"""Recover source fields and build one clean, nullable 32-column DataFrame."""

import csv
import gc
import hashlib
import ipaddress
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import compute as pc
from pyarrow import csv as arrow_csv

from .config import RAW_DIR
from .data_loader import DEFAULT_INPUT, SKIP_NAMES, UNSW_RAW_NAMES
from .schema import ALIASES, CANONICAL_COLUMNS, UNSW_RAW_HEADERS, useful_columns


DEFAULT_RAW = RAW_DIR
TEXT_COLUMNS = {"timestamp", "src_ip", "dst_ip", "protocol", "label",
                "attack_category", "attack_technique", "source_dataset"}
COUNT_COLUMNS = {"src_port", "dst_port", "fwd_packets", "bwd_packets", "fwd_bytes",
                 "bwd_bytes", "syn_flag", "ack_flag", "rst_flag", "fin_flag", "psh_flag"}
TARGET_COLUMNS = {"label", "attack_category", "attack_technique"}
MISSING = ["", "-", "?", "nan", "null", "none", "na", "n/a"]
NUMBER = r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$"
PROTOCOLS = {"6": "tcp", "17": "udp", "1": "icmp", "58": "icmpv6",
             "50": "esp", "51": "ah", "132": "sctp", "33": "dccp", "0": "hopopt"}
BENIGN = {"benign", "normal", "0", "false"}
ATTACK_NAMES = {"ddos", "portscan", "bot", "infiltration", "infilteration",
                "web attack brute force", "web attack xss", "web attack sql injection",
                "ftp patator", "ssh patator", "dos hulk", "dos goldeneye", "dos slowloris",
                "dos slowhttptest", "heartbleed", "dos attacks hulk", "dos attacks slowhttptest",
                "brute force web", "brute force xss", "sql injection", "ddos attacks loic http",
                "dos attacks goldeneye", "dos attacks slowloris", "ftp bruteforce",
                "ssh bruteforce", "ddos attack hoic", "ddos attack loic udp",
                "exploits", "fuzzers", "reconnaissance", "generic", "dos", "shellcode",
                "backdoor", "backdoors", "analysis", "worms", "attack", "malicious"}
UNSW_CLASSES = {0: "Benign", 1: "Analysis", 2: "Backdoor", 3: "DoS", 4: "Exploits",
                5: "Fuzzers", 6: "Generic", 7: "Reconnaissance", 8: "Shellcode", 9: "Worms"}
EXTRA_ALIASES = {
    "src_ip": ["conn-src_ip_zeek", "conn-src_ip"],
    "src_port": ["conn-src_port_zeek", "conn-src_port"],
    "dst_ip": ["conn-dest_ip_zeek", "conn-dest_ip"],
    "dst_port": ["dest_port", "conn-dest_port_zeek", "conn-dest_port"],
    "timestamp": ["Stime"],
    "attack_category": ["mitre_attack_tactics"],
    "fwd_packet_len_mean": ["smeansz"], "bwd_packet_len_mean": ["dmeansz"],
    "_uid": ["uid", "conn-uid"],
    "_variance": ["Packet Length Variance", "Pkt Len Var"],
}


def _array(series):
    return series.array.__arrow_array__()


def _series(array):
    return pd.Series(array, dtype=pd.ArrowDtype(array.type))


def _strings(values):
    array = pc.utf8_trim_whitespace(_array(values))
    return pc.if_else(pc.is_in(pc.utf8_lower(array), value_set=pa.array(MISSING)),
                      pa.scalar(None, pa.string()), array)


def _map_strings(values, function, output_type=pa.string()):
    """Apply Python rules only to distinct strings, not every dataset row."""
    encoded = pc.dictionary_encode(_array(values)).combine_chunks()
    mapped = pa.array([function(value) for value in encoded.dictionary.to_pylist()], type=output_type)
    return _series(pc.take(mapped, encoded.indices))


def _token(value):
    return re.sub(r"[^a-z0-9]+", " ", (value or "").casefold()).strip()


def _family(relative):
    name = relative.casefold()
    if "uwf" in name:
        return "uwf"
    if "cic-version" in name or "cicflowmeter_out" in name:
        return "unsw_cic"
    if Path(relative).name.casefold() in UNSW_RAW_NAMES:
        return "unsw_original"
    if "cic-2017" in name or "cic-2018" in name:
        return "cic"
    return "generic"


def _mapping(header):
    lookup = {name.strip().lstrip("\ufeff").casefold(): index for index, name in enumerate(header)}
    result = {}
    for column in [*CANONICAL_COLUMNS, "_uid", "_variance"]:
        aliases = [column, *ALIASES.get(column, []), *EXTRA_ALIASES.get(column, [])]
        # Directional IATs and average packet size are different measurements.
        aliases = [name for name in aliases if name.casefold() not in {
            "fwd iat mean", "bwd iat mean", "fwd iat std", "bwd iat std",
            "fwd iat max", "bwd iat max", "fwd iat min", "bwd iat min",
            "average packet size", "packet length variance", "fwd psh flags", "bwd psh flags"}]
        if column == "_variance":
            aliases = EXTRA_ALIASES[column]
        for alias in aliases:
            index = lookup.get(alias.strip().casefold())
            if index is not None:
                result[column] = index
                break
    return result


def _record_identities(path, encoding, inject, expected_rows):
    """Fingerprint complete source records without retaining their extra columns."""
    with path.open(encoding="utf-8-sig" if encoding == "utf8" else encoding, newline="") as stream:
        reader = csv.reader(stream)
        if not inject:
            next(reader, None)
        identities = np.fromiter((int.from_bytes(hashlib.blake2b(
            repr(row).encode("utf8"), digest_size=8).digest(), "little")
            for row in reader if row), dtype=np.uint64)
    if len(identities) != expected_rows:
        raise ValueError("Source record counts disagree; duplicate identities cannot be aligned")
    return identities


def _read_source(path):
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        header = next(csv.reader(stream), [])
    mapping = _mapping(header)
    inject = (path.name.casefold() in UNSW_RAW_NAMES and len(header) == len(UNSW_RAW_HEADERS)
              and len(useful_columns.intersection(mapping)) < 2)
    if inject:
        header = UNSW_RAW_HEADERS
        mapping = _mapping(header)
    if len(useful_columns.intersection(mapping)) < 2:
        raise ValueError(f"No recognizable flow schema in {path}")
    # Synthetic names also handle duplicate, unused headers in original CIC files.
    names = [f"field_{i}" for i in range(len(header))]
    selected = sorted(set(mapping.values()))
    options = arrow_csv.ConvertOptions(
        include_columns=[names[i] for i in selected],
        column_types={names[i]: pa.string() for i in selected}, strings_can_be_null=False)
    encoding = "utf8"
    try:
        table = arrow_csv.read_csv(str(path), read_options=arrow_csv.ReadOptions(
            column_names=names, skip_rows=0 if inject else 1), convert_options=options)
    except pa.ArrowInvalid as error:
        if "utf8" not in str(error).casefold():
            raise
        encoding = "cp1252"
        table = arrow_csv.read_csv(str(path), read_options=arrow_csv.ReadOptions(
            column_names=names, skip_rows=0 if inject else 1, encoding=encoding), convert_options=options)
    frame = pd.DataFrame({column: _series(table[names[index]]) for column, index in mapping.items()})
    if "_uid" not in mapping:
        # Reduced feature projections can coincide for distinct original records.
        frame["_raw_identity"] = _record_identities(path, encoding, inject, len(frame))
    return frame, {column: header[index] for column, index in mapping.items()}, encoding


def _numeric(values, integer=False):
    text = _strings(values)
    valid = pc.fill_null(pc.match_substring_regex(text, NUMBER), False)
    numbers = pc.cast(pc.if_else(valid, text, pa.scalar(None, pa.string())), pa.float64())
    finite = pc.fill_null(pc.is_finite(numbers), False)
    acceptable = pc.and_(finite, pc.fill_null(pc.greater_equal(numbers, 0), False))
    if integer:
        acceptable = pc.and_(acceptable, pc.fill_null(pc.equal(numbers, pc.floor(numbers)), False))
        acceptable = pc.and_(acceptable, pc.fill_null(pc.less(numbers, float(2**64)), False))
    bad = int(pc.sum(pc.and_(pc.is_valid(text), pc.invert(acceptable))).as_py() or 0)
    return _series(pc.if_else(acceptable, numbers, pa.scalar(None, pa.float64()))), bad


def _timestamp(values, source_column):
    text = _strings(values)
    numeric = pc.fill_null(pc.match_substring_regex(text, NUMBER), False)
    all_numeric = bool(pc.any(numeric).as_py()) and bool(pc.all(pc.or_(numeric, pc.is_null(text))).as_py())
    if source_column.casefold() in {"ts", "conn-ts", "stime"} or all_numeric:
        numbers, _ = _numeric(_series(text))
        array = _array(numbers)
        valid = pc.fill_null(pc.less_equal(array, 253402300799), False)
        microseconds = pc.cast(pc.round(pc.multiply(pc.if_else(valid, array, None), 1_000_000)), pa.int64())
        timestamp = pc.cast(pc.cast(microseconds, pa.timestamp("us")), pa.string())
        return _series(pc.binary_join_element_wise(timestamp, "Z", ""))
    # Parse distinct formatted timestamps once. Local timestamps keep their local time.
    encoded = pc.dictionary_encode(text).combine_chunks()
    parsed = pd.to_datetime(pd.Series(encoded.dictionary.to_pylist()), format="mixed",
                            dayfirst=True, errors="coerce")
    # ISO text retains explicit offsets; no timezone is invented for CIC timestamps.
    formatted = pa.array([None if pd.isna(value) else value.isoformat() for value in parsed], pa.string())
    return _series(pc.take(formatted, encoded.indices))


def _valid_ip(value):
    if not value or value.casefold() in MISSING:
        return None
    try:
        return str(ipaddress.ip_address(value.strip()))
    except ValueError:
        return None


def _category(value, namespace):
    token = _token(value)
    if not token or token in MISSING or token == "duplicate":
        return None
    if token in BENIGN:
        return "benign"
    token = {"infilteration": "infiltration", "backdoors": "backdoor"}.get(token, token)
    return f"{namespace}:{token.replace(' ', '_')}"


def _clean_source(raw, mapping, relative, recovered, family=None):
    rows = len(raw)
    blank = np.ones(rows, dtype=bool)
    header = np.ones(rows, dtype=bool)
    for column in raw:
        if column == "_raw_identity":
            continue
        values = pc.utf8_trim_whitespace(_array(raw[column]))
        if column != "source_dataset":
            blank &= np.asarray(pc.fill_null(pc.equal(values, ""), True))
        header &= np.asarray(pc.fill_null(pc.equal(pc.utf8_lower(values), mapping[column].strip().casefold()), False))
    keep = ~(blank | header)
    if not keep.all():
        raw = raw.loc[keep].reset_index(drop=True)
    kind = family or _family(relative)
    scope = str(Path(relative).parent) if kind in {"uwf", "unsw_original"} else relative
    identity_columns = [column for column in raw if column not in {"source_dataset", "_raw_identity"}]
    if kind == "uwf" and "_uid" in raw:
        identity_columns = [column for column in identity_columns if column not in TARGET_COLUMNS]
    identity = (raw["_raw_identity"].to_numpy().copy() if "_raw_identity" in raw
                else pd.util.hash_pandas_object(raw[sorted(identity_columns)], index=False).to_numpy())
    if kind == "uwf":
        uid_missing = (raw["_uid"].str.strip().str.lower().isin(MISSING).fillna(True).to_numpy(dtype=bool)
                       if "_uid" in raw else np.ones(len(raw), dtype=bool))
        # Missing connection IDs do not establish that separate host events are duplicates.
        salt = int.from_bytes(hashlib.blake2b(relative.encode(), digest_size=8).digest(), "little")
        identity[uid_missing] ^= (np.arange(len(raw), dtype=np.uint64) ^ np.uint64(salt))[uid_missing]
    data = pd.DataFrame(index=raw.index)
    invalid = {}
    empty = _series(pa.nulls(len(raw), pa.string()))
    for column in CANONICAL_COLUMNS:
        source = raw[column] if column in raw else empty
        if column not in TEXT_COLUMNS:
            values, bad = _numeric(source, column in COUNT_COLUMNS)
            invalid[column] = bad
            data[column] = values
        else:
            data[column] = _series(_strings(source))
    data["protocol"] = _map_strings(data["protocol"], lambda value: PROTOCOLS.get(value, value.casefold()) if value else None)
    for column in ("src_ip", "dst_ip"):
        data[column] = _map_strings(data[column], _valid_ip)
    data["timestamp"] = (_timestamp(raw["timestamp"], mapping["timestamp"]) if "timestamp" in raw else empty)
    if kind in {"cic", "unsw_cic"}:
        for column in ("duration", "flow_iat_mean", "flow_iat_std", "flow_iat_max", "flow_iat_min"):
            data[column] = _series(pc.divide(_array(data[column]), 1_000_000))
    for column in ("src_port", "dst_port"):
        ports = _array(data[column])
        transport = data["protocol"].isin(["tcp", "udp", "sctp", "dccp"]) | data["protocol"].isna()
        valid = pc.and_(pa.array(transport), pc.fill_null(pc.less_equal(ports, 65535), False))
        data[column] = _series(pc.cast(pc.if_else(valid, ports, None), pa.uint16()))
    for prefix in ("packet_len", "flow_iat"):
        inverted = (data[f"{prefix}_min"] > data[f"{prefix}_max"]).fillna(False)
        for suffix in ("min", "max"):
            data[f"{prefix}_{suffix}"] = _series(pc.if_else(pa.array(inverted), None, _array(data[f"{prefix}_{suffix}"])))
        invalid[f"{prefix}_inverted"] = int(inverted.sum())
    derived = {}
    if "packet_len_std" not in raw and "_variance" in raw:
        variance, _ = _numeric(raw["_variance"])
        data["packet_len_std"] = _series(pc.sqrt(_array(variance)))
        derived["packet_len_std"] = int(data["packet_len_std"].notna().sum())
    for column, left, right in (("flow_bytes_per_sec", "fwd_bytes", "bwd_bytes"),
                                ("flow_packets_per_sec", "fwd_packets", "bwd_packets")):
        duration = _array(data["duration"])
        valid = pc.fill_null(pc.greater(duration, 0), False)
        estimate = pc.divide(pc.add(_array(data[left]), _array(data[right])), pc.if_else(valid, duration, None))
        estimate = pc.if_else(pc.fill_null(pc.is_finite(estimate), False), estimate, None)
        derived[column] = int(pc.sum(pc.and_(pc.is_null(_array(data[column])), pc.is_valid(estimate))).as_py() or 0)
        data[column] = _series(pc.coalesce(_array(data[column]), estimate))
    namespace = "mitre" if kind == "uwf" else "unsw" if kind.startswith("unsw") else "cic" if kind == "cic" else "source"
    original_label = raw["label"] if "label" in raw else empty
    def binary(value):
        token = _token(value)
        if token in BENIGN:
            return 0
        if token in {"1", "true"} or token in ATTACK_NAMES:
            return 1
        return None
    data["label"] = _map_strings(original_label, binary, pa.uint8())
    data["attack_category"] = _map_strings(raw["attack_category"] if "attack_category" in raw else empty,
                                          lambda value: _category(value, namespace))
    if kind == "uwf" and mapping.get("attack_category", "").casefold() == "mitre_attack_tactics":
        data["label"] = _map_strings(raw["attack_category"], lambda value: 0 if _token(value) == "none"
                                     else 1 if _category(value, "mitre") else None, pa.uint8())
    elif kind == "uwf" and Path(relative).name.casefold() == "benign.csv" and "label" not in raw:
        # Publisher-provided Benign.csv exports have no inline binary label.
        data["label"] = _series(pa.array(np.zeros(len(raw), dtype=np.uint8)))
    fallback = _map_strings(original_label, lambda value: _category(value, namespace)
                            if _token(value) in ATTACK_NAMES - {"attack", "malicious"} else None)
    data["attack_category"] = _series(pc.coalesce(_array(data["attack_category"]), _array(fallback)))
    data["attack_category"] = _series(pc.if_else(pc.fill_null(pc.equal(_array(data["label"]), 0), False),
                                                 "benign", _array(data["attack_category"])))
    data["attack_technique"] = _map_strings(data["attack_technique"], lambda value: value.strip()
                                           if value and _token(value) != "duplicate" else None)
    for column in COUNT_COLUMNS - {"src_port", "dst_port"}:
        values = _array(data[column])
        maximum = pc.max(values).as_py() or 0
        dtype = pa.uint32() if maximum < 2**32 else pa.uint64()
        # Safe casting rejects integer overflow rather than wrapping values.
        data[column] = _series(pc.cast(values, dtype, safe=True))
    data["source_dataset"] = _series(pa.DictionaryArray.from_arrays(
        pa.array(np.zeros(len(raw), dtype=np.int32)), pa.array([scope])))
    data["_identity"] = identity
    info = {"file": relative, "source": scope, "family": kind, "input_rows": rows,
            "empty_rows_removed": int(blank.sum()), "headers_removed": int(header.sum()),
            "raw_recovery": recovered, "invalid_measurements": sum(invalid.values()),
            "invalid_details": "; ".join(f"{column}: {count}" for column, count in invalid.items() if count),
            "derived_values": sum(derived.values()), "rows": len(data),
            "derived_details": "; ".join(f"{column}: {count}" for column, count in derived.items() if count),
            "unavailable_columns": "; ".join(column for column in CANONICAL_COLUMNS
                                               if column != "source_dataset" and column not in mapping)}
    return data, info


def _consolidate(data, family):
    candidates = data["_identity"].duplicated(keep=False)
    remove = np.zeros(len(data), dtype=bool)
    if candidates.any():
        repeated = data.loc[candidates].duplicated([*CANONICAL_COLUMNS, "_identity"])
        remove[data.loc[candidates].index[repeated]] = True
    exact = int(remove.sum())
    if exact:
        data = data.loc[~remove].reset_index(drop=True)
    merged = conflicts = 0
    if family == "uwf":
        candidates = data["_identity"].duplicated(keep=False)
        updates = {column: {} for column in TARGET_COLUMNS}
        remove = np.zeros(len(data), dtype=bool)
        features = [column for column in CANONICAL_COLUMNS if column not in TARGET_COLUMNS]
        for indices in data.loc[candidates].groupby("_identity", sort=False).groups.values():
            group = data.loc[indices]
            if len(group[features].drop_duplicates()) != 1:
                continue
            first = indices[0]
            labels = group["label"].dropna().unique().tolist()
            updates["label"][first] = labels[0] if len(labels) == 1 else None
            conflicts += len(labels) > 1
            for column in ("attack_category", "attack_technique"):
                values = sorted({part for value in group[column].dropna() for part in value.split(";")})
                updates[column][first] = ";".join(values) or None
            remove[indices[1:]] = True
            merged += len(indices) - 1
        for column, changes in updates.items():
            if changes:
                mask = np.zeros(len(data), dtype=bool)
                positions = sorted(changes)
                mask[positions] = True
                values = pa.array([changes[index] for index in positions], type=_array(data[column]).type)
                data[column] = _series(pc.replace_with_mask(_array(data[column]), pa.array(mask), values))
        if merged:
            data = data.loc[~remove].reset_index(drop=True)
    return data.drop(columns="_identity"), exact, merged, conflicts


def load_clean_dataframe(input_dir=DEFAULT_INPUT, raw_dir=DEFAULT_RAW):
    """Return a combined DataFrame; cleaning statistics are in attrs['cleaning']."""
    root, raw_root = Path(input_dir).resolve(), Path(raw_dir).resolve() if raw_dir else None
    files = [root] if root.is_file() else sorted(root.rglob("*.csv"))
    files = [path for path in files if path.name.casefold() not in SKIP_NAMES]
    if not files:
        raise FileNotFoundError(f"No eligible CSV files in {root}")
    selected_files = set(files)
    groups, report, excluded = {}, [], []
    for path in files:
        relative = str(path.relative_to(root)) if root.is_dir() else path.name
        for base in (DEFAULT_INPUT.resolve(), DEFAULT_RAW.resolve()):
            if path.is_relative_to(base):
                relative = str(path.relative_to(base))
                break
        if "machinelearningcve" in relative.casefold():
            counterpart = path.parent.parent / "GeneratedLabelledFlows" / "TrafficLabelling" / path.name
            if counterpart in selected_files:
                excluded.append({"file": relative, "reason": "Alternate CIC2017 export; retained fuller GL version"})
                continue
        if path.name.casefold() == "data.csv" and (path.parent / "CICFlowMeter_out.csv") in selected_files:
            excluded.append({"file": relative, "reason": "Subset of retained CICFlowMeter_out.csv"})
            continue
        counterpart = raw_root / relative if raw_root else path
        source = counterpart if counterpart.is_file() else path
        print(f"Cleaning: {relative}", flush=True)
        try:
            raw, mapping, encoding = _read_source(source)
            if path.name.casefold() == "data.csv" and "label" not in raw:
                labels, _, _ = _read_label_file(source.parent / "Label.csv")
                if len(labels) != len(raw):
                    raise ValueError("Data.csv and Label.csv row counts differ; cannot align labels")
                raw["label"] = labels
                mapping["label"] = "Label"
            frame, info = _clean_source(raw, mapping, relative, source != path, _family(str(path)))
            info["encoding"] = encoding
        except (OSError, ValueError, pa.ArrowException) as error:
            raise ValueError(f"Could not clean {relative}: {error}") from error
        groups.setdefault(info["source"], []).append(frame)
        report.append(info)
        del raw, frame
        gc.collect()
    frames, consolidation = [], []
    while groups:
        scope = next(iter(groups))
        source_frames = groups.pop(scope)
        data = pd.concat(source_frames, ignore_index=True, copy=False)
        del source_frames
        family = next(info["family"] for info in report if info["source"] == scope)
        data, exact, merged, conflicts = _consolidate(data, family)
        for column in ("protocol", "attack_category", "attack_technique"):
            data[column] = _series(pc.dictionary_encode(_array(data[column])))
        consolidation.append({"source": scope, "rows": len(data), "exact_duplicates_removed": exact,
                              "connections_merged": merged, "label_conflicts": conflicts})
        frames.append(data)
        del data
        gc.collect()
    data = pd.concat(frames, ignore_index=True, copy=False).reindex(columns=CANONICAL_COLUMNS)
    data.attrs["cleaning"] = {"files": report, "sources": consolidation, "excluded": excluded}
    return data


def _read_label_file(path):
    table = arrow_csv.read_csv(str(path), convert_options=arrow_csv.ConvertOptions(
        column_types={"Label": pa.string()}, strings_can_be_null=False))
    labels = _series(table["Label"])
    labels = _map_strings(labels, lambda value: UNSW_CLASSES.get(int(value)) if value.isdecimal() else None)
    return labels, {}, "utf8"
