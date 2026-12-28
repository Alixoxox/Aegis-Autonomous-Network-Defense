"""Build nullable 32-column data, preserving the legacy and new-source workflows."""

import csv
from collections import Counter
from contextlib import closing, contextmanager, nullcontext
import gc
import hashlib
import ipaddress
import json
import os
from itertools import chain, islice
from pathlib import Path
import re
import sqlite3
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import compute as pc
from pyarrow import csv as arrow_csv
from pyarrow import parquet as pq

from config import RAW_DIR
from .data_loader import DEFAULT_INPUT, SKIP_NAMES, UNSW_RAW_NAMES
from .schema import (ALIASES, NEW_DATASET_ALIASES, CANONICAL_COLUMNS, UNSW_RAW_HEADERS,
                     useful_columns, new_dataset_type)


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

ORIGINAL_UNSW_SOURCE = "unsw-nb15-[Orgional-2015]"
NEW_NUMERIC_LABELS = {"bot-iot", "ton-iot", "hikari2021", "litnet-2020"}
DAPT_ATTACKS = {"account bruteforce", "account discovery", "backdoor", "csrf",
                "command injection", "data exfiltration", "directory bruteforce",
                "malware download", "network scan", "privilege escalation",
                "sql injection", "web vulnerability scan"}
CIC_DDOS_ATTACKS = {"drdos dns", "drdos ldap", "drdos mssql", "drdos netbios",
                    "drdos ntp", "drdos snmp", "drdos ssdp", "drdos udp",
                    "ldap", "mssql", "netbios", "portmap", "portscan", "udp",
                    "udp lag", "udplag", "syn", "tftp", "webddos"}


def _stream_schema():
    fields = []
    for name in CANONICAL_COLUMNS:
        dtype = (pa.uint8() if name == "label" else pa.string() if name in TEXT_COLUMNS
                 else pa.uint16() if name in {"src_port", "dst_port"}
                 else pa.uint64() if name in COUNT_COLUMNS else pa.float64())
        fields.append(pa.field(name, dtype))
    return pa.schema(fields)


def _array(series):
    array = series.array
    if hasattr(array, "__arrow_array__"):
        return array.__arrow_array__()
    return pa.chunked_array([pa.array(series, from_pandas=True)])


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


def _mapping(header, dataset=None):
    lookup = {name.strip().lstrip("\ufeff").casefold(): index for index, name in enumerate(header)}
    aliases_by_column = {**ALIASES, **NEW_DATASET_ALIASES.get(dataset, {})}
    result = {}
    for column in [*CANONICAL_COLUMNS, "_uid", "_variance"]:
        aliases = [column, *aliases_by_column.get(column, []), *EXTRA_ALIASES.get(column, [])]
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


def _read_source(path, dataset=None):
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        header = next(csv.reader(stream), [])

    dapt_headerless = (
        dataset == "dapt2020"
        and path.name.casefold() == "enp0s3-pvt-thursday.pcap_flow.csv"
        and not any(name.strip().lstrip("\ufeff").casefold() == "src ip" for name in header)
    )
    if dapt_headerless:
        reference = path.parent / "enp0s3-public-thursday.pcap_Flow.csv"
        with reference.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
            header = next(csv.reader(stream), [])
        if len(header) != 85:
            raise ValueError(f"DAPT reference header must contain 85 columns: {reference}")

    inject_unsw = (
        path.name.casefold() in UNSW_RAW_NAMES
        and len(header) == len(UNSW_RAW_HEADERS)
        and len(useful_columns.intersection(_mapping(header, dataset))) < 2
    )
    if inject_unsw:
        header = UNSW_RAW_HEADERS

    inject = dapt_headerless or inject_unsw
    mapping = _mapping(header, dataset)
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


def _timestamp(values, source_column, *, cic_ddos=False, iso=False):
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
    values = pd.Series(encoded.dictionary.to_pylist())
    parsed = pd.to_datetime(values, format="ISO8601", errors="coerce") if iso else None
    # These new CIC exports spell dates as year/day/month. Keep the existing
    # day-first interpretation while avoiding dateutil's per-value parsing.
    if not iso and cic_ddos and len(values) and values.str.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2} (?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]\.[0-9]{1,6}").all():
        parsed = pd.to_datetime(values, format="%Y-%d-%m %H:%M:%S.%f", errors="coerce")
        if parsed.isna().any():
            parsed = None
    if parsed is None:
        parsed = pd.to_datetime(values, format="mixed", dayfirst=True, errors="coerce")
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
                else pd.util.hash_pandas_object(raw[sorted(identity_columns)], index=False).to_numpy().copy())
    if kind == "uwf":
        if identity.dtype.kind not in "iu":
            identity = np.fromiter((int.from_bytes(value[:8], "little") for value in identity), dtype=np.uint64, count=len(identity))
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
    timestamp_column = {"bot-iot": "stime", "ton-iot": "ts"}.get(kind, mapping.get("timestamp", ""))
    data["timestamp"] = (_timestamp(raw["timestamp"], timestamp_column, cic_ddos=kind == "cicddos2019", iso=kind == "litnet-2020")
                         if "timestamp" in raw else empty)
    if kind in {"cic", "unsw_cic", "cicddos2019", "dapt2020", "hikari2021"}:
        time_columns = ["flow_iat_mean", "flow_iat_std", "flow_iat_max", "flow_iat_min"]
        if kind != "hikari2021":
            time_columns.insert(0, "duration")
        for column in time_columns:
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
    namespace = ("mitre" if kind == "uwf" else "unsw" if kind.startswith("unsw")
                 else "cic" if kind in {"cic", "cicddos2019"}
                 else kind.replace("-", "_") if kind in NEW_NUMERIC_LABELS | {"dapt2020"} else "source")
    original_label = raw["label"] if "label" in raw else empty
    attacks = (DAPT_ATTACKS if kind == "dapt2020" else ATTACK_NAMES | CIC_DDOS_ATTACKS
               if kind == "cicddos2019" else ATTACK_NAMES)
    def binary(value):
        if kind in NEW_NUMERIC_LABELS:
            literal = (value or "").strip()
            return int(literal) if literal in {"0", "1"} else None
        token = _token(value)
        if token in BENIGN:
            return 0
        if token in {"1", "true"} or token in attacks:
            return 1
        return None
    data["label"] = _map_strings(original_label, binary, pa.uint8())
    data["attack_category"] = _map_strings(raw["attack_category"] if "attack_category" in raw else empty,
                                          lambda value: _category(value, namespace))
    if kind == "uwf" and "uwf-hostdata25" in relative.casefold() and "label" in raw and "attack_category" in raw:
        duplicate = raw["label"].map(_token).eq("duplicate")
        tactic = raw["attack_category"].map(lambda value: _category(value, "mitre"))
        evidenced_attack = duplicate & tactic.notna() & tactic.ne("benign")
        data.loc[evidenced_attack, "label"] = 1
    fallback = _map_strings(original_label, lambda value: _category(value, namespace)
                            if _token(value) in attacks - {"attack", "malicious"} else None)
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
            family = new_dataset_type(path) or _family(relative)
            raw, mapping, encoding = _read_source(source, family)
            if path.name.casefold() == "data.csv" and "label" not in raw:
                labels, _, _ = _read_label_file(source.parent / "Label.csv")
                if len(labels) != len(raw):
                    raise ValueError("Data.csv and Label.csv row counts differ; cannot align labels")
                raw["label"] = labels
                mapping["label"] = "Label"
            frame, info = _clean_source(raw, mapping, relative, source != path, family)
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


def _source_fingerprints(path, family):
    """Yield full raw-record identities in normalized row order, with header flags."""
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
    encoding = (
        "cp1252"
        if family == "cic" and "webattacks" in path.name.casefold()
        else "utf-8-sig"
    )
    with path.open(encoding=encoding, newline="") as stream:
        reader = csv.reader(stream, strict=True)
        first = next(reader, None)
        if not first:
            raise ValueError(f"Empty raw counterpart: {path}")
        headerless = family in {"bot-iot", "litnet-2020"} or (
            family == "dapt2020" and path.name.casefold() == "enp0s3-pvt-thursday.pcap_flow.csv"
            and first[0].strip().casefold() != "flow id")
        width = 35 if family == "bot-iot" else 85 if headerless else len(first)
        for position, row in enumerate(chain((first,), reader) if headerless else reader, 1):
            if len(row) != width:
                raise ValueError(f"Raw record {position}: expected {width} fields, got {len(row)}")
            yield hashlib.blake2b(repr(row).encode("utf8"), digest_size=16).digest(), not headerless and row == first


def _normalized_batches(path, batch_size):
    options = arrow_csv.ConvertOptions(column_types={name: pa.string() for name in CANONICAL_COLUMNS},
                                       strings_can_be_null=False)
    with arrow_csv.open_csv(str(path), read_options=arrow_csv.ReadOptions(
            block_size=16 * 1024 * 1024, use_threads=False), convert_options=options) as reader:
        if reader.schema.names != CANONICAL_COLUMNS:
            raise ValueError(f"Input must have the canonical 32-column header: {path}")
        for batch in reader:
            for start in range(0, len(batch), batch_size):
                yield batch.slice(start, batch_size).to_pandas(types_mapper=pd.ArrowDtype)


def _checked_stream_table(table):
    table = table.cast(_stream_schema(), safe=True)
    for field in table.schema:
        if field.name not in TEXT_COLUMNS:
            values = table[field.name]
            invalid = pc.and_(pc.is_valid(values), pc.or_(pc.invert(pc.is_finite(values)), pc.less(values, 0)))
            if pc.any(invalid).as_py():
                raise ValueError(f"Non-finite or negative cleaned values in {field.name}")
    if pc.any(pc.and_(pc.is_valid(table["label"]), pc.invert(pc.is_in(
            table["label"], value_set=pa.array([0, 1], pa.uint8()))))).as_py():
        raise ValueError("Cleaned labels must be 0, 1, or null")
    return table


def write_clean_streaming(input_dir, raw_dir, output_dir, *, base_parquet=None, batch_size=100_000, resume=False):
    """Clean the six new datasets and optionally append retained base rows, with bounded RAM."""
    root, raw_root, output = (Path(value).resolve() for value in (input_dir, raw_dir, output_dir))
    base = Path(base_parquet).resolve() if base_parquet is not None else None
    if batch_size < 1 or batch_size > 100_000:
        raise ValueError("Streaming batch size must be between 1 and 100,000")
    if not root.is_dir() or not raw_root.is_dir():
        raise ValueError("Normalized and raw input directories must exist")
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in (root, raw_root)):
        raise ValueError("Output directory must be separate from both input directories")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    if base is not None:
        if not base.is_file() or base.is_relative_to(output):
            raise ValueError("Base Parquet must exist outside the new output directory")
        if pq.ParquetFile(base).schema_arrow.names != CANONICAL_COLUMNS:
            raise ValueError("Base Parquet must have the canonical 32-column schema")
    candidates = sorted(path for path in root.rglob("*.csv") if path.is_file())
    files, pre_excluded = [], []
    for path in candidates:
        relative = str(path.relative_to(root))
        if "machinelearningcve" in relative.casefold() and "cic-2017" in {part.casefold() for part in path.parts}:
            pre_excluded.append(dict(file=relative, source=relative, rows=0,
                                     reason="Alternate CIC2017 export; retained fuller TrafficLabelling export"))
            continue
        raw_path = raw_root / path.relative_to(root)
        if not raw_path.is_file():
            raise ValueError(f"Missing raw counterpart: {path.relative_to(root)}")
        family = new_dataset_type(path) or new_dataset_type(raw_path)
        if family is None:
            raise ValueError(f"Unsupported streaming input: {path}")
        files.append((path, family))
    if not files:
        raise ValueError(f"No supported CSV inputs in {root}")

    summary = dict(base_input_rows=0, base_retained=0, base_excluded=0, new_input_rows=0,
                   exact_duplicates_removed=0, empty_rows_removed=0, headers_removed=0,
                   rows=0, files=len(files))
    missing, distribution, duplicates = Counter(), Counter(), Counter()
    file_reports, excluded = [], list(pre_excluded)

    def write_batch(table, writer):
        if not len(table):
            return
        table = _checked_stream_table(table)
        writer.write_table(table, row_group_size=batch_size)
        summary["rows"] += len(table)
        for name in CANONICAL_COLUMNS:
            missing[name] += table[name].null_count
        counts = table.select(["source_dataset", "label", "attack_category", "attack_technique"])
        counts = counts.append_column("rows", pa.repeat(pa.scalar(1, pa.int64()), len(table)))
        for record in counts.group_by(counts.column_names[:-1]).aggregate([("rows", "sum")]).to_pylist():
            key = tuple(record[name] for name in ("source_dataset", "label", "attack_category", "attack_technique"))
            distribution[key] += record["rows_sum"]

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}-parts"
    context = nullcontext(staging) if resume else tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent)
    with context as temporary:
        work = Path(temporary).resolve()
        if work.parent != output.parent:
            raise ValueError("Temporary output escaped its intended parent")
        work.mkdir(exist_ok=True)
        completed = []
        state_file = work / "state.json"
        part_names = (["0000-base"] if base is not None else []) + [f"{index:04d}-input" for index in range(1, len(files) + 1)]
        if resume:
            def signature(path):
                stat = path.stat()
                return [str(path), stat.st_size, stat.st_mtime_ns]
            manifest = dict(version=1, normalized=str(root), raw=str(raw_root),
                            code=hashlib.sha256(Path(__file__).read_bytes() + Path(__file__).with_name("schema.py").read_bytes()).hexdigest(),
                            base=signature(base) if base is not None else None,
                            inputs=[[signature(path), signature(raw_root / path.relative_to(root))] for path, _ in files])
            (work / "parts").mkdir(exist_ok=True)
            if state_file.exists():
                state = json.loads(state_file.read_text(encoding="utf-8"))
                if state["manifest"] != manifest:
                    raise ValueError(f"Resume inputs or cleaning code changed; use a new output directory: {work}")
                completed = state["completed"]
                if completed != part_names[:len(completed)]:
                    raise ValueError(f"Invalid completed part order in {state_file}")
                saved_rows = 0
                for name in completed:
                    with pq.ParquetFile(work / "parts" / f"{name}.parquet") as part:
                        if part.schema_arrow != _stream_schema():
                            raise ValueError(f"Invalid completed part schema: {name}")
                        saved_rows += part.metadata.num_rows
                summary.update(state["summary"])
                if saved_rows != summary["rows"]:
                    raise ValueError("Completed part row counts do not match the resume state")
                missing.update(state["missing"])
                distribution.update({tuple(key): rows for key, rows in state["distribution"]})
                duplicates.update(state["duplicates"])
                file_reports.extend(state["file_reports"])
                excluded = state["excluded"]
                print(f"Resuming: {len(completed)}/{len(part_names)} completed parts; {saved_rows:,} saved rows", flush=True)
            else:
                print(f"Resume checkpoints: {work}", flush=True)

        def save_state():
            state = dict(manifest=manifest, completed=completed, summary=summary, missing=dict(missing),
                         distribution=list(distribution.items()), duplicates=dict(duplicates),
                         file_reports=file_reports, excluded=excluded)
            temporary_state = state_file.with_suffix(".json.tmp")
            with temporary_state.open("w", encoding="utf-8") as stream:
                json.dump(state, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            temporary_state.replace(state_file)

        @contextmanager
        def part_writer(name):
            if not resume:
                yield writer
                return
            if name in completed:
                print(f"  Reusing completed part: {name}", flush=True)
                yield None
                return
            target = work / "parts" / f"{name}.parquet"
            partial = target.with_suffix(".parquet.tmp")
            with pq.ParquetWriter(partial, _stream_schema(), compression="zstd",
                    use_dictionary=["protocol", "attack_category", "attack_technique", "source_dataset"]) as part:
                yield part
            with partial.open("rb+") as stream:
                os.fsync(stream.fileno())
            partial.replace(target)
            completed.append(name)
            save_state()
            print(f"  Checkpoint saved: {len(completed)}/{len(part_names)} parts", flush=True)

        writer_context = nullcontext(None) if resume else pq.ParquetWriter(
            work / "cleaned.parquet", _stream_schema(), compression="zstd",
            use_dictionary=["protocol", "attack_category", "attack_technique", "source_dataset"])
        # A shutdown may corrupt the disposable index. Completed part files are the checkpoint.
        (work / "seen.sqlite").unlink(missing_ok=True)
        with closing(sqlite3.connect(work / "seen.sqlite")) as database, writer_context as writer:
            # This database is disposable. A failed run never publishes its Parquet.
            database.execute("PRAGMA journal_mode=OFF")
            database.execute("PRAGMA synchronous=OFF")
            database.execute("PRAGMA cache_size=-65536")
            if base is not None:
                with part_writer("0000-base") as current_writer:
                    if current_writer is not None:
                        original = pq.ParquetFile(base)
                        print(f"Reusing base: {base} ({original.metadata.num_rows:,} rows)", flush=True)
                        for batch in original.iter_batches(batch_size=batch_size, use_threads=False):
                            table = pa.Table.from_batches([batch])
                            source = pc.cast(table["source_dataset"], pa.string())
                            omit = pc.fill_null(pc.equal(source, ORIGINAL_UNSW_SOURCE), False)
                            summary["base_input_rows"] += len(table)
                            summary["base_excluded"] += int(pc.sum(omit).as_py() or 0)
                            table = table.filter(pc.invert(omit))
                            summary["base_retained"] += len(table)
                            write_batch(table, current_writer)
                            if summary["base_input_rows"] % 1_000_000 < batch_size:
                                print(f"  Base scanned: {summary['base_input_rows']:,}; retained: {summary['base_retained']:,}", flush=True)
                        file_reports.append(dict(file=str(base), source="<reused base>", family="reused",
                                                 input_rows=summary["base_input_rows"], rows=summary["base_retained"],
                                                 excluded_rows=summary["base_excluded"]))
                        excluded.append(dict(file=str(base), source=ORIGINAL_UNSW_SOURCE,
                                             rows=summary["base_excluded"], reason="Original UNSW excluded; CIC version retained"))

            for index, (path, family) in enumerate(files, 1):
                with part_writer(f"{index:04d}-input") as current_writer:
                    if current_writer is None:
                        continue
                    relative = str(path.relative_to(root))
                    print(f"Cleaning [{index}/{len(files)}]: {relative} ({family})", flush=True)
                    database.execute("DROP TABLE IF EXISTS seen")
                    database.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
                    info = dict(file=relative, source=relative, family=family, input_rows=0, rows=0,
                                empty_rows_removed=0, headers_removed=0, exact_duplicates_removed=0,
                                invalid_measurements=0, derived_values=0, raw_recovery=False,
                                encoding=("cp1252" if family == "cic" and "webattacks" in path.name.casefold()
                                          else "utf-8-sig"))
                    details = {name: Counter() for name in ("invalid_details", "derived_details")}
                    file_missing = Counter()
                    try:
                        with closing(_source_fingerprints(raw_root / path.relative_to(root), family)) as fingerprints:
                            for raw in _normalized_batches(path, batch_size):
                                input_rows = len(raw)
                                identities = list(islice(fingerprints, input_rows))
                                if len(identities) != input_rows:
                                    raise ValueError("Raw counterpart has fewer records than normalized input")
                                raw["_raw_identity"] = [key for key, _ in identities]
                                raw_headers = np.array([header for _, header in identities], dtype=bool)
                                raw = raw.loc[~raw_headers].reset_index(drop=True)
                                if len(raw):
                                    frame, batch_info = _clean_source(raw, {name: name for name in CANONICAL_COLUMNS},
                                                                      relative, False, family=family)
                                    with database:
                                        keep = np.fromiter((database.execute("INSERT OR IGNORE INTO seen VALUES (?)", (int(key).to_bytes(8, "little", signed=False) if isinstance(key, (int, np.integer)) else key,)).rowcount == 1
                                                           for key in frame["_identity"]), dtype=bool, count=len(frame))
                                    removed = int((~keep).sum())
                                    frame = frame.loc[keep]
                                    table = pa.Table.from_arrays([_array(frame[name]) for name in CANONICAL_COLUMNS], names=CANONICAL_COLUMNS)
                                    write_batch(table, current_writer)
                                    for name in CANONICAL_COLUMNS:
                                        file_missing[name] += table[name].null_count
                                    info["rows"] += len(frame)
                                    info["exact_duplicates_removed"] += removed
                                    for name in ("empty_rows_removed", "headers_removed", "invalid_measurements", "derived_values"):
                                        info[name] += batch_info[name]
                                    for name, counter in details.items():
                                        for entry in batch_info[name].split("; "):
                                            if entry:
                                                measurement, count = entry.rsplit(": ", 1)
                                                counter[measurement] += int(count)
                                info["headers_removed"] += int(raw_headers.sum())
                                info["input_rows"] += input_rows
                                if info["input_rows"] % 1_000_000 < input_rows:
                                    print(f"  Read: {info['input_rows']:,}; kept: {info['rows']:,}; duplicates: {info['exact_duplicates_removed']:,}", flush=True)
                            if next(fingerprints, None) is not None:
                                raise ValueError("Raw counterpart has more records than normalized input")
                    except (OSError, ValueError, csv.Error, sqlite3.Error, pa.ArrowException) as error:
                        raise ValueError(f"Could not clean {relative}: {error}") from error
                    for name, counter in details.items():
                        info[name] = "; ".join(f"{key}: {value}" for key, value in sorted(counter.items()))
                    info["unavailable_columns"] = "; ".join(name for name in CANONICAL_COLUMNS
                        if name != "source_dataset" and info["rows"] and file_missing[name] == info["rows"])
                    file_reports.append(info)
                    duplicates[relative] = info["exact_duplicates_removed"]
                    summary["new_input_rows"] += info["input_rows"]
                    for name in ("empty_rows_removed", "headers_removed", "exact_duplicates_removed"):
                        summary[name] += info[name]
                    print(f"  Done: {info['input_rows']:,} read; {info['rows']:,} kept; {info['exact_duplicates_removed']:,} duplicates", flush=True)
        (work / "seen.sqlite").unlink()
        if resume:
            print(f"Merging {len(completed)} completed parts into the final master", flush=True)
            merged_rows = 0
            with pq.ParquetWriter(work / "cleaned.parquet.tmp", _stream_schema(), compression="zstd",
                    use_dictionary=["protocol", "attack_category", "attack_technique", "source_dataset"]) as merged:
                for index, name in enumerate(completed, 1):
                    with pq.ParquetFile(work / "parts" / f"{name}.parquet") as part:
                        for batch in part.iter_batches(batch_size=batch_size, use_threads=False):
                            merged.write_batch(batch, row_group_size=batch_size)
                            merged_rows += len(batch)
                    print(f"  Merged [{index}/{len(completed)}]: {merged_rows:,} rows", flush=True)
            if merged_rows != summary["rows"]:
                raise ValueError("Merged part row counts do not reconcile")
            (work / "cleaned.parquet.tmp").replace(work / "cleaned.parquet")
        expected = summary["base_retained"] + summary["new_input_rows"] - sum(
            summary[name] for name in ("empty_rows_removed", "headers_removed", "exact_duplicates_removed"))
        if summary["rows"] != expected or pq.ParquetFile(work / "cleaned.parquet").metadata.num_rows != expected:
            raise ValueError("Final Parquet row counts do not reconcile")

        label_counts = Counter()
        for (source, label, _, _), rows in distribution.items():
            label_counts[(source, label)] += rows
        sources = sorted({key[0] for key in distribution} | set(duplicates))
        source_reports = []
        for source in sources:
            values = dict(benign=label_counts[(source, 0)], attack=label_counts[(source, 1)], unknown=label_counts[(source, None)])
            source_reports.append(dict(source=source, rows=sum(values.values()), **values,
                                       exact_duplicates_removed=duplicates[source], connections_merged=0, label_conflicts=0))
        pd.DataFrame(file_reports).to_csv(work / "cleaning_files.csv", index=False)
        pd.DataFrame(source_reports).to_csv(work / "cleaning_sources.csv", index=False)
        pd.DataFrame(excluded, columns=["file", "source", "rows", "reason"]).to_csv(work / "cleaning_excluded.csv", index=False)
        pd.DataFrame(dict(column=CANONICAL_COLUMNS, missing=[missing[name] for name in CANONICAL_COLUMNS])).to_csv(
            work / "cleaning_missing.csv", index=False)
        records = [dict(source_dataset=source, label="unknown" if label is None else label,
                        attack_category=category, attack_technique=technique, rows=rows)
                   for (source, label, category, technique), rows in sorted(distribution.items(),
                       key=lambda item: tuple("" if value is None else str(value) for value in item[0]))]
        pd.DataFrame(records, columns=["source_dataset", "label", "attack_category", "attack_technique", "rows"]).to_csv(
            work / "cleaning_distribution.csv", index=False)
        totals = {name: sum(record[name] for record in source_reports) for name in ("benign", "attack", "unknown")}
        lines = ["# Stage 4 streaming cleaning", "", f"Rows: {summary['rows']:,}. Columns: 32.", "",
                 f"Base retained: {summary['base_retained']:,}; Original UNSW excluded: {summary['base_excluded']:,}.",
                 f"New input: {summary['new_input_rows']:,}; exact duplicates removed: {summary['exact_duplicates_removed']:,}.",
                 f"Empty rows removed: {summary['empty_rows_removed']:,}; repeated headers removed: {summary['headers_removed']:,}.", "",
                 *[f"{name.capitalize()}: {count:,} ({100 * count / max(summary['rows'], 1):.2f}%)." for name, count in totals.items()], "",
                 "Duration and flow IAT values use seconds. Rates use bytes/second and packets/second.",
                 "Missing measurements remain null. Raw payload statistics and flag presence are not substituted for packet statistics or flag counts.",
                 "The retained base rows are reused without re-cleaning; the CIC UNSW version is retained.",
                 "Source taxonomies remain separate. DAPT categories retain attack stages and techniques retain activity names.",
                 "Exact raw-record duplicates are removed within each new source; distinct source records with equal projected features remain distinct.",
                 "Input record order is preserved within each source. No class balancing, resampling, imputation, encoding, or scaling is applied.", "",
                 "## Later training", "",
                 "Split by capture/session before training-only sampling or augmentation. Use the distribution report to cap dominant attack families and sources.",
                 "Keep validation/test unaltered by balancing and preserve episodes for DRL. Exclude unknown labels from supervised targets.", ""]
        (work / "cleaning_summary.md").write_text("\n".join(lines), encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"Output appeared while cleaning: {output}")
        if resume:
            publish = work / "publish"
            publish.mkdir(exist_ok=True)
            for name in ("cleaned.parquet", "cleaning_files.csv", "cleaning_sources.csv", "cleaning_excluded.csv",
                         "cleaning_missing.csv", "cleaning_distribution.csv", "cleaning_summary.md"):
                (work / name).replace(publish / name)
            publish.rename(output)
        else:
            work.rename(output)
    summary.update(totals)
    return summary
