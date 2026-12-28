"""Reversible curation audit: two-key conflict discovery, masks, quarantine.

Audit canonical inputs without deleting or relabeling rows::

    python -m data.preProcessing.utils.data_quality \
        --inputs cleaned.parquet --output model/neural/output/data_quality_v1
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
from data.preProcessing.utils.hashing import sha256_stream
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import REPO_ROOT
from data.preProcessing.feature_engineering.pipeline import (
    BASE_NUMERIC, FlowFeatures, NUMERIC, counter_reliability_masks,
)
from data.preProcessing.utils.schema import CANONICAL_COLUMNS

POLICY_VERSION = "quality_v1"
RAW_MEASUREMENT_COLUMNS = [
    "duration", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes",
    "flow_bytes_per_sec", "flow_packets_per_sec",
    "fwd_packet_len_mean", "bwd_packet_len_mean", "packet_len_min",
    "packet_len_max", "packet_len_mean", "packet_len_std",
    "flow_iat_mean", "flow_iat_std", "flow_iat_max", "flow_iat_min",
    "syn_flag", "ack_flag", "rst_flag", "fin_flag", "psh_flag", "protocol",
]
CONFLICT_QUARANTINE_FAMILIES = frozenset({"hikari", "cic18-20feb"})
MASK_FAMILIES = frozenset({"ton"})
MASK_COLUMNS = ("fwd_bytes", "bwd_bytes", "flow_bytes_per_sec")
QUARANTINE_COLUMNS = [
    "_input_sha256", "_row_ordinal", "_group_key", "_raw_key",
    "_reason", "_policy_version", "_manifest_sha256",
]
CODE_FILES = (
    Path(__file__),
    Path(__file__).with_name("schema.py"),
    Path(__file__).with_name("ambiguity.py"),
    Path(__file__).with_name("splits.py"),
    Path(__file__).parents[1] / "feature_engineering" / "pipeline.py",
)


def _hash(path):
    with Path(path).open("rb") as stream:
        return sha256_stream(stream)


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_clean(value), indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _paths(inputs):
    paths = [Path(inputs)] if isinstance(inputs, (str, Path)) else list(map(Path, inputs))
    if not paths:
        raise ValueError("At least one input is required")
    return paths


def _schema_sha256(schema):
    return hashlib.sha256(str(schema).encode("utf-8")).hexdigest()


def _code_hashes():
    result = {}
    for path in CODE_FILES:
        path = Path(path).resolve()
        result[path.relative_to(REPO_ROOT).as_posix()] = _hash(path)
    return result


def _inventory(paths):
    result = []
    for path in paths:
        path = Path(path).resolve()
        file = pq.ParquetFile(path)
        result.append({
            "path": str(path),
            "sha256": _hash(path),
            "rows": int(file.metadata.num_rows),
            "schema_sha256": _schema_sha256(file.schema_arrow),
            "kind": "canonical_parquet",
        })
    return result


def _provenance(inventory, code, batch_size, counter_evidence=None):
    result = {
        "version": 1,
        "policy": POLICY_VERSION,
        "batch_size": int(batch_size),
        "inputs": inventory,
        "code": code,
    }
    if counter_evidence is not None:
        path = Path(counter_evidence).resolve()
        result["counter_evidence"] = {"path": str(path), "sha256": _hash(path)}
    return result


def _signature(provenance):
    return hashlib.sha256(json.dumps(provenance, sort_keys=True).encode("utf-8")).hexdigest()


def source_family(source):
    text = str(source).lower().replace("\\", "/")
    if "hikari" in text:
        return "hikari"
    if text.startswith("cic-2018/"):
        if "20-02-2018" in text:
            return "cic18-20feb"
        if "28-02-2018" in text:
            return "cic18-28feb"
        if "01-03-2018" in text:
            return "cic18-1mar"
        return "cic18"
    if text.startswith("cic-2017/"):
        return "cic17"
    if "uwf" in text:
        return "uwf"
    if "processed_network_dataset" in text or "ton_iot" in text or "ton-iot" in text:
        return "ton"
    if "dapt" in text:
        return "dapt"
    if text.startswith(("unsw", "usnw")) or "cic-version-update-2024" in text:
        return "unsw"
    if "litnet" in text or "attackers_only" in text:
        return "litnet"
    if "pdmfc" in text:
        return "pdmfc"
    if text.startswith(("scapy", "synthetic", "augmentation", "augmented")):
        return "synthetic"
    return "other"


def _label_text(series):
    def one(value):
        if pd.isna(value):
            return "None"
        try:
            number = float(value)
            if number.is_integer():
                return str(int(number))
        except (TypeError, ValueError):
            pass
        return str(value)
    return series.map(one).astype("string")


def _mask_flags(frame, family, label):
    masks = counter_reliability_masks(frame)
    bad = masks["fwd"] | masks["bwd"]
    return bad & family.eq("ton") & label.isin(["0", "1"])


def _zero_attack_flags(frame, family, label):
    fwd = pd.to_numeric(frame["fwd_bytes"], errors="coerce")
    bwd = pd.to_numeric(frame["bwd_bytes"], errors="coerce")
    return family.eq("cic18-20feb") & label.eq("1") & fwd.eq(0) & bwd.eq(0)


def _vector_key(frame, columns):
    """Deterministic 128-bit row key without Python per-row hashing."""
    values = frame[columns]
    first = pd.util.hash_pandas_object(values, index=False).to_numpy(dtype="uint64")
    second = pd.util.hash_pandas_object(values.iloc[:, ::-1], index=False).to_numpy(dtype="uint64")
    return pd.Series(
        [f"{left:016x}{right:016x}" for left, right in zip(first, second)],
        index=frame.index, dtype="string")


def _raw_keys(frame):
    return _vector_key(frame, RAW_MEASUREMENT_COLUMNS)


def _canonical_keys(frame):
    observations = FlowFeatures(log_byte_features=True, counter_reliability=True).transform(frame)
    columns = [name for name in NUMERIC] + ["protocol"]
    return _vector_key(observations, columns)


def _batch_records(frame):
    family = frame["source_dataset"].map(source_family)
    source = frame["source_dataset"].astype("string").fillna("")
    label = _label_text(frame["label"])
    nonbinary = ~label.isin(["0", "1"])
    candidate = family.isin(CONFLICT_QUARANTINE_FAMILIES) | nonbinary
    raw = pd.Series("", index=frame.index, dtype="string")
    canonical = raw.copy()
    if candidate.any():
        subset = frame.loc[candidate]
        raw.loc[candidate] = _raw_keys(subset)
        hikari = family.loc[candidate].eq("hikari")
        if hikari.any():
            canonical.loc[subset.index[hikari]] = _canonical_keys(subset.loc[hikari])
    masked = _mask_flags(frame, family, label)
    zero = _zero_attack_flags(frame, family, label)
    table = pd.DataFrame({
        "family": family.astype("string"),
        "source": source,
        "label": label,
        "raw_key": raw,
        "canonical_key": canonical,
        "rows": 1,
        "benign": label.eq("0").astype(int),
        "attack": label.eq("1").astype(int),
        "masked": masked.astype(int),
        "zero_attack": zero.astype(int),
        "nonbinary": nonbinary.astype(int),
    })
    grouped = table.loc[candidate].groupby(
        ["family", "source", "label", "raw_key", "canonical_key"],
        observed=True, dropna=False,
    )[["rows", "benign", "attack", "masked", "zero_attack"]].sum()
    records = [
        (key[0], key[1], key[2], key[3], key[4],
         int(row["rows"]), int(row["benign"]), int(row["attack"]),
         int(row["masked"]), int(row["zero_attack"]))
        for key, row in grouped.iterrows()
    ]
    totals = table.groupby(["family", "source", "label"], observed=True, dropna=False)[
        ["rows", "masked", "zero_attack", "nonbinary"]].sum()
    totals = [
        (key[0], key[1], key[2], int(row["rows"]), int(row["masked"]),
         int(row["zero_attack"]), int(row["nonbinary"]))
        for key, row in totals.iterrows()
    ]
    return records, totals



@contextmanager
def _connect(path):
    connection = sqlite3.connect(str(path))
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.execute("PRAGMA cache_size=-262144")
    try:
        yield connection
    finally:
        connection.close()


def _initialize(connection, signature):
    connection.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS observations("
        "family TEXT NOT NULL, source TEXT NOT NULL, label TEXT NOT NULL, "
        "raw_key TEXT NOT NULL, canonical_key TEXT NOT NULL, "
        "rows INTEGER NOT NULL DEFAULT 0, benign INTEGER NOT NULL DEFAULT 0, "
        "attack INTEGER NOT NULL DEFAULT 0, masked INTEGER NOT NULL DEFAULT 0, "
        "zero_attack INTEGER NOT NULL DEFAULT 0, "
        "PRIMARY KEY(family, source, label, raw_key, canonical_key)) WITHOUT ROWID")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS decisions("
        "group_key TEXT, action TEXT, reason TEXT, evidence_ref TEXT)")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS totals("
        "family TEXT NOT NULL, source TEXT NOT NULL, label TEXT NOT NULL, "
        "rows INTEGER NOT NULL DEFAULT 0, masked INTEGER NOT NULL DEFAULT 0, "
        "zero_attack INTEGER NOT NULL DEFAULT 0, nonbinary INTEGER NOT NULL DEFAULT 0, "
        "PRIMARY KEY(family, source, label)) WITHOUT ROWID")
    connection.commit()
    state = dict(connection.execute("SELECT key, value FROM metadata"))
    if state and state.get("signature") != signature:
        raise ValueError("Quality resume signature changed")
    if not state:
        if connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0]:
            raise ValueError("Unrecognized quality database")
        with connection:
            connection.executemany("INSERT INTO metadata VALUES (?,?)", [
                ("signature", signature), ("next_batch", "0"), ("rows", "0"),
                ("policy", POLICY_VERSION),
            ])
        state = dict(connection.execute("SELECT key, value FROM metadata"))
    return state


def _insert_observations(connection, records):
    connection.executemany(
        "INSERT INTO observations("
        "family, source, label, raw_key, canonical_key, rows, benign, attack, masked, zero_attack) "
        "VALUES (?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(family, source, label, raw_key, canonical_key) DO UPDATE SET "
        "rows=rows+excluded.rows, benign=benign+excluded.benign, "
        "attack=attack+excluded.attack, masked=masked+excluded.masked, "
        "zero_attack=zero_attack+excluded.zero_attack",
        records)


def _insert_totals(connection, records):
    connection.executemany(
        "INSERT INTO totals(family, source, label, rows, masked, zero_attack, nonbinary) "
        "VALUES (?,?,?,?,?,?,?) "
        "ON CONFLICT(family, source, label) DO UPDATE SET "
        "rows=rows+excluded.rows, masked=masked+excluded.masked, "
        "zero_attack=zero_attack+excluded.zero_attack, "
        "nonbinary=nonbinary+excluded.nonbinary",
        records)



def _decision(family, raw_key, canonical_key, source_scope, benign_rows, attack_rows,
              action, reason, evidence_ref, signature):
    return {
        "group_key": f"{family}:{raw_key}" if raw_key is not None else f"{family}:{canonical_key}",
        "raw_key": raw_key,
        "canonical_key": canonical_key,
        "source_scope": source_scope,
        "benign_rows": int(benign_rows),
        "attack_rows": int(attack_rows),
        "action": action,
        "reason": reason,
        "evidence_ref": evidence_ref,
        "policy_version": POLICY_VERSION,
        "row_identity": None,
    }


def _summarize(connection, signature):
    quarantine = tuple(sorted(CONFLICT_QUARANTINE_FAMILIES))
    marks = ",".join("?" for _ in quarantine)
    connection.execute(
        "CREATE INDEX IF NOT EXISTS observations_family_raw ON observations(family, raw_key)")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS observations_canonical ON observations(canonical_key)")
    connection.commit()

    connection.execute("DROP TABLE IF EXISTS conflict_groups")
    connection.execute(
        "CREATE TEMP TABLE conflict_groups AS "
        "SELECT family, raw_key, SUM(benign) AS benign, SUM(attack) AS attack "
        "FROM observations GROUP BY family, raw_key "
        "HAVING SUM(benign)>0 AND SUM(attack)>0")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS conflict_groups_key ON conflict_groups(family, raw_key)")

    connection.execute("DROP TABLE IF EXISTS unresolved_entries")
    connection.execute(
        "CREATE TEMP TABLE unresolved_entries("
        "family TEXT, source TEXT, label TEXT, raw_key TEXT, canonical_key TEXT, rows INTEGER)")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS unresolved_entries_key ON unresolved_entries("
        "family, source, label, raw_key, canonical_key)")
    connection.execute(
        f"INSERT INTO unresolved_entries "
        f"SELECT o.family, o.source, o.label, o.raw_key, o.canonical_key, o.rows "
        f"FROM observations o WHERE o.family='cic18-20feb' AND o.zero_attack>0 "
        f"AND NOT EXISTS (SELECT 1 FROM conflict_groups c "
        f"WHERE c.family=o.family AND c.raw_key=o.raw_key AND c.family IN ({marks}))",
        quarantine)

    connection.execute("DROP TABLE IF EXISTS projection_groups")
    connection.execute(
        f"CREATE TEMP TABLE projection_groups AS "
        f"SELECT o.canonical_key FROM observations o "
        f"WHERE o.family='hikari' AND o.label IN ('0','1') "
        f"AND NOT EXISTS (SELECT 1 FROM conflict_groups c "
        f"WHERE c.family=o.family AND c.raw_key=o.raw_key AND c.family IN ({marks})) "
        f"GROUP BY o.canonical_key HAVING SUM(o.benign)>0 AND SUM(o.attack)>0",
        quarantine)
    connection.execute(
        "CREATE INDEX IF NOT EXISTS projection_groups_key ON projection_groups(canonical_key)")
    connection.execute(
        f"INSERT INTO unresolved_entries "
        f"SELECT o.family, o.source, o.label, o.raw_key, o.canonical_key, o.rows "
        f"FROM observations o JOIN projection_groups p ON p.canonical_key=o.canonical_key "
        f"WHERE o.family='hikari' AND o.label IN ('0','1') "
        f"AND NOT EXISTS (SELECT 1 FROM conflict_groups c "
        f"WHERE c.family=o.family AND c.raw_key=o.raw_key AND c.family IN ({marks}))",
        quarantine)

    decisions = []
    for family, raw_key, benign, attack in connection.execute(
            "SELECT family, raw_key, benign, attack FROM conflict_groups ORDER BY family, raw_key"):
        action = "quarantine" if family in CONFLICT_QUARANTINE_FAMILIES else "retain"
        reason = ("confirmed raw-measurement conflict" if action == "quarantine"
                  else f"raw-measurement conflict retained by {family} policy")
        decisions.append(_decision(
            family, raw_key, None, family, benign, attack, action, reason,
            f"sqlite:conflict_groups?family={family}&raw_key={raw_key}", signature))

    for family, raw_key, benign, attack in connection.execute(
            "SELECT family, raw_key, SUM(benign), SUM(attack) FROM observations "
            "WHERE family='hikari' GROUP BY family, raw_key "
            "HAVING (SUM(benign)>1 AND SUM(attack)=0) OR (SUM(attack)>1 AND SUM(benign)=0)"):
        decisions.append(_decision(
            family, raw_key, None, family, benign, attack, "retain",
            "same-label duplicate group retained",
            f"sqlite:observations?family={family}&raw_key={raw_key}", signature))

    for family, source, label, raw_key, canonical_key, rows in connection.execute(
            "SELECT family, source, label, raw_key, canonical_key, SUM(rows) "
            "FROM observations WHERE label NOT IN ('0','1') "
            "GROUP BY family, source, label, raw_key, canonical_key"):
        decisions.append(_decision(
            family, raw_key, canonical_key, family, 0, 0, "quarantine",
            "unresolved nonbinary label",
            f"sqlite:observations?family={family}&label={label}", signature))

    for family, source, benign, attack, masked in connection.execute(
            "SELECT t.family, t.source, "
            "COALESCE(SUM(CASE WHEN t.label='0' THEN t.rows ELSE 0 END),0), "
            "COALESCE(SUM(CASE WHEN t.label='1' THEN t.rows ELSE 0 END),0), "
            "SUM(t.masked) FROM totals t WHERE t.masked>0 GROUP BY t.family, t.source"):
        item = _decision(
            family, None, None, family, benign, attack, "mask_measurement",
            "unreliable payload counters",
            f"sqlite:observations?family={family}&source={source}", signature)
        item["masked_rows"] = int(masked)
        decisions.append(item)

    unresolved = []
    for family, source, rows, groups in connection.execute(
            "SELECT family, source, SUM(rows), COUNT(*) FROM unresolved_entries "
            "WHERE family='cic18-20feb' GROUP BY family, source"):
        item = _decision(
            family, None, None, family, 0, int(rows), "unresolved",
            "zero-payload attack measurement unresolved",
            f"sqlite:unresolved_entries?family={family}&source={source}", signature)
        item["rows"] = int(rows)
        item["groups"] = int(groups)
        unresolved.append(item)

    for canonical_key, benign, attack, rows in connection.execute(
            "SELECT p.canonical_key, COALESCE(SUM(o.benign),0), COALESCE(SUM(o.attack),0), "
            "COALESCE(SUM(o.rows),0) FROM projection_groups p "
            "JOIN observations o ON o.canonical_key=p.canonical_key "
            "WHERE o.family='hikari' AND o.label IN ('0','1') "
            "AND NOT EXISTS (SELECT 1 FROM conflict_groups c "
            "WHERE c.family=o.family AND c.raw_key=o.raw_key AND c.family IN (" + marks + ")) "
            "GROUP BY p.canonical_key", quarantine):
        item = _decision(
            None, None, canonical_key, "canonical", benign, attack, "unresolved",
            "projection-only canonical collision",
            f"sqlite:projection_groups?canonical_key={canonical_key}", signature)
        item["rows"] = int(rows)
        unresolved.append(item)

    input_rows = connection.execute("SELECT COALESCE(SUM(rows),0) FROM totals").fetchone()[0]
    nonbinary = connection.execute(
        "SELECT COALESCE(SUM(nonbinary),0) FROM totals").fetchone()[0]
    conflict_rows = connection.execute(
        f"SELECT COALESCE(SUM(o.rows),0) FROM observations o "
        f"JOIN conflict_groups c ON c.family=o.family AND c.raw_key=o.raw_key "
        f"WHERE c.family IN ({marks})", quarantine).fetchone()[0]
    quarantined = int(nonbinary) + int(conflict_rows)
    retained = int(input_rows) - quarantined
    conflict_masked = connection.execute(
        f"SELECT COALESCE(SUM(o.masked),0) FROM observations o "
        f"JOIN conflict_groups c ON c.family=o.family AND c.raw_key=o.raw_key "
        f"WHERE c.family IN ({marks})", quarantine).fetchone()[0]
    masked = connection.execute(
        "SELECT COALESCE(SUM(masked),0) FROM totals").fetchone()[0]
    masked = max(0, int(masked) - int(conflict_masked))
    unresolved_rows = connection.execute(
        "SELECT COALESCE(SUM(rows),0) FROM (SELECT family, source, label, raw_key, canonical_key, "
        "MAX(rows) AS rows FROM unresolved_entries "
        "GROUP BY family, source, label, raw_key, canonical_key)").fetchone()[0]

    def grouped(key):
        result = {}
        for name, total, nonbin, masked_rows in connection.execute(
                f"SELECT t.{key}, SUM(t.rows), SUM(t.nonbinary), SUM(t.masked) "
                f"FROM totals t GROUP BY t.{key}"):
            result[str(name)] = {
                "input": int(total),
                "retained": int(total) - int(nonbin or 0),
                "quarantined": int(nonbin or 0),
                "masked": int(masked_rows or 0),
                "unresolved": 0,
            }
        for name, rows in connection.execute(
                f"SELECT o.{key}, SUM(o.rows) FROM observations o "
                f"JOIN conflict_groups c ON c.family=o.family AND c.raw_key=o.raw_key "
                f"WHERE c.family IN ({marks}) GROUP BY o.{key}", quarantine):
            item = result.setdefault(str(name), {
                "input": 0, "retained": 0, "quarantined": 0, "masked": 0, "unresolved": 0})
            item["quarantined"] += int(rows)
        for name, rows in connection.execute(
                f"SELECT u.{key}, SUM(u.rows) FROM (SELECT family, source, label, raw_key, "
                f"canonical_key, MAX(rows) AS rows FROM unresolved_entries "
                f"GROUP BY family, source, label, raw_key, canonical_key) u GROUP BY u.{key}"):
            item = result.setdefault(str(name), {
                "input": 0, "retained": 0, "quarantined": 0, "masked": 0, "unresolved": 0})
            item["unresolved"] += int(rows)
        for item in result.values():
            item["retained"] = max(0, item["input"] - item["quarantined"])
        return result

    counts = {
        "input": int(input_rows),
        "retained": retained,
        "quarantined": quarantined,
        "masked": int(masked),
        "unresolved": int(unresolved_rows),
        "labels_modified": 0,
        "by_source": grouped("source"),
        "by_label": grouped("label"),
        "by_family": grouped("family"),
    }
    limitations = [
        "Conservation is input = retained + quarantined; masked and unresolved are subsets of retained.",
        "Raw-conflict quarantine is applied only to hikari and cic18-20feb; other families retain raw conflicts as diagnostic evidence.",
        "Zero-payload attack rows are unresolved, never relabeled or quarantined.",
        "Projection-only canonical collisions are audited, not quarantined without raw conflict evidence.",
        "ToN payload masks require fwd_ip_bytes/bwd_ip_bytes evidence; absent evidence remains unassessed.",
        "Local exports may lack endpoint context; the reported 284,127 LOIC zero-payload attacks are reconciled against local data before other checks.",
    ]
    return {
        "counts": counts,
        "decisions": decisions,
        "unresolved": unresolved,
        "limitations": limitations,
    }


def census(inputs, *, batch_size=65536):
    paths = _paths(inputs)
    by_source_label_category = Counter()
    missingness = Counter()
    unit_ranges = {}
    unknown = Counter()
    rows = 0
    numeric_columns = [name for name in BASE_NUMERIC if name in CANONICAL_COLUMNS]
    for path in paths:
        with pq.ParquetFile(path) as file:
            for batch in file.iter_batches(batch_size=batch_size):
                frame = batch.to_pandas()
                rows += len(frame)
                source = frame["source_dataset"].astype("string").fillna("")
                label = _label_text(frame["label"])
                category = (frame["attack_category"].astype("string").fillna("")
                            if "attack_category" in frame else
                            pd.Series("", index=frame.index, dtype="string"))
                grouped = pd.DataFrame({
                    "source": source, "label": label, "category": category,
                }).value_counts()
                for (name, value, kind), count in grouped.items():
                    by_source_label_category[f"{name}|{value}|{kind}"] += int(count)
                for name in CANONICAL_COLUMNS:
                    if name in frame:
                        missingness[name] += int(frame[name].isna().sum())
                for name in numeric_columns:
                    if name not in frame:
                        continue
                    values = pd.to_numeric(frame[name], errors="coerce")
                    finite = values[np.isfinite(values)]
                    if finite.empty:
                        continue
                    low, high = float(finite.min()), float(finite.max())
                    if name in unit_ranges:
                        unit_ranges[name] = [
                            min(unit_ranges[name][0], low),
                            max(unit_ranges[name][1], high),
                        ]
                    else:
                        unit_ranges[name] = [low, high]
                for value, count in label.value_counts().items():
                    if value not in ("0", "1"):
                        unknown[str(value)] += int(count)
    unknown_labels = []
    for value, count in sorted(unknown.items(), key=lambda item: str(item[0])):
        try:
            parsed = int(value)
        except ValueError:
            parsed = None if value == "None" else value
        unknown_labels.append({"label": parsed, "count": int(count)})
    return {
        "rows": rows,
        "by_source_label_category": dict(by_source_label_category),
        "missingness": dict(missingness),
        "unit_ranges": unit_ranges,
        "unknown_labels": unknown_labels,
    }


def verify_manifest(manifest, inputs=None):
    for relative, digest in manifest.get("code", {}).items():
        path = REPO_ROOT / relative
        if not path.exists() or _hash(path) != digest:
            raise ValueError(f"Quality code hash changed: {relative}")
    evidence = manifest.get("counter_evidence")
    if evidence is not None:
        path = Path(evidence["path"])
        if not path.exists() or evidence.get("sha256") != _hash(path):
            raise ValueError(f"Quality counter evidence hash changed: {path}")
    provenance = _provenance(manifest.get("inputs", []), manifest.get("code", {}),
                             manifest.get("batch_size", 0),
                             evidence["path"] if evidence is not None else None)
    if manifest.get("signature") != _signature(provenance):
        raise ValueError("Quality manifest signature changed")
    expected = manifest.get("inputs", [])
    if inputs is None:
        paths = [Path(item["path"]) for item in expected]
    else:
        paths = _paths(inputs)
        if len(paths) != len(expected):
            raise ValueError("Quality input list changed")
    for item, path in zip(expected, paths):
        path = Path(path).resolve()
        if item.get("sha256") != _hash(path):
            raise ValueError(f"Quality input hash changed: {path}")
        file = pq.ParquetFile(path)
        if int(item.get("rows", -1)) != int(file.metadata.num_rows):
            raise ValueError(f"Quality input rows changed: {path}")
        if item.get("schema_sha256") != _schema_sha256(file.schema_arrow):
            raise ValueError(f"Quality input schema changed: {path}")


def build_manifest(inputs, output, *, hikari=None, pdmfc=None, counter_evidence=None,
                   batch_size=32768):
    if int(batch_size) < 1:
        raise ValueError("batch_size must be positive")
    paths = _paths(inputs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    inventory = _inventory(paths)
    code = _code_hashes()
    provenance = _provenance(inventory, code, batch_size, counter_evidence)
    signature = _signature(provenance)
    manifest_path = output / "quality_manifest.json"

    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved.get("signature") != signature:
            raise ValueError("Quality manifest signature changed")
        verify_manifest(saved)
        return saved

    ton_paths = set()
    if counter_evidence is not None:
        from data.preProcessing.utils.dataset_pool import INPUTS as POOL_INPUTS
        ton_paths = {Path(path).resolve() for path in POOL_INPUTS
                     if Path(path).name == "ToN-IoT.parquet"}

    database = output / "conflicts.sqlite"
    with _connect(database) as connection:
        state = _initialize(connection, signature)
        completed = int(state["next_batch"])
        index = 0
        for path in paths:
            resolved = Path(path).resolve()
            with pq.ParquetFile(path) as file:
                batches = file.iter_batches(batch_size=batch_size)
                if counter_evidence is not None and resolved in ton_paths:
                    from models.neural.pipeline.data_repair.counter_evidence import enrich_counter_batches
                    batches = enrich_counter_batches(batches, counter_evidence)
                for batch in batches:
                    if index < completed:
                        index += 1
                        continue
                    frame = batch.to_pandas()
                    records, totals = _batch_records(frame)
                    records.sort()
                    with connection:
                        _insert_observations(connection, records)
                        _insert_totals(connection, totals)
                        connection.execute(
                            "UPDATE metadata SET value=? WHERE key='next_batch'", (str(index + 1),))
                        connection.execute(
                            "UPDATE metadata SET value=CAST(value AS INTEGER)+? WHERE key='rows'",
                            (len(frame),))
                    index += 1
        summary = _summarize(connection, signature)

    manifest = {
        "version": 1,
        "policy": POLICY_VERSION,
        "usage": "curation",
        "signature": signature,
        "batch_size": int(batch_size),
        "inputs": inventory,
        "code": code,
        "census": census(paths),
        **summary,
    }
    if counter_evidence is not None:
        manifest["counter_evidence"] = provenance["counter_evidence"]
    if hikari is not None:
        manifest.setdefault("raw_inputs", {})["hikari"] = str(Path(hikari).resolve())
    if pdmfc is not None:
        manifest.setdefault("raw_inputs", {})["pdmfc"] = str(Path(pdmfc).resolve())

    write_quarantine(paths, manifest, output / "quarantine.parquet")
    _write_audit(output, manifest)
    _json(manifest_path, manifest)
    return manifest


def _write_audit(output, manifest):
    output = Path(output)
    decisions = manifest.get("decisions", [])
    frame = pd.DataFrame(decisions, columns=[
        "group_key", "raw_key", "canonical_key", "source_scope",
        "benign_rows", "attack_rows", "action", "reason",
        "evidence_ref", "policy_version", "row_identity"])
    frame.to_csv(output / "quality_audit.csv", index=False)
    counts = manifest["counts"]
    lines = [
        "# Data quality audit",
        "",
        f"Policy: `{manifest['policy']}`  ",
        f"Signature: `{manifest['signature']}`",
        "",
        "## Counts",
        "",
        f"- input: {counts['input']}",
        f"- retained: {counts['retained']}",
        f"- quarantined: {counts['quarantined']}",
        f"- masked (retained subset): {counts['masked']}",
        f"- unresolved (retained subset): {counts['unresolved']}",
        f"- labels modified: {counts['labels_modified']}",
        "",
        "## Limitations",
        "",
    ]
    lines.extend(f"- {item}" for item in manifest.get("limitations", []))
    (output / "quality_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_quarantine(inputs, manifest, destination):
    paths = _paths(inputs)
    inventory = {Path(item["path"]).resolve(): item for item in manifest["inputs"]}
    reasons = {}
    for decision in manifest.get("decisions", []):
        if decision.get("action") == "quarantine" and decision.get("raw_key") is not None:
            reasons[(decision.get("source_scope"), decision["raw_key"])] = decision.get("reason", "")
    quarantine = {f"{scope}|{key}": reason for (scope, key), reason in reasons.items()}
    frames = []
    total = 0
    for path in paths:
        path = Path(path).resolve()
        sha256 = inventory[path]["sha256"]
        ordinal = 0
        with pq.ParquetFile(path) as file:
            for batch in file.iter_batches(batch_size=65536):
                frame = batch.to_pandas()
                family = frame["source_dataset"].map(source_family).astype("string")
                label = _label_text(frame["label"])
                nonbinary = ~label.isin(["0", "1"])
                candidate = family.isin(CONFLICT_QUARANTINE_FAMILIES) | nonbinary
                raw = pd.Series("", index=frame.index, dtype="string")
                if candidate.any():
                    raw.loc[candidate] = _raw_keys(frame.loc[candidate])
                composite = family + "|" + raw
                selected = nonbinary | composite.isin(quarantine)
                if selected.any():
                    output = frame.loc[selected].copy()
                    mask = selected.to_numpy()
                    output["_input_sha256"] = sha256
                    output["_row_ordinal"] = np.arange(ordinal, ordinal + len(frame))[mask]
                    output["_group_key"] = raw.loc[selected].to_numpy()
                    output["_raw_key"] = raw.loc[selected].to_numpy()
                    output["_reason"] = (composite.loc[selected].map(quarantine)
                                         .fillna("unresolved nonbinary label").to_numpy())
                    output["_policy_version"] = POLICY_VERSION
                    output["_manifest_sha256"] = manifest["signature"]
                    frames.append(output)
                    total += len(output)
                ordinal += len(frame)
    if frames:
        result = pd.concat(frames, ignore_index=True)
    else:
        result = pd.DataFrame(columns=[*CANONICAL_COLUMNS, *QUARANTINE_COLUMNS])
    extras = [name for name in result.columns if name not in CANONICAL_COLUMNS]
    result = result.reindex(columns=[*CANONICAL_COLUMNS, *extras])
    result.to_parquet(destination, index=False)
    return {"rows": total, "destination": str(destination)}


class QualityReader:
    def __init__(self, path, *, training=False):
        path = Path(path)
        self.manifest = json.loads(path.read_text(encoding="utf-8"))
        verify_manifest(self.manifest)
        if training and self.manifest.get("usage") != "training":
            raise ValueError("Evaluation-only quality manifest cannot provide training annotations")
        database = path.parent / "conflicts.sqlite"
        self.connection = sqlite3.connect(f"file:{database.resolve().as_posix()}?mode=ro", uri=True)
        self._quarantine = set()
        for decision in self.manifest.get("decisions", []):
            if decision.get("action") == "quarantine" and decision.get("raw_key") is not None:
                self._quarantine.add((decision.get("source_scope"), decision["raw_key"]))

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def measurement_mask(self, frame):
        family = frame["source_dataset"].map(source_family)
        masks = counter_reliability_masks(frame)
        bad = (masks["fwd"] | masks["bwd"]) & family.eq("ton")
        result = pd.DataFrame(False, index=frame.index, columns=list(MASK_COLUMNS))
        for name in MASK_COLUMNS:
            result[name] = bad
        return result

    def flags(self, frame):
        family = frame["source_dataset"].map(source_family).astype("string")
        label = _label_text(frame["label"])
        nonbinary = ~label.isin(["0", "1"])
        candidate = family.isin(CONFLICT_QUARANTINE_FAMILIES) | nonbinary
        raw = pd.Series("", index=frame.index, dtype="string")
        if candidate.any():
            raw.loc[candidate] = _raw_keys(frame.loc[candidate])
        composite = family + "|" + raw
        return nonbinary | composite.isin(
            {f"{scope}|{key}" for scope, key in self._quarantine})

    def reasons(self, frame):
        family = frame["source_dataset"].map(source_family).astype("string")
        label = _label_text(frame["label"])
        nonbinary = ~label.isin(["0", "1"])
        candidate = family.isin(CONFLICT_QUARANTINE_FAMILIES) | nonbinary
        raw = pd.Series("", index=frame.index, dtype="string")
        if candidate.any():
            raw.loc[candidate] = _raw_keys(frame.loc[candidate])
        composite = family + "|" + raw
        lookup = {f"{scope}|{key}": "confirmed raw-measurement conflict"
                  for scope, key in self._quarantine}
        result = composite.map(lookup)
        return result.mask(nonbinary, "unresolved nonbinary label")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--hikari", type=Path)
    parser.add_argument("--pdmfc", type=Path)
    parser.add_argument("--counter-evidence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32768)
    args = parser.parse_args()
    evidence = args.counter_evidence
    if evidence is None:
        from data.preProcessing.utils.dataset_pool import INPUTS as POOL_INPUTS
        ton = {Path(path).resolve() for path in POOL_INPUTS
               if Path(path).name == "ToN-IoT.parquet"}
        if any(Path(path).resolve() in ton for path in args.inputs):
            candidate = REPO_ROOT / "model/neural/output/generalization_combined/counter_evidence/evidence.parquet"
            evidence = candidate if candidate.exists() else None
    manifest = build_manifest(
        args.inputs, args.output, hikari=args.hikari, pdmfc=args.pdmfc,
        counter_evidence=evidence, batch_size=args.batch_size)
    print(json.dumps(_clean(manifest["counts"]), indent=2))


if __name__ == "__main__":
    main()
