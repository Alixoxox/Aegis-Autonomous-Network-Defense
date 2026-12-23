"""Verify original ToN records against cleaned rows before adding byte evidence."""

import csv
from contextlib import closing
import hashlib
from itertools import islice
import json
from pathlib import Path
import runpy
import sqlite3
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.preProcessing.feature_engineering.pipeline import COUNTER_POLICY, counter_reliability_masks

BATCH_SIZE = 32768
EVIDENCE_COLUMNS = ("fwd_ip_bytes", "bwd_ip_bytes")


class _Rows:
    """Bounded positional reader; no timestamp or five-tuple joins."""

    def __init__(self, path):
        self.file = pq.ParquetFile(path)
        self.batches = iter(self.file.iter_batches(batch_size=BATCH_SIZE, use_threads=False))
        self.pending = None

    def take(self, count):
        parts = []
        while count:
            if self.pending is None or not len(self.pending):
                batch = next(self.batches, None)
                if batch is None:
                    raise ValueError("Counter evidence row alignment ran past the end")
                self.pending = pa.Table.from_batches([batch])
            length = min(count, len(self.pending))
            parts.append(self.pending.slice(0, length))
            self.pending = self.pending.slice(length)
            count -= length
        return pa.concat_tables(parts)

    def skip(self, count):
        while count:
            length = min(count, BATCH_SIZE)
            self.take(length)
            count -= length

    def exhausted(self):
        return (self.pending is None or not len(self.pending)) and next(self.batches, None) is None

    def close(self):
        self.file.close()


def _source_name(path):
    return str(Path("Processed_Network_dataset") / path.name)


def _replay_file(path, source, reference, output, database, normalizer):
    from data.preProcessing.utils.cleaning import _clean_source
    from data.preProcessing.utils.schema import CANONICAL_COLUMNS
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
    database.execute("DROP TABLE IF EXISTS seen")
    database.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
    stats = dict(rows=0, raw_rows=0, duplicates=0, fwd_masked=0, bwd_masked=0)
    schema = pa.schema([(name, pa.float64()) for name in EVIDENCE_COLUMNS])
    with path.open(encoding="utf-8-sig", newline="") as stream, pq.ParquetWriter(
            output, schema, compression="zstd") as writer:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        mapping = normalizer["create_column_map"](header, "ton-iot")
        required = {"src_ip_bytes", "dst_ip_bytes", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts"}
        if required - set(header):
            raise ValueError(f"Missing original ToN counter columns: {path}")
        while rows := list(islice(reader, BATCH_SIZE)):
            stats["raw_rows"] += len(rows)
            if any(len(row) != len(header) for row in rows):
                raise ValueError(f"Malformed original ToN record: {path}")
            rows = [row for row in rows if row != header]
            if not rows:
                continue
            normalized = pd.DataFrame({name: [normalizer["normalize_value"](row[header.index(mapping[name])])
                         if name in mapping else "" for row in rows] for name in CANONICAL_COLUMNS})
            keys = [hashlib.blake2b(repr(row).encode("utf8"), digest_size=16).digest() for row in rows]
            normalized["_raw_identity"] = keys
            cleaned, _ = _clean_source(normalized, {name: name for name in CANONICAL_COLUMNS},
                                       source, False, family="ton-iot")
            with database:
                keep = np.fromiter((database.execute("INSERT OR IGNORE INTO seen VALUES (?)", (key,)).rowcount == 1
                                    for key in cleaned["_identity"]), dtype=bool, count=len(cleaned))
            stats["duplicates"] += int((~keep).sum())
            cleaned = cleaned.loc[keep].reset_index(drop=True)
            if cleaned.empty:
                continue
            expected = reference.take(len(cleaned))
            actual = pa.Table.from_arrays([pa.array(cleaned[name]) for name in CANONICAL_COLUMNS],
                                          names=CANONICAL_COLUMNS).cast(expected.schema)
            if not actual.equals(expected):
                raise ValueError(f"Original ToN replay differs from cleaned records: {path}")
            # Equal raw identities have identical evidence; all discarded duplicates
            # match their original first occurrence, without changing cleaned order.
            evidence = {key: (row[header.index("src_ip_bytes")], row[header.index("dst_ip_bytes")])
                        for key, row in zip(keys, rows)}
            frame = cleaned.copy()
            for i, name in enumerate(EVIDENCE_COLUMNS):
                frame[name] = pd.to_numeric(pd.Series([evidence[key][i] for key in cleaned["_identity"]]),
                                            errors="coerce").astype("float64")
            masks = counter_reliability_masks(frame)
            stats["fwd_masked"] += int(masks.fwd.sum())
            stats["bwd_masked"] += int(masks.bwd.sum())
            writer.write_table(pa.Table.from_pandas(frame[list(EVIDENCE_COLUMNS)], preserve_index=False).cast(schema))
            stats["rows"] += len(cleaned)
    return stats


def prepare_counter_evidence(output, cleaned_path=None, raw_dir=None):
    """Publish/reuse ordinal evidence only after exact full cleaned-row replay."""
    from config import DATA_ROOT
    from data.preProcessing.utils import dataset_pool as pool
    from ..core.data import ROOT, _fingerprint, _json
    raw_dir = Path(raw_dir) if raw_dir is not None else DATA_ROOT / "attacker/TON_IOT/Processed_Network_dataset"
    if cleaned_path is None:
        candidates = []
        for path in pool.INPUTS:
            with pq.ParquetFile(path) as file:
                first = next(file.iter_batches(batch_size=1, columns=["source_dataset"]), None)
                if first is not None and str(first.column(0)[0].as_py()).replace("\\", "/").startswith("Processed_Network_dataset/"):
                    candidates.append(Path(path))
        if len(candidates) != 1:
            raise ValueError("Need exactly one cleaned ToN input for counter evidence")
        cleaned_path = candidates[0]
    cleaned_path = Path(cleaned_path).resolve()
    raw_files = sorted(raw_dir.glob("Network_dataset_*.csv"))
    if not raw_files:
        raise ValueError(f"Original ToN counter files are absent: {raw_dir}")
    output = Path(output).resolve()
    if output == cleaned_path or output in cleaned_path.parents or raw_dir.resolve() in output.parents:
        raise ValueError("Counter evidence output overlaps original input")
    sources = [cleaned_path, *raw_files, Path(__file__),
               ROOT / "data/preProcessing/2-nomalize.py", ROOT / "data/preProcessing/utils/cleaning.py",
               ROOT / "data/preProcessing/utils/schema.py", ROOT / "data/preProcessing/feature_engineering/pipeline.py"]
    provenance = [_fingerprint(path) for path in sources]
    signature = hashlib.sha256(json.dumps(dict(inputs=provenance, policy=COUNTER_POLICY), sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    state_path, final = output / "manifest.json", output / "evidence.parquet"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["signature"] != signature:
            raise ValueError("Counter evidence inputs/code changed; use a fresh output directory")
    else:
        if any(output.iterdir()):
            raise ValueError("Unrecognized counter evidence directory")
        state = dict(signature=signature, policy=COUNTER_POLICY, source_inputs=provenance, completed=[])
        _json(state_path, state)
    if "evidence" in state:
        if not final.exists() or _fingerprint(final) != state["evidence"]:
            raise ValueError("Published counter evidence changed or is incomplete")
        return final, state_path, provenance
    reference = _Rows(cleaned_path)
    parts = output / "parts"
    parts.mkdir(exist_ok=True)
    try:
        normalizer = runpy.run_path(str(ROOT / "data/preProcessing/2-nomalize.py"), run_name="counter_normalizer_definitions")
        with tempfile.TemporaryDirectory(prefix="counter-dedup-", dir=output) as work:
            with closing(sqlite3.connect(str(Path(work) / "seen.sqlite"))) as database:
                for index, path in enumerate(raw_files):
                    destination = parts / f"{index:02d}.parquet"
                    if index < len(state["completed"]):
                        saved = state["completed"][index]
                        if saved["source"] != str(path) or not destination.exists() or _fingerprint(destination) != saved["part"]:
                            raise ValueError("Counter evidence completed source changed")
                        reference.skip(saved["stats"]["rows"])
                        continue
                    temporary = destination.with_suffix(".parquet.tmp")
                    try:
                        stats = _replay_file(path, _source_name(path), reference, temporary, database, normalizer)
                        temporary.replace(destination)
                    finally:
                        temporary.unlink(missing_ok=True)
                    state["completed"].append(dict(source=str(path), stats=stats, part=_fingerprint(destination)))
                    _json(state_path, state)
                    print(f"Counter evidence verified source {index + 1}/{len(raw_files)}: {stats['rows']:,} rows", flush=True)
        if not reference.exhausted():
            raise ValueError("Original ToN replay leaves unmatched cleaned rows")
    finally:
        reference.close()
    temporary = final.with_suffix(".parquet.tmp")
    try:
        with pq.ParquetWriter(temporary, pa.schema([(name, pa.float64()) for name in EVIDENCE_COLUMNS]), compression="zstd") as writer:
            for index in range(len(raw_files)):
                with pq.ParquetFile(parts / f"{index:02d}.parquet") as part:
                    for batch in part.iter_batches(batch_size=BATCH_SIZE, use_threads=False):
                        writer.write_batch(batch)
        temporary.replace(final)
    finally:
        temporary.unlink(missing_ok=True)
    state["evidence"] = _fingerprint(final)
    state["rows"] = sum(saved["stats"]["rows"] for saved in state["completed"])
    _json(state_path, state)
    return final, state_path, provenance


def enrich_counter_batches(batches, evidence):
    """Attach verified evidence to ToN ordinals; other sources stay unassessed."""
    reader = _Rows(evidence)
    try:
        for table in batches:
            sources = table.column("source_dataset").to_pandas().astype(str).str.replace("\\", "/", regex=False)
            mask = sources.str.startswith("Processed_Network_dataset/").to_numpy()
            count = int(mask.sum())
            values = reader.take(count) if count else None
            for name in EVIDENCE_COLUMNS:
                column = np.full(len(table), np.nan)
                if count:
                    column[mask] = values.column(name).to_numpy()
                table = table.append_column(name, pa.array(column, from_pandas=True))
            yield table
        if not reader.exhausted():
            raise ValueError("Counter evidence was not consumed in full")
    finally:
        reader.close()
