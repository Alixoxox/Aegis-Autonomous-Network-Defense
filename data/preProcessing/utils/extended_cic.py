"""Recover raw CIC measurements by deterministic cleaning replay, never a feature join.

Run with ``python -m data.preProcessing.utils.extended_cic --help``.
The input must contain the complete, ordered cleaned source cohorts.
"""
import argparse
import codecs
from contextlib import closing
import csv
import hashlib
from itertools import islice
import json
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import parquet as pq

from .cleaning import _array, _clean_source, _mapping, _numeric, _series, _stream_schema
from .schema import CANONICAL_COLUMNS


EXTENDED_ALIASES = {}
for direction, short in (("fwd", "Fwd"), ("bwd", "Bwd")):
    for stat in ("min", "max", "std"):
        EXTENDED_ALIASES[f"{direction}_packet_len_{stat}"] = [
            f"{short} Packet Length {stat.title()}", f"{short} Pkt Len {stat.title()}"]
    for stat in ("mean", "std", "min", "max"):
        EXTENDED_ALIASES[f"{direction}_iat_{stat}"] = [f"{short} IAT {stat.title()}"]
    EXTENDED_ALIASES[f"init_{direction}_win_bytes"] = [
        f"Init_Win_bytes_{direction}",
        "Init_Win_bytes_" + ("forward" if direction == "fwd" else "backward"),
        f"Init {short} Win Byts", f"Init{short}WinByts"]
for period in ("active", "idle"):
    for stat in ("mean", "std", "min", "max"):
        EXTENDED_ALIASES[f"{period}_{stat}"] = [f"{period.title()} {stat.title()}"]
EXTENDED_ALIASES = {"cic_" + name: [name, *aliases] for name, aliases in EXTENDED_ALIASES.items()}
EXTENDED_COLUMNS = list(EXTENDED_ALIASES)
TIME_COLUMNS = {name for name in EXTENDED_COLUMNS if "_iat_" in name or name.startswith(("cic_active_", "cic_idle_"))}


def _fingerprint(path):
    """Hash complete bytes and detect the cleaner's UTF8/CP1252 choice in bounded RAM."""
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8-sig")()
    utf8 = True
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            if utf8:
                try:
                    decoder.decode(block)
                except UnicodeDecodeError:
                    utf8 = False
        if utf8:
            try:
                decoder.decode(b"", final=True)
            except UnicodeDecodeError:
                utf8 = False
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}, "utf-8-sig" if utf8 else "cp1252"


def _replay(path, source, database, batch_size, report):
    print(f"Recovering CIC source: {source}", flush=True)
    original_stat = (path.stat().st_size, path.stat().st_mtime_ns)
    fingerprint, encoding = _fingerprint(path)
    report.update(fingerprint, encoding=encoding, raw_rows=0, duplicates_removed=0, rows=0)
    database.execute("DROP TABLE IF EXISTS seen")
    # Full record bytes avoid both projection collisions and digest collisions.
    database.execute("CREATE TABLE seen (record BLOB PRIMARY KEY) WITHOUT ROWID")
    with path.open(encoding=encoding, newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Empty raw source: {path}")
        mapping = _mapping(header)
        lookup = {value.strip().casefold(): i for i, value in enumerate(header)}
        extras = {name: next((lookup[alias.casefold()] for alias in [name, *aliases]
                             if alias.casefold() in lookup), None)
                  for name, aliases in EXTENDED_ALIASES.items()}
        while True:
            records = list(islice(reader, batch_size))
            if not records:
                break
            retained = []
            for row in records:
                if not row:
                    continue
                report["raw_rows"] += 1
                if len(row) != len(header):
                    raise ValueError(f"Wrong raw record width in {source}, record {report['raw_rows']}")
                identity = repr(row).encode("utf8")
                if database.execute("INSERT OR IGNORE INTO seen VALUES (?)", (identity,)).rowcount:
                    retained.append(row)
                else:
                    report["duplicates_removed"] += 1
            if report["raw_rows"] % 100_000 < len(records):
                print(f"  {source}: {report['raw_rows']:,} raw records scanned; "
                      f"{report['duplicates_removed']:,} duplicates skipped", flush=True)
            if not retained:
                continue
            raw = pd.DataFrame({name: _series(pa.array([row[index] for row in retained], pa.string()))
                                for name, index in mapping.items()})
            raw["_raw_identity"] = np.arange(len(retained), dtype=np.uint64)
            cleaned, _ = _clean_source(raw, {name: header[i] for name, i in mapping.items()},
                                       source, True, "cic")
            positions = cleaned.pop("_identity").to_numpy(dtype=int)
            values = {}
            for name, index in extras.items():
                text = [retained[i][index] if index is not None else "" for i in positions]
                numbers, _ = _numeric(_series(pa.array(text, pa.string())))
                values[name] = _array(numbers).combine_chunks()
                if name in TIME_COLUMNS:
                    values[name] = pa.compute.divide(values[name], 1_000_000)
            for prefix in ("fwd_packet_len", "bwd_packet_len", "fwd_iat", "bwd_iat", "active", "idle"):
                prefix = "cic_" + prefix
                bad = pa.compute.fill_null(pa.compute.greater(values[prefix + "_min"], values[prefix + "_max"]), False)
                for suffix in ("min", "max"):
                    name = prefix + "_" + suffix
                    values[name] = pa.compute.if_else(bad, None, values[name])
            canonical = pa.Table.from_pandas(cleaned, preserve_index=False).cast(_stream_schema())
            report["rows"] += len(canonical)
            yield canonical, pa.table(values)
            database.commit()
    if original_stat != (path.stat().st_size, path.stat().st_mtime_ns):
        raise ValueError(f"Raw source changed during replay: {path}")


def recover_extended(cleaned_parquet, raw_root, output_parquet, *, batch_size=20_000):
    """Append 24 nullable float64 fields, preserving all input rows and labels.

    Fail closed unless each complete CIC17/18 source block equals canonical replay.
    SQLite stores exact raw records on disk; memory is bounded by batch_size.
    A fresh output and ``<output>.manifest.json`` are published only after validation.
    """
    source_path, root, target = (Path(p).resolve() for p in (cleaned_parquet, raw_root, output_parquet))
    manifest_path = Path(str(target) + ".manifest.json")
    if target.exists() or manifest_path.exists():
        raise FileExistsError(f"Output already exists: {target}")
    if not 1 <= batch_size <= 100_000:
        raise ValueError("batch_size must be between 1 and 100000")
    original = pq.ParquetFile(source_path)
    input_stat = (source_path.stat().st_size, source_path.stat().st_mtime_ns)
    if not set(CANONICAL_COLUMNS).issubset(original.schema_arrow.names):
        raise ValueError("Input must contain all canonical columns")
    if set(EXTENDED_COLUMNS).intersection(original.schema_arrow.names):
        raise ValueError("Input already contains extended fields")
    target.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([*original.schema_arrow, *(pa.field(name, pa.float64()) for name in EXTENDED_COLUMNS)])
    report = {"version": 1, "alignment": "ordered canonical cleaning replay with exact full raw-record deduplication",
              "input": str(source_path), "input_fingerprint": _fingerprint(source_path)[0],
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes() +
                  Path(__file__).with_name("cleaning.py").read_bytes() +
                  Path(__file__).with_name("schema.py").read_bytes()).hexdigest(),
              "raw_root": str(root), "columns": EXTENDED_COLUMNS, "timing_unit": "seconds",
              "rows": 0, "labels_modified": 0, "rows_deleted": 0, "sources": []}
    with tempfile.TemporaryDirectory(prefix=".extended-cic-", dir=target.parent) as temp:
        work = Path(temp)
        active = None
        replay = None
        replay_table = extras = None
        offset = 0
        visited = set()

        def finish():
            if replay is not None and ((replay_table is not None and offset != len(replay_table))
                                       or next(replay, None) is not None):
                raise ValueError(f"Cleaned source is shorter than raw replay: {active}")

        with closing(sqlite3.connect(work / "seen.sqlite")) as database, pq.ParquetWriter(work / "data.parquet", schema, compression="zstd") as writer:
            database.execute("PRAGMA cache_size=-16384")
            for batch in original.iter_batches(batch_size=batch_size, use_threads=False):
                table = pa.Table.from_batches([batch])
                sources = table["source_dataset"].to_pylist()
                start = 0
                while start < len(table):
                    source = sources[start]
                    stop = start + 1
                    while stop < len(table) and sources[stop] == source:
                        stop += 1
                    if source != active:
                        finish()
                        if source in visited:
                            raise ValueError(f"Source blocks must be contiguous: {source}")
                        visited.add(source)
                        active, replay, replay_table, extras, offset = source, None, None, None, 0
                        normalized = (source or "").replace("\\", "/")
                        if normalized.casefold().startswith(("cic-2017/", "cic-2018/")):
                            path = (root / normalized).resolve()
                            if not path.is_relative_to(root) or not path.is_file():
                                raise FileNotFoundError(f"Missing raw counterpart: {source}")
                            entry = {"source": source}
                            report["sources"].append(entry)
                            replay = _replay(path, source, database, batch_size, entry)
                    part = table.slice(start, stop - start)
                    cursor = 0
                    while cursor < len(part):
                        if replay is None:
                            count = len(part)
                            recovered = pa.table({name: pa.nulls(count, pa.float64()) for name in EXTENDED_COLUMNS})
                        else:
                            while replay_table is None or offset == len(replay_table):
                                item = next(replay, None)
                                if item is None:
                                    raise ValueError(f"Cleaned source is longer than raw replay: {source}")
                                replay_table, extras = item
                                offset = 0
                            count = min(len(part) - cursor, len(replay_table) - offset)
                            actual = part.slice(cursor, count).select(CANONICAL_COLUMNS).cast(_stream_schema())
                            expected = replay_table.slice(offset, count)
                            if not actual.equals(expected, check_metadata=False):
                                columns = [name for name in CANONICAL_COLUMNS if not actual[name].equals(expected[name])]
                                raise ValueError(f"Canonical replay mismatch in {source}: {columns}")
                            recovered = extras.slice(offset, count)
                            offset += count
                        enriched = part.slice(cursor, count)
                        for name in EXTENDED_COLUMNS:
                            enriched = enriched.append_column(name, recovered[name])
                        writer.write_table(enriched.cast(schema))
                        report["rows"] += count
                        cursor += count
                    start = stop
            finish()
        if input_stat != (source_path.stat().st_size, source_path.stat().st_mtime_ns):
            raise ValueError("Canonical input changed during recovery")
        report["output_fingerprint"] = _fingerprint(work / "data.parquet")[0]
        (work / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8")
        # No partial artifact survives an alignment failure.
        (work / "data.parquet").rename(target)
        (work / "manifest.json").rename(manifest_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=20_000)
    args = parser.parse_args()
    print(json.dumps(recover_extended(args.input, args.raw_root, args.output, batch_size=args.batch_size), indent=2))


if __name__ == "__main__":
    main()
