
"""Stage 3: validate normalized CSVs, optionally in bounded batches."""
import argparse
import csv
import sys
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
import ipaddress
import math
import re

import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import csv as arrow_csv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import NORMALIZED_DIR, VALIDATION_OUTPUT_DIR
from data.preProcessing.utils.data_loader import load_dataframe
from data.preProcessing.utils.schema import (
    CANONICAL_COLUMNS,
    CANONICAL_EXTRA_COLUMNS,
    CANONICAL_36_COLUMNS,
)


DATE_ORDER = "day-first"
TEXT_COLUMNS = {"timestamp", "src_ip", "dst_ip", "protocol", "label",
                "attack_category", "attack_technique", "source_dataset", "attack_family"}
INTEGER_COLUMNS = {"src_port", "dst_port", "fwd_packets", "bwd_packets",
                   "fwd_bytes", "bwd_bytes", "syn_flag", "ack_flag", "rst_flag", "fin_flag", "psh_flag"}
MISSING = {"", "-", "?", "nan", "null", "none", "na", "n/a"}
VALUE_COLUMNS = {"label", "attack_category", "attack_technique", "protocol", "source_dataset"}


@lru_cache(maxsize=8192)
def valid_ip(value):
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


@lru_cache(maxsize=8192)
def valid_timestamp(value, date_order):
    try:
        seconds = float(value)
        return math.isfinite(seconds) and 0 <= seconds <= 253402300799
    except ValueError:
        pass
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except ValueError:
        pass
    date = "%d/%m/%Y" if date_order == "day-first" else "%m/%d/%Y"
    for time in ("%H:%M:%S.%f", "%H:%M:%S", "%H:%M", "%I:%M:%S %p", "%I:%M %p"):
        try:
            datetime.strptime(value, f"{date} {time}")
            return True
        except ValueError:
            continue
    return False


def validate_dataframe(data, *, date_order="day-first"):
    """Return summary, column statistics, and value counts as pandas DataFrames."""
    summary, columns, counts = [], [], []
    sources = defaultdict(list)
    for info in data.attrs["files"]:
        frame = data.iloc[info["start"]:info["stop"]]
        errors, warnings, empty = [], [], []
        numeric = {}
        if info["error"]:
            errors.append(f"File could not be loaded: {info['error']}")
        elif len(frame) == 0:
            errors.append("No data rows")
        if not info["header_ok"]:
            errors.append("Header differs from the canonical 32 or 36 columns")
        check_cols = [c for c in (CANONICAL_36_COLUMNS if any(c in frame.columns for c in CANONICAL_EXTRA_COLUMNS) else CANONICAL_COLUMNS) if c in frame.columns]
        candidates = frame.loc[frame["timestamp"].eq("timestamp")]
        repeated = int(candidates[check_cols].eq(check_cols, axis="columns").all(axis=1).sum()) if len(candidates) else 0
        if repeated:
            errors.append(f"Repeated header rows: {repeated}")
        for column in check_cols:
            values = frame[column].str.strip()
            missing = values.str.lower().isin(MISSING)
            stats = {"file": info["file"], "column": column, "rows": len(frame),
                     "missing": int(missing.sum()), "invalid_numeric": 0, "non_finite": 0,
                     "negative": 0, "non_integer": 0, "out_of_range": 0,
                     "invalid_ip": 0, "invalid_timestamp": 0, "min": None, "max": None}
            if len(frame) and stats["missing"] == len(frame):
                empty.append(column)
            if column in {"label", "source_dataset"} and stats["missing"]:
                target = errors if stats["missing"] == len(frame) else warnings
                target.append(f"{column}: {stats['missing']} missing values")
            if column in VALUE_COLUMNS:
                distribution = values[~missing].value_counts()
                counts.extend({"file": info["file"], "column": column, "value": value, "count": int(count)}
                              for value, count in distribution.items())
                if column == "source_dataset":
                    for value in distribution.index:
                        sources[value].append(len(summary))
                if column == "label":
                    labels = {value.lower() for value in distribution.index}
                    if labels & {"0", "1", "true", "false"}:
                        warnings.append("Numeric/Boolean labels need mapping during cleaning")
                    if "duplicate" in labels:
                        warnings.append("Duplicate labels need a source-specific interpretation")
            if column not in TEXT_COLUMNS:
                numbers = pd.to_numeric(values, errors="coerce").astype("float64")
                finite = numbers.notna() & np.isfinite(numbers)
                stats.update(
                    invalid_numeric=int((~missing & numbers.isna()).sum()),
                    non_finite=int((~missing & numbers.notna() & ~np.isfinite(numbers)).sum()),
                    negative=int((finite & (numbers < 0)).sum()),
                )
                if column in INTEGER_COLUMNS:
                    stats["non_integer"] = int((finite & (numbers % 1 != 0)).sum())
                if column in {"src_port", "dst_port"}:
                    stats["out_of_range"] = int((finite & ((numbers < 0) | (numbers > 65535))).sum())
                if finite.any():
                    stats["min"], stats["max"] = float(numbers[finite].min()), float(numbers[finite].max())
                if column in {"packet_len_min", "packet_len_max", "flow_iat_min", "flow_iat_max"}:
                    numeric[column] = numbers.where(finite)
            elif column in {"src_ip", "dst_ip", "timestamp"}:
                present = values[~missing]
                valid = present.map(valid_ip) if column != "timestamp" else present.map(
                    lambda value: valid_timestamp(value, date_order)
                )
                key = "invalid_timestamp" if column == "timestamp" else "invalid_ip"
                stats[key] = int((~valid.astype(bool)).sum())
            for problem in ("invalid_numeric", "non_finite", "negative", "non_integer",
                            "out_of_range", "invalid_ip", "invalid_timestamp"):
                if stats[problem]:
                    target = warnings if problem == "non_finite" else errors
                    target.append(f"{column}: {stats[problem]} {problem}")
            columns.append(stats)
        for prefix in ("packet_len", "flow_iat"):
            inverted = int((numeric[f"{prefix}_min"] > numeric[f"{prefix}_max"]).sum())
            if inverted:
                errors.append(f"{prefix}: minimum exceeds maximum in {inverted} rows")
        summary.append({"file": info["file"], "rows": len(frame), "header_ok": info["header_ok"],
                        "status": "error" if errors else "warning" if warnings else "ok",
                        "empty_columns": "; ".join(empty), "findings": "; ".join(errors + warnings)})
    for value, indices in sources.items():
        if len(indices) > 1:
            for index in indices:
                row = summary[index]
                row["findings"] += f"; source_dataset '{value}' also occurs in another file"
                if row["status"] == "ok":
                    row["status"] = "warning"
    return {
        "summary": pd.DataFrame(summary), "columns": pd.DataFrame(columns),
        "values": pd.DataFrame(counts, columns=["file", "column", "value", "count"]),
    }


def validate_streaming(root, *, batch_size=65536, date_order=DATE_ORDER):
    """Reuse the same checks per batch and aggregate complete-file reports."""
    paths = [root] if root.is_file() else sorted(root.rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files found in {root}")
    summaries, column_rows, value_counts = [], [], Counter()
    problems = ("invalid_numeric", "non_finite", "negative", "non_integer", "out_of_range",
                "invalid_ip", "invalid_timestamp")
    for file in paths:
        name = file.name if root.is_file() else str(file.relative_to(root))
        stats, findings, messages, rows, header_ok = {}, Counter(), set(), 0, False
        load_error = ""
        try:
            with file.open(encoding="utf-8-sig", newline="") as stream:
                header = next(csv.reader(stream), [])
            header_ok = header == CANONICAL_COLUMNS or header == CANONICAL_36_COLUMNS
            if not header or len(set(header)) != len(header):
                raise ValueError("Missing or duplicate CSV column names")
            target_reindex = CANONICAL_36_COLUMNS if any(c in header for c in CANONICAL_EXTRA_COLUMNS) else CANONICAL_COLUMNS
            reader = arrow_csv.open_csv(str(file),
                read_options=arrow_csv.ReadOptions(block_size=4 * 1024 * 1024, use_threads=False),
                convert_options=arrow_csv.ConvertOptions(
                    column_types={column: pa.string() for column in header}, strings_can_be_null=False))
            with reader:
                for record in reader:
                    for offset in range(0, len(record), batch_size):
                        frame = record.slice(offset, batch_size).to_pandas(types_mapper=pd.ArrowDtype)
                        frame = frame.reindex(columns=target_reindex, fill_value="")
                        frame.attrs["files"] = [dict(file=name, start=0, stop=len(frame),
                                                    header_ok=header_ok, error="")]
                        reports = validate_dataframe(frame, date_order=date_order)
                        rows += len(frame)
                        for item in reports["columns"].to_dict("records"):
                            column = item["column"]
                            if column not in stats:
                                stats[column] = item
                            else:
                                current = stats[column]
                                for key in ("rows", "missing", *problems):
                                    current[key] += item[key]
                                for key, reduce in (("min", min), ("max", max)):
                                    values = [value for value in (current[key], item[key]) if pd.notna(value)]
                                    current[key] = reduce(values) if values else None
                        for item in reports["values"].to_dict("records"):
                            value_counts[(name, item["column"], item["value"])] += item["count"]
                        for message in reports["summary"].iloc[0]["findings"].split("; "):
                            if not message:
                                continue
                            numbers = re.findall(r"\b\d+\b", message)
                            if len(numbers) == 1:
                                findings[re.sub(r"\b\d+\b", "{}", message)] += int(numbers[0])
                            else:
                                messages.add(message)
        except (OSError, ValueError, pa.ArrowException, csv.Error) as error:
            load_error = f"File could not be fully loaded: {error}"
        messages.update(template.format(count) for template, count in findings.items())
        if load_error:
            messages.add(load_error)
        if not header_ok:
            messages.add("Header differs from the canonical 32 columns")
        if not rows:
            messages.add("No data rows")
        invalid = any(item[key] for item in stats.values() for key in problems if key != "non_finite")
        invalid |= any(item["missing"] == rows and rows > 0 for column, item in stats.items()
                       if column in {"label", "source_dataset"})
        invalid |= any("Repeated header rows" in text or "minimum exceeds maximum" in text for text in messages)
        invalid |= bool(load_error) or not header_ok or not rows
        summaries.append(dict(file=name, rows=rows, header_ok=header_ok,
            status="error" if invalid else "warning" if messages else "ok",
            empty_columns="; ".join(column for column, item in stats.items() if rows and item["missing"] == rows),
            findings="; ".join(sorted(messages))))
        column_rows.extend(stats.values())
        print(f"Validated {name}: {rows:,} rows", flush=True)
    # Detect provenance collisions across files, rather than across batches of one file.
    sources = defaultdict(set)
    for (file, column, value), count in value_counts.items():
        if column == "source_dataset":
            sources[value].add(file)
    for row in summaries:
        duplicates = sorted(value for value, files in sources.items() if row["file"] in files and len(files) > 1)
        if duplicates:
            row["findings"] += "; source_dataset also occurs in another file: " + ", ".join(duplicates)
            if row["status"] == "ok":
                row["status"] = "warning"
    return {"summary": pd.DataFrame(summaries), "columns": pd.DataFrame(column_rows),
            "values": pd.DataFrame([dict(file=file, column=column, value=value, count=count)
                for (file, column, value), count in sorted(value_counts.items())],
                columns=["file", "column", "value", "count"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=NORMALIZED_DIR)
    parser.add_argument("--output-dir", type=Path, default=VALIDATION_OUTPUT_DIR)
    parser.add_argument("--streaming", action="store_true", help="Validate one bounded CSV batch at a time")
    parser.add_argument("--batch-size", type=int, default=65536)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    root, output = args.input_dir.resolve(), args.output_dir.resolve()
    try:
        if output.is_relative_to(root):
            raise ValueError("Report directory must be outside the input directory")
        if args.streaming:
            reports = validate_streaming(root, batch_size=args.batch_size)
        else:
            print(f"Loading all data from {root} ...", flush=True)
            data = load_dataframe(root)
            print(f"Loaded {len(data):,} rows. Validating ...", flush=True)
            reports = validate_dataframe(data, date_order=DATE_ORDER)
        total_rows = int(reports["summary"]["rows"].sum())
        output.mkdir(parents=True, exist_ok=True)
        for name, report in reports.items():
            report.to_csv(output / f"validation_{name}.csv", index=False)
        lines = ["# Stage 3 validation", "", f"Input: {root}", "",
                 f"Loaded rows: {total_rows:,}. Files inspected: {len(reports['summary'])}.", "",
                 "Empty feature columns are listed because source schemas differ. "
                 "Timestamp parsing checks syntax; timezones and measurement units remain unchanged.", "",
                 "| File | Rows | Status | Findings |", "| --- | ---: | --- | --- |"]
        for row in reports["summary"].to_dict("records"):
            findings = row["findings"].replace("|", "&#124;").replace("\n", " ") or "None"
            lines.append(f"| {row['file']} | {row['rows']:,} | {row['status']} | {findings} |")
        (output / "validation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    print(f"Reports: {output}")
    print(reports["summary"]["status"].value_counts().to_string())
    return int(reports["summary"]["status"].eq("error").any())


if __name__ == "__main__":
    raise SystemExit(main())
