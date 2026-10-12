
"""Stage 3: load normalized data into RAM and write CSV validation reports."""
import argparse
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
import ipaddress
import math
from pathlib import Path

import numpy as np
import pandas as pd

from utils.data_loader import DEFAULT_INPUT, load_dataframe
from utils.schema import CANONICAL_COLUMNS


TEXT_COLUMNS = {"timestamp", "src_ip", "dst_ip", "protocol", "label",
                "attack_category", "attack_technique", "source_dataset"}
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
            errors.append("Header differs from the canonical 32 columns")
        candidates = frame.loc[frame["timestamp"].eq("timestamp")]
        repeated = int(candidates.eq(CANONICAL_COLUMNS, axis="columns").all(axis=1).sum())
        if repeated:
            errors.append(f"Repeated header rows: {repeated}")
        for column in CANONICAL_COLUMNS:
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "reports" / "validation")
    parser.add_argument("--date-order", choices=("day-first", "month-first"), default="day-first")
    args = parser.parse_args(argv)
    root, output = args.input_dir.resolve(), args.output_dir.resolve()
    if output.is_relative_to(root):
        parser.error("Report directory must be outside the input directory")
    try:
        print(f"Loading all data from {root} ...", flush=True)
        data = load_dataframe(root)
        print(f"Loaded {len(data):,} rows. Validating ...", flush=True)
        reports = validate_dataframe(data, date_order=args.date_order)
        output.mkdir(parents=True, exist_ok=True)
        for name, report in reports.items():
            report.to_csv(output / f"validation_{name}.csv", index=False)
        lines = ["# Stage 3 validation", "", f"Input: {root}", "",
                 f"Loaded rows: {len(data):,}. Files inspected: {len(reports['summary'])}.", "",
                 "Empty feature columns are listed because source schemas differ. "
                 "Timestamp parsing checks syntax; timezones and measurement units remain unchanged.", "",
                 "| File | Rows | Status | Findings |", "| --- | ---: | --- | --- |"]
        for row in reports["summary"].to_dict("records"):
            findings = row["findings"].replace("|", "&#124;").replace("\n", " ") or "None"
            lines.append(f"| {row['file']} | {row['rows']:,} | {row['status']} | {findings} |")
        (output / "validation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Reports: {output}")
    print(reports["summary"]["status"].value_counts().to_string())
    return int(reports["summary"]["status"].eq("error").any())


if __name__ == "__main__":
    raise SystemExit(main())
