"""Stage 4: build a clean master Parquet, in memory or streaming new datasets."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import pyarrow as pa
from pyarrow import compute as pc
from pyarrow import parquet as pq

from config import CLEANING_OUTPUT_DIR, NORMALIZED_DIR, RAW_DIR
from data.preProcessing.utils.cleaning import TEXT_COLUMNS, load_clean_dataframe, write_clean_streaming
from data.preProcessing.utils.schema import CANONICAL_COLUMNS, CANONICAL_36_COLUMNS


def save_clean_dataframe(data, output_dir):
    """Save the final dataset and CSV/Markdown cleaning reports."""
    output = Path(output_dir)
    cols = list(data.columns)
    if cols not in (CANONICAL_COLUMNS, CANONICAL_36_COLUMNS):
        if not (set(CANONICAL_COLUMNS).issubset(cols) and set(cols).issubset(CANONICAL_36_COLUMNS)):
            raise ValueError("Cleaned data must have canonical 32 or 36 columns")
    for column in set(cols) - TEXT_COLUMNS - {"family_benign_reserved"}:
        values = data[column].array.__arrow_array__()
        invalid = pc.and_(pc.is_valid(values), pc.or_(pc.invert(pc.is_finite(values)), pc.less(values, 0)))
        if pc.any(invalid).as_py():
            raise ValueError(f"Cleaned {column} still contains invalid numeric values")
    output.mkdir(parents=True, exist_ok=True)
    info = data.attrs["cleaning"]
    pd.DataFrame(info["files"]).to_csv(output / "cleaning_files.csv", index=False)
    pd.DataFrame(info["sources"]).to_csv(output / "cleaning_sources.csv", index=False)
    pd.DataFrame(info["excluded"], columns=["file", "reason"]).to_csv(output / "cleaning_excluded.csv", index=False)
    missing = pd.DataFrame({"column": cols,
                            "missing": [int(data[column].isna().sum()) for column in cols]})
    missing.to_csv(output / "cleaning_missing.csv", index=False)
    # Construct directly from Arrow columns to avoid copying the full frame or serializing attrs.
    table = pa.Table.from_arrays([data[column].array.__arrow_array__() for column in cols],
                                 names=cols)
    temporary = output / "cleaned.parquet.tmp"
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(output / "cleaned.parquet")
    lines = ["# Stage 4 cleaning", "", f"Rows: {len(data):,}. Columns: 32.", "",
             f"Unknown binary labels: {int(data['label'].isna().sum()):,}.", "",
             "Reload with `pd.read_parquet(path, dtype_backend=\"pyarrow\")` to retain compact "
             "nullable columns. Or use `data.preProcessing.utils.cleaning.load_clean_dataframe()` directly in Python.", "",
             "Binary label: 0 = benign, 1 = attack; missing = unknown. Attack categories use "
             "cic:, unsw:, or mitre: prefixes to preserve different taxonomies. Multiple verified "
             "tactics/techniques are separated by semicolons.", "",
             "Duration and flow IAT values use seconds. Rates use bytes/second and packets/second. "
             "Source-specific byte and packet accounting remains documented by source identity. "
             "Timestamps retain source offsets; local timestamps have no invented timezone.", "",
             "Missing measurements are recovered or derived only where the source supports them. "
             "Invalid values become missing; absent measurements are not filled with zero.", "",
             "## Later modeling", "",
             "Split by capture/source and time where possible before fitting imputation, encoders, "
             "scalers, feature selection, or resampling. Original UNSW and its CIC re-extraction "
             "share captures and must not leak across evaluation splits. Exclude unknown labels "
             "for supervised targets. Exclude label, attack_category, attack_technique, and "
             "source_dataset from model observations. Retain identifiers/timestamps for DRL "
             "episode construction; define actions, rewards, and transitions in the environment.", "",
             "Train statistical imputers on training rows only. Fields never measured by a source "
             "need an explicit feature policy or missingness indicators; means cannot recreate "
             "packet distributions or TCP flag counts.", "",
             "### Augmentation plan", "",
             "Measure imbalance and establish a baseline first. Compare class weighting or "
             "training-only undersampling with constrained augmentation. Split before resampling "
             "or generating synthetic rows, and use training data only. Preserve valid feature "
             "relationships and labels; do not augment validation or test data. For DRL, preserve "
             "episode boundaries and time order instead of generating independent rows."]
    (output / "cleaning_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=NORMALIZED_DIR)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=CLEANING_OUTPUT_DIR)
    parser.add_argument("--streaming", action="store_true",
                        help="Clean the six new dataset families in bounded batches")
    parser.add_argument("--base-parquet", type=Path,
                        help="Reuse an existing clean master, excluding Original UNSW (requires --streaming)")
    parser.add_argument("--resume", action="store_true",
                        help="Save and reuse each completed source file (requires --streaming)")
    args = parser.parse_args()
    if args.resume and not args.streaming:
        parser.error("--resume requires --streaming")
    if args.base_parquet is not None and not args.streaming:
        parser.error("--base-parquet requires --streaming")
    root, raw, output = args.input_dir.resolve(), args.raw_dir.resolve(), args.output_dir.resolve()
    try:
        if any(output.is_relative_to(path) for path in (root, raw)):
            raise ValueError("Output directory must be outside the source directories")
        if args.streaming:
            info = write_clean_streaming(root, raw, output, base_parquet=args.base_parquet, resume=args.resume)
            unknown = info["unknown"]
            print(f"Combined: {info['rows']:,} rows, 32 columns. "
                  f"Benign: {info['benign']:,}; attack: {info['attack']:,}; unknown: {unknown:,}.", flush=True)
        else:
            data = load_clean_dataframe(root, raw)
            print(f"Combined: {len(data):,} rows, {len(data.columns)} columns. "
                  f"DataFrame memory: {data.memory_usage(deep=True).sum() / 1024**3:.2f} GiB.", flush=True)
            save_clean_dataframe(data, output)
            unknown = int(data['label'].isna().sum())
    except (OSError, ValueError, pa.ArrowException) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except MemoryError as error:
        print(f"Insufficient memory during cleaning: {error}", file=sys.stderr)
        return 2
    print(f"Dataset: {output / 'cleaned.parquet'}")
    print(f"Unknown labels retained: {unknown:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
