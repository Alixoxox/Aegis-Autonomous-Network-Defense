"""Stage 4: build a clean master DataFrame and save it as Parquet."""

import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
from pyarrow import compute as pc
from pyarrow import parquet as pq

from config import CLEANING_OUTPUT_DIR, NORMALIZED_DIR, RAW_DIR
from data.preProcessing.utils.cleaning import TEXT_COLUMNS, load_clean_dataframe
from data.preProcessing.utils.schema import CANONICAL_COLUMNS


def save_clean_dataframe(data, output_dir):
    """Save the final dataset and CSV/Markdown cleaning reports."""
    output = Path(output_dir)
    if list(data.columns) != CANONICAL_COLUMNS:
        raise ValueError("Cleaned data must have exactly the canonical 32 columns")
    for column in set(CANONICAL_COLUMNS) - TEXT_COLUMNS:
        values = data[column].array.__arrow_array__()
        invalid = pc.and_(pc.is_valid(values), pc.or_(pc.invert(pc.is_finite(values)), pc.less(values, 0)))
        if pc.any(invalid).as_py():
            raise ValueError(f"Cleaned {column} still contains invalid numeric values")
    output.mkdir(parents=True, exist_ok=True)
    info = data.attrs["cleaning"]
    pd.DataFrame(info["files"]).to_csv(output / "cleaning_files.csv", index=False)
    pd.DataFrame(info["sources"]).to_csv(output / "cleaning_sources.csv", index=False)
    pd.DataFrame(info["excluded"], columns=["file", "reason"]).to_csv(output / "cleaning_excluded.csv", index=False)
    missing = pd.DataFrame({"column": CANONICAL_COLUMNS,
                            "missing": [int(data[column].isna().sum()) for column in CANONICAL_COLUMNS]})
    missing.to_csv(output / "cleaning_missing.csv", index=False)
    # Construct directly from Arrow columns to avoid copying the full frame or serializing attrs.
    table = pa.Table.from_arrays([data[column].array.__arrow_array__() for column in CANONICAL_COLUMNS],
                                 names=CANONICAL_COLUMNS)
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
    output = CLEANING_OUTPUT_DIR
    try:
        if any(output.is_relative_to(path) for path in (NORMALIZED_DIR, RAW_DIR)):
            raise ValueError("Output directory must be outside the source directories")
        data = load_clean_dataframe(NORMALIZED_DIR, RAW_DIR)
        print(f"Combined: {len(data):,} rows, {len(data.columns)} columns. "
              f"DataFrame memory: {data.memory_usage(deep=True).sum() / 1024**3:.2f} GiB.", flush=True)
        save_clean_dataframe(data, output)
    except (OSError, ValueError, pa.ArrowException) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except MemoryError as error:
        print(f"Insufficient memory to build the combined DataFrame: {error}", file=sys.stderr)
        return 2
    print(f"Dataset: {output / 'cleaned.parquet'}")
    print(f"Unknown labels retained: {int(data['label'].isna().sum()):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
