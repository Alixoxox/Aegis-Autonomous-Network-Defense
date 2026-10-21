import sys
from pathlib import Path

if any(arg.split("=", 1)[0] == "--profile" for arg in sys.argv[1:]):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from data.preProcessing.utils.general_pool import main
    main("plan")
    raise SystemExit

from collections import defaultdict
from pathlib import Path
import csv

import pyarrow as pa
import pyarrow.parquet as pq

DATA_PATH = Path("/mnt/c/Materials/FYDP - Datasets/raw/cleaned.parquet")
OUTPUT_DIR = Path(__file__).resolve().parent / "reports" / "split_plan"
ASSIGNMENT_PATH = OUTPUT_DIR / "source_split_assignment.csv"
REPORT_PATH = OUTPUT_DIR / "split_plan_summary.txt"

SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
parquet = pq.ParquetFile(DATA_PATH)

# Count labels per source one row group at a time.
source_counts = defaultdict(lambda: {"label_0": 0, "label_1": 0, "unknown": 0})

for i in range(parquet.num_row_groups):
    table = parquet.read_row_group(
        i, columns=["source_dataset", "label"]
    )

    grouped = table.group_by(
        ["source_dataset", "label"]
    ).aggregate([("source_dataset", "count")])

    for item in grouped.to_pylist():
        source = item["source_dataset"]
        label = item["label"]
        count = int(item["source_dataset_count"])

        if source is None:
            raise ValueError("Found rows with missing source_dataset.")

        if label is None:
            source_counts[source]["unknown"] += count
        elif label == 0:
            source_counts[source]["label_0"] += count
        elif label == 1:
            source_counts[source]["label_1"] += count
        else:
            raise ValueError(f"Unexpected label {label!r} in {source!r}")

# Keep original UNSW-NB15 and its CIC re-extraction in the same split.
def group_key(source):
    normalized = source.lower()
    if "unsw-nb15" in normalized or "usnw-nb15" in normalized:
        return "RELATED_UNSW_NB15"
    return source

groups = defaultdict(list)

for source, counts in source_counts.items():
    groups[group_key(source)].append(source)

group_sizes = {}
for key, sources in groups.items():
    group_sizes[key] = sum(
        source_counts[s]["label_0"] + source_counts[s]["label_1"]
        for s in sources
    )

total_labelled = sum(group_sizes.values())
if total_labelled == 0:
    raise ValueError("No labelled rows found.")

targets = {
    split: total_labelled * ratio
    for split, ratio in SPLIT_RATIOS.items()
}
assigned = {split: 0 for split in SPLIT_RATIOS}
group_assignment = {}

# Greedy, size-balanced assignment. Each source group stays intact.
ordered_groups = sorted(
    group_sizes,
    key=lambda key: group_sizes[key],
    reverse=True,
)

for key in ordered_groups:
    split = min(
        SPLIT_RATIOS,
        key=lambda name: assigned[name] / targets[name],
    )
    group_assignment[key] = split
    assigned[split] += group_sizes[key]

# One CSV row per original source.
with ASSIGNMENT_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "source_dataset",
            "group_key",
            "split",
            "label_0_rows",
            "label_1_rows",
            "unknown_label_rows",
            "labelled_rows",
            "total_rows",
        ],
    )
    writer.writeheader()

    for source in sorted(source_counts):
        c = source_counts[source]
        labelled = c["label_0"] + c["label_1"]
        writer.writerow({
            "source_dataset": source,
            "group_key": group_key(source),
            "split": group_assignment[group_key(source)],
            "label_0_rows": c["label_0"],
            "label_1_rows": c["label_1"],
            "unknown_label_rows": c["unknown"],
            "labelled_rows": labelled,
            "total_rows": labelled + c["unknown"],
        })

# Write a small human-readable summary.
with REPORT_PATH.open("w", encoding="utf-8") as f:
    f.write(f"Input dataset: {DATA_PATH}\n")
    f.write(f"Total rows: {parquet.metadata.num_rows:,}\n")
    f.write(f"Row groups: {parquet.num_row_groups}\n")
    f.write(f"Unique sources: {len(source_counts)}\n")
    f.write(f"Source groups assigned: {len(groups)}\n")
    f.write(f"Labelled rows: {total_labelled:,}\n")
    f.write(
        "Unknown-label rows: "
        f"{sum(c['unknown'] for c in source_counts.values()):,}\n\n"
    )
    f.write("Requested ratios apply to labelled rows.\n")
    for split in SPLIT_RATIOS:
        actual_pct = assigned[split] / total_labelled * 100
        f.write(
            f"{split}: {assigned[split]:,} labelled rows "
            f"({actual_pct:.2f}%; target {SPLIT_RATIOS[split] * 100:.0f}%)\n"
        )

    f.write(
        "\nNOTE: This is a source-level plan only. No Parquet split files "
        "or augmented data have been created.\n"
    )

print("Split plan created successfully.")
print(f"Assignment CSV: {ASSIGNMENT_PATH}")
print(f"Summary report: {REPORT_PATH}")
print("\nLabelled-row split estimates:")
for split in SPLIT_RATIOS:
    actual_pct = assigned[split] / total_labelled * 100
    print(
        f"  {split}: {assigned[split]:,} "
        f"({actual_pct:.2f}%; target {SPLIT_RATIOS[split] * 100:.0f}%)"
    )

print(
    "\nUnknown-label rows preserved in the assignment report for planning; "
    "they have NOT been written to a separate Parquet file yet."
)
