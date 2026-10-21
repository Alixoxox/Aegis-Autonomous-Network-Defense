"""Audit actual block assignments before writing any split Parquet files."""

from collections import Counter
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.preProcessing.utils.dataset_pool import (
    INPUTS, OUTPUT, EXTRA_UNSEEN, batches, totals, source_totals, split_labels,
)

OUTPUT_DIR = OUTPUT / "split_plan"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ASSIGNMENT_PATH = OUTPUT_DIR / "source_split_assignment.csv"
COVERAGE_PATH = OUTPUT_DIR / "category_split_counts.csv"
REPORT_PATH = OUTPUT_DIR / "split_plan_summary.txt"

total_rows, batch_count = totals()
total, new_sources = source_totals()
seen = {source: 0 for source in total}
counts = Counter()
for i, table in enumerate(batches(columns=["source_dataset", "label", "attack_category"])):
    meta = table.to_pandas()
    meta["split"] = split_labels(meta, total, seen, new_sources)
    # Preserve null labels/categories as explicit report values.
    meta["label"] = meta["label"].astype("float64").map(
        lambda label: "unknown" if np.isnan(label) else str(int(label)))
    meta["attack_category"] = meta["attack_category"].astype("string").fillna("<missing>")
    counts.update(meta.groupby(["source_dataset", "split", "label", "attack_category"],
                               observed=True).size().to_dict())
    if i % 100 == 0 or i + 1 == batch_count:
        print(f"planning batch {i + 1}/{batch_count}", flush=True)

if sum(counts.values()) != total_rows or seen != total:
    raise ValueError("Split plan does not account for every input row")
coverage = pd.DataFrame([(*key, count) for key, count in sorted(counts.items())],
                       columns=["source_dataset", "split", "label", "attack_category", "rows"])
coverage.to_csv(COVERAGE_PATH, index=False)
assignment = coverage.groupby(["source_dataset", "split", "label"], observed=True)["rows"].sum().unstack(fill_value=0)
assignment = assignment.reindex(columns=["0", "1", "unknown"], fill_value=0)
assignment.columns = ["label_0_rows", "label_1_rows", "unknown_label_rows"]
assignment["labelled_rows"] = assignment["label_0_rows"] + assignment["label_1_rows"]
assignment["total_rows"] = assignment["labelled_rows"] + assignment["unknown_label_rows"]
assignment.to_csv(ASSIGNMENT_PATH)
summary = coverage.groupby(["split", "label"], observed=True)["rows"].sum().unstack(fill_value=0)
summary["total"] = summary.sum(axis=1)
# Categories unique to a source can disappear from evaluation in an ordered
# export. Report this explicitly; random row stratification would change policy.
category_counts = coverage.groupby(["attack_category", "split"], observed=True)["rows"].sum().unstack(fill_value=0)
missing = []
for category, row in category_counts.iterrows():
    if category == "<missing>":
        continue
    absent = [name for name in ("train", "validation", "test") if row.get(name, 0) == 0]
    if absent:
        missing.append(f"{category}: no rows in {', '.join(absent)}")

with REPORT_PATH.open("w", encoding="utf-8") as report:
    report.write(f"Inputs: {INPUTS}\nRows: {total_rows:,}\nSources: {coverage['source_dataset'].nunique()}\n")
    report.write("Legacy inputs: 40 ordered blocks/source. New inputs: 40 ordered blocks per (source, attack_category, label).\n")
    report.write("Both retain source CRC32 offsets, 70/15/15 pattern and 1% boundary gaps; no row shuffle.\n")
    report.write("UNSW and its CIC re-extraction stay in train; legacy unseen capture overrides apply.\n")
    report.write(f"Extra exact unseen sources: {EXTRA_UNSEEN}\n\n{summary.to_string()}\n\n")
    report.write("Missing category coverage (including deliberate unseen-only categories):\n")
    report.write("\n".join(missing) if missing else "None")
    report.write("\n\nSource is an export identifier, not proof of independent capture.\n")
    report.write("DAPT interfaces may share captures; ToN numbered exports may share sessions.\n")
    report.write("HIKARI has one export; LITNET inputs are attack-only with distinct categories per file.\n")
    report.write("New whole-source unseen overrides require provenance review; no dataset is automatically held out.\n")
    report.write("Coverage counts do not establish event/session independence or chronological ordering.\n")
    report.write("Gap rows are counted but not written by stage 6; unknown rows go to unknown.parquet.\n")

print(summary.to_string())
print(f"\nActual source assignments: {ASSIGNMENT_PATH}")
print(f"Category coverage: {COVERAGE_PATH}")
print(f"Summary: {REPORT_PATH}")
for warning in missing:
    print(f"COVERAGE: {warning}")
