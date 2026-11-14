"""Audit whether the fixed splits are capture-grouped or row-grouped.

Only the source identifier is read. If the same source file appears in more than
one split, that split pair shares a capture and is not an independent holdout.
"""
import json
from pathlib import Path

import pyarrow.parquet as pq

from models.xgb_study.common import FEATURES

OUTPUT = Path(__file__).parent / "output/split_audit"
SPLITS = dict(train=FEATURES / "train.parquet", validation=FEATURES / "validation.parquet",
              test=FEATURES / "test.parquet", unseen=FEATURES / "unseen_test.parquet")


def counts(path):
    result, total = {}, 0
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=262144, columns=["source_dataset"]):
            for item in batch.column("source_dataset").value_counts().to_pylist():
                result[item["values"]] = result.get(item["values"], 0) + item["counts"]
            total += batch.num_rows
    return result, total


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    found = {name: counts(path) for name, path in SPLITS.items()}
    sets = {name: set(value[0]) for name, value in found.items()}
    report = dict(rows={name: value[1] for name, value in found.items()},
                  sources={name: len(value[0]) for name, value in found.items()},
                  sources_by_split={name: sorted(value[0]) for name, value in found.items()},
                  overlap={}, capture_grouped={})
    names = sorted(found)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            shared = sets[left] & sets[right]
            left_rows = sum(found[left][0][s] for s in shared)
            right_rows = sum(found[right][0][s] for s in shared)
            report["overlap"][f"{left}|{right}"] = dict(
                shared_sources=len(shared), left_rows=left_rows, right_rows=right_rows,
                left_share=left_rows / max(found[left][1], 1), right_share=right_rows / max(found[right][1], 1))
            report["capture_grouped"][f"{left}|{right}"] = not shared
    (OUTPUT / "split_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("rows", "sources", "overlap", "capture_grouped")}, indent=2))
    print(f"wrote {OUTPUT / 'split_audit.json'}")


if __name__ == "__main__":
    main()
