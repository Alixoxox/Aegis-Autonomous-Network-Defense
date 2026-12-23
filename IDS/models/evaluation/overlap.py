"""Leakage audits for benchmark splits."""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .manifest import BENCHMARK_VERSION, OBSERVATION_GROUPED_SOURCES
from .schema import METADATA_COLUMNS, SPLIT_NAMES, feature_columns, split_path


def _hash_batches(
    path: str | Path,
    columns: Sequence[str],
    batch_size: int,
    keep_full: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    file = pq.ParquetFile(path)
    unique_parts: list[np.ndarray] = []
    full_parts: list[np.ndarray] = [] if keep_full else []
    total = 0
    for batch in file.iter_batches(batch_size=batch_size, columns=list(columns)):
        frame = batch.to_pandas()
        hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64)
        unique_parts.append(np.unique(hashes))
        if keep_full:
            full_parts.append(hashes)
        total += len(hashes)
    if not unique_parts:
        empty = np.empty(0, dtype=np.uint64)
        return empty, (empty if keep_full else None), total
    unique = np.unique(np.concatenate(unique_parts))
    full = np.concatenate(full_parts) if keep_full else None
    return unique, full, total


def _pairwise_unique_overlap(unique_by_split: dict[str, np.ndarray]) -> dict[str, int]:
    overlaps: dict[str, int] = {}
    for left, right in combinations(SPLIT_NAMES, 2):
        if left not in unique_by_split or right not in unique_by_split:
            continue
        overlaps[f"{left}:{right}"] = int(
            np.intersect1d(unique_by_split[left], unique_by_split[right], assume_unique=True).size
        )
    return overlaps


def _label_conflict_stats(
    path: str | Path,
    columns: Sequence[str],
    batch_size: int,
) -> dict[str, Any]:
    hash_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=batch_size, columns=list(columns) + ["label"]
    ):
        frame = batch.to_pandas()
        hash_parts.append(
            pd.util.hash_pandas_object(frame[list(columns)], index=False).to_numpy(
                dtype=np.uint64
            )
        )
        label_parts.append(frame["label"].to_numpy(dtype=np.uint8))
    if not hash_parts:
        return {
            "groups": 0,
            "conflicting_groups": 0,
            "conflicting_rows": 0,
            "conflicting_attack_rows": 0,
            "conflicting_group_rate": None,
            "conflicting_row_rate": None,
        }

    hashes = np.concatenate(hash_parts)
    labels = np.concatenate(label_parts)
    order = np.argsort(hashes, kind="stable")
    hashes = hashes[order]
    labels = labels[order]
    starts = np.flatnonzero(np.r_[True, hashes[1:] != hashes[:-1]])
    ends = np.r_[starts[1:], len(hashes)]
    min_label = np.minimum.reduceat(labels, starts)
    max_label = np.maximum.reduceat(labels, starts)
    conflict = min_label != max_label
    sizes = ends - starts
    attack_cumsum = np.r_[0, np.cumsum(labels, dtype=np.int64)]
    attack_rows = attack_cumsum[ends] - attack_cumsum[starts]

    conflicting_groups = int(conflict.sum())
    conflicting_rows = int(sizes[conflict].sum())
    conflicting_attack_rows = int(attack_rows[conflict].sum())
    return {
        "groups": int(len(starts)),
        "conflicting_groups": conflicting_groups,
        "conflicting_rows": conflicting_rows,
        "conflicting_attack_rows": conflicting_attack_rows,
        "conflicting_group_rate": (
            float(conflicting_groups / len(starts)) if len(starts) else None
        ),
        "conflicting_row_rate": (
            float(conflicting_rows / len(hashes)) if len(hashes) else None
        ),
    }


def _source_counts(path: str | Path, batch_size: int) -> Counter[str]:
    counts: Counter[str] = Counter()
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=batch_size, columns=["source_dataset"]
    ):
        counts.update(batch.column(0).to_pylist())
    return counts


def _source_overlap(
    experiment_dir: Path,
    selected: Sequence[str],
    batch_size: int,
) -> dict[str, Any]:
    counts = {split: _source_counts(split_path(experiment_dir, split), batch_size) for split in selected}
    pairwise: dict[str, Any] = {}
    for left, right in combinations(selected, 2):
        shared = sorted(set(counts[left]).intersection(counts[right]))
        pairwise[f"{left}:{right}"] = {
            "shared_sources": shared,
            "left_rows_from_shared_sources": int(sum(counts[left][name] for name in shared)),
            "right_rows_from_shared_sources": int(sum(counts[right][name] for name in shared)),
        }
    return {
        "definition": "source_dataset overlap; source_dataset is capture-level for file/day sources and observation-level for grouped sources",
        "rows_by_split_source": {
            split: dict(sorted(values.items())) for split, values in counts.items()
        },
        "pairwise": pairwise,
    }


def _matched_rows(
    path: str | Path,
    columns: Sequence[str],
    reference: np.ndarray,
    batch_size: int,
) -> tuple[dict[str, int], dict[str, int], int]:
    source_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    matched = 0
    columns_with_source = list(columns) + ["source_dataset", "label"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns_with_source):
        frame = batch.to_pandas()
        feature_hashes = pd.util.hash_pandas_object(
            frame[list(columns)], index=False
        ).to_numpy(dtype=np.uint64)
        mask = np.isin(feature_hashes, reference)
        if not mask.any():
            continue
        matched += int(mask.sum())
        source_counts.update(frame.loc[mask, "source_dataset"].astype(str).tolist())
        label_counts.update(frame.loc[mask, "label"].astype(int).astype(str).tolist())
    return dict(source_counts.most_common(25)), dict(label_counts), matched


def audit_overlaps(
    experiment_dir: str | Path,
    *,
    model_features: Sequence[str] | None = None,
    batch_size: int = 250_000,
    splits: Sequence[str] | None = None,
    include_label_conflicts: bool = True,
    include_source_overlap: bool = True,
) -> dict[str, Any]:
    experiment_dir = Path(experiment_dir)
    selected = list(splits or SPLIT_NAMES)
    reference_path = split_path(experiment_dir, "train")
    all_features = feature_columns(reference_path)
    near_features = list(model_features) if model_features is not None else all_features
    missing = sorted(set(near_features).difference(all_features))
    if missing:
        raise ValueError(f"model_features not present in split schema: {missing}")

    exact_columns = all_features + ["timestamp"]
    exact_unique: dict[str, np.ndarray] = {}
    exact_totals: dict[str, int] = {}
    near_unique: dict[str, np.ndarray] = {}
    near_totals: dict[str, int] = {}
    test_full: np.ndarray | None = None

    for split in selected:
        path = split_path(experiment_dir, split)
        exact_unique[split], _, exact_totals[split] = _hash_batches(
            path, exact_columns, batch_size
        )
        near_unique[split], full, near_totals[split] = _hash_batches(
            path, near_features, batch_size, keep_full=(split == "test")
        )
        if split == "test":
            test_full = full

    exact_pairs = _pairwise_unique_overlap(exact_unique)
    near_pairs = _pairwise_unique_overlap(near_unique)
    exact_gate = all(count == 0 for count in exact_pairs.values())

    matched_by_source: dict[str, int] = {}
    matched_labels: dict[str, int] = {}
    test_matching_rows = 0
    if test_full is not None and "train" in near_unique:
        matched_by_source, matched_labels, test_matching_rows = _matched_rows(
            split_path(experiment_dir, "test"),
            near_features,
            near_unique["train"],
            batch_size,
        )

    test_rows = near_totals.get("test", 0)
    unique_test_matches = 0
    if "test" in near_unique and "train" in near_unique:
        unique_test_matches = int(
            np.intersect1d(near_unique["test"], near_unique["train"], assume_unique=True).size
        )

    label_conflicts = None
    if include_label_conflicts:
        label_conflicts = {
            split: {
                **{
                    "columns": all_features,
                    "definition": "identical feature vector (timestamp excluded) carrying both labels inside this split",
                },
                **_label_conflict_stats(
                    split_path(experiment_dir, split), all_features, batch_size
                ),
            }
            for split in selected
        }

    source_overlap = None
    if include_source_overlap:
        source_overlap = _source_overlap(experiment_dir, selected, batch_size)

    return {
        "benchmark_version": BENCHMARK_VERSION,
        "experiment_dir": str(experiment_dir),
        "split_rows": {
            split: int(pq.ParquetFile(split_path(experiment_dir, split)).metadata.num_rows)
            for split in selected
        },
        "exact_full_row": {
            "columns": exact_columns,
            "definition": "all benchmark feature columns plus timestamp",
            "unique_rows": {split: int(values.size) for split, values in exact_unique.items()},
            "total_hashed_rows": exact_totals,
            "pairwise_unique_overlap": exact_pairs,
            "gate": "pass" if exact_gate else "fail",
        },
        "near_duplicate": {
            "columns": near_features,
            "definition": "champion model-feature vector without metadata",
            "unique_rows": {split: int(values.size) for split, values in near_unique.items()},
            "total_hashed_rows": near_totals,
            "pairwise_unique_overlap": near_pairs,
            "test_rows_matching_train": int(test_matching_rows),
            "test_unique_rows_matching_train": unique_test_matches,
            "test_matching_rate": (float(test_matching_rows) / test_rows) if test_rows else None,
            "matched_test_rows_by_source": matched_by_source,
            "matched_test_rows_by_label": matched_labels,
        },
        "label_conflicts": label_conflicts,
        "source_overlap": source_overlap,
        "gate": "pass" if exact_gate else "fail",
    }


def _capture_grouping(source: str, observation_grouped: set[str]) -> str:
    if source in observation_grouped:
        return "observation_grouped"
    if "Network_dataset_" in source:
        return "calendar_day_grouped"
    return "capture_file_or_day"


def build_capture_map(
    experiment_dir: str | Path,
    *,
    splits: Sequence[str] | None = None,
    batch_size: int = 250_000,
    observation_grouped_sources: Sequence[str] = OBSERVATION_GROUPED_SOURCES,
) -> dict[str, Any]:
    experiment_dir = Path(experiment_dir)
    selected = list(splits or SPLIT_NAMES)
    grouped = set(observation_grouped_sources)
    split_sources: dict[str, dict[str, Any]] = {}

    for split in selected:
        path = split_path(experiment_dir, split)
        names = set(pq.ParquetFile(path).schema_arrow.names)
        columns = ["source_dataset", "label"]
        for optional in ("attack_family", "timestamp"):
            if optional in names:
                columns.append(optional)
        stats: dict[str, Any] = {}
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=batch_size, columns=columns
        ):
            frame = batch.to_pandas()
            grouped_rows = frame.groupby("source_dataset", dropna=False).agg(
                rows=("label", "size"),
                attacks=("label", "sum"),
            )
            for name, row in grouped_rows.iterrows():
                key = str(name)
                entry = stats.setdefault(
                    key,
                    {
                        "rows": 0,
                        "benign": 0,
                        "attack": 0,
                        "attack_families": Counter(),
                        "timestamp_min": None,
                        "timestamp_max": None,
                    },
                )
                rows = int(row["rows"])
                attacks = int(row["attacks"])
                entry["rows"] += rows
                entry["attack"] += attacks
                entry["benign"] += rows - attacks
            if "attack_family" in frame.columns:
                attack_rows = frame.loc[frame["label"] == 1]
                if not attack_rows.empty:
                    for (name, family), count in attack_rows.groupby(
                        ["source_dataset", "attack_family"], dropna=False
                    ).size().items():
                        stats[str(name)]["attack_families"][str(family)] += int(count)
            if "timestamp" in frame.columns:
                stamps = frame[["source_dataset", "timestamp"]].dropna()
                if not stamps.empty:
                    for name, values in stamps.groupby("source_dataset", dropna=False)["timestamp"]:
                        entry = stats[str(name)]
                        low = str(values.min())
                        high = str(values.max())
                        entry["timestamp_min"] = (
                            low
                            if entry["timestamp_min"] is None
                            else min(entry["timestamp_min"], low)
                        )
                        entry["timestamp_max"] = (
                            high
                            if entry["timestamp_max"] is None
                            else max(entry["timestamp_max"], high)
                        )
        split_sources[split] = {
            source: {
                **entry,
                "attack_families": dict(entry["attack_families"].most_common(20)),
                "grouping": _capture_grouping(source, grouped),
            }
            for source, entry in sorted(stats.items())
        }

    sources: dict[str, Any] = {}
    for split, entries in split_sources.items():
        for source, entry in entries.items():
            aggregate = sources.setdefault(source, {"splits": {}})
            aggregate["splits"][split] = {
                "rows": entry["rows"],
                "benign": entry["benign"],
                "attack": entry["attack"],
                "timestamp_min": entry["timestamp_min"],
                "timestamp_max": entry["timestamp_max"],
            }

    warnings: list[str] = []
    for source, aggregate in sorted(sources.items()):
        present = sorted(aggregate["splits"])
        aggregate["appears_in_splits"] = present
        aggregate["cross_split_source"] = len(present) > 1
        aggregate["grouping"] = _capture_grouping(source, grouped)
        if len(present) > 1 and aggregate["grouping"] == "capture_file_or_day":
            warnings.append(
                f"{source} appears in multiple splits as a capture-level source: {present}"
            )

    return {
        "benchmark_version": BENCHMARK_VERSION,
        "experiment_dir": str(experiment_dir),
        "grouping": {
            "default": "source_dataset",
            "observation_grouped_sources": sorted(grouped),
            "day_grouped_sources": "ToN Network_dataset_* rows are separated by UTC day",
            "note": (
                "source_dataset is a capture proxy for file/day sources. "
                "Observation-grouped and ToN day-grouped sources are not capture-disjoint."
            ),
        },
        "splits": split_sources,
        "sources": dict(sorted(sources.items())),
        "warnings": warnings,
    }


def write_audit(report: dict[str, Any], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
