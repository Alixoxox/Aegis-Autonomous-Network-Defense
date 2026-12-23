"""Shared schema helpers for benchmark split files."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import pyarrow.parquet as pq

METADATA_COLUMNS = (
    "label",
    "source_dataset",
    "attack_family",
    "attack_category",
    "timestamp",
    "capture_id",
    "src_ip",
)
SPLIT_NAMES = ("train", "selection", "calibration", "test", "diagnostic", "external_test")
DERIVED_LABEL_PREFIX = "label__"
DEVELOPMENT_SPLITS = ("train", "selection", "calibration")
EVALUATION_MODES = (
    "development",
    "supervised_unseen_capture",
    "open_set_unseen_family",
    "temporal_forward",
    "external_author_labels",
)


def split_dir(experiment_dir: str | Path) -> Path:
    return Path(experiment_dir) / "features"


def split_path(experiment_dir: str | Path, split: str) -> Path:
    path = split_dir(experiment_dir) / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing benchmark split: {path}")
    return path


def parquet_metadata(path: str | Path) -> dict:
    file = pq.ParquetFile(path)
    return {
        "rows": int(file.metadata.num_rows),
        "row_groups": int(file.num_row_groups),
        "schema": file.schema_arrow,
    }


def feature_columns(path: str | Path) -> list[str]:
    names = list(pq.ParquetFile(path).schema_arrow.names)
    return [
        name
        for name in names
        if name not in METADATA_COLUMNS and not name.startswith(DERIVED_LABEL_PREFIX)
    ]


def label_and_group_columns(path: str | Path) -> list[str]:
    names = set(pq.ParquetFile(path).schema_arrow.names)
    required = {"label", "source_dataset"}
    missing = required.difference(names)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return ["label", "source_dataset"]


def identity_columns(path: str | Path, include_timestamp: bool = True) -> list[str]:
    names = feature_columns(path)
    if include_timestamp and "timestamp" in pq.ParquetFile(path).schema_arrow.names:
        names.append("timestamp")
    return names


def ensure_columns(path: str | Path, columns: Iterable[str]) -> None:
    available = set(pq.ParquetFile(path).schema_arrow.names)
    missing = sorted(set(columns).difference(available))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")


def resolve_splits(experiment_dir: str | Path, splits: Sequence[str] | None = None) -> list[str]:
    selected = list(splits or SPLIT_NAMES)
    unknown = sorted(set(selected).difference(SPLIT_NAMES))
    if unknown:
        raise ValueError(f"Unknown split names: {unknown}")
    return selected
