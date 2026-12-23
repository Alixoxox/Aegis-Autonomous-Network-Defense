from pathlib import Path

import pandas as pd

from models.evaluation.overlap import audit_overlaps


def _write(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_exact_gate_passes_and_near_duplicates_are_reported(tmp_path):
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    base = {
        "numeric__a": 1.0,
        "numeric__b": 2.0,
        "label": 0,
        "source_dataset": "train_source",
        "attack_family": "benign",
        "attack_category": "benign",
        "timestamp": "2026-01-01",
    }
    test = dict(base)
    test["source_dataset"] = "test_source"
    test["timestamp"] = "2026-01-02"
    _write(features_dir / "train.parquet", [base])
    _write(features_dir / "test.parquet", [test])

    report = audit_overlaps(
        tmp_path,
        model_features=["numeric__a", "numeric__b"],
        splits=("train", "test"),
        batch_size=10,
    )
    assert report["exact_full_row"]["gate"] == "pass"
    assert report["exact_full_row"]["pairwise_unique_overlap"]["train:test"] == 0
    assert report["near_duplicate"]["test_rows_matching_train"] == 1
    assert report["near_duplicate"]["matched_test_rows_by_source"] == {"test_source": 1}


def test_label_conflicts_and_source_overlap_are_reported(tmp_path):
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    base = {
        "numeric__a": 1.0,
        "numeric__b": 2.0,
        "label": 0,
        "source_dataset": "same_source",
        "attack_family": "benign",
        "attack_category": "benign",
        "timestamp": "2026-01-01",
    }
    conflicting = dict(base)
    conflicting["label"] = 1
    conflicting["timestamp"] = "2026-01-02"
    test = dict(base)
    test["timestamp"] = "2026-01-03"
    _write(features_dir / "train.parquet", [base, conflicting])
    _write(features_dir / "test.parquet", [test])

    report = audit_overlaps(
        tmp_path,
        model_features=["numeric__a", "numeric__b"],
        splits=("train", "test"),
        batch_size=10,
    )
    assert report["label_conflicts"]["train"]["conflicting_groups"] == 1
    assert report["label_conflicts"]["train"]["conflicting_rows"] == 2
    assert report["source_overlap"]["pairwise"]["train:test"]["shared_sources"] == [
        "same_source"
    ]
