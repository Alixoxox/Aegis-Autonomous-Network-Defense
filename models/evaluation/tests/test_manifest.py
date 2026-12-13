import json
from pathlib import Path

import pandas as pd
import pytest

from models.evaluation.manifest import BENCHMARK_VERSION, build_manifest, validate_manifest


def _write_splits(experiment_dir: Path) -> None:
    features_dir = experiment_dir / "features"
    features_dir.mkdir(parents=True)
    row = {
        "numeric__a": 1.0,
        "label": 0,
        "source_dataset": "s",
        "attack_family": "benign",
        "attack_category": "benign",
        "timestamp": "2026-01-01",
    }
    for split in ("train", "selection", "calibration", "test", "diagnostic", "external_test"):
        pd.DataFrame([row]).to_parquet(features_dir / f"{split}.parquet", index=False)
    (experiment_dir / "preparation.json").write_text(
        json.dumps({"policy": "test_policy", "features": {}}), encoding="utf-8"
    )


def test_build_manifest_freezes_roles_and_threshold(tmp_path):
    _write_splits(tmp_path)
    manifest = build_manifest(
        tmp_path,
        tmp_path / "manifest.json",
        threshold_policy="external_frozen",
        frozen_threshold=0.5,
    )
    assert manifest["benchmark_version"] == BENCHMARK_VERSION
    assert manifest["splits"]["test"]["role"] == "final_test_read_once"
    assert manifest["evaluation_protocol"]["frozen_threshold"] == 0.5
    assert validate_manifest(manifest) == []


def test_manifest_rejects_unfrozen_external_policy(tmp_path):
    _write_splits(tmp_path)
    with pytest.raises(ValueError, match="external_frozen policy requires frozen_threshold"):
        build_manifest(tmp_path, threshold_policy="external_frozen")
