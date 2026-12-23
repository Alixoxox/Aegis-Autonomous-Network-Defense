from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.evaluation.evaluate import _external_corrected, _record_test_access


class _Adapter:
    name = "test_adapter"


def test_test_ledger_blocks_second_read_and_allows_explicit_reread(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest = {"benchmark_version": "test", "content_hash": "abc"}
    _record_test_access(manifest_path, manifest, _Adapter(), ("test",), False)
    with pytest.raises(RuntimeError, match="already read"):
        _record_test_access(manifest_path, manifest, _Adapter(), ("test",), False)
    entry = _record_test_access(manifest_path, manifest, _Adapter(), ("test",), True)
    assert entry["allow_reread"] is True


def test_external_corrected_uses_canonical_src_ip(tmp_path):
    frame = pd.DataFrame(
        {
            "label": [0, 0, 1],
            "source_dataset": ["pdmfc"] * 3,
            "attack_score": [0.9, 0.9, 0.1],
            "alert": [True, True, False],
        }
    )
    canonical = pd.DataFrame(
        {
            "src_ip": ["192.168.61.51", "10.0.0.2", "10.0.0.3"],
        }
    )
    canonical_path = tmp_path / "canonical" / "external_test.parquet"
    canonical_path.parent.mkdir(parents=True)
    canonical.to_parquet(canonical_path, index=False)
    manifest = {
        "label_policy": {
            "external_test": "external_author_labels",
            "known_inversions": [
                {"dataset": "PDMFC", "attacker_ips": ["192.168.61.51"]}
            ],
        }
    }
    report = _external_corrected(
        frame, tmp_path, manifest, threshold=0.5, bootstrap_iterations=0, seed=42
    )
    assert report["available"] is not False
    assert report["overall"]["attack"] == 2
    assert report["overall"]["tn"] == 0
    assert report["overall"]["tp"] == 1
