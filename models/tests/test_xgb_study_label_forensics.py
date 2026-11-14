import json

import numpy as np
import pandas as pd
import pytest

from models.xgb_study import label_forensics as lf


def frame():
    return pd.DataFrame(dict(
        label=[1, 1, 0, 0, 1, 0],
        source_dataset=["cic-2018/wed.csv"] * 3 + ["cic-2017/fri.csv"] * 3,
        timestamp=pd.to_datetime(["2018-02-28 01:00", "2018-02-28 01:05", "2018-02-28 02:30",
                                  "2018-02-28 02:40", "2018-02-28 03:00", "2018-02-28 03:10"]),
        numeric__a=[1., 1., 1., 2., 3., 4.],
        numeric__b=[5., 5., 5., 6., 7., 8.],
        missing__a=[0., 0., 0., 0., 0., 0.],
        protocol__tcp=[1., 1., 1., 1., 0., 1.],
    ))


def test_recall_ceiling():
    groups = pd.DataFrame(dict(size=[2, 2, 4], sum=[2, 0, 2]), index=[1, 2, 3])
    assert lf.recall_ceiling(groups, 0.0) == pytest.approx(0.5)
    assert lf.recall_ceiling(groups, 0.5) == pytest.approx(1.0)


def test_mixed_vectors_and_twins(tmp_path):
    data = frame()
    features = [c for c in data if c.startswith(("numeric__", "missing__", "protocol__"))]
    data, _ = lf.vector_groups(data, features)
    report, mixed, twins, _ = lf.summarize(data, features, decimals=6, out=tmp_path)
    assert report["rows"] == 6
    assert report["mixed_label_vectors"] == 1
    assert report["mixed_label_attack_rows"] == 2
    assert report["mixed_label_benign_rows"] == 1
    assert report["vector_recall_ceiling"]["fpr_0.0"] == pytest.approx(1 / 3)
    assert len(mixed) == 1


def test_attack_windows_split_on_gap():
    when = pd.Series(pd.to_datetime(["2018-02-28 01:00", "2018-02-28 01:05", "2018-02-28 03:00"]))
    windows, inside = lf.attack_windows(when, np.array([1, 1, 1]), gap_minutes=10)
    assert len(windows) == 2
    assert inside.sum() == 3


def test_external_agreement(tmp_path):
    data = frame()
    data["row_id"] = range(len(data))
    path = tmp_path / "labels.csv"
    pd.DataFrame(dict(row_id=[0, 1, 2, 3, 4, 5], label=[0, 1, 0, 1, 0, 0])).to_csv(path, index=False)
    result, merged = lf.external_agreement(data, path)
    assert result["rows"] == 6
    assert result["existing_attack_now_benign"] == 2
    assert result["existing_benign_now_attack"] == 1
    assert result["kappa"] == pytest.approx(0.0)
    assert len(merged) == 6


def test_summary_writes_missing_marker_to_out(tmp_path):
    data = frame()
    features = [c for c in data if c.startswith(("numeric__", "missing__", "protocol__"))]
    data, _ = lf.vector_groups(data, features)
    lf.summarize(data, features, out=tmp_path)
    missing = json.loads((tmp_path / "liu_missing.json").read_text(encoding="utf-8"))
    assert missing["status"] == "missing"


def test_load_focus(tmp_path):
    path = tmp_path / "split.parquet"
    data = frame()
    data.to_parquet(path, index=False)
    loaded, features = lf.load(path, focus="cic-2017")
    assert len(loaded) == 3
    assert loaded.source_dataset.str.startswith("cic-2017").all()
    assert len(features) == 4
