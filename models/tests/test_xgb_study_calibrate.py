import numpy as np
import pytest

from models.xgb_study import calibrate as cal


def data():
    return dict(label=np.array([1, 1, 0, 0, 1, 0], dtype=np.uint8),
                group=np.array(["a", "a", "a", "b", "b", "b"]),
                score=np.array([1., 1., 0., 0., 1., 0.]),
                vector=np.array([1, 1, 2, 2, 3, 3]),
                row_id=np.arange(6))


def test_metrics_and_empty_class():
    result = cal.metrics(np.array([1, 0, 0]), np.array([1., 0., 2.]), .5)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(1.0)
    assert result["fpr"] == pytest.approx(0.5)
    assert cal.metrics(np.array([0, 0]), np.array([0., 1.]), .5)["recall"] is None


def test_calibrate_per_source():
    result = cal.calibrate(data())
    assert set(result["sources"]) == {"a", "b"}
    assert result["sources"]["a"]["fpr"] == pytest.approx(0.0)
    assert result["sources"]["b"]["recall"] == pytest.approx(1.0)
    assert result["pooled"] > 0


def test_ambiguity_marks_mixed_vectors():
    mixed, ambiguous = cal.ambiguity(data())
    assert len(mixed) == 1
    assert ambiguous.tolist() == [False, False, False, False, True, True]


def test_evaluate_reports_supported_and_oracle():
    source = data()
    calibration = cal.calibrate(source)
    rows = cal.evaluate(source, calibration, 0.5)
    assert {r["group"] for r in rows} == {"a", "b"}
    assert all(r["calibration_supported"] for r in rows)
    assert rows[0]["calibrated"]["recall"] == pytest.approx(1.0)
    assert rows[0]["oracle_not_deployable"]["fpr"] <= 0.01
