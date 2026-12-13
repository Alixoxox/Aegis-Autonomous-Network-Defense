import numpy as np
import pytest

from models.evaluation.thresholds import (
    calibrated_fpr_threshold,
    fpr_threshold,
    macro_median_fpr_threshold,
    select_threshold,
)


def test_frozen_threshold_is_returned_without_calibration():
    threshold = select_threshold(
        "external_frozen", [], [], frozen_threshold=0.25
    )
    assert threshold == 0.25


def test_frozen_threshold_requires_value():
    with pytest.raises(ValueError):
        select_threshold("external_frozen", [], [])


def test_fpr_threshold_respects_cap():
    benign = np.arange(100, dtype=float)
    threshold = fpr_threshold(benign, 0.05)
    assert (benign >= threshold).mean() <= 0.05


def test_macro_median_groups_are_combined():
    y = np.array([0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.8, 0.2, 0.3, 0.4, 0.5, 0.7, 0.6])
    groups = np.array(["a"] * 6 + ["b"] * 6)
    threshold = macro_median_fpr_threshold(y, scores, groups, 0.5)
    assert isinstance(threshold, float)


def test_calibrated_threshold_is_pooled():
    y = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.8])
    assert calibrated_fpr_threshold(y, scores, 0.5) > 0
