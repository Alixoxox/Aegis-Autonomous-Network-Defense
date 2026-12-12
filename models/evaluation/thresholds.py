"""Threshold policies that are frozen before the test split is read."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import f1_score


def _benign_scores(y_true: np.ndarray, scores: np.ndarray) -> np.ndarray:
    values = scores[y_true == 0]
    return values[np.isfinite(values)]


def fpr_threshold(benign_scores: np.ndarray, max_fpr: float) -> float:
    if not 0.0 <= max_fpr <= 1.0:
        raise ValueError("max_fpr must be between 0 and 1")
    values = np.asarray(benign_scores, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("inf")
    if max_fpr <= 0.0:
        return float(np.nextafter(values.max(), np.inf))
    return float(np.quantile(values, 1.0 - max_fpr, method="higher"))


def macro_median_fpr_threshold(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    groups: Sequence[str] | np.ndarray,
    max_fpr: float,
) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups, dtype=object)
    thresholds: list[float] = []
    for group in np.unique(g):
        mask = g == group
        benign = _benign_scores(y[mask], s[mask])
        if benign.size:
            thresholds.append(fpr_threshold(benign, max_fpr))
    if not thresholds:
        raise ValueError("No benign calibration groups are available")
    return float(np.median(thresholds))


def calibrated_fpr_threshold(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    max_fpr: float,
) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    return fpr_threshold(_benign_scores(y, s), max_fpr)


def optimal_flow_balanced_threshold(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    max_fpr: float = 0.01,
) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    candidates = np.unique(s)
    if candidates.size > 4096:
        candidates = np.quantile(s, np.linspace(0.0, 1.0, 4096))
    best_threshold = float(np.nextafter(s.max(), np.inf))
    best_f1 = -1.0
    benign_total = max(int((y == 0).sum()), 1)
    for threshold in candidates:
        predicted = s >= threshold
        fpr = float((predicted & (y == 0)).sum()) / benign_total
        if fpr > max_fpr:
            continue
        score = f1_score(y, predicted.astype(np.int8), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_threshold = float(threshold)
    return best_threshold


def select_threshold(
    policy: str,
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    groups: Sequence[str] | np.ndarray | None = None,
    *,
    max_fpr: float = 0.05,
    frozen_threshold: float | None = None,
) -> float:
    if policy == "external_frozen":
        if frozen_threshold is None:
            raise ValueError("external_frozen requires a frozen threshold")
        return float(frozen_threshold)
    if policy == "calibration_macro_median_fpr":
        if groups is None:
            raise ValueError("calibration_macro_median_fpr requires groups")
        return macro_median_fpr_threshold(y_true, scores, groups, max_fpr)
    if policy == "calibration_calibrated_fpr":
        return calibrated_fpr_threshold(y_true, scores, max_fpr)
    if policy == "calibration_optimal_flow_balanced":
        return optimal_flow_balanced_threshold(y_true, scores, max_fpr=min(max_fpr, 0.01))
    raise ValueError(f"Unsupported threshold policy: {policy}")
