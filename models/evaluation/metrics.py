"""Metric computation with per-capture reporting and grouped uncertainty."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def _safe_auc(y_true: np.ndarray, scores: np.ndarray, average_precision: bool = False) -> float | None:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return None
    if average_precision:
        return float(average_precision_score(y_true, scores))
    return float(roc_auc_score(y_true, scores))


def low_fpr_metrics(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    target_fprs: Sequence[float] = (0.001, 0.01, 0.05),
    target_recalls: Sequence[float] = (0.90, 0.95),
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    benign = s[y == 0]
    attack = s[y == 1]
    result: dict[str, Any] = {
        "recall_at_fpr": {},
        "fpr_at_recall": {},
        "partial_auc_at_1pct_fpr": None,
    }
    for fpr in target_fprs:
        if benign.size:
            threshold = float(np.quantile(benign, 1.0 - fpr, method="higher"))
            result["recall_at_fpr"][f"{fpr:g}"] = (
                float((attack >= threshold).mean()) if attack.size else None
            )
        else:
            result["recall_at_fpr"][f"{fpr:g}"] = None
    for recall in target_recalls:
        if attack.size:
            threshold = float(np.quantile(attack, 1.0 - recall, method="higher"))
            result["fpr_at_recall"][f"{recall:g}"] = (
                float((benign >= threshold).mean()) if benign.size else None
            )
        else:
            result["fpr_at_recall"][f"{recall:g}"] = None
    if benign.size and attack.size:
        fpr_curve, tpr_curve, _ = roc_curve(y, s)
        mask = fpr_curve <= 0.01
        if mask.sum() >= 2:
            integrate = getattr(np, "trapezoid", np.trapz)
            result["partial_auc_at_1pct_fpr"] = float(
                integrate(tpr_curve[mask], fpr_curve[mask]) / 0.01
            )
    return result


def binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float | None,
    *,
    predicted: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError("y_true and scores must have the same shape")
    if predicted is None:
        if threshold is None:
            raise ValueError("threshold or predicted decisions are required")
        decisions = s >= threshold
    else:
        decisions = np.asarray(predicted, dtype=bool)
        if decisions.shape != y.shape:
            raise ValueError("predicted and scores must have the same shape")
    tp = int((decisions & (y == 1)).sum())
    fp = int((decisions & (y == 0)).sum())
    tn = int((~decisions & (y == 0)).sum())
    fn = int((~decisions & (y == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "rows": int(y.size),
        "benign": int((y == 0).sum()),
        "attack": int((y == 1).sum()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "alert_rate": float(decisions.mean()) if decisions.size else 0.0,
        "alerts_per_100k": float(decisions.mean() * 100_000) if decisions.size else 0.0,
        "auroc": _safe_auc(y, s),
        "auprc": _safe_auc(y, s, average_precision=True),
        "threshold": float(threshold) if threshold is not None else None,
        "low_fpr": low_fpr_metrics(y, s),
    }


def _macro(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def per_group_metrics(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    groups: Sequence[str] | np.ndarray,
    threshold: float | None,
    *,
    predicted: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups, dtype=object)
    decisions = None if predicted is None else np.asarray(predicted, dtype=bool)
    per_group: dict[str, Any] = {}
    for group in np.unique(g):
        mask = g == group
        per_group[group] = binary_metrics(
            y[mask],
            s[mask],
            threshold,
            predicted=None if decisions is None else decisions[mask],
        )
    attack_groups = [
        (name, metrics)
        for name, metrics in per_group.items()
        if metrics["attack"] > 0
    ]
    auc_groups = [
        metrics
        for metrics in per_group.values()
        if metrics["auroc"] is not None
    ]
    worst = min(attack_groups, key=lambda item: item[1]["f1"]) if attack_groups else None
    return {
        "per_group": per_group,
        "macro": {
            "recall": _macro([metrics["recall"] for _, metrics in attack_groups]),
            "precision": _macro([metrics["precision"] for _, metrics in attack_groups]),
            "f1": _macro([metrics["f1"] for _, metrics in attack_groups]),
            "fpr": _macro([metrics["fpr"] for metrics in per_group.values()]),
            "auroc": _macro([metrics["auroc"] for metrics in auc_groups]),
            "auprc": _macro([
                metrics["auprc"] for metrics in per_group.values()
                if metrics["auprc"] is not None
            ]),
        },
        "median": {
            "recall": _median([metrics["recall"] for _, metrics in attack_groups]),
            "f1": _median([metrics["f1"] for _, metrics in attack_groups]),
            "fpr": _median([metrics["fpr"] for metrics in per_group.values()]),
            "auroc": _median([metrics["auroc"] for metrics in auc_groups]),
        },
        "worst_group": (
            {"group": str(worst[0]), **worst[1]} if worst is not None else None
        ),
    }


def grouped_bootstrap_ci(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    groups: Sequence[str] | np.ndarray,
    threshold: float | None,
    *,
    predicted: Sequence[bool] | np.ndarray | None = None,
    metrics: Sequence[str] = ("recall", "f1", "fpr", "auroc"),
    iterations: int = 200,
    seed: int = 42,
) -> dict[str, dict[str, float | None]]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups, dtype=object)
    decisions = None if predicted is None else np.asarray(predicted, dtype=bool)
    names = np.unique(g)
    if len(names) < 2 or iterations <= 0:
        return {metric: {"low": None, "high": None} for metric in metrics}

    values_by_metric: dict[str, np.ndarray] = {}
    for metric in metrics:
        values: list[float] = []
        for name in names:
            mask = g == name
            group = binary_metrics(
                y[mask],
                s[mask],
                threshold,
                predicted=None if decisions is None else decisions[mask],
            )
            if metric in {"recall", "precision", "f1"} and group["attack"] == 0:
                continue
            value = group.get(metric)
            if value is not None:
                values.append(float(value))
        values_by_metric[metric] = np.asarray(values, dtype=np.float64)

    rng = np.random.default_rng(seed)
    result: dict[str, dict[str, float | None]] = {}
    for metric in metrics:
        values = values_by_metric[metric]
        if values.size == 0:
            result[metric] = {"low": None, "high": None}
            continue
        draws = np.empty(iterations, dtype=np.float64)
        for index in range(iterations):
            picked = rng.integers(0, values.size, size=values.size)
            draws[index] = float(values[picked].mean())
        result[metric] = {
            "low": float(np.quantile(draws, 0.025)),
            "high": float(np.quantile(draws, 0.975)),
        }
    return result


def evaluate_predictions(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    groups: Sequence[str] | np.ndarray,
    threshold: float,
    *,
    bootstrap_iterations: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    overall = binary_metrics(y_true, scores, threshold)
    grouped = per_group_metrics(y_true, scores, groups, threshold)
    return {
        "threshold": float(threshold),
        "overall": overall,
        "grouped": grouped,
        "bootstrap_ci_95": grouped_bootstrap_ci(
            y_true,
            scores,
            groups,
            threshold,
            iterations=bootstrap_iterations,
            seed=seed,
        ),
    }


def evaluate_decisions(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    groups: Sequence[str] | np.ndarray,
    predicted: Sequence[bool] | np.ndarray,
    threshold: float | None,
    *,
    bootstrap_iterations: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    overall = binary_metrics(y_true, scores, threshold, predicted=predicted)
    grouped = per_group_metrics(
        y_true, scores, groups, threshold, predicted=predicted
    )
    return {
        "threshold": float(threshold) if threshold is not None else None,
        "decision": "policy",
        "overall": overall,
        "grouped": grouped,
        "bootstrap_ci_95": grouped_bootstrap_ci(
            y_true,
            scores,
            groups,
            threshold,
            predicted=predicted,
            iterations=bootstrap_iterations,
            seed=seed,
        ),
    }
