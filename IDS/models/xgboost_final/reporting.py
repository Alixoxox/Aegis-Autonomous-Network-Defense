"""Self-contained evaluation and metrics reporting utilities for Aegis XGBoost."""

from typing import Any, Dict, Optional, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score


def _count_metrics(counts: Tuple[int, int, int, int]) -> Dict[str, Any]:
    """Compute standard classification metrics from (tn, fp, fn, tp) counts."""
    tn, fp, fn, tp = (int(v) for v in counts)
    benign, attack = tn + fp, fn + tp
    rows = benign + attack
    ratio = lambda num, den: num / den if den else 0.0
    recall = ratio(tp, attack)
    precision = ratio(tp, tp + fp)
    fpr = ratio(fp, benign)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "rows": rows,
        "benign_rows": benign,
        "attack_rows": attack,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "fpr": fpr,
    }


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute binary classification metrics, confusion counts, and AUROC."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred = np.asarray(y_pred, dtype=np.bool_)

    pos = (y_true == 1)
    neg = (y_true == 0)

    tp = int((y_pred & pos).sum())
    fp = int((y_pred & neg).sum())
    fn = int((~y_pred & pos).sum())
    tn = int((~y_pred & neg).sum())

    metrics = _count_metrics((tn, fp, fn, tp))
    if scores is not None and len(np.unique(y_true)) > 1:
        try:
            metrics["auroc"] = float(roc_auc_score(y_true, scores))
        except Exception:
            metrics["auroc"] = None
    else:
        metrics["auroc"] = None

    return metrics


def format_confusion_matrix(metrics: Dict[str, Any]) -> str:
    """Format an ASCII confusion matrix table."""
    return (
        f"TP: {metrics['tp']:,} | FP: {metrics['fp']:,}\n"
        f"FN: {metrics['fn']:,} | TN: {metrics['tn']:,}\n"
        f"Precision: {metrics['precision'] * 100:.2f}% | Recall: {metrics['recall'] * 100:.2f}% | FPR: {metrics['fpr'] * 100:.2f}%"
    )
