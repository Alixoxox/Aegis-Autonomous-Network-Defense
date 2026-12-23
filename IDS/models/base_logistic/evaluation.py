"""Threshold selection and bounded-batch evaluation of binary flow classifiers."""

from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score


METADATA = ("source_dataset", "attack_family", "attack_category")


def _vectors(y, scores):
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or scores.ndim != 1 or y.shape != scores.shape:
        raise ValueError("Labels and scores must be matching one-dimensional arrays")
    if y.dtype.kind not in "biuf" or not np.isfinite(y).all():
        raise ValueError("Labels must be finite binary values")
    if not ((y == 0) | (y == 1)).all():
        raise ValueError("Labels must contain only 0 (benign) and 1 (attack)")
    if not np.isfinite(scores).all():
        raise ValueError("Decision scores must be finite")
    return y.astype(np.uint8, copy=False), scores


def select_threshold(y, scores):
    """Maximize attack F1 for score >= threshold; ties use the highest score."""
    y, scores = _vectors(y, scores)
    positives = int(y.sum())
    if not 0 < positives < len(y):
        raise ValueError("Threshold selection requires both benign and attack rows")
    order = np.argsort(scores)[::-1]
    ordered_scores = scores[order]
    # Only complete tied-score groups are valid >= threshold predictions.
    ends = np.r_[np.flatnonzero(ordered_scores[:-1] != ordered_scores[1:]), len(y) - 1]
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    f1 = 2.0 * tp / (positives + ends + 1)
    return float(ordered_scores[ends[np.argmax(f1)]])


def _count_metrics(counts):
    tn, fp, fn, tp = (int(value) for value in counts)
    benign, attack = tn + fp, fn + tp
    rows = benign + attack
    ratio = lambda numerator, denominator: numerator / denominator if denominator else None
    recall, fpr = ratio(tp, attack), ratio(fp, benign)
    return {
        "rows": rows, "benign_rows": benign, "attack_rows": attack,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": ratio(tp, tp + fp), "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn), "false_positive_rate": fpr,
        "balanced_accuracy": (recall + tn / benign) / 2 if attack and benign else None,
        "accuracy": ratio(tn + tp, rows),
    }


def metrics(y, scores, threshold):
    """Compute binary metrics from unrounded decision scores and a fixed threshold."""
    y, scores = _vectors(y, scores)
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    codes = 2 * y + (scores >= threshold).astype(np.uint8)
    result = _count_metrics(np.bincount(codes, minlength=4))
    both_classes = bool(result["benign_rows"] and result["attack_rows"])
    result["roc_auc"] = float(roc_auc_score(y, scores)) if both_classes else None
    result["average_precision"] = float(average_precision_score(y, scores)) if both_classes else None
    # The loss is on raw logits, avoiding clipping and unstable sigmoid/log calls.
    loss = np.logaddexp(0.0, scores) - y * scores
    result["log_loss"] = float(np.sum(loss / len(y))) if len(y) else None
    return result


def _parquet(parquet_path, model_features, batch_size, metadata=False):
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("Batch size must be a positive integer")
    features = list(model_features)
    if not features or any(not isinstance(name, str) for name in features):
        raise ValueError("Model features must be a nonempty list of column names")
    if len(set(features)) != len(features) or "label" in features:
        raise ValueError("Model features must be unique and exclude the label")
    parquet = pq.ParquetFile(parquet_path)
    names = parquet.schema_arrow.names
    if len(names) != len(set(names)):
        raise ValueError("Parquet schema contains duplicate column names")
    required = features + ["label"] + (list(METADATA) if metadata else [])
    missing = sorted(set(required).difference(names))
    if missing:
        raise ValueError(f"Missing required Parquet columns: {missing}")
    return parquet, features


def collect_scores(classifier, parquet_path, model_features, batch_size=32768):
    """Read only one feature batch at a time; retain compact labels and float64 scores."""
    parquet, features = _parquet(parquet_path, model_features, batch_size)
    rows = parquet.metadata.num_rows
    labels, scores = np.empty(rows, dtype=np.uint8), np.empty(rows, dtype=np.float64)
    offset, next_progress = 0, 1_000_000
    for batch in parquet.iter_batches(batch_size=batch_size, columns=features + ["label"]):
        frame = batch.to_pandas()
        x = frame[features].to_numpy(dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite model features near row {offset:,}")
        y, z = _vectors(frame["label"].to_numpy(), classifier.decision_function(x))
        end = offset + len(y)
        if end > rows:
            raise ValueError("Parquet batches exceed footer row count")
        labels[offset:end], scores[offset:end] = y, z
        offset = end
        if offset >= next_progress:
            print(f"Scored {offset:,}/{rows:,} rows", flush=True)
            next_progress += 1_000_000
    if offset != rows:
        raise ValueError("Scored row count differs from Parquet footer")
    return labels, scores


def evaluate_file(classifier, parquet_path, model_features, threshold, batch_size=32768,
                  scores=None, dataset_group=None):
    """Evaluate cached scores and stream metadata for source/family/category reports."""
    parquet, features = _parquet(parquet_path, model_features, batch_size, metadata=True)
    y, z = _vectors(*(scores if scores is not None else collect_scores(
        classifier, parquet_path, features, batch_size)))
    if len(y) != parquet.metadata.num_rows:
        raise ValueError("Cached score row count differs from Parquet footer")
    overall = metrics(y, z, threshold)
    totals = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    offset = 0
    for batch in parquet.iter_batches(batch_size=batch_size, columns=list(METADATA)):
        meta = batch.to_pandas().astype("string").fillna("<missing>")
        end = offset + len(meta)
        if end > len(y):
            raise ValueError("Metadata batches exceed cached score row count")
        codes = 2 * y[offset:end] + (z[offset:end] >= threshold).astype(np.uint8)
        if dataset_group is not None:
            mapping = {source: dataset_group(source) for source in meta["source_dataset"].unique()}
            meta["dataset"] = meta["source_dataset"].map(mapping).fillna("<missing>")
        for grouping in meta.columns:
            for value, positions in meta.groupby(grouping, sort=False, dropna=False).indices.items():
                totals[(grouping, str(value))] += np.bincount(codes[positions], minlength=4)
        offset = end
    if offset != len(y):
        raise ValueError("Metadata row count differs from cached score row count")
    records = [{"grouping": grouping, "value": value, **_count_metrics(counts)}
               for (grouping, value), counts in sorted(totals.items())]
    columns = ["grouping", "value", *_count_metrics([0, 0, 0, 0])]
    # Object dtype retains undefined rates as Python None for strict JSON callers.
    return overall, pd.DataFrame(records, columns=columns, dtype=object)
