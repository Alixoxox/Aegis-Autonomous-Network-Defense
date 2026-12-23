"""Evaluate a model adapter against a frozen benchmark manifest."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .adapters import ModelAdapter
from .decisions import DecisionPolicy, policy_from_manifest
from .manifest import load_manifest, stable_hash
from .metrics import evaluate_decisions, per_group_metrics
from .overlap import _hash_batches
from .schema import METADATA_COLUMNS, SPLIT_NAMES, split_path
from .thresholds import select_threshold


SLICE_COLUMNS = ("source_dataset", "capture_id", "attack_family", "attack_category")


def _available_metadata(path: str | Path) -> list[str]:
    names = set(pq.ParquetFile(path).schema_arrow.names)
    required = ("label", "source_dataset")
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return [name for name in METADATA_COLUMNS if name in names]


def _iter_frames(
    path: str | Path,
    feature_columns: Sequence[str],
    batch_size: int,
):
    columns = list(feature_columns) + _available_metadata(path)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        yield batch.to_pandas()


def _score_frame(adapter: ModelAdapter, frame: pd.DataFrame, features: Sequence[str]) -> np.ndarray:
    if hasattr(adapter, "score"):
        scores = adapter.score(frame[list(features)])
    else:
        predictions = adapter.predict(frame[list(features)])
        if "attack_score" not in predictions:
            raise ValueError("Adapter predictions must include attack_score")
        scores = predictions["attack_score"]
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (len(frame),):
        raise ValueError("Adapter scores must be one value per input row")
    if not np.isfinite(values).all():
        raise ValueError("Adapter scores must be finite")
    return values


def _predict_split(
    adapter: ModelAdapter,
    path: str | Path,
    feature_columns: Sequence[str],
    model_features: Sequence[str],
    batch_size: int,
    *,
    policy: DecisionPolicy | None = None,
    threshold: float | None = None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for frame in _iter_frames(path, feature_columns, batch_size):
        scores = _score_frame(adapter, frame, feature_columns)
        keep = frame.copy().reset_index(drop=True)
        keep["attack_score"] = scores
        if policy is not None:
            keep["alert"] = policy.apply(scores, frame, threshold=threshold)
        elif threshold is not None:
            keep["alert"] = scores >= threshold
        else:
            keep["alert"] = np.zeros(len(frame), dtype=bool)
        keep["_dedupe_hash"] = pd.util.hash_pandas_object(
            frame[list(feature_columns) + (["timestamp"] if "timestamp" in frame else [])],
            index=False,
        ).to_numpy(dtype=np.uint64)
        keep["_model_hash"] = pd.util.hash_pandas_object(
            frame[list(model_features)], index=False
        ).to_numpy(dtype=np.uint64)
        metadata = [name for name in METADATA_COLUMNS if name in keep.columns]
        frames.append(
            keep[
                metadata + ["attack_score", "alert", "_dedupe_hash", "_model_hash"]
            ]
        )
    if not frames:
        return pd.DataFrame(columns=[*METADATA_COLUMNS, "attack_score", "alert"])
    return pd.concat(frames, ignore_index=True)


def _dedupe_mask(frame: pd.DataFrame) -> np.ndarray:
    _, first = np.unique(frame["_dedupe_hash"].to_numpy(), return_index=True)
    mask = np.zeros(len(frame), dtype=bool)
    mask[first] = True
    return mask


def _resolve_threshold(
    manifest: dict[str, Any],
    calibration: pd.DataFrame | None,
) -> float:
    decision = manifest.get("decision_policy", {})
    protocol = manifest.get("evaluation_protocol", {})
    policy = decision.get("threshold_policy", protocol.get("threshold_policy"))
    frozen = decision.get("frozen_threshold", protocol.get("frozen_threshold"))
    if policy == "external_frozen":
        if frozen is None:
            raise ValueError("external_frozen requires a frozen threshold")
        return float(frozen)
    if calibration is None:
        raise ValueError(f"threshold policy {policy} requires the calibration split")
    groups = (
        calibration["capture_id"].astype(str).to_numpy()
        if "capture_id" in calibration
        else calibration["source_dataset"].astype(str).to_numpy()
    )
    return float(
        select_threshold(
            policy,
            calibration["label"].to_numpy(),
            calibration["attack_score"].to_numpy(),
            groups,
            frozen_threshold=frozen,
        )
    )


def _slice_metrics(frame: pd.DataFrame, threshold: float | None) -> dict[str, Any]:
    y = frame["label"].to_numpy(dtype=np.int64)
    scores = frame["attack_score"].to_numpy(dtype=np.float64)
    predicted = frame["alert"].to_numpy(dtype=bool)
    slices: dict[str, Any] = {}
    for column in SLICE_COLUMNS:
        if column not in frame:
            continue
        groups = frame[column].astype(str).to_numpy()
        slices[column] = per_group_metrics(
            y, scores, groups, threshold, predicted=predicted
        )
    return slices


def _composition(frame: pd.DataFrame) -> dict[str, Any]:
    y = frame["label"].to_numpy(dtype=np.int64)
    result: dict[str, Any] = {
        "rows": int(len(frame)),
        "benign": int((y == 0).sum()),
        "attack": int((y == 1).sum()),
    }
    for column in ("source_dataset", "attack_family", "attack_category"):
        if column not in frame:
            continue
        counts = (
            frame.assign(_attack=(y == 1))
            .groupby(column, dropna=False)
            .agg(rows=("label", "size"), attacks=("_attack", "sum"))
            .sort_values(["attacks", "rows"], ascending=False)
            .head(25)
        )
        result[column] = {
            str(name): {
                "rows": int(row["rows"]),
                "attacks": int(row["attacks"]),
                "attack_share": float(row["attacks"] / len(frame)) if len(frame) else 0.0,
            }
            for name, row in counts.iterrows()
        }
    return result


def _frame_report(
    frame: pd.DataFrame,
    threshold: float | None,
    bootstrap_iterations: int,
    seed: int,
    *,
    labels: np.ndarray | None = None,
) -> dict[str, Any]:
    y = frame["label"].to_numpy(dtype=np.int64) if labels is None else labels
    scores = frame["attack_score"].to_numpy(dtype=np.float64)
    predicted = frame["alert"].to_numpy(dtype=bool)
    groups = frame["source_dataset"].astype(str).to_numpy()
    report = evaluate_decisions(
        y,
        scores,
        groups,
        predicted,
        threshold,
        bootstrap_iterations=bootstrap_iterations,
        seed=seed,
    )
    report["slices"] = _slice_metrics(frame, threshold)
    report["composition"] = _composition(frame)
    return report


def _reference_model_hashes(
    experiment_dir: Path,
    model_features: Sequence[str],
    batch_size: int,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    for split in ("train", "selection", "calibration"):
        unique, _, _ = _hash_batches(
            split_path(experiment_dir, split), model_features, batch_size
        )
        parts.append(unique)
    if not parts:
        return np.empty(0, dtype=np.uint64)
    return np.unique(np.concatenate(parts))


def _external_corrected(
    frame: pd.DataFrame,
    experiment_dir: Path,
    manifest: dict[str, Any],
    threshold: float | None,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    policy = manifest.get("label_policy", {})
    inversions = policy.get("known_inversions", [])
    if not inversions:
        return {"available": False, "reason": "no known label inversion"}
    canonical = experiment_dir / "canonical" / "external_test.parquet"
    if not canonical.exists():
        return {"available": False, "reason": "canonical external_test not available"}
    source_names = set(pq.ParquetFile(canonical).schema_arrow.names)
    if "src_ip" not in source_names:
        return {"available": False, "reason": "canonical external_test has no src_ip"}
    canonical_columns = ["src_ip"]
    if "timestamp" in source_names and "timestamp" in frame:
        canonical_columns.append("timestamp")
    canonical_table = pq.read_table(canonical, columns=canonical_columns)
    src_ip = canonical_table.column("src_ip").to_pylist()
    if len(src_ip) != len(frame):
        return {"available": False, "reason": "canonical row count mismatch"}
    if "timestamp" in canonical_columns:
        canonical_timestamps = canonical_table.column("timestamp").to_pylist()
        frame_timestamps = frame["timestamp"].astype(str).tolist()
        if canonical_timestamps != frame_timestamps:
            return {
                "available": False,
                "reason": "canonical timestamp order does not match feature split",
            }
    corrected = frame["label"].to_numpy(dtype=np.int64).copy()
    for inversion in inversions:
        for address in inversion.get("attacker_ips", []):
            corrected[np.asarray(src_ip) == address] = 1
    report = _frame_report(
        frame,
        threshold,
        bootstrap_iterations,
        seed,
        labels=corrected,
    )
    report["available"] = True
    report["scoring"] = False
    report["label_policy"] = policy.get("external_test", "external_author_labels")
    return report


def _read_test_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return payload if isinstance(payload, list) else []


def _record_test_access(
    manifest_path: Path,
    manifest: dict[str, Any],
    adapter: ModelAdapter,
    splits: Sequence[str],
    allow_reread: bool,
) -> dict[str, Any]:
    ledger_path = manifest_path.parent / "test_access.json"
    entries = _read_test_ledger(ledger_path)
    content_hash = manifest.get("content_hash") or stable_hash(manifest)
    previous = [
        entry for entry in entries
        if entry.get("benchmark_content_hash") == content_hash
        and entry.get("adapter") == adapter.name
        and entry.get("read") is True
    ]
    if previous and not allow_reread:
        raise RuntimeError(
            "test split was already read for this benchmark and adapter; "
            "use allow_reread=True only for reporting, never for selection"
        )
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_version": manifest.get("benchmark_version"),
        "benchmark_content_hash": content_hash,
        "adapter": adapter.name,
        "splits": list(splits),
        "allow_reread": bool(allow_reread),
        "read": True,
    }
    entries.append(entry)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return entry


def evaluate_benchmark(
    manifest_path: str | Path,
    adapter: ModelAdapter,
    output_path: str | Path | None = None,
    *,
    batch_size: int = 200_000,
    bootstrap_iterations: int = 200,
    seed: int = 42,
    splits: Sequence[str] = ("test", "diagnostic", "external_test"),
    include_calibration_for_threshold: bool = True,
    allow_reread: bool = False,
    train_disjoint: bool = True,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    experiment_dir = Path(manifest["experiment_dir"])
    features = manifest["features"]["feature_columns"]
    metadata = adapter.metadata()
    model_features = metadata.get("model_features") or features
    missing = sorted(set(model_features).difference(features))
    if missing:
        raise ValueError(f"Adapter model_features are missing from the manifest: {missing}")

    decision_policy = policy_from_manifest(manifest, model_features=model_features)
    calibration = None
    threshold_policy = decision_policy.threshold
    if (
        include_calibration_for_threshold
        and manifest.get("decision_policy", {}).get(
            "threshold_policy",
            manifest["evaluation_protocol"].get("threshold_policy"),
        ) != "external_frozen"
    ):
        calibration = _predict_split(
            adapter,
            split_path(experiment_dir, "calibration"),
            features,
            model_features,
            batch_size,
            policy=None,
            threshold=None,
        )

    threshold = _resolve_threshold(manifest, calibration)
    if threshold_policy is not None and threshold_policy != threshold:
        decision_policy = DecisionPolicy(
            threshold=threshold,
            guardrail=decision_policy.guardrail,
            model_features=decision_policy.model_features,
            numeric_clip=decision_policy.numeric_clip,
            true_missing_to_nan=decision_policy.true_missing_to_nan,
            zero_byte_threshold=decision_policy.zero_byte_threshold,
            mask_zero_bytes=decision_policy.mask_zero_bytes,
        )

    test_access = None
    if "test" in splits:
        test_access = _record_test_access(
            manifest_path, manifest, adapter, splits, allow_reread
        )

    reference_hashes = None
    if train_disjoint and "test" in splits:
        reference_hashes = _reference_model_hashes(experiment_dir, model_features, batch_size)

    reports: dict[str, Any] = {}
    external_corrected = None
    for split in splits:
        if split not in SPLIT_NAMES:
            raise ValueError(f"Unknown split: {split}")
        frame = _predict_split(
            adapter,
            split_path(experiment_dir, split),
            features,
            model_features,
            batch_size,
            policy=decision_policy,
            threshold=threshold,
        )
        split_report = _frame_report(
            frame, threshold, bootstrap_iterations, seed
        )
        split_report["scoring"] = bool(
            manifest["splits"].get(split, {}).get("scoring", split == "test")
        )
        split_report["evaluation_mode"] = manifest["splits"].get(split, {}).get(
            "evaluation_mode"
        )
        deduped = frame.loc[_dedupe_mask(frame)].reset_index(drop=True)
        split_report["deduped"] = _frame_report(
            deduped, threshold, bootstrap_iterations, seed
        )
        split_report["deduped"]["rows_removed"] = int(len(frame) - len(deduped))
        split_report["deduped"]["scope"] = "within_split_exact_duplicate"

        if split == "test" and reference_hashes is not None:
            matched = np.isin(frame["_model_hash"].to_numpy(), reference_hashes)
            disjoint = frame.loc[~matched].reset_index(drop=True)
            split_report["test_train_disjoint"] = _frame_report(
                disjoint, threshold, bootstrap_iterations, seed
            )
            split_report["test_train_disjoint"]["rows_removed"] = int(matched.sum())
            split_report["test_train_disjoint"]["scope"] = (
                "no exact adapter-model-feature match in train, selection, or calibration"
            )

        if split == "external_test":
            external_corrected = _external_corrected(
                frame,
                experiment_dir,
                manifest,
                threshold,
                bootstrap_iterations,
                seed,
            )

        reports[split] = split_report

    report = {
        "benchmark_version": manifest["benchmark_version"],
        "benchmark_content_hash": manifest.get("content_hash"),
        "experiment_dir": str(experiment_dir),
        "adapter": metadata,
        "decision_policy": manifest.get("decision_policy", {}),
        "threshold_policy": manifest.get("decision_policy", {}).get(
            "threshold_policy",
            manifest["evaluation_protocol"].get("threshold_policy"),
        ),
        "resolved_threshold": threshold,
        "splits": reports,
        "test_access": test_access,
        "notes": [
            "test is read once and never used for threshold or checkpoint selection",
            "diagnostic is family-disjoint late-ToN evidence, development-exposed, "
            "and not a fresh broad zero-day holdout",
            "external_test is non-scoring because author labels contain a known inversion",
            "test_train_disjoint removes rows whose adapter model-feature vector appears "
            "in train, selection, or calibration",
        ],
    }
    if external_corrected is not None:
        report["external_corrected"] = external_corrected
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
