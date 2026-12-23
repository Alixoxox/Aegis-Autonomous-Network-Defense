"""High-throughput, production-grade flow inference engine for XGBoost IDS.

This module provides a pure-Python/NumPy inference pipeline with zero PyTorch
runtime dependencies, designed for sub-millisecond CPU flow scoring.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from models.xgboost_final.features import (
    TRUE_MISSING_INDICATOR_PAIRS,
    UNIVERSAL_BEHAVIORAL_FEATURES,
    UNIVERSAL_REQUIRED_RAW_COLS,
    apply_true_missingness,
)


def prepare_values(
    values: Union[np.ndarray, pd.DataFrame, List[Any]],
    names: List[str],
    numeric_clip: Optional[float] = 10.0,
    *,
    allow_nan: bool = False,
) -> np.ndarray:
    """Validate, format, and clip numeric features for XGBoost inference."""
    if isinstance(values, pd.DataFrame):
        missing = set(names).difference(values.columns)
        if missing:
            raise ValueError(f"DataFrame input missing required features: {sorted(missing)}")
        values = values[names].to_numpy()

    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        if len(values) == len(names):
            values = values.reshape(1, -1)
        elif len(values) == 0:
            values = values.reshape(0, len(names))
        else:
            raise ValueError(f"1D input length ({len(values)}) does not match expected features ({len(names)})")

    if len(values) == 0:
        return np.empty((0, len(names)), dtype=np.float32)

    values = np.ascontiguousarray(values, dtype=np.float32)
    valid = (not np.isinf(values).any()) if allow_nan else np.isfinite(values).all()
    if values.ndim != 2 or values.shape[1] != len(names) or not valid:
        raise ValueError("Model features must be finite and match the saved feature schema")

    numeric_indices = [i for i, name in enumerate(names) if name.startswith("numeric__")]
    if numeric_clip is not None:
        if not np.isfinite(numeric_clip) or numeric_clip <= 0:
            raise ValueError("Numeric clip must be a positive finite float")
        if allow_nan:
            for idx in numeric_indices:
                finite_mask = np.isfinite(values[:, idx])
                values[finite_mask, idx] = np.clip(
                    values[finite_mask, idx], -numeric_clip, numeric_clip
                )
        else:
            values[:, numeric_indices] = np.clip(
                values[:, numeric_indices], -numeric_clip, numeric_clip
            )
    return values


def score_values(
    values: Union[np.ndarray, pd.DataFrame, List[Any]],
    classifier: xgb.Booster,
    names: List[str],
    numeric_clip: Optional[float] = 10.0,
    *,
    allow_nan: bool = False,
) -> np.ndarray:
    """Score feature matrix directly through XGBoost C++ engine via margin prediction."""
    prepared = prepare_values(values, names, numeric_clip=numeric_clip, allow_nan=allow_nan)
    if len(prepared) == 0:
        return np.empty(0, dtype=np.float64)
    scores = np.asarray(classifier.inplace_predict(prepared, predict_type='margin'), dtype=np.float64)
    if scores.shape != (len(prepared),) or not np.isfinite(scores).all():
        raise ValueError("XGBoost returned invalid or non-finite decision margins")
    return scores


def load_detector(folder: Union[str, Path]) -> Dict[str, Any]:
    """Load and validate the self-contained production champion detector package.
    
    Verifies cryptographic SHA-256 hashes, schema constraints, and operating thresholds.
    """
    folder = Path(folder)
    contract_path = folder / "contract.json"
    if not contract_path.exists():
        raise FileNotFoundError(f"Missing contract.json in detector bundle: {folder}")

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("contract_version", 1) not in (1, 2, 3):
        raise ValueError(f"Unsupported detector contract version: {contract.get('contract_version')}")

    required_artifacts = {"classifier.ubj", "preprocessor.joblib", "preprocessor.json"}
    declared_artifacts = set(contract.get("artifact_sha256", {}).keys())
    if not required_artifacts.issubset(declared_artifacts):
        raise ValueError(f"Incomplete artifact declarations in contract.json: {required_artifacts - declared_artifacts}")

    # Cryptographic integrity check
    for filename, expected_digest in contract["artifact_sha256"].items():
        if filename == "novelty.pt":
            continue  # Novelty autoencoder optional/deferred
        file_path = folder / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Missing declared artifact file: {file_path}")
        actual_digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if actual_digest != expected_digest:
            raise ValueError(f"Cryptographic hash mismatch for {filename}: expected {expected_digest}, got {actual_digest}")

    # Load preprocessor manifest and verify compatibility
    manifest_path = folder / "preprocessor.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    names = contract["model_features"]
    manifest_names = manifest.get("model_features", names)
    if contract.get("true_missing_to_nan", False):
        if not set(names).issubset(manifest_names):
            raise ValueError("Preprocessor feature names do not cover detector contract schema")
    elif manifest_names != names:
        raise ValueError("Preprocessor feature names differ from detector contract schema")

    # Load compiled XGBoost Booster
    classifier = xgb.Booster(model_file=str(folder / "classifier.ubj"))

    # Load preprocessor pipeline if present
    preprocessor = None
    if (folder / "preprocessor.joblib").exists():
        preprocessor = joblib.load(folder / "preprocessor.joblib")

    return {
        "classifier": classifier,
        "preprocessor": preprocessor,
        "contract": contract,
        "folder": folder,
        "novelty": None,  # Standalone XGBoost engine operates without neural novelty detector
    }


def predict_features(
    frame: pd.DataFrame,
    detector: Dict[str, Any],
    raw_context: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Predict attack probability and apply behavioral guardrails on transformed features."""
    if not isinstance(frame, pd.DataFrame) or frame.columns.duplicated().any():
        raise ValueError("Input must be a pandas DataFrame with unique columns")

    contract = detector["contract"]
    names = contract["model_features"]
    missing = set(names).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required model features: {sorted(missing)}")

    if len(frame) == 0:
        return pd.DataFrame(
            {
                "attack_score": np.empty(0, dtype=np.float64),
                "label": np.empty(0, dtype=np.uint8),
                "alert": np.empty(0, dtype=bool),
                "alert_level": pd.Categorical([], categories=["none", "known_threat"]),
                "status": pd.Categorical([], categories=["benign", "attack"]),
            },
            index=frame.index,
        )

    true_miss = bool(contract.get("true_missing_to_nan", False))
    allow_nan = bool(contract.get("allow_nan", False) or true_miss)
    clip_raw = contract.get("numeric_clip", 10.0)
    clip = float(clip_raw) if clip_raw is not None else None

    if true_miss:
        raw_values = apply_true_missingness(
            frame,
            names,
            numeric_clip=clip,
            true_missing_to_nan=True,
            zero_byte_threshold=contract.get("zero_byte_threshold"),
            mask_zero_bytes=bool(contract.get("mask_zero_bytes", False)),
        )
    else:
        raw_values = frame[names].to_numpy()

    scores = score_values(
        raw_values,
        detector["classifier"],
        names,
        numeric_clip=clip,
        allow_nan=allow_nan,
    )

    # Primary detection threshold
    threshold = float(contract["threshold"])
    attack = scores >= threshold

    # Multi-environment behavioral guardrail
    guardrail = contract.get("behavioral_guardrail", {})
    if guardrail.get("enabled", False):
        low_thr = float(guardrail.get("low_threshold", -2.0))
        frac_max = float(guardrail.get("fwd_packet_fraction_max", -0.70))
        proto_name = guardrail.get("protocol_feature", "protocol__protocol_tcp")
        dur_max = guardrail.get("duration_max", None)
        exclude_ports = guardrail.get("exclude_dst_ports", None)
        exclude_src_ports = guardrail.get("exclude_src_ports") or []
        raw_frac_max = guardrail.get("raw_fwd_packet_fraction_max")

        tcp_idx = names.index(proto_name) if proto_name in names else None
        frac_idx = names.index("numeric__fwd_packet_fraction") if "numeric__fwd_packet_fraction" in names else None
        dur_idx = names.index("numeric__duration") if ("numeric__duration" in names and dur_max is not None) else None
        dst_idx = names.index("numeric__dst_port") if ("numeric__dst_port" in names and exclude_ports) else None

        if tcp_idx is not None and frac_idx is not None:
            is_proto = (raw_values[:, tcp_idx] == 1.0)
            low_frac = (raw_values[:, frac_idx] <= frac_max)
            guard_cond = (scores >= low_thr) & is_proto & low_frac

            if dur_idx is not None:
                guard_cond = guard_cond & (raw_values[:, dur_idx] <= float(dur_max))

            source_df = raw_context if raw_context is not None else frame
            if raw_frac_max is not None and {"fwd_packets", "bwd_packets"}.issubset(source_df.columns):
                fwd = pd.to_numeric(source_df["fwd_packets"], errors="coerce").to_numpy(dtype=np.float64)
                bwd = pd.to_numeric(source_df["bwd_packets"], errors="coerce").to_numpy(dtype=np.float64)
                total = fwd + bwd
                valid = np.isfinite(fwd) & np.isfinite(bwd) & (total > 0)
                raw_frac = fwd / np.where(valid, total, 1.0)
                guard_cond = guard_cond & valid & (raw_frac <= float(raw_frac_max))

            if exclude_ports:
                if "dst_port" in source_df.columns:
                    ports = pd.to_numeric(source_df["dst_port"], errors="coerce")
                    guard_cond = guard_cond & (~ports.isin(exclude_ports).to_numpy())
                elif dst_idx is not None:
                    # Normalized z-score for excluded ports
                    for p in exclude_ports:
                        target_z = (p - 10729.013605496308) / 18345.44973036683
                        guard_cond = guard_cond & ~(np.abs(raw_values[:, dst_idx] - target_z) < 1e-3)

            if exclude_src_ports and "src_port" in source_df.columns:
                src_ports = pd.to_numeric(source_df["src_port"], errors="coerce")
                guard_cond = guard_cond & (~src_ports.isin(exclude_src_ports).to_numpy())

            attack = attack | guard_cond

    # Use memory-efficient Categorical representations to prevent multi-gigabyte object allocations on millions of flows
    alert_level = pd.Categorical.from_codes(attack.astype(np.int8), categories=["none", "known_threat"])
    status = pd.Categorical.from_codes(attack.astype(np.int8), categories=["benign", "attack"])

    result = pd.DataFrame(
        {
            "attack_score": scores,
            "label": attack.astype(np.uint8),
            "alert": attack,
            "alert_level": alert_level,
            "status": status,
        },
        index=frame.index,
    )
    return result


def _prepare_flow_frame(frame: pd.DataFrame, names: List[str], contract: Dict[str, Any]) -> pd.DataFrame:
    """Fill unreferenced canonical columns with NaN only for non-byte universal feature contracts."""
    if not contract.get('true_missing_to_nan', False):
        return frame
    from models.xgboost_final.features import UNIVERSAL_BEHAVIORAL_FEATURES, UNIVERSAL_REQUIRED_RAW_COLS
    if not set(names).issubset(UNIVERSAL_BEHAVIORAL_FEATURES):
        return frame
    from data.preProcessing.feature_engineering.pipeline import BASE_NUMERIC
    missing_required = [col for col in UNIVERSAL_REQUIRED_RAW_COLS if col not in frame.columns]
    if missing_required:
        return frame
    optional_missing = [col for col in BASE_NUMERIC if col not in frame.columns]
    if not optional_missing:
        return frame
    work = frame.copy()
    for col in optional_missing:
        work[col] = np.nan
    return work


def predict_flows(frame: pd.DataFrame, detector: Dict[str, Any]) -> pd.DataFrame:
    """End-to-end inference on raw completed network flow records."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame")

    if len(frame) == 0:
        return predict_features(
            pd.DataFrame(columns=detector["contract"]["model_features"]),
            detector,
            raw_context=frame,
        )

    preprocessor = detector.get("preprocessor")
    if preprocessor is None:
        raise ValueError("Detector package lacks a loaded preprocessor pipeline")

    contract = detector["contract"]
    names = contract["model_features"]

    prepared_frame = _prepare_flow_frame(frame, names, contract)

    # Transform raw flow features
    transformed_matrix = preprocessor.transform(prepared_frame)
    if hasattr(transformed_matrix, "toarray"):
        transformed_matrix = transformed_matrix.toarray()

    if hasattr(preprocessor, "get_feature_names_out"):
        cols = list(preprocessor.get_feature_names_out())
    elif transformed_matrix.shape[1] == len(names):
        cols = names
    else:
        raise ValueError(
            f"Transformed matrix width ({transformed_matrix.shape[1]}) does not match model features ({len(names)}) "
            "and preprocessor does not supply get_feature_names_out"
        )

    df_transformed = pd.DataFrame(transformed_matrix, columns=cols, index=frame.index)
    return predict_features(df_transformed, detector, raw_context=frame)
