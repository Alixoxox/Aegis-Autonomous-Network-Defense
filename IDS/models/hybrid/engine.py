"""Aegis Dual-Head Hybrid Architecture: XGBoost (Supervised) + Autoencoder (Unsupervised).

Implements the multi-tier alert engine combining:
- XGBoost Head (Supervised): Predicts calibrated intrusion log-odds for known attack profiles.
- Autoencoder Head (Unsupervised): Computes reconstruction error (MSE) for novel zero-day anomalies.
- Multi-Tier Alert Engine: Categorizes flows into 4 distinct operational tiers:
    1. 'critical_hybrid': Known Threat + Structural Anomaly (Score >= Thr & Error >= Novelty_Thr)
    2. 'known_threat': Matches Known Attack Profile (Score >= Thr & Error < Novelty_Thr)
    3. 'novel_anomaly': Zero-Day / Out-of-Distribution Alert (Score < Thr & Error >= Novelty_Thr)
    4. 'none': Normal Corporate Traffic (Score < Thr & Error < Novelty_Thr)
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from models.neural.architectures.anomaly import load_autoencoder_model, compute_reconstruction_error
from models.xgboost_final.features import UNIVERSAL_REQUIRED_RAW_COLS, apply_true_missingness
from models.xgboost_final.inference import _prepare_flow_frame, prepare_values


def score_tree(booster, x, names, numeric_clip=10.0, *, allow_nan=False):
    """Score XGBoost margins using inference-only preprocessing."""
    if booster.feature_names is not None and list(booster.feature_names) != list(names):
        raise ValueError("Tree feature order differs from the input contract")

    values = prepare_values(x, names, numeric_clip, allow_nan=allow_nan)
    if len(values) == 0:
        return np.empty(0, dtype=np.float64)

    scores = np.asarray(
        booster.inplace_predict(values, predict_type="margin"),
        dtype=np.float64,
    )
    if scores.shape != (len(values),) or not np.isfinite(scores).all():
        raise ValueError("Tree returned invalid decision margins")
    return scores


class MultiTierAlertEngine:
    """Multi-Tier Alert Decision Engine resolving supervised and unsupervised outputs."""

    CATEGORIES = ["none", "known_threat", "novel_anomaly", "critical_hybrid"]
    STATUS_CATEGORIES = ["benign", "attack", "suspicious"]

    @classmethod
    def resolve_tiers(
        cls,
        attack_mask: np.ndarray,
        novelty_mask: np.ndarray,
    ) -> Tuple[pd.Categorical, pd.Categorical]:
        """Classify each flow into the 4 architectural alert tiers and 3 SOC operational statuses."""
        tier_codes = np.zeros(len(attack_mask), dtype=np.int8)
        tier_codes[attack_mask & ~novelty_mask] = 1   # known_threat
        tier_codes[~attack_mask & novelty_mask] = 2   # novel_anomaly
        tier_codes[attack_mask & novelty_mask] = 3    # critical_hybrid
        alert_level = pd.Categorical.from_codes(tier_codes, categories=cls.CATEGORIES)

        status_codes = np.zeros(len(attack_mask), dtype=np.int8)
        status_codes[attack_mask] = 1                  # attack
        status_codes[~attack_mask & novelty_mask] = 2  # suspicious
        status = pd.Categorical.from_codes(status_codes, categories=cls.STATUS_CATEGORIES)

        return alert_level, status

    @staticmethod
    def resolve_alert_policy(
        attack_mask: np.ndarray,
        novelty_mask: np.ndarray,
        scores: np.ndarray,
        policy: str = "classifier_only",
        p05_threshold: float = 0.0,
    ) -> np.ndarray:
        """Resolve binary blocking/alert decision under the chosen operational policy."""
        if policy == "hybrid_full":
            return attack_mask | novelty_mask
        elif policy == "hybrid_conservative":
            return attack_mask | (novelty_mask & (scores >= p05_threshold))
        return attack_mask


class HybridDetector:
    """Unified container for XGBoost + Autoencoder dual-head inference."""

    def __init__(
        self,
        classifier: xgb.Booster,
        novelty: Optional[torch.nn.Module],
        contract: Dict[str, Any],
        preprocessor: Optional[Any] = None,
        bundle_path: Optional[Path] = None,
    ):
        self.classifier = classifier
        self.novelty = novelty
        self.contract = contract
        self.preprocessor = preprocessor
        self.bundle_path = bundle_path
        self.feature_names = contract.get("model_features", [])
        self.threshold = float(contract.get("threshold", 0.3836305588483811))
        self.novelty_threshold = float(contract.get("novelty_threshold", 0.10803255438804626))
        self.alert_policy = contract.get("alert_policy", "classifier_only")
        self.p05 = float(contract.get("operating_points", {}).get("default_p05", 0.0))

    def predict(
        self,
        frame: pd.DataFrame,
        raw_context: Optional[pd.DataFrame] = None,
        alert_policy: Optional[str] = None,
    ) -> pd.DataFrame:
        """Execute dual-head inference and return per-flow 4-tier alert telemetry."""
        return predict_hybrid(self, frame, raw_context=raw_context, alert_policy=alert_policy)

    def predict_flows(
        self,
        frame: pd.DataFrame,
        alert_policy: Optional[str] = None,
    ) -> pd.DataFrame:
        """End-to-end inference on raw canonical network flow records."""
        return predict_flows_hybrid(self, frame, alert_policy=alert_policy)


def load_hybrid_detector(
    bundle_path: Union[str, Path],
    xgboost_path: Optional[Union[str, Path]] = None,
    autoencoder_path: Optional[Union[str, Path]] = None,
) -> HybridDetector:
    """Load a dual-head hybrid detector from a bundle folder or explicit model paths."""
    folder = Path(bundle_path)
    contract_file = folder / "contract.json"
    if not contract_file.exists():
        raise FileNotFoundError(f"Missing contract.json in detector bundle: {folder}")

    contract = json.loads(contract_file.read_text(encoding="utf-8"))
    names = contract["model_features"]

    # Verify SHA-256 integrity for bundle artifacts present in folder
    for filename, expected_digest in contract.get("artifact_sha256", {}).items():
        if filename == "novelty.pt" and autoencoder_path is not None:
            continue
        if filename == "classifier.ubj" and xgboost_path is not None:
            continue
        file_path = folder / filename
        if file_path.exists():
            actual_digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
            if actual_digest != expected_digest:
                raise ValueError(
                    f"Cryptographic hash mismatch for {filename}: expected {expected_digest}, got {actual_digest}"
                )

    # 1. Load XGBoost Head (Supervised)
    xgb_file = Path(xgboost_path) if xgboost_path else (folder / "classifier.ubj")
    if not xgb_file.exists():
        raise FileNotFoundError(f"Missing XGBoost classifier artifact: {xgb_file}")
    classifier = xgb.Booster(model_file=str(xgb_file))

    # 2. Load Autoencoder Head (Unsupervised)
    ae_file = Path(autoencoder_path) if autoencoder_path else (folder / "novelty.pt")
    novelty = None
    if ae_file.exists():
        try:
            novelty = load_autoencoder_model(ae_file, len(names))
        except Exception as exc:
            raise RuntimeError(f"Failed to load Autoencoder novelty head from {ae_file}: {exc}") from exc

    # 3. Load preprocessor if present
    preprocessor = None
    prep_file = folder / "preprocessor.joblib"
    if prep_file.exists():
        preprocessor = joblib.load(prep_file)

    return HybridDetector(
        classifier=classifier,
        novelty=novelty,
        contract=contract,
        preprocessor=preprocessor,
        bundle_path=folder,
    )


def predict_hybrid(
    detector: Union[HybridDetector, Dict[str, Any]],
    frame: pd.DataFrame,
    raw_context: Optional[pd.DataFrame] = None,
    alert_policy: Optional[str] = None,
) -> pd.DataFrame:
    """Execute dual-head feature scoring, behavioral guardrails, and multi-tier alert resolution."""
    if not isinstance(frame, pd.DataFrame) or frame.columns.duplicated().any():
        raise ValueError("Input must be a pandas DataFrame with unique columns")

    contract = detector.contract if isinstance(detector, HybridDetector) else detector["contract"]
    classifier = detector.classifier if isinstance(detector, HybridDetector) else detector["classifier"]
    novelty = detector.novelty if isinstance(detector, HybridDetector) else detector.get("novelty")
    names = contract["model_features"]

    missing = set(names).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required model features: {sorted(missing)}")

    if len(frame) == 0:
        return pd.DataFrame(
            {
                "attack_score": np.empty(0, dtype=np.float64),
                "novelty_score": np.empty(0, dtype=np.float64),
                "label": np.empty(0, dtype=np.uint8),
                "is_unknown": np.empty(0, dtype=bool),
                "alert": np.empty(0, dtype=bool),
                "alert_level": pd.Categorical([], categories=MultiTierAlertEngine.CATEGORIES),
                "status": pd.Categorical([], categories=MultiTierAlertEngine.STATUS_CATEGORIES),
            },
            index=frame.index,
        )

    true_miss = bool(contract.get("true_missing_to_nan", False))
    allow_nan = bool(contract.get("allow_nan", False) or true_miss)
    clip_raw = contract.get("numeric_clip", 10.0)
    clip = float(clip_raw) if clip_raw is not None else None

    # Preprocessing with true-missing indicator preservation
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

    # Branch 1: Supervised XGBoost Head (Log-Odds)
    scores = score_tree(classifier, raw_values, names, numeric_clip=clip, allow_nan=allow_nan)

    # Primary detection threshold
    threshold = float(contract.get("threshold", 0.3836305588483811))
    attack = scores >= threshold

    # Behavioral guardrails (Port 445 SMB shield & sub-second scan recovery)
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
                    for p in exclude_ports:
                        target_z = (p - 10729.013605496308) / 18345.44973036683
                        guard_cond = guard_cond & ~(np.abs(raw_values[:, dst_idx] - target_z) < 1e-3)

            if exclude_src_ports and "src_port" in source_df.columns:
                src_ports = pd.to_numeric(source_df["src_port"], errors="coerce")
                guard_cond = guard_cond & (~src_ports.isin(exclude_src_ports).to_numpy())

            attack = attack | guard_cond

    # Branch 2: Unsupervised Autoencoder Head (Reconstruction Error)
    nov_thr = contract.get("novelty_threshold")
    if novelty is not None and nov_thr is not None:
        ae_clip = contract.get("novelty_numeric_clip", 10.0)
        errors = compute_reconstruction_error(novelty, raw_values, numeric_clip=ae_clip)
        unknown = errors >= float(nov_thr)
    else:
        errors = np.zeros(len(scores), dtype=np.float64)
        unknown = np.zeros(len(scores), dtype=bool)

    # Multi-Tier Alert Engine (Categorization into 4 operational tiers)
    alert_level, status = MultiTierAlertEngine.resolve_tiers(attack, unknown)

    # Operational Alert Policy Resolution
    policy = alert_policy or contract.get("alert_policy", "classifier_only")
    p05 = float(contract.get("operating_points", {}).get("default_p05", 0.0))
    alert = MultiTierAlertEngine.resolve_alert_policy(attack, unknown, scores, policy=policy, p05_threshold=p05)

    return pd.DataFrame(
        {
            "attack_score": scores,
            "novelty_score": errors,
            "label": attack.astype(np.uint8),
            "is_unknown": unknown,
            "alert": alert,
            "alert_level": alert_level,
            "status": status,
        },
        index=frame.index,
    )


def validate_raw_flow_schema(frame: pd.DataFrame) -> None:
    """Validate that a raw flow DataFrame contains required canonical columns."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame")
    if frame.columns.duplicated().any():
        dupes = sorted(set(frame.columns[frame.columns.duplicated()]))
        raise ValueError(f"Input DataFrame contains duplicate columns: {dupes}")
    if len(frame) == 0:
        return
    missing_req = [col for col in UNIVERSAL_REQUIRED_RAW_COLS if col not in frame.columns]
    if missing_req:
        raise ValueError(
            f"Raw flow DataFrame missing required canonical columns: {missing_req}"
        )


def predict_flows_hybrid(
    detector: Union[HybridDetector, Dict[str, Any]],
    frame: pd.DataFrame,
    *,
    alert_policy: Optional[str] = None,
) -> pd.DataFrame:
    """End-to-end dual-head inference on raw canonical network flow records.

    Preserves the full 66-column preprocessor output (including missing-indicator
    columns) so ``apply_true_missingness`` can recover true NaN values for both
    XGBoost and the Autoencoder novelty head.
    """
    validate_raw_flow_schema(frame)

    contract = detector.contract if isinstance(detector, HybridDetector) else detector["contract"]
    preprocessor = detector.preprocessor if isinstance(detector, HybridDetector) else detector.get("preprocessor")
    names = contract["model_features"]

    if len(frame) == 0:
        return predict_hybrid(
            detector,
            pd.DataFrame(columns=names, index=frame.index),
            raw_context=frame,
            alert_policy=alert_policy,
        )

    if preprocessor is None:
        raise ValueError("Detector package lacks a loaded preprocessor pipeline")

    prepared_frame = _prepare_flow_frame(frame, names, contract)
    transformed = preprocessor.transform(prepared_frame)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    if hasattr(preprocessor, "get_feature_names_out"):
        cols = list(preprocessor.get_feature_names_out())
    elif transformed.shape[1] == len(names):
        cols = names
    else:
        raise ValueError(
            f"Transformed matrix width ({transformed.shape[1]}) does not match model features ({len(names)}) "
            "and preprocessor does not supply get_feature_names_out"
        )

    df_transformed = pd.DataFrame(transformed, columns=cols, index=frame.index)
    return predict_hybrid(detector, df_transformed, raw_context=frame, alert_policy=alert_policy)
