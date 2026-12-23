"""Thread-safe model inference engine wrapping Champion XGBoost and Hybrid Dual-Head detectors."""

from __future__ import annotations

import os
import time
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from models.hybrid.engine import HybridDetector, load_hybrid_detector, predict_flows_hybrid
from models.xgboost_final.inference import load_detector, predict_flows

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHAMPION_DIR = Path(os.environ.get("AEGIS_CHAMPION_DIR", ROOT / "models/champion")).expanduser()
DEFAULT_HYBRID_DIR = Path(
    os.environ.get(
        "AEGIS_MODEL_BUNDLE",
        ROOT / "data/data_repair_v5/tree_behavioral_21/final_model",
    )
).expanduser()

VALID_MODELS = {"xgboost", "hybrid"}
VALID_POLICIES = {"classifier_only", "hybrid_full", "hybrid_conservative"}


class ModelEngine:
    """Manages Champion XGBoost and Hybrid XGBoost + Autoencoder inference."""

    def __init__(
        self,
        champion_dir: Path = DEFAULT_CHAMPION_DIR,
        hybrid_dir: Path = DEFAULT_HYBRID_DIR,
    ):
        self.champion_dir = Path(champion_dir)
        self.hybrid_dir = Path(hybrid_dir)
        self._lock = Lock()
        self._champion: Optional[Dict[str, Any]] = None
        self._hybrid: Optional[HybridDetector] = None
        self.active_model: str = "hybrid"
        self.active_policy: str = "hybrid_conservative"
        self.load_error: Optional[str] = None
        self.hybrid_load_error: Optional[str] = None

    def ensure_loaded(self, *, require_hybrid: bool = False) -> None:
        with self._lock:
            if self._champion is None:
                try:
                    self._champion = load_detector(self.champion_dir)
                except Exception as exc:
                    self.load_error = str(exc)
                    raise
                self.load_error = None
            if self._hybrid is None:
                try:
                    hybrid = load_hybrid_detector(self.hybrid_dir)
                    if hybrid.novelty is None:
                        raise RuntimeError(
                            f"Hybrid autoencoder novelty.pt did not load from {self.hybrid_dir}"
                        )
                    self._hybrid = hybrid
                    self.hybrid_load_error = None
                except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
                    self.hybrid_load_error = str(exc)
                    self._hybrid = None
                    if self.active_model == "hybrid":
                        self.active_model = "xgboost"
                        self.active_policy = "classifier_only"
            if require_hybrid and (self._hybrid is None or self._hybrid.novelty is None):
                raise ValueError(
                    f"Hybrid model is unavailable: {self.hybrid_load_error or 'novelty.pt not loaded'}"
                )

    def select_model(self, model: str, policy: Optional[str] = None) -> Dict[str, Any]:
        if model not in VALID_MODELS:
            raise ValueError(f"Unknown model {model!r}; expected one of {sorted(VALID_MODELS)}")
        self.ensure_loaded(require_hybrid=(model == "hybrid"))
        with self._lock:
            self.active_model = model
            if model == "xgboost":
                self.active_policy = "classifier_only"
            else:
                if policy is None or policy == "classifier_only":
                    # Prevent Hybrid mode from remaining silently stuck in classifier_only
                    self.active_policy = (
                        self.active_policy
                        if self.active_policy in {"hybrid_full", "hybrid_conservative"}
                        else "hybrid_conservative"
                    )
                elif policy in VALID_POLICIES:
                    self.active_policy = policy
                else:
                    raise ValueError(
                        f"Unknown alert policy {policy!r}; expected one of {sorted(VALID_POLICIES)}"
                    )
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        champion_loaded = self._champion is not None
        novelty_available = self._hybrid is not None and self._hybrid.novelty is not None
        contract = (
            self._hybrid.contract
            if self.active_model == "hybrid" and self._hybrid is not None
            else (self._champion["contract"] if self._champion is not None else {})
        )
        return {
            "loaded": champion_loaded,
            "load_error": self.load_error,
            "hybrid_load_error": self.hybrid_load_error,
            "active_model": self.active_model,
            "active_policy": self.active_policy,
            "novelty_available": novelty_available,
            "threshold": float(contract.get("threshold", 0.3836305588483811)),
            "novelty_threshold": (
                float(contract.get("novelty_threshold", 0.10803255438804626))
                if self.active_model == "hybrid" and novelty_available
                else None
            ),
            "feature_count": len(contract.get("model_features", [])),
            "models": [
                {
                    "id": "xgboost",
                    "name": "Champion XGBoost",
                    "description": "Supervised Behavioral-21 XGBoost classifier for known threats",
                    "supports_novelty": False,
                    "available": champion_loaded,
                    "default_policy": "classifier_only",
                },
                {
                    "id": "hybrid",
                    "name": "Hybrid XGBoost + Autoencoder",
                    "description": "Dual-head supervised XGBoost + unsupervised Autoencoder novelty detector",
                    "supports_novelty": True,
                    "available": novelty_available,
                    "default_policy": "hybrid_conservative",
                },
            ],
        }

    def score_flows(
        self,
        raw_df: pd.DataFrame,
        *,
        model: Optional[str] = None,
        policy: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Score raw canonical flow rows using the selected model and return predictions + latency."""
        if model is not None and model not in VALID_MODELS:
            raise ValueError(f"Unknown model {model!r}")
        self.ensure_loaded(require_hybrid=(model == "hybrid"))
        chosen_model = model or self.active_model
        if chosen_model not in VALID_MODELS:
            raise ValueError(f"Unknown model {chosen_model!r}")
        if chosen_model == "hybrid" and (self._hybrid is None or self._hybrid.novelty is None):
            raise ValueError(
                f"Hybrid model is unavailable: {self.hybrid_load_error or 'novelty.pt not loaded'}"
            )

        if chosen_model == "xgboost":
            chosen_policy = "classifier_only"
        else:
            chosen_policy = policy or self.active_policy
            if chosen_policy not in VALID_POLICIES:
                raise ValueError(f"Unknown policy {chosen_policy!r}")

        t0 = time.perf_counter()
        with self._lock:
            if chosen_model == "xgboost":
                preds = predict_flows(raw_df, self._champion)
                preds = preds.copy()
                preds["novelty_score"] = np.nan
                preds["is_unknown"] = False
            else:
                preds = predict_flows_hybrid(self._hybrid, raw_df, alert_policy=chosen_policy)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_flow_ms = elapsed_ms / max(len(raw_df), 1)
        return {
            "predictions": preds,
            "model": chosen_model,
            "policy": chosen_policy,
            "total_latency_ms": round(elapsed_ms, 3),
            "per_flow_latency_ms": round(per_flow_ms, 3),
            "threshold": float(self._hybrid.threshold if chosen_model == "hybrid" else self._champion["contract"]["threshold"]),
            "novelty_threshold": (
                float(self._hybrid.novelty_threshold) if chosen_model == "hybrid" else None
            ),
        }
