"""Architecture-agnostic model adapter protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class ModelAdapter(Protocol):
    """Interface every candidate architecture must implement."""

    name: str

    def metadata(self) -> dict[str, Any]:
        """Return adapter, artifact, and feature-contract metadata."""

    def score(self, frame: pd.DataFrame) -> pd.Series:
        """Return attack scores only; the harness owns thresholding and post-processing."""

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a frame containing attack_score and alert columns."""

    def fit(self, train_path: str | Path, *, seed: int = 42) -> dict[str, Any]:
        """Fit an artifact from the benchmark train split and return metadata."""


class ChampionAdapter:
    """Evaluate the frozen XGBoost champion without retraining it."""

    name = "xgboost_champion"

    def __init__(self, bundle_dir: str | Path = "models/champion") -> None:
        from models.xgboost_final.inference import load_detector

        self.bundle_dir = Path(bundle_dir)
        self.detector = load_detector(self.bundle_dir)

    def metadata(self) -> dict[str, Any]:
        contract = self.detector["contract"]
        return {
            "name": self.name,
            "bundle_dir": str(self.bundle_dir),
            "classifier_backend": contract.get("classifier_backend"),
            "classifier_architecture": contract.get("classifier_architecture"),
            "feature_profile": contract.get("feature_profile"),
            "model_features": contract.get("model_features"),
            "threshold": contract.get("threshold"),
            "behavioral_guardrail": contract.get("behavioral_guardrail"),
            "artifact_sha256": contract.get("artifact_sha256"),
        }

    def score(self, frame: pd.DataFrame) -> pd.Series:
        from models.xgboost_final.features import apply_true_missingness
        from models.xgboost_final.inference import predict_features

        contract = self.detector["contract"]
        names = contract["model_features"]
        values = apply_true_missingness(
            frame,
            names,
            numeric_clip=contract.get("numeric_clip", 10.0),
            true_missing_to_nan=bool(contract.get("true_missing_to_nan", True)),
            zero_byte_threshold=contract.get("zero_byte_threshold"),
            mask_zero_bytes=bool(contract.get("mask_zero_bytes", False)),
        )
        result = predict_features(
            pd.DataFrame(values, columns=names, index=frame.index), self.detector
        )
        return result["attack_score"]

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        from models.xgboost_final.features import apply_true_missingness
        from models.xgboost_final.inference import predict_features

        contract = self.detector["contract"]
        names = contract["model_features"]
        values = apply_true_missingness(
            frame,
            names,
            numeric_clip=contract.get("numeric_clip", 10.0),
            true_missing_to_nan=bool(contract.get("true_missing_to_nan", True)),
            zero_byte_threshold=contract.get("zero_byte_threshold"),
            mask_zero_bytes=bool(contract.get("mask_zero_bytes", False)),
        )
        return predict_features(pd.DataFrame(values, columns=names, index=frame.index), self.detector)

    def fit(self, train_path: str | Path, *, seed: int = 42) -> dict[str, Any]:
        raise NotImplementedError("The frozen champion must not be retrained by the benchmark")
