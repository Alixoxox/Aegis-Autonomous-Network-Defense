"""Aegis Stage B Behavioral-21 XGBoost Intrusion Detection Engine.

This package provides the core feature engineering, model training, scoring,
and inference pipeline for the production champion XGBoost IDS.
"""

import sys

# Backward-compatibility alias
sys.modules['model.xgboost_final'] = sys.modules[__name__]

from models.xgboost_final.inference import (
    load_detector,
    predict_flows,
    predict_features,
    score_values,
    prepare_values,
)
from models.xgboost_final.features import (
    UNIVERSAL_BEHAVIORAL_FEATURES,
    UNIVERSAL_PROTO_BUCKET_COLUMNS,
    UNIVERSAL_REQUIRED_RAW_COLS,
    apply_true_missingness,
    resolve_universal_features,
    infer_zero_byte_threshold,
)

from models.xgboost_final import tree_utils
from models.xgboost_final import tree_baseline

__all__ = [
    "load_detector",
    "predict_flows",
    "predict_features",
    "score_values",
    "prepare_values",
    "UNIVERSAL_BEHAVIORAL_FEATURES",
    "UNIVERSAL_PROTO_BUCKET_COLUMNS",
    "UNIVERSAL_REQUIRED_RAW_COLS",
    "apply_true_missingness",
    "resolve_universal_features",
    "infer_zero_byte_threshold",
    "tree_utils",
    "tree_baseline",
]
