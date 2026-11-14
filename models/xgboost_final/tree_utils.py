"""Tree utilities for XGBoost loading, scoring, training, and configuration."""

from pathlib import Path
import numpy as np
import xgboost as xgb

from models.xgboost_final.tree_baseline import (
    DEFAULTS,
    PARAMS,
    resolved_parameters,
    load_tree,
    score_tree,
    train_tree,
    summarize_validation,
    _Resources,
    _Iterator,
    _Selection,
    _Pilot,
)

__all__ = [
    "load_tree",
    "score_tree",
    "train_tree",
    "summarize_validation",
    "resolved_parameters",
    "PARAMS",
    "DEFAULTS",
    "_Resources",
    "_Iterator",
    "_Selection",
    "_Pilot",
]
