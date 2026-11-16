"""Feedforward, Residual, and Self-Normalizing neural architecture package."""

from .residual_mlp import (
    ResidualBlock,
    ResidualMLPClassifier,
    build_residual_mlp,
    load_residual_mlp_model,
    score_feedforward,
    # Backward compatibility aliases for superseded vanilla MLP
    MLPClassifier,
    build_mlp,
    load_mlp_model,
    score_mlp,
)
from .snn import SNNClassifier

__all__ = [
    "ResidualBlock",
    "ResidualMLPClassifier",
    "SNNClassifier",
    "build_residual_mlp",
    "load_residual_mlp_model",
    "score_feedforward",
    "MLPClassifier",
    "build_mlp",
    "load_mlp_model",
    "score_mlp",
]
