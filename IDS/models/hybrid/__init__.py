"""Aegis Hybrid Dual-Head Architecture Package.

Combines Supervised XGBoost + Unsupervised Autoencoder via a Multi-Tier Alert Engine.
"""

from .engine import (
    HybridDetector,
    MultiTierAlertEngine,
    load_hybrid_detector,
    predict_hybrid,
)

__all__ = [
    "HybridDetector",
    "MultiTierAlertEngine",
    "load_hybrid_detector",
    "predict_hybrid",
]
