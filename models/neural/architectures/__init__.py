"""Aegis Neural Architecture Package for Tabular Flow Intrusion Detection.

This package provides pure tabular neural architecture subpackages:
- feedforward/: Deep Tabular Residual ResNet and Self-Normalizing (SNN) architectures (superseding vanilla MLP)
- attention/: Feature Tokenizer Transformer (FT-Transformer) with cross-feature self-attention
- anomaly/: Undercomplete bottleneck reconstruction autoencoder for unsupervised zero-day novelty
- factory.py: Dynamic instantiation factory, GPU hyperparameter presets, and backbone freezing utilities
"""

import sys

from . import feedforward
from . import attention
from . import anomaly

from .feedforward import MLPClassifier, ResidualBlock, ResidualMLPClassifier, SNNClassifier
from .attention import FeatureTokenizer, TabularTransformerClassifier
from .anomaly import BenignAutoencoder
from .factory import (
    ARCHITECTURE_DEFAULTS,
    build_neural_classifier,
    build_mlp,
    build_residual_mlp,
    build_transformer,
    build_snn,
    build_autoencoder,
    freeze_backbone,
)

# Compatibility aliases so imports like .transformer and .autoencoder resolve cleanly
transformer = attention
autoencoder = anomaly
mlp = feedforward
residual_mlp = feedforward
snn = feedforward

sys.modules['models.neural.architectures.transformer'] = attention
sys.modules['models.neural.architectures.snn'] = feedforward
sys.modules['models.neural.architectures.residual_mlp'] = feedforward
sys.modules['models.neural.architectures.mlp'] = feedforward
sys.modules['models.neural.architectures.autoencoder'] = anomaly

__all__ = [
    "feedforward",
    "attention",
    "anomaly",
    "transformer",
    "autoencoder",
    "mlp",
    "residual_mlp",
    "snn",
    "MLPClassifier",
    "ResidualBlock",
    "ResidualMLPClassifier",
    "SNNClassifier",
    "FeatureTokenizer",
    "TabularTransformerClassifier",
    "BenignAutoencoder",
    "ARCHITECTURE_DEFAULTS",
    "build_neural_classifier",
    "build_mlp",
    "build_residual_mlp",
    "build_transformer",
    "build_snn",
    "build_autoencoder",
    "freeze_backbone",
]
