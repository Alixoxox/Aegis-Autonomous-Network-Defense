"""Aegis Neural Core Pipeline.

Provides core data streaming, feature extraction, neural network architectures,
sliding-window host tracking, model training routines, and metrics reporting.
"""

from . import data
from . import inference
from . import universal_features
from . import reporting
from . import host_tracker
from . import training

__all__ = [
    "data",
    "inference",
    "universal_features",
    "reporting",
    "host_tracker",
    "training",
]
