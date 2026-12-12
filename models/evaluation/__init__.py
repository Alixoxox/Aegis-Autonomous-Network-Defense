"""Model-agnostic evaluation benchmark for Aegis."""

from .manifest import BENCHMARK_VERSION, build_manifest, validate_manifest
from .metrics import binary_metrics, evaluate_predictions
from .overlap import audit_overlaps

__all__ = [
    "BENCHMARK_VERSION",
    "audit_overlaps",
    "binary_metrics",
    "build_manifest",
    "evaluate_predictions",
    "validate_manifest",
]
