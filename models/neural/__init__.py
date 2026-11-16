"""Aegis Neural & Research Experimentation Package.

This package hosts:
- mlp/: Supervised deep learning classifier architecture and scoring
- autoencoder/: Unsupervised reconstruction novelty detector
- pipeline/: Consolidated dataset repair, census checking, and historical training pipeline
"""

import sys
from . import architectures
from . import pipeline

# Backward-compatibility shims aliasing feedforward and anomaly architectures
mlp = architectures.feedforward
autoencoder = architectures.anomaly

sys.modules['models.neural.mlp'] = mlp
sys.modules['models.neural.mlp.model'] = mlp
sys.modules['models.neural.mlp.inference'] = mlp
sys.modules['models.neural.autoencoder'] = autoencoder
sys.modules['models.neural.autoencoder.model'] = autoencoder
sys.modules['models.neural.autoencoder.inference'] = autoencoder

try:
    from .. import tests as models_tests
except (ImportError, ValueError):
    models_tests = None

# Backward compatibility: expose subpackage modules at models.neural & model.neural level
# so existing tests and legacy references resolve without breaking.
data = pipeline.data
inference = pipeline.inference
universal_features = pipeline.universal_features
reporting = pipeline.reporting
host_tracker = pipeline.host_tracker
data_repair = pipeline.data_repair
repair_diagnosis = pipeline.repair_diagnosis
repair_inputs = pipeline.repair_inputs
repair_selection = pipeline.repair_selection
counter_evidence = pipeline.counter_evidence

baseline = pipeline.baseline
combined = pipeline.combined
raw_only = pipeline.raw_only
training = pipeline.training
from models.xgboost_final import tree_baseline
from models.xgboost_final import train as repaired_tree

from .architectures import (
    TabularTransformerClassifier,
    ResidualMLPClassifier,
    MLPClassifier,
    SNNClassifier,
    BenignAutoencoder,
    build_neural_classifier,
    ARCHITECTURE_DEFAULTS,
    freeze_backbone,
)

_COMPAT_MODULES = {
    'models.neural': sys.modules[__name__],
    'model.neural': sys.modules[__name__],
    'models.neural.architectures': architectures,
    'model.neural.architectures': architectures,
    'models.neural.data': data,
    'model.neural.data': data,
    'models.neural.inference': inference,
    'model.neural.inference': inference,
    'models.neural.universal_features': universal_features,
    'model.neural.universal_features': universal_features,
    'models.neural.reporting': reporting,
    'model.neural.reporting': reporting,
    'models.neural.host_tracker': host_tracker,
    'model.neural.host_tracker': host_tracker,
    'models.neural.data_repair': data_repair,
    'model.neural.data_repair': data_repair,
    'models.neural.repair_diagnosis': repair_diagnosis,
    'model.neural.repair_diagnosis': repair_diagnosis,
    'models.neural.repair_inputs': repair_inputs,
    'model.neural.repair_inputs': repair_inputs,
    'models.neural.repair_selection': repair_selection,
    'model.neural.repair_selection': repair_selection,
    'models.neural.counter_evidence': counter_evidence,
    'model.neural.counter_evidence': counter_evidence,
    'models.neural.baseline': baseline,
    'model.neural.baseline': baseline,
    'models.neural.combined': combined,
    'model.neural.combined': combined,
    'models.neural.raw_only': raw_only,
    'model.neural.raw_only': raw_only,
    'models.neural.training': training,
    'model.neural.training': training,
    'models.neural.tree_baseline': tree_baseline,
    'model.neural.tree_baseline': tree_baseline,
    'models.neural.repaired_tree': repaired_tree,
    'model.neural.repaired_tree': repaired_tree,
    'models.neural.tests': models_tests,
    'model.neural.tests': models_tests,
}

for _name, _mod in _COMPAT_MODULES.items():
    sys.modules[_name] = _mod

__all__ = [
    "mlp",
    "autoencoder",
    "architectures",
    "pipeline",
    "data",
    "inference",
    "universal_features",
    "reporting",
    "host_tracker",
    "data_repair",
    "repair_diagnosis",
    "repair_inputs",
    "repair_selection",
    "counter_evidence",
    "baseline",
    "combined",
    "raw_only",
    "training",
    "tree_baseline",
    "repaired_tree",
    "TabularTransformerClassifier",
    "ResidualMLPClassifier",
    "MLPClassifier",
    "SNNClassifier",
    "BenignAutoencoder",
    "build_neural_classifier",
    "ARCHITECTURE_DEFAULTS",
    "freeze_backbone",
]
