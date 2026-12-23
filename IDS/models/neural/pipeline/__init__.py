"""Aegis Consolidated Pipeline Package.

Organized into 3 structured subpackages:
- core/: Data ingestion, universal features, model architectures, host tracking, training, and reporting
- data_repair/: Dataset synthesis, counter-evidence censuses, and audit gates
- experiments/: Historical baseline and ablation experiments (superseded by models/xgboost_final)
"""

import sys
from . import core
from . import data_repair as data_repair_pkg
from . import experiments as experiments_pkg

# Re-export core modules
data = core.data
inference = core.inference
universal_features = core.universal_features
reporting = core.reporting
host_tracker = core.host_tracker
training = core.training

# Re-export data_repair modules
repair_diagnosis = data_repair_pkg.repair_diagnosis
repair_inputs = data_repair_pkg.repair_inputs
repair_selection = data_repair_pkg.repair_selection
counter_evidence = data_repair_pkg.counter_evidence
data_repair = data_repair_pkg.data_repair

# Re-export experiments modules
baseline = experiments_pkg.baseline
combined = experiments_pkg.combined
raw_only = experiments_pkg.raw_only
from models.xgboost_final import tree_baseline
from models.xgboost_final import train as repaired_tree

# Ensure backward compatibility in sys.modules
_MODULE_MAP = {
    'models.neural.pipeline.core': core,
    'models.neural.pipeline.data_repair': data_repair_pkg,
    'models.neural.pipeline.experiments': experiments_pkg,
    'models.neural.pipeline.data': data,
    'models.neural.pipeline.inference': inference,
    'models.neural.pipeline.universal_features': universal_features,
    'models.neural.pipeline.reporting': reporting,
    'models.neural.pipeline.host_tracker': host_tracker,
    'models.neural.pipeline.training': training,
    'models.neural.pipeline.counter_evidence': counter_evidence,
    'models.neural.pipeline.repair_inputs': repair_inputs,
    'models.neural.pipeline.repair_selection': repair_selection,
    'models.neural.pipeline.repair_diagnosis': repair_diagnosis,
    'models.neural.pipeline.baseline': baseline,
    'models.neural.pipeline.combined': combined,
    'models.neural.pipeline.raw_only': raw_only,
    'models.neural.pipeline.tree_baseline': tree_baseline,
    'models.neural.pipeline.repaired_tree': repaired_tree,
}

for _k, _v in _MODULE_MAP.items():
    sys.modules[_k] = _v

__all__ = [
    "core",
    "data_repair",
    "experiments",
    "data",
    "inference",
    "universal_features",
    "reporting",
    "host_tracker",
    "training",
    "repair_diagnosis",
    "repair_inputs",
    "repair_selection",
    "counter_evidence",
    "baseline",
    "combined",
    "raw_only",
    "tree_baseline",
    "repaired_tree",
]
