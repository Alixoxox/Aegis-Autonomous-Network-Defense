"""Aegis Network Defense Models package."""

import sys

# Backward-compatibility alias so legacy imports of 'model' resolve to 'models'
models_mod = sys.modules[__name__]
sys.modules['model'] = models_mod

from . import base_logistic
sys.modules['models.base'] = base_logistic
sys.modules['model.base'] = base_logistic

from .base_logistic import evaluation, inference
sys.modules['models.base.evaluation'] = evaluation
sys.modules['models.base.inference'] = inference
sys.modules['model.base.evaluation'] = evaluation
sys.modules['model.base.inference'] = inference
