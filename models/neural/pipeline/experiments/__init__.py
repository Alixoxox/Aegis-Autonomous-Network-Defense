"""Aegis Historical Experiments & Ablations.

Contains legacy baseline training scripts, raw-only ablations, and combined neural experiments.
NOTE: These scripts represent historical research stages and are superseded by
models/xgboost_final/ and models/champion/.
"""

from . import baseline
from . import combined
from . import raw_only

__all__ = [
    "baseline",
    "combined",
    "raw_only",
]
