"""Shared paths for the IDS checkout and installed IDS package."""

import os
from pathlib import Path

IDS_ROOT = Path(__file__).resolve().parent
DATA_DIR = IDS_ROOT / "data"
CHAMPION_DIR = IDS_ROOT / "models" / "champion"

_EXPERIMENT = DATA_DIR / "data_repair_v5"
_MOVED_OVERLAY = (
    DATA_DIR / "new data 11-12-2026" / "01-Cleaned" / "repo-overlay" / "data" / _EXPERIMENT.name
)
DATA_REPAIR_DIR = _MOVED_OVERLAY if not _EXPERIMENT.is_dir() and _MOVED_OVERLAY.is_dir() else _EXPERIMENT
CANONICAL_DIR = Path(os.environ.get("AEGIS_CANONICAL_DIR", DATA_REPAIR_DIR / "canonical")).expanduser()
