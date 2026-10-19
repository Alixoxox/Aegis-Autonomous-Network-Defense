"""Shared project paths, loaded from the repository's local .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parent
load_dotenv(REPO_ROOT / ".env", override=False)


def _path(name, default=None):
    value = os.getenv(name, str(default) if default is not None else "").strip()
    if not value:
        raise SystemExit(f"Configuration error: set {name} in {REPO_ROOT / '.env'} "
                         "or your environment. See .env.example.")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()

DATA_ROOT = _path("FYDP_DATA_ROOT")
RAW_DIR = _path("FYDP_RAW_DIR", DATA_ROOT / "raw")
NORMALIZED_DIR = _path("FYDP_NORMALIZED_DIR", DATA_ROOT / "normalized-wo")
VALIDATION_OUTPUT_DIR = _path("FYDP_VALIDATION_OUTPUT_DIR", REPO_ROOT / "data/preProcessing/reports/validation")
CLEANING_OUTPUT_DIR = _path("FYDP_CLEANING_OUTPUT_DIR", REPO_ROOT / "data/preProcessing/outputs/cleaning")
SCAPY_OUTPUT_DIR = _path("FYDP_SCAPY_OUTPUT_DIR", REPO_ROOT / "data/scapy/output/offline")