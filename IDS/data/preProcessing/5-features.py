"""Person 1 feature engineering entry point; run from the repository root."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.preProcessing.feature_engineering.cli import main

if __name__ == "__main__":
    main()
