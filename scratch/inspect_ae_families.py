import sys
sys.path.insert(0, '.')
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
import torch
from model.neural.inference import build_autoencoder
from model.neural.universal_features import apply_true_missingness

# Load newly trained AE weights
ae = build_autoencoder(21)
# We can load the weights from scratch/improve_autoencoder run if saved or evaluate inline
print("Evaluating per-family reconstruction error...")

