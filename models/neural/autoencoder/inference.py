"""Inference and anomaly reconstruction scoring for the Benign Autoencoder."""

from pathlib import Path
from typing import Optional, Union
import numpy as np
import torch

from models.neural.autoencoder.model import build_autoencoder


def load_autoencoder_model(checkpoint_path: Union[str, Path], n_features: int) -> torch.nn.Module:
    """Load trained weights into the BenignAutoencoder architecture."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    model = build_autoencoder(n_features)
    state_dict = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(state_dict, dict) and 'model' in state_dict:
        state_dict = state_dict['model']

    # Normalize between flat Sequential (core) and encoder/decoder modules
    flat_to_hierarchical = {
        '0.': 'encoder.0.',
        '2.': 'encoder.2.',
        '4.': 'decoder.0.',
        '6.': 'decoder.2.',
    }
    hierarchical_to_flat = {v: k for k, v in flat_to_hierarchical.items()}
    has_hierarchical = any(k.startswith(('encoder.', 'decoder.')) for k in state_dict.keys())
    model_has_hierarchical = any(k.startswith(('encoder.', 'decoder.')) for k in model.state_dict().keys())

    if not has_hierarchical and model_has_hierarchical:
        mapped = {}
        for k, v in state_dict.items():
            for prefix, target_prefix in flat_to_hierarchical.items():
                if k.startswith(prefix):
                    mapped[target_prefix + k[len(prefix):]] = v
                    break
            else:
                mapped[k] = v
        state_dict = mapped
    elif has_hierarchical and not model_has_hierarchical:
        mapped = {}
        for k, v in state_dict.items():
            for prefix, target_prefix in hierarchical_to_flat.items():
                if k.startswith(prefix):
                    mapped[target_prefix + k[len(prefix):]] = v
                    break
            else:
                mapped[k] = v
        state_dict = mapped

    model.load_state_dict(state_dict)
    model.eval()
    return model


def compute_reconstruction_error(
    model: torch.nn.Module,
    features: np.ndarray,
    batch_size: int = 32768,
    numeric_clip: Optional[float] = 10.0,
) -> np.ndarray:
    """Compute per-flow mean squared reconstruction error (MSE).
    
    Higher reconstruction error signifies flows that deviate significantly from
    the benign training distribution.
    """
    model.eval()
    errors = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(np.asarray(features[start:start + batch_size], dtype=np.float32))
            batch = torch.nan_to_num(batch, nan=0.0)
            if numeric_clip is not None:
                batch = torch.clamp(batch, -float(numeric_clip), float(numeric_clip))
            reconstructed = model(batch)
            mse = (reconstructed - batch).square().mean(dim=1)
            errors.append(mse.numpy().astype(np.float64))
    return np.concatenate(errors) if errors else np.empty(0, dtype=np.float64)

