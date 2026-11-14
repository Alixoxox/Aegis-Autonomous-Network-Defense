"""Inference engine for PyTorch MLP classification."""

from pathlib import Path
from typing import Union
import numpy as np
import torch

from models.neural.mlp.model import build_mlp


def load_mlp_model(checkpoint_path: Union[str, Path], n_features: int, architecture: str = 'mlp') -> torch.nn.Module:
    """Load trained weights into the configured MLP architecture."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    model = build_mlp(n_features, architecture)
    state_dict = torch.load(path, map_location='cpu', weights_only=True)
    # Support both raw state dict and wrapper dictionaries
    if isinstance(state_dict, dict) and 'model' in state_dict:
        state_dict = state_dict['model']
    # Normalize keys between flat Sequential (core) and nested self.network (mlp subpackage)
    has_network_prefix = any(k.startswith('network.') for k in state_dict.keys())
    model_has_network_prefix = any(k.startswith('network.') for k in model.state_dict().keys())
    if has_network_prefix and not model_has_network_prefix:
        state_dict = {k[len('network.'):]: v for k, v in state_dict.items()}
    elif not has_network_prefix and model_has_network_prefix:
        state_dict = {f'network.{k}': v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    return model


def score_mlp(model: torch.nn.Module, features: np.ndarray, batch_size: int = 32768) -> np.ndarray:
    """Compute decision logits using the PyTorch MLP classifier in batches."""
    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(np.asarray(features[start:start + batch_size], dtype=np.float32))
            # Impute NaNs to 0 for PyTorch tensor compatibility
            batch = torch.nan_to_num(batch, nan=0.0)
            logits = model(batch)
            scores.append(logits.numpy().astype(np.float64))
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float64)

