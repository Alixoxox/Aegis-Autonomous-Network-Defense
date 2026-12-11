"""Undercomplete bottleneck autoencoder for unsupervised novelty and zero-day anomaly detection."""

from pathlib import Path
from typing import Optional, Union
import numpy as np
import torch
from torch import nn


class BenignAutoencoder(nn.Module):
    """Undercomplete bottleneck autoencoder trained strictly on benign network traffic.

    Reconstructs normal flow distributions; high reconstruction error (MSE) indicates
    unseen structural deviations or novel zero-day attack behavior.
    """

    def __init__(self, n_features: int, bottleneck_dim: int = 16, hidden_dim: int = 64):
        super().__init__()
        if not isinstance(n_features, int) or isinstance(n_features, bool) or n_features <= 0:
            raise ValueError(f"n_features must be a positive integer, got {n_features}")

        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)
        x = torch.clamp(x, -10.0, 10.0)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        encoded = self.encoder(x)
        return self.decoder(encoded)

    def load_state_dict(self, state_dict, strict: bool = True):
        flat_to_hierarchical = {
            '0.': 'encoder.0.',
            '2.': 'encoder.2.',
            '4.': 'decoder.0.',
            '6.': 'decoder.2.',
        }
        has_hierarchical = any(k.startswith(('encoder.', 'decoder.')) for k in state_dict.keys())
        if not has_hierarchical and any(k.startswith(('0.', '2.', '4.', '6.')) for k in state_dict.keys()):
            mapped = {}
            for k, v in state_dict.items():
                for prefix, target_prefix in flat_to_hierarchical.items():
                    if k.startswith(prefix):
                        mapped[target_prefix + k[len(prefix):]] = v
                        break
                else:
                    mapped[k] = v
            state_dict = mapped
        return super().load_state_dict(state_dict, strict=strict)


def build_autoencoder(n_features: int, bottleneck_dim: int = 16, hidden_dim: int = 64) -> BenignAutoencoder:
    """Factory helper to construct configured BenignAutoencoder."""
    if not isinstance(n_features, int) or isinstance(n_features, bool) or n_features <= 0:
        raise ValueError(f"n_features must be a positive integer, got {n_features}")
    return BenignAutoencoder(n_features, bottleneck_dim=bottleneck_dim, hidden_dim=hidden_dim)


def load_autoencoder_model(
    checkpoint_path: Union[str, Path],
    n_features: int,
    bottleneck_dim: int = 16,
    hidden_dim: int = 64,
) -> torch.nn.Module:
    """Load trained weights into the BenignAutoencoder architecture."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    model = build_autoencoder(n_features, bottleneck_dim=bottleneck_dim, hidden_dim=hidden_dim)
    state_dict = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(state_dict, dict) and 'model' in state_dict:
        state_dict = state_dict['model']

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
    """Compute per-flow mean squared reconstruction error (MSE)."""
    model.eval()
    device = next(model.parameters()).device
    errors = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(np.asarray(features[start:start + batch_size], dtype=np.float32)).to(device)
            batch = torch.nan_to_num(batch, nan=0.0)
            if numeric_clip is not None:
                batch = torch.clamp(batch, -float(numeric_clip), float(numeric_clip))
            reconstructed = model(batch)
            mse = (reconstructed - batch).square().mean(dim=1)
            errors.append(mse.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(errors) if errors else np.empty(0, dtype=np.float64)
