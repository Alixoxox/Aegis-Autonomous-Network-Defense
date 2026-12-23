"""Deep Residual Multi-Layer Perceptron (ResNet style) for tabular network flow telemetry."""

from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np
import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Residual block with LayerNorm, ReLU, and Dropout for tabular representations."""

    def __init__(self, hidden_dim: int = 128, dropout_rate: float = 0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.layers(x))


class ResidualMLPClassifier(nn.Module):
    """Deep residual tabular network with stacked residual blocks."""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 128,
        num_blocks: int = 2,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        if not isinstance(n_features, int) or isinstance(n_features, bool) or n_features <= 0:
            raise ValueError(f"n_features must be a positive integer, got {n_features}")

        layers = [
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        ]
        for _ in range(num_blocks):
            layers.append(ResidualBlock(hidden_dim, dropout_rate))
        layers.append(nn.Linear(hidden_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)
        x = torch.clamp(x, -10.0, 10.0)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return self.network(x)

    def load_state_dict(self, state_dict, strict: bool = True):
        if isinstance(state_dict, dict) and 'model' in state_dict:
            state_dict = state_dict['model']
        has_network = any(k.startswith('network.') for k in state_dict.keys())
        model_has_network = any(k.startswith('network.') for k in self.state_dict().keys())
        if not has_network and model_has_network:
            state_dict = {f'network.{k}': v for k, v in state_dict.items()}
        elif has_network and not model_has_network:
            state_dict = {k[len('network.'):]: v for k, v in state_dict.items() if k.startswith('network.')}
        return super().load_state_dict(state_dict, strict=strict)


def build_residual_mlp(n_features: int, hidden_dim: int = 128, num_blocks: int = 2, dropout_rate: float = 0.1) -> ResidualMLPClassifier:
    return ResidualMLPClassifier(n_features, hidden_dim=hidden_dim, num_blocks=num_blocks, dropout_rate=dropout_rate)


def load_residual_mlp_model(
    checkpoint_path: Union[str, Path],
    n_features: int,
    **kwargs,
) -> ResidualMLPClassifier:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    model = build_residual_mlp(n_features, **kwargs)
    state_dict = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(state_dict, dict) and 'model' in state_dict:
        state_dict = state_dict['model']

    model.load_state_dict(state_dict)
    model.eval()
    return model


def score_feedforward(
    model: torch.nn.Module,
    features: np.ndarray,
    batch_size: int = 32768,
) -> np.ndarray:
    """Compute decision logits using the PyTorch feedforward classifier in batches."""
    model.eval()
    device = next(model.parameters()).device
    scores = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(np.asarray(features[start:start + batch_size], dtype=np.float32)).to(device)
            batch = torch.nan_to_num(batch, nan=0.0)
            logits = model(batch)
            scores.append(logits.detach().cpu().numpy().ravel().astype(np.float64))
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float64)


# Backward-compatibility aliases for superseded vanilla MLP
MLPClassifier = ResidualMLPClassifier


def build_mlp(n_features: int, architecture: str = 'residual_mlp', **kwargs) -> ResidualMLPClassifier:
    """Compatibility builder for superseded MLP architecture, returning ResidualMLPClassifier."""
    if architecture.lower() not in ('mlp', 'residual_mlp'):
        raise ValueError(f"Unknown architecture: {architecture}")
    return build_residual_mlp(n_features, **kwargs)


score_mlp = score_feedforward
load_mlp_model = load_residual_mlp_model
