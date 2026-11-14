"""PyTorch Multi-Layer Perceptron (MLP) architectures for network intrusion classification."""

from typing import Literal
import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Residual block with LayerNorm and Dropout for deep tabular representations."""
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


class MLPClassifier(nn.Module):
    """Standard 3-layer feedforward network with LayerNorm and Dropout."""
    def __init__(self, n_features: int, hidden_dims: tuple = (128, 64, 32), dropout_rate: float = 0.1):
        super().__init__()
        layers = []
        in_dim = n_features
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).flatten()


class ResidualMLPClassifier(nn.Module):
    """Deep residual tabular network with stacked residual blocks."""
    def __init__(self, n_features: int, hidden_dim: int = 128, dropout_rate: float = 0.1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            ResidualBlock(hidden_dim, dropout_rate),
            ResidualBlock(hidden_dim, dropout_rate),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).flatten()


def build_mlp(n_features: int, architecture: Literal['mlp', 'residual_mlp'] = 'mlp') -> nn.Module:
    """Factory helper to construct configured MLP classifier."""
    if not isinstance(n_features, int) or n_features <= 0:
        raise ValueError(f"n_features must be a positive integer, got {n_features}")
    if architecture == 'residual_mlp':
        return ResidualMLPClassifier(n_features)
    elif architecture == 'mlp':
        return MLPClassifier(n_features)
    raise ValueError(f"Unknown classifier architecture: {architecture}")

