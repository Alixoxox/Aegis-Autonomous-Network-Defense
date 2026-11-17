"""Self-Normalizing Neural Network (SNN) using SELU and AlphaDropout for tabular flow telemetry."""

from typing import Tuple
import torch
from torch import nn


class SNNClassifier(nn.Module):
    """Self-Normalizing Neural Network for tabular network telemetry.

    Uses Scaled Exponential Linear Units (SELU) and AlphaDropout to mathematically
    guarantee fixed-point convergence to mean 0, variance 1 activations across deep
    layers without needing batch normalization or layer normalization.
    """

    def __init__(
        self,
        n_features: int,
        hidden_dims: Tuple[int, ...] = (128, 128, 64, 32),
        dropout_rate: float = 0.05,
    ):
        super().__init__()
        if not isinstance(n_features, int) or isinstance(n_features, bool) or n_features <= 0:
            raise ValueError(f"n_features must be a positive integer, got {n_features}")

        layers = []
        in_dim = n_features
        for h_dim in hidden_dims:
            lin = nn.Linear(in_dim, h_dim)
            nn.init.kaiming_normal_(lin.weight, nonlinearity='linear')
            nn.init.zeros_(lin.bias)
            layers.extend([lin, nn.SELU(), nn.AlphaDropout(dropout_rate)])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)
        x = torch.clamp(x, -10.0, 10.0)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return self.network(x)

    def load_state_dict(self, state_dict, strict: bool = True):
        has_network = any(k.startswith('network.') for k in state_dict.keys())
        if not has_network and any(k.startswith(('0.', '1.', '2.', '3.')) for k in state_dict.keys()):
            state_dict = {f'network.{k}': v for k, v in state_dict.items()}
        return super().load_state_dict(state_dict, strict=strict)
