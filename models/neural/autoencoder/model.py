"""PyTorch Unsupervised Benign Autoencoder architecture for novelty anomaly detection."""

import torch
from torch import nn


class BenignAutoencoder(nn.Module):
    """Undercomplete bottleneck autoencoder trained strictly on benign network traffic.
    
    Reconstructs normal flow distributions; high reconstruction error (MSE) indicates
    unseen structural deviations or novel zero-day attack behavior.
    """
    def __init__(self, n_features: int, bottleneck_dim: int = 16, hidden_dim: int = 64):
        super().__init__()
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
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


def build_autoencoder(n_features: int, bottleneck_dim: int = 16, hidden_dim: int = 64) -> BenignAutoencoder:
    """Factory helper to construct configured BenignAutoencoder."""
    if not isinstance(n_features, int) or n_features <= 0:
        raise ValueError(f"n_features must be a positive integer, got {n_features}")
    return BenignAutoencoder(n_features, bottleneck_dim=bottleneck_dim, hidden_dim=hidden_dim)

