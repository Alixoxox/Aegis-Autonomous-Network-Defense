"""Feature Tokenizer Transformer (FT-Transformer) for tabular network flow telemetry."""

from typing import Tuple
import torch
from torch import nn


class FeatureTokenizer(nn.Module):
    """Linear tokenization projection for continuous tabular features."""

    def __init__(self, n_features: int, d_model: int = 64):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model
        self.weight = nn.Parameter(torch.empty(n_features, d_model))
        self.bias = nn.Parameter(torch.empty(n_features, d_model))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_features) -> tokens: (B, n_features, d_model)
        return x.unsqueeze(-1) * self.weight + self.bias


class TabularTransformerClassifier(nn.Module):
    """Feature Tokenizer Transformer (FT-Transformer) for tabular intrusion detection.

    Projects each scalar feature into a dense embedding token, prepends a learnable
    [CLS] token, and processes all cross-feature interactions using multi-head self-attention
    before projecting the [CLS] representation into a single intrusion classification logit.
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        if not isinstance(n_features, int) or isinstance(n_features, bool) or n_features <= 0:
            raise ValueError(f"n_features must be a positive integer, got {n_features}")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.n_features = n_features
        self.d_model = d_model
        self.tokenizer = FeatureTokenizer(n_features, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        self.pos_embedding = nn.Parameter(torch.empty(1, n_features + 1, d_model))
        nn.init.normal_(self.pos_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout_rate,
            activation="relu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)
        x = torch.clamp(x, -10.0, 10.0)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        batch_size = x.shape[0]
        tokens = self.tokenizer(x)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1) + self.pos_embedding
        encoded = self.transformer(tokens)
        cls_out = self.norm(encoded[:, 0, :])
        return self.head(cls_out)
