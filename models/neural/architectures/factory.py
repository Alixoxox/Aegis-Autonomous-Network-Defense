"""Factory instantiation helpers, hyperparameter presets, and fine-tuning utilities."""

from typing import List, Literal
import torch
from torch import nn

from .feedforward import MLPClassifier, ResidualMLPClassifier, SNNClassifier
from .attention import TabularTransformerClassifier
from .anomaly import BenignAutoencoder


# Empirical hyperparameter presets optimized for RTX 3090 training on 25.7M flows
ARCHITECTURE_DEFAULTS = {
    'residual_mlp': {'learning_rate': 0.001, 'weight_decay': 0.0001, 'minibatch': 8192, 'finetune_lr': 0.0001},
    'transformer': {'learning_rate': 0.0003, 'weight_decay': 0.001, 'minibatch': 4096, 'finetune_lr': 0.00003},
    'snn': {'learning_rate': 0.001, 'weight_decay': 0.0001, 'minibatch': 8192, 'finetune_lr': 0.0001},
}


def freeze_backbone(model: nn.Module) -> List[torch.nn.Parameter]:
    """Freeze feature extraction layers and return trainable parameters in the final head.

    Useful for fine-tuning pre-trained networks on scarce minority classes without
    catastrophic forgetting or false-positive rate drift.
    """
    for param in model.parameters():
        param.requires_grad = False

    head_module = getattr(model, 'head', None)
    if head_module is None and hasattr(model, 'network'):
        head_module = model.network[-1]

    if head_module is not None:
        for param in head_module.parameters():
            param.requires_grad = True
        return [p for p in head_module.parameters() if p.requires_grad]

    # Fallback: unfreeze last parameter tensor
    params = list(model.parameters())
    if params:
        params[-1].requires_grad = True
        if len(params) > 1:
            params[-2].requires_grad = True
    return [p for p in model.parameters() if p.requires_grad]


def build_neural_classifier(
    n_features: int,
    architecture: Literal['residual_mlp', 'transformer', 'tabular_transformer', 'snn', 'mlp'] = 'residual_mlp',
    **kwargs,
) -> nn.Module:
    """Factory helper to construct configured neural classifier architecture."""
    if not isinstance(n_features, int) or isinstance(n_features, bool) or n_features <= 0:
        raise ValueError(f"n_features must be a positive integer, got {n_features}")

    arch = architecture.lower()
    if arch in ('residual_mlp', 'mlp'):
        return ResidualMLPClassifier(n_features, **kwargs)
    elif arch in ('transformer', 'tabular_transformer'):
        return TabularTransformerClassifier(n_features, **kwargs)
    elif arch == 'snn':
        return SNNClassifier(n_features, **kwargs)
    raise ValueError(f"Unknown classifier architecture: {architecture}")


def build_mlp(n_features: int, architecture: str = 'residual_mlp', **kwargs) -> nn.Module:
    return build_neural_classifier(n_features, architecture=architecture, **kwargs)


def build_residual_mlp(n_features: int, **kwargs) -> ResidualMLPClassifier:
    return ResidualMLPClassifier(n_features, **kwargs)


def build_transformer(n_features: int, **kwargs) -> TabularTransformerClassifier:
    return TabularTransformerClassifier(n_features, **kwargs)


def build_snn(n_features: int, **kwargs) -> SNNClassifier:
    return SNNClassifier(n_features, **kwargs)


def build_autoencoder(n_features: int, bottleneck_dim: int = 16, hidden_dim: int = 64) -> BenignAutoencoder:
    return BenignAutoencoder(n_features, bottleneck_dim=bottleneck_dim, hidden_dim=hidden_dim)
