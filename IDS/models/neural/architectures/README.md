# Aegis Neural Architecture Suite

This package hosts specialized neural network architectures designed for evaluating tabular network flow telemetry (21 universal behavioral features) across the 25.7M-row Aegis benchmark.

The architecture suite is categorized into **3 high-value inductive bias paradigms**, each with its own subpackage and dedicated technical guide.

---

## Architectural Paradigms & Directory Layout

| Paradigm Subpackage | Primary Class | Approach & Inductive Bias | Primary Role in Network Defense |
| :--- | :--- | :--- | :--- |
| **[feedforward/](feedforward/README.md)** | `ResidualMLPClassifier`<br>`SNNClassifier` | **Residual & Self-Normalizing:** Deep ResNet ($x + \mathcal{F}(x)$) and Self-Normalizing SELU with LeCun initialization (supersedes vanilla MLP). | Deep tabular representation without vanishing gradients; ultra-low latency (<0.05 ms/flow). |
| **[attention/](attention/README.md)** | `TabularTransformerClassifier` | **Relational / Self-Attention:** Continuous feature tokenizer ($d_{\text{model}}=64$) + `[CLS]` token + 2 Transformer Encoder layers with 4 Multi-Head Self-Attention heads. | All-to-all cross-feature attention discovering complex, non-linear dependencies (e.g. how IAT variance correlates with TCP window sizes). |
| **[anomaly/](anomaly/README.md)** | `BenignAutoencoder` | **Unsupervised Bottleneck:** Symmetric undercomplete autoencoder ($21 \rightarrow 64 \rightarrow 16 \rightarrow 64 \rightarrow 21$). | Zero-day anomaly detector trained purely on clean enterprise benign traffic; reconstruction error (MSE) flags novel attacks without labels. |
| **[factory.py](factory.py)** | `build_neural_classifier` | **Unified Builder & Adapter:** Dynamic model factory, `ARCHITECTURE_DEFAULTS`, and `freeze_backbone()`. | Dynamic model instantiation, optimal GPU hyperparameter presets, and fine-tuning layer freezing. |

---

## Usage Examples

### 1. Unified Dynamic Factory
```python
from models.neural.architectures import build_neural_classifier

# Dynamically instantiate any architecture by string name
transformer_model = build_neural_classifier(n_features=21, architecture='transformer')
snn_model = build_neural_classifier(n_features=21, architecture='snn')
resnet_model = build_neural_classifier(n_features=21, architecture='residual_mlp')
```

### 2. Paradigm Subpackage Import
```python
from models.neural.architectures.feedforward import ResidualMLPClassifier, SNNClassifier
from models.neural.architectures.attention import TabularTransformerClassifier
from models.neural.architectures.anomaly import BenignAutoencoder
```

### 3. Parameter-Efficient Fine-Tuning
```python
from models.neural.architectures import freeze_backbone

# Freeze lower feature-representation layers; keep only head trainable
trainable_parameters = freeze_backbone(transformer_model)
```

---

## Remote GPU Cluster Presets (`ARCHITECTURE_DEFAULTS`)

Empirical hyperparameters optimized for NVIDIA GeForce RTX 3090 (24 GB GDDR6X) on 25.7M flows:

| Architecture | Default Learning Rate | Weight Decay | Minibatch Size | Fine-Tuning LR |
| :--- | :--- | :--- | :--- | :--- |
| `residual_mlp` | `0.001` | `0.0001` | `8192` | `0.0001` |
| `transformer` | `0.0003` | `0.001` | `4096` | `0.00003` |
| `snn` | `0.001` | `0.0001` | `8192` | `0.0001` |
