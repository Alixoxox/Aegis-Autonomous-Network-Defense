# PyTorch MLP Intrusion Detection Classifier (`models/neural/mlp/`)

This subpackage contains the decoupled, standalone implementation of the **Multi-Layer Perceptron (MLP)** neural network classifier.

## Architectures Available
1. **`MLPClassifier`**:
   - 3 feedforward layers: `[n_features -> 128 -> 64 -> 32 -> 1]`
   - LayerNorm and Dropout (0.10) after each linear transformation.
   - Fast CPU inference with sub-millisecond execution.
2. **`ResidualMLPClassifier`**:
   - Deep tabular network utilizing skip connections (`ResidualBlock`) with LayerNorm to prevent gradient vanishing on wide feature sets.

## Python Usage Example

```python
import numpy as np
from models.neural.mlp import build_mlp, score_mlp

# 1. Instantiate MLP classifier
model = build_mlp(n_features=21, architecture='mlp')

# 2. Score feature matrix (NumPy array)
sample_features = np.random.randn(100, 21).astype(np.float32)
logits = score_mlp(model, sample_features)
```
