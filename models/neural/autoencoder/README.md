# PyTorch Benign Autoencoder Anomaly Detector (`models/neural/autoencoder/`)

This subpackage contains the decoupled, standalone implementation of the **Benign Traffic Reconstruction Autoencoder**.

## Role in Defense
- **Purpose**: Evaluated as an unsupervised anomaly detection mechanism to discover novel/zero-day attacks without signature supervision.
- **Architecture**: `[n_features -> 64 -> 16 (bottleneck) -> 64 -> n_features]`.
- **Training Strategy**: Trained strictly on verified benign traffic using Mean Squared Error (MSE) reconstruction loss.
- **Empirical Findings & Retirement**:
  1. **Zero-Byte Sensitivity**: Single-packet flows and sparse protocol headers produced artificially high reconstruction errors, causing false alarm spikes on legitimate enterprise traffic.
  2. **Inference Latency**: Decision tree forward passes via XGBoost (`gbtree`) outperformed neural autoencoders by over an order of magnitude on CPU inference.
  3. **Conclusion**: Decoupled from active production alerting; preserved here for FYDP defense documentation and future research.

## Python Usage Example

```python
import numpy as np
from models.neural.autoencoder import build_autoencoder, compute_reconstruction_error

# 1. Instantiate Autoencoder
ae = build_autoencoder(n_features=21, bottleneck_dim=16)

# 2. Compute reconstruction error (MSE) across network flows
sample_features = np.random.randn(100, 21).astype(np.float32)
errors = compute_reconstruction_error(ae, sample_features)
```
