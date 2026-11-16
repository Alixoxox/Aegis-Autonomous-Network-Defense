# Anomaly Paradigm: Unsupervised Benign Autoencoder

## High-Level Purpose & Approach
The **Benign Autoencoder (`BenignAutoencoder`)** is an undercomplete bottleneck reconstruction network ($21 \rightarrow 64 \rightarrow 16 \rightarrow 64 \rightarrow 21$). It is trained strictly on verified enterprise benign network traffic. During inference, it reconstructs incoming flow feature vectors; novel zero-day attacks or stealthy malware produce high Mean Squared Reconstruction Errors ($MSE$).

---

## Architectural Details
- **Implementation File:** [autoencoder.py](autoencoder.py)
- **Encoder:** Dense compression ($21 \rightarrow 64 \rightarrow 16$) with ReLU activations.
- **Bottleneck:** 16-dimensional latent space capturing the intrinsic manifold of normal enterprise network communications.
- **Decoder:** Symmetric expansion ($16 \rightarrow 64 \rightarrow 21$) with ReLU activations.
- **Anomaly Score:** Mean squared error between input and decoded output:
  $$\text{Reconstruction Error} = \frac{1}{N} \sum_{i=1}^N (x_i - \hat{x}_i)^2$$

---

## Inductive Bias & When to Use
- **Inductive Bias:** Normal traffic lies on a low-dimensional manifold. Anomalous or zero-day behavior lies off-manifold and cannot be faithfully reconstructed.
- **Recommended Use Case:** Zero-day anomaly detection and hybrid conservative alerting (`alert_policy='hybrid_conservative'`) where attack labels are unavailable or untrusted.

---

## Recommended Hyperparameters
- **Learning Rate:** `0.001` with AdamW
- **Weight Decay:** `0.0001`
- **Training Epochs:** 50
- **Threshold Policy:** 99.5th percentile of validation benign reconstruction errors (enforcing <0.5% FPR).
