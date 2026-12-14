# Anomaly Paradigm: Unsupervised Benign Autoencoder

## High-Level Purpose & Approach
The **Benign Autoencoder (`BenignAutoencoder`)** is an undercomplete bottleneck reconstruction network. The frozen 66-feature universal model ($66 \rightarrow 64 \rightarrow 16 \rightarrow 64 \rightarrow 66$) is parameterised by `n_features`, which must match the detector contract (the Stage-B `train_gpu.py` runner builds the same architecture on the 21 behavioural features). It is trained strictly on verified benign network traffic. During inference, it reconstructs incoming flow feature vectors; novel zero-day attacks or stealthy malware produce high Mean Squared Reconstruction Errors ($MSE$).

---

## Architectural Details
- **Implementation File:** [autoencoder.py](autoencoder.py)
- **Encoder:** Dense compression ($66 \rightarrow 64 \rightarrow 16$) with ReLU activations.
- **Bottleneck:** 16-dimensional latent space capturing the intrinsic manifold of normal enterprise network communications.
- **Decoder:** Symmetric expansion ($16 \rightarrow 64 \rightarrow 66$) with a ReLU hidden layer and a linear output layer.
- **Parameters:** 10,658 trainable weights and biases at 66 input features.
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
- **Training Epochs:** 6 (early stopping patience 3 on the benign selection MSE)
- **Minibatch:** 4,096
- **Threshold Policy:** 99.0th percentile of selection-split benign reconstruction errors (1% FPR budget). The calibrated `raw+scapy` threshold is `0.049171`.
- **Numeric Clip:** `10.0` for both training and inference.

---

## Measured Benchmark Snapshot

Frozen `raw+scapy` autoencoder, threshold `0.049171` (selection benign 99th percentile):

| Split | Rows | Precision | Recall | F1 | FPR | AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| In-Distribution Test | 2,858,816 | 68.63% | 26.80% | 38.55% | 2.37% | 0.8481 |
| Unseen Zero-Day Diagnostic | 3,683,624 | 79.10% | 1.73% | 3.39% | 2.93% | 0.7046 |
| External Enterprise (author labels) | 49,515 | 2.90% | 0.01% | 0.02% | 1.09% | 0.1216 |

The autoencoder is a weak zero-day detector on the held-out diagnostic split (1.73% recall at a 1% FPR budget). Reported external labels are the inverted author labels, so external recall/F1 are not meaningful; non-attacker-specificity is 94.49%.

Standalone bundle (no classifier): `models/neural/output/autoencoder_raw_scapy/`. Its contract sets `evaluation_head=novelty`, so `load_detector` returns `classifier=None` and `python models/neural/evaluate.py --detector-dir models/neural/output/autoencoder_raw_scapy --score-head novelty` reproduces the table above.
