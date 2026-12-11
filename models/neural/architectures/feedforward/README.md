# Feedforward & Residual Tabular Paradigm

## Paradigm Overview & Purpose
This subpackage groups dense feedforward and residual architectures explored for Aegis network intrusion classification. Rather than using fragile vanilla feedforward networks, these models focus on activation stability, skip connections, and gradient propagation through tabular flow vectors:

---

## Architecture Profiles

### 1. Deep Residual MLP ([residual_mlp.py](residual_mlp.py))
- **Primary Class:** `ResidualMLPClassifier`
- **Approach:** Skip connections ($x + \mathcal{F}(x)$) across 2 stacked residual blocks with LayerNorm and Dropout.
- **Role:** Primary supervised deep learning workhorse; completely supersedes vanilla MLPs by eliminating gradient degradation while maintaining line-rate inference (<0.05 ms/flow).

### 2. Self-Normalizing Neural Network ([snn.py](snn.py))
- **Primary Class:** `SNNClassifier`
- **Approach:** Scaled Exponential Linear Units (`SELU`) + `AlphaDropout` with LeCun normal initialization.
- **Role:** Mathematical fixed-point attractor keeping activations at mean 0 and variance 1 across arbitrary depth without requiring explicit normalization layers; resilient against covariate shift.

---

## When to Use Which Approach
- Use **Residual MLP** as the primary supervised deep learning workhorse for high-speed line-rate evaluation.
- Use **SNN** when mini-batch statistics are unstable or when evaluating unseen attack distributions where normalization statistics drift.
