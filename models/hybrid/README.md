# Aegis Dual-Head Hybrid Architecture

This package implements the unified **XGBoost (Supervised) + Autoencoder (Unsupervised)** dual-head intrusion detection system.

```
Incoming Network Flow Record
            │
            ▼
Extract 66 Contract Features
(30 numeric + 30 true-missing + 6 protocol)
      │                │
      ▼                ▼
XGBoost Head      Autoencoder Head
(21 behavioral)    (all 66)
(Supervised)       (Unsupervised)
      │                │
      ▼                ▼
 attack_score     novelty_score
  (Log-Odds)        (MSE Error)
      │                │
      └───────┬────────┘
              │
              ▼
    Multi-Tier Alert Engine
              │
              ├── Score >= Thr & Error >= Novelty_Thr ──► 'critical_hybrid' (Known Threat + Structural Anomaly)
              ├── Score >= Thr & Error <  Novelty_Thr ──► 'known_threat'    (Matches Known Attack Profile)
              ├── Score <  Thr & Error >= Novelty_Thr ──► 'novel_anomaly'   (Zero-Day / Out-of-Distribution Alert)
              └── Score <  Thr & Error <  Novelty_Thr ──► 'none'            (Normal Corporate Traffic)
```

## Quick Start

### Python Inference

```python
from models.hybrid import load_hybrid_detector

# Load bundle containing classifier.ubj, novelty.pt, and contract.json.
# Verified 66-feature bundle (behavioural-21 tree + 66-feature AE):
detector = load_hybrid_detector("results/trained_models/neural/autoencoder/raw_scapy/hybrid_bundle")

# Predict network flow features
result = detector.predict(flow_dataframe, alert_policy="hybrid_full")

print(result[["attack_score", "novelty_score", "alert_level", "alert", "status"]])
```

### Benchmark Evaluation

```bash
# Evaluate across In-Distribution Test, Zero-Day Diagnostic, and External Enterprise splits
python models/hybrid/evaluate.py --detector-dir data/data_repair_v5/tree_behavioral_21/final_model --alert-policy hybrid_full
```

## Alert Policies

1. `classifier_only`: Strict supervised defense (`alert = attack_score >= threshold`).
2. `hybrid_full`: Maximum zero-day coverage (`alert = (attack_score >= threshold) | (novelty_score >= novelty_threshold)`).
3. `hybrid_conservative`: Gated novelty alerts (`alert = (attack_score >= threshold) | ((novelty_score >= novelty_threshold) & (attack_score >= default_p05))`).

## Measured Results

Verified bundle: XGBoost `raw+scapy` (best matrix variant, threshold `1.206652`) + autoencoder `raw+scapy` (threshold `0.049171`), behavioural guardrail enabled.

| Split | Policy | Precision | Recall | F1 | FPR |
| :--- | :--- | ---: | ---: | ---: | ---: |
| test | `classifier_only` | 89.67% | 83.30% | 86.36% | 1.85% |
| test | `hybrid_full` | 80.65% | 89.94% | 85.04% | 4.17% |
| test | `hybrid_conservative` | 89.57% | 83.44% | 86.40% | 1.88% |
| diagnostic | `classifier_only` | 98.89% | 88.01% | 93.13% | 6.33% |
| diagnostic | `hybrid_full` | 98.49% | 88.12% | 93.02% | 8.66% |

`hybrid_full` adds autoencoder alerts at the cost of roughly doubling test FPR; `hybrid_conservative` is effectively classifier-only once the guardrail is applied. Full matrices, tier counts, external split caveats, artifact hashes and the engine verification are in [`reports/README.md`](../../reports/README.md#8-dual-head-hybrid-xgboost--autoencoder).

`predict_hybrid` slices the tree input to `classifier.feature_names` (behavioural-21) and scores the autoencoder on all 66 contract features, so a 66-feature contract can carry a smaller-tree booster.
