# Aegis Dual-Head Hybrid Architecture

This package implements the unified **XGBoost (Supervised) + Autoencoder (Unsupervised)** dual-head intrusion detection system.

```
Incoming Network Flow Record
            │
            ▼
Extract 21 Behavioral Features
      │                │
      ▼                ▼
XGBoost Head      Autoencoder Head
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

# Load bundle containing classifier.ubj, novelty.pt, and contract.json
detector = load_hybrid_detector("data/data_repair_v5/tree_behavioral_21/final_model")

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
