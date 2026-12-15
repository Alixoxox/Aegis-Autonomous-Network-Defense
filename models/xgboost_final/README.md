# Aegis XGBoost Intrusion Detection Engine (`models/xgboost_final/`)

This package is the authoritative, self-contained home for training, evaluating, and running inference with the **Aegis Production Champion (Stage B Behavioral-21 XGBoost IDS)** as well as tree-based baselines. All tree modeling logic, feature definitions, and inference pipelines are consolidated here.

---

## Architecture & Design Highlights

- **Booster Architecture:** Gradient-Boosted Decision Trees (XGBoost `gbtree` via CPU `hist` method).
- **Features (Behavioral-21):** 21 Schema-Universal Behavioral Features defined in [features.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/features.py).
  - Byte-counter-free to completely eliminate capture artifact shortcut memorization.
  - Native IEEE NaN support for true missing flow measurements (`TrueMiss -> NaN`).
  - Rate clamping and numerical stabilization.
- **Gradient Balancing:** 70% attack mass / 30% benign mass weighting (`attack_mass_share=0.70`) to prevent minority attack cohort starvation during optimization.
- **NZ-ToN Filtering:** Filters zero-byte corrupted flows during training to prevent artifact memorization.
- **Multi-Environment Behavioral Guardrail:** Sub-second burst threshold (`-2.00` alert down to `-2.00` for TCP unidirectional sweeps) with Windows SMB destination port 445 exclusion to eliminate enterprise false alarms while detecting malware (e.g., WannaCry, Cobalt Strike).

---

## Module Overview

The package contains six core modules:

1. [train.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/train.py): **Authoritative training engine** for reproducing the Stage B Behavioral-21 champion model. Features streaming Parquet ingestion, external-memory histogram caching, 70/30 class-mass weighting, NZ-ToN zero-byte filtering, early stopping on selection split, threshold calibration, and bundle export.
2. [tree_baseline.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/tree_baseline.py): **Authoritative CPU streaming tree baseline implementation** and reproduction tooling (relocated from neural experiments to unify all tree modeling). Supports resource pilots, checkpoint recovery, and early-stopping comparison against the champion.
3. [tree_utils.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/tree_utils.py): **Booster lifecycle and scoring utilities**. Provides booster loading (`load_tree()`), batch scoring (`score_tree()`), tree parameter resolution, and checkpoint digest validation.
4. [inference.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/inference.py): **Production flow-scoring engine**. Implements `load_detector()`, `predict_flows()`, and `predict_features()`. Enforces behavioral guardrails, threshold policies, and schema alignment for live and batch telemetry.
5. [features.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/features.py): **Universal Behavioral-21 feature schema definitions**. Handles missingness masking (`apply_true_missingness()`), zero-byte ToN threshold inference, rate clipping, and protocol one-hot encoding.
6. [reporting.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/reporting.py): **Evaluation metrics & threshold selection engine**. Implements `select_operating_points()`, macro-AUROC, partial-AUC @ 1% FPR, confusion matrix generation, and formatted Markdown/JSON reporting.

---

## Bundled Models

| Bundle | Model | Contract | Threshold | Notes |
| :--- | :--- | :--- | ---: | :--- |
| `models/champion/` | Deployed champion (`raw`) | 21 behavioral features | `0.38363056` | Benchmark v2 guardrail-inclusive test F1 85.42% |
| `models/xgboost_final/bundle/` | Best matrix variant (`raw+scapy`) | 21 tree features inside a 66-feature contract | `1.206652` | Guardrail-inclusive test F1 86.36%; identical to the hybrid `classifier_only` rows |

The `raw+scapy` bundle ships the 66-feature contract (with true-missing indicators) while the booster consumes its 21-feature behavioral subset; inference slicing handles the difference. Keep the 66-feature contract: scoring the same booster with a 21-feature-only contract skips true-missing conversion and collapses diagnostic F1 from 93.13% to 49.24%.

Evaluate the standalone bundle:

```powershell
python models/neural/evaluate.py --detector-dir models/xgboost_final/bundle --score-head classifier
```

---

## How to Reproduce the Champion Model

To reproduce the exact 800-round Stage B Behavioral-21 champion from scratch:

1. Ensure the clean splits are prepared at `data/data_repair_v5/`.
2. Run the training command:
   ```bash
   python -m models.xgboost_final.train \
       --experiment-dir data/data_repair_v5 \
       --feature-set behavioral_21 \
       --num-rounds 800 \
       --max-depth 7 \
       --attack-mass-share 0.70 \
       --output-dir models/champion
   ```
3. The training pipeline streams Parquet batches, fits the booster, calibrates operating thresholds, and exports the production bundle ([classifier.ubj](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/classifier.ubj), [contract.json](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/contract.json), [preprocessor.json](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/preprocessor.json), [preprocessor.joblib](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/preprocessor.joblib)).

---

## How to Run Tree Baselines

To run the CPU streaming tree baseline comparator:

```bash
python -m models.xgboost_final.tree_baseline \
    --experiment-dir data/data_repair_v3 \
    --output-dir models/neural/output/data_repair_v3/tree_repaired \
    --num-rounds 300 \
    --checkpoint-step 50 \
    --patience 20 \
    --threads 4
```

---

## How to Run Production Inference

```python
from models.xgboost_final.inference import load_detector, predict_flows

# 1. Load the production champion bundle
detector = load_detector("models/champion")

# 2. Score a DataFrame of raw network flows
# Requires standard flow columns: src_port, dst_port, duration, protocol, packet counts, etc.
predictions = predict_flows(df_raw_flows, detector)

# The result DataFrame contains:
# - attack_score: raw logit margin
# - label: binary decision (1 = attack, 0 = benign)
# - alert: boolean flag indicating if alert triggered
# - alert_level: alert classification ('known_threat' or 'none')
# - guardrail_triggered: whether the multi-environment guardrail fired
```
