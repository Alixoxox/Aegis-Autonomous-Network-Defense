# Aegis Model Registry

> Last updated: 2026-11-12  
> All models trained with Python 3.12, XGBoost 3.4.1, scikit-learn 1.7.2

---

## Current Champion — Universal NaN-Aware XGBoost (`tree_repaired`)

**Location:** `model/neural/output/data_repair_v2/tree_repaired/final_model/` (classifier checkpoint `tree_repaired/best.ubj`)  
**Training module:** `model/neural/repaired_tree.py` (with `model/neural/universal_features.py`, `model/neural/inference.py`, `model/neural/tree_baseline.py`, `model/neural/data.py`)  
**Training data:** `model/neural/output/data_repair_v2/features/train.parquet` (`20,288,874` kept rows after `NZ-ToN` filtering of `ToN-IoT` zero-byte flows; zero-byte threshold `-0.967413`)  
**Features:** `UNIVERSAL_NO_BYTES_FEATURES` (`13` schema-universal numeric & protocol columns, `numeric_clip=None`, `TrueMiss->NaN` for indicator-backed missing values, family-balanced `support_floor=2000` weights)  
**Selected round:** `150` of `400` (`max_depth=7`, `colsample_bytree=0.80`, `subsample=0.85`, `min_child_weight=100.0`, `reg_lambda=5.0`, `eta=0.05`, pure `selection.parquet` checkpoint selection)

### Performance vs Prior `tree/` Baseline (`evaluation_results.json` vs `tree/evaluation_results_300.json`)

| Operating Point | Split | Baseline F1 / Rec / FPR (AUC) | Repaired F1 / Rec / FPR (AUC) |
|---|---|---:|---:|
| `default_p05` (`0.0000`) | `test` | 86.04% / 77.39% / 25.47% (0.7868) | **95.47% / 91.75% / 4.75% (0.9828)** |
| `default_p05` (`0.0000`) | `clean_unseen` | 62.93% / 49.94% / 6.34% (0.8787) | **76.85% / 74.86% / 14.43% (0.8915)** |
| `default_p05` (`0.0000`) | `external_test` (`PDMFC`) | 6.75% / 3.98% / 41.90% (0.2911) | **86.93% / 84.06% / 28.28% (0.8968)** |
| `optimal_balanced` (`0.0546`) | `test` / `clean_unseen` / `PDMFC` | — | **95.27%** (4.46% FPR) / **77.04%** (12.97%) / **87.17%** (25.12%) |
| `macro_median_1pct_fpr` (`0.4785`) | `test` | 81.61% / 70.59% / 24.60% (0.7868) | **91.62% / 84.75% / 2.63% (0.9828)** |
| `macro_median_1pct_fpr` (`0.4785`) | `clean_unseen` | 59.42% / 45.50% / 5.52% (0.8787) | **72.39% / 64.91% / 10.43% (0.8915)** |
| `macro_median_1pct_fpr` (`0.4785`) | `external_test` (`PDMFC`) | 3.46% / 1.88% / 19.75% (0.2911) | **86.04% / 78.40% / 11.64% (0.8968)** |
| `calibrated_1pct_fpr` (`1.6700`) | `test` | 13.69% / 7.40% / 7.24% (0.7868) | **85.20% / 74.24% / 0.42% (0.9828)** |

> **Recommended threshold policy:** Use `macro_median_1pct_fpr` (`0.4785`) for balanced low-FPR generalization across seen & external captures, `optimal_balanced` (`0.0546`, saved in `final_model/contract.json`) for maximum F1/recall, or `calibrated_1pct_fpr` (`1.6700`) for strict `<1%` pooled test FPR.

### How to Retrain & Evaluate `tree_repaired`

```bash
python -u -m model.neural.repaired_tree --experiment-dir model/neural/output/data_repair_v2 --num-rounds 400 --max-depth 7 --nthread 6
```

---

## Prior Baseline — CPU XGBoost on `data_repair_v2` (`tree`)

**Location:** `model/neural/output/data_repair_v2/tree/model.ubj`  
**Training data:** `model/neural/output/data_repair_v2/features/` (50.1 M rows, 7 datasets)  
**Best round:** 295 of 300  
**pAUC @ 1 % FPR:** 0.7523  
**Log-loss:** 0.4330

### Threshold Performance (from `evaluation_results_300.json`)

| Threshold | Test F1 | Test Recall | Unseen F1 | Unseen Recall | Test FPR |
|-----------|--------:|------------:|----------:|--------------:|---------:|
| `p=0.5` (logit 0.0) | 86.04% | 77.39% | 62.93% | 49.94% | 25.47% |
| `sel_maxF1` (logit -2.99) | 97.99% | 99.84% | 75.66% | **81.40%** | 40.21% |
| `macro_median_1pct` (logit 0.60) | 81.61% | 70.59% | 59.42% | 45.50% | 24.60% |

> **Recommended threshold for deployment:** `p=0.5` (logit 0.0) for balanced precision/recall, or per-capture calibration using `model/neural/output/data_repair_v2/ambiguity/calibration.sqlite`.

### How to Retrain

```bash
cd c:\Users\Sufyan_Ali\OneDrive\Desktop\code\fydp
python C:\Users\Sufyan_Ali\.gemini\antigravity\brain\b925e172-d482-4d46-aedb-8ff1ec9623b8\scratch\run_champion.py
```

The script uses `model/neural/output/data_repair_v2/config.json` for parameters and trains
300 rounds with `patience=300` (no early stop), saving checkpoints at rounds 295 and 300.

### How to Evaluate

```bash
python C:\Users\Sufyan_Ali\.gemini\antigravity\brain\b925e172-d482-4d46-aedb-8ff1ec9623b8\scratch\probe_live.py
```

Results are written to `model/neural/output/data_repair_v2/tree/evaluation_results_300.json`.

### Key Files

```
model/neural/output/data_repair_v2/
├── config.json              # Training configuration (params, splits, policy)
├── preparation.json         # Data-prep manifest
├── preprocessor.joblib      # Fitted sklearn ColumnTransformer (for inference)
├── preprocessor.json        # Preprocessor schema (feature list, dtypes)
├── label_policy.json        # Attack/benign label mapping per source
├── capture_weights.csv      # Per-capture sample weights used during training
├── training_weights.csv     # Per-row weight summary
├── ambiguity.json           # Ambiguity audit across splits
├── ambiguity/
│   ├── calibration.sqlite   # Threshold calibration data
│   └── diagnostic.sqlite    # Diagnostic split calibration
└── tree/
    ├── model.ubj            # Prior baseline checkpoint (copy of round-000295.ubj)
    ├── round-000295.ubj     # Round 295 checkpoint (best pAUC)
    ├── round-000300.ubj     # Final round checkpoint
    ├── completed.json       # Training manifest (params, timing, best_round)
    ├── evaluation_results_300.json  # Full 5-threshold evaluation
    └── resume.json          # Resume state (for further fine-tuning)
└── tree_repaired/
    ├── best.ubj             # ← CURRENT CHAMPION (round 150 selected on selection.parquet)
    ├── model_400.ubj        # Full 400-round checkpoint
    ├── evaluation_results.json # Full 6-threshold evaluation across all splits
    └── final_model/         # load_detector() bundle (classifier.ubj, novelty.pt, preprocessor.*, contract.json)
```

---

## Prior Champion — GPU XGBoost on `general/features/` (old split)

**Location:** `model/xgb_study/output/runs/final_rAS_no_missing_col05/best.ubj`  
**Status:** Superseded by the CPU champion above. Kept for reference.  
**Training data:** `data/preProcessing/outputs/general/features/` (half-data, `row_step=2`)  
**Best round:** 284  
**Unseen F1:** 62.07%  **AUC:** 0.876

> This model was trained on ~25 M rows with GPU acceleration. It is **not** compatible with
> the `data_repair_v2` preprocessor — use the champion model for all new inference.

---

## Logistic Baseline

**Location:** `model/base/output/final_model.joblib`  
**Selected experiment:** `raw` (see `model/base/output/selection.json`)  
**Selection criterion:** validation F1 (ties broken by lower FPR, then experiment order)

| Split | Precision | Recall | F1 | FPR |
|-------|----------:|-------:|---:|----:|
| Validation | 97.66% | 88.30% | 92.74% | 3.57% |
| Unseen Test | 98.93% | **18.98%** | **31.85%** | 0.06% |

> Logistic baseline over-fits to in-distribution data; FPR is very low but recall collapses on unseen captures. Use XGBoost champion instead.

---

## Notes on FPR / Threshold Tuning

- **ToN-IoT** contributes 8.6 M training rows at **96.45 % attack rate**, which biases logits negative.
- `scale_pos_weight=0.76` further amplifies this shift.
- `low_fpr_v3` selection policy optimises `pAUC@1%` FPR budget → optimal pooled threshold ≈ +3.60 logit → **recall collapses to < 15 %**.
- Use **per-capture calibration** (`ambiguity/calibration.sqlite`) or drop back to `logit=0.0` (p=0.5) for a better precision/recall trade-off.
- `UWF-HostData25` has inverted AUROC (0.087) — this capture's label convention differs from the rest; investigate before deploying.

---

## Deleted / Archived (Reproducibility Notes)

The following were removed to reduce clutter. They can be regenerated from source code:

| Path (relative to `model/`) | Reason Removed |
|------------------------------|----------------|
| `xgb_study/output/runs/baseline_legacy_R*` | Incomplete / baseline-only runs |
| `xgb_study/output/runs/rAS_all*` | Ablation variants, superseded |
| `xgb_study/output/runs/ablation_*` | Ablation variants, superseded |
| `xgb_study/output/runs/rAS_no_missing` | Selected on unseen (data leakage) |
| `xgb_study/output/runs/mlp_rAS_no_missing` | MLP, worse than XGBoost |
| `neural/output/data_repair_v1/` | Old repair pipeline, superseded by v2 |
| `neural/output/data_quality_v1/` | Old quality manifests, superseded |
| `neural/output/data_quality_v2/` | Intermediate quality, superseded by v2_final |
| `neural/output/data_repair_v2/tree_r57_backup/` | Temporary Round-57 backup |
| `neural/output/data_repair_v2/tree/round-000299.ubj` | Intermediate checkpoint |
| `base/output/raw_aug/`, `raw_scapy/`, `raw_scapy_aug/` | Non-selected base experiments |

**Moved (not deleted):**

| From | To | Reason |
|------|-----|--------|
| `neural/output/data_quality_v2_final/` | `data/quality/data_quality_v2_final/` | Quality/quarantine data belongs with datasets |

