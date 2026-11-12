# Aegis Model Registry

> Last updated: 2026-11-12  
> All models trained with Python 3.12, XGBoost 3.4.1, scikit-learn 1.7.2

---

## Current Champion — Universal NaN-Aware XGBoost (`data_repair_v3` / `coverage_v6`)

- **Location:** `model/neural/output/data_repair_v3/tree_repaired/final_model/` (classifier checkpoint `tree_repaired/best.ubj`)
- **Training module:** `model/neural/repaired_tree.py` (with `model/neural/universal_features.py`, `model/neural/inference.py`, `model/neural/tree_baseline.py`, `model/neural/data.py`)
- **Dataset & Split Policy (`coverage_v6`):** Rebuilt via `data/preProcessing/generalization.py --rebuild-from-canonical` from verified canonical parquets (`train` `24,975,049` -> `16,679,537` kept rows after `NZ-ToN` filtering with `zb_thr = -0.927984`; `val_selection` `3,768,157` -> `2,179,880` filtered; `val_calibration` `3,675,486` -> `2,086,479` filtered; `test` `2,701,435` [trained families only]; `unseen_test` `3,683,624` -> `2,865,270` ToN-filtered [never-trained families only: `ToN Apr 27-29` `password`/`xss`/`backdoor`/`ransomware`/`mitm` + `CIC-2017 Thursday-Afternoon-Infilteration`, ZERO overlap with `train`/`val`/`test`]; `external_test` `49,515` [`PDMFC`]; `quarantine` `5,840,669` [`CIC-2018 21-02/28-02/01-03`, `UWF-HostData25`, `ToN Apr 26`, `DAPT2020 friday`, nonbinary/boundary flows]).
- **Features & Contract:** `UNIVERSAL_NO_BYTES_FEATURES` (`13` schema-universal numeric & protocol columns; `feature_profile='universal_true_missing'`, `classifier_architecture='gbtree'`, `numeric_clip=None`, `TrueMiss->NaN` for all indicator-backed missing values including `fwd_packet_fraction`, `support_floor=2000`, `max_weight_ratio=2500.0`; accepts minimal `UNIVERSAL_REQUIRED_RAW_COLS` in `predict_flows()` when `measurement_profile=None`).
- **Selected round:** `400` of `400` (`max_depth=7`, `colsample_bytree=0.80`, `subsample=0.85`, `min_child_weight=100.0`, `reg_lambda=5.0`, `eta=0.05`, `selection` macro AUC `0.8996`, `f1_low = 0.3979`, `bal_fpr = 2.00%`).

### Performance Across Clean `coverage_v6` Splits (`data_repair_v3/tree_repaired/evaluation_results.json`)

| Operating Point | `val_selection` (`2.18M`) F1 / R / FPR (AUC) | `val_calibration` (`2.09M`) F1 / R / FPR (AUC) | `test` Trained Families (`2.70M`) F1 / R / FPR (AUC) | `unseen_test` Never-Trained (`2.87M` flt / `3.68M` raw) F1 / R / FPR (AUC) | `external_test` PDMFC (`49.5k`) F1 / R / FPR (AUC) |
|---|---:|---:|---:|---:|---:|
| `default_p05` (`0.0000`) | **74.69%** / 61.15% / 1.56% (0.9465) | 55.34% / 46.03% / 30.23% (0.6814) | **56.96%** / 43.89% / 1.70% (**0.9631**) | **97.39%** / **96.26%** / 9.20% (**0.9821**) *(raw: 94.25%)* | **87.27%** / **82.57%** / 20.16% (0.8922) |
| `calibrated_5pct_fpr` (`0.6372`) | 71.39% / 56.76% / 1.36% | **58.33%** / 42.55% / 5.00% | 50.75% / 36.71% / 1.32% | **96.35%** / **93.97%** / 7.01% *(raw: 91.04%)* | **78.04%** / 65.93% / 9.17% |
| `macro_median_1pct_fpr` (`0.8719`) | 69.29% / 54.11% / 1.24% | 55.88% / 39.63% / 3.29% | 48.65% / 34.37% / 1.15% | **95.80%** / **92.82%** / 6.25% *(raw: 89.71%)* | **75.62%** / 62.19% / 6.93% |
| **`optimal_balanced` (`1.1205`)** *(bundled)* | 66.40% / 50.70% / **1.21%** | 53.91% / 37.33% / **1.70%** | 46.33% / 32.00% / **1.02%** | **94.64%** / **90.55%** / **5.29%** *(raw: 87.20%, 4.14%)* | **70.77%** / 55.67% / **4.96%** |
| `calibrated_1pct_fpr` (`1.5767`) | 58.84% / 42.47% / 1.13% | 47.95% / 31.74% / 0.98% | 41.34% / 27.07% / 0.64% | **93.04%** / 87.45% / 3.50% *(raw: 84.22%)* | 62.64% / 46.06% / 3.04% |
| `macro_weighted_1pct_fpr` (`1.8257`) | 54.72% / 38.36% / 1.11% | 44.29% / 28.60% / 0.84% | 38.20% / 24.39% / **0.55%** | **91.22%** / 84.18% / **2.49%** *(raw: 81.92%)* | 59.27% / 42.44% / **2.36%** |

- **Dataset Breakdown inside `unseen_test` (`ton_filtered`, `@optimal_balanced = 1.1205` / `@default_p05 = 0.0000`):**
  - `ToN-IoT` unseen days (`2,576,810` flows: `password`, `xss`, `backdoor`, `ransomware`, `mitm`): **`95.0%` F1 / `90.6%` recall at `0.66%` FPR** (`0.9938` AUROC); at `default_p05`: **`98.1%` F1 / `96.3%` recall at `1.21%` FPR**.
  - `CIC-2017 Thursday-Afternoon-Infilteration` (`288,460` flows, only `36` attacks): `0.4075` AUROC, `0.0%` recall, `6.80%` FPR (`11.80%` at `0.0`) — supplies `75.5%` of `unseen_test` benigns, driving the `5.29%` pooled `unseen_test` FPR.
- **Why `test` recall is conservative (`32.00%` at `1.1205`) despite `0.9631` AUROC:** `calibration.parquet` contains `CIC-2018 Friday-16-02-2018` (`900,988` flows, `446,653` benign), where `AUC = 0.2314` and benign FPR is `48.95%` at `0.0`, pulling calibration cutoffs up to `+1.1205`. At `1.1205`, `HIKARI-2022` (`97.0%` F1, `0.05%` FPR, `0.9995` AUC), `UNSW-CIC2024` (`74.7%` F1, `97.5%` recall, `0.9951` AUC), `HIKARI-2021` (`70.5%` F1, `99.6%` recall, `0.9975` AUC), and `UWF-Sum25-1` (`78.6%` F1) hold, while `CIC-2017 PortScan` (`0.9023` AUC -> `3.1%` recall) and `DAPT2020 pvt-thursday` (`0.9738` AUC -> `0.8%` recall) are threshold-starved.
- **Novelty Autoencoder (`novelty.pt`, MSE threshold `0.119042`, ToN non-zero filtered training):** `benign_unknown_rate` / `attack_unknown_rate` = `1.00%` / `0.15%` (`calibration`), `1.64%` / `0.15%` (`selection`), `1.45%` / `0.52%` (`test`), `3.09%` / `0.06%` (`unseen_diagnostic`), and `0.16%` / `0.00%` (`PDMFC`).

> **Recommended threshold policy:** `optimal_balanced` (`1.1205`, bundled in `data_repair_v3/tree_repaired/final_model/contract.json`) gives **`94.64%` F1 / `90.55%` recall at `5.29%` FPR (`0.9821` AUROC)** on never-trained `unseen_test` families (`95.0%` F1 / `0.66%` FPR on unseen `ToN`), **`70.77%` F1 at `4.96%` FPR** on `PDMFC`, and **`1.02%` FPR** on `test` (`0.9631` AUROC). When target benign baseline calibration is available, call `calibrate_target_threshold(benign_scores, max_fpr=0.01)` rather than inheriting `CIC-2018 Friday-16-02`'s elevated `+1.1205` threshold.

### How to Retrain & Evaluate `tree_repaired` (`data_repair_v3`)

```powershell
# Full retrain from data_repair_v3 streaming Parquets:
python -u -m model.neural.repaired_tree --experiment-dir model/neural/output/data_repair_v3 --output-dir model/neural/output/data_repair_v3/tree_repaired --num-rounds 400 --max-depth 7 --nthread 6

# Fast checkpoint re-selection, calibration & novelty audit on existing model_400.ubj:
python -u -m model.neural.repaired_tree --experiment-dir model/neural/output/data_repair_v3 --output-dir model/neural/output/data_repair_v3/tree_repaired --reuse-booster model/neural/output/data_repair_v3/tree_repaired/model_400.ubj --nthread 6
```

---

## Superseded Intermediate Run — `data_repair_v2` / `tree_repaired` (`coverage_v4` + `--reuse-booster`)

- **Location:** `model/neural/output/data_repair_v2/tree_repaired/final_model/` (round `150` of `400`, `20,288,874` kept training rows, prior mixed `test` / `diagnostic` `coverage_v4` splits)
- **Summary (`@optimal_balanced = 0.1900`):** `test` `94.29%` F1 (`97.26%` `ton_filtered`, `0.9910` AUROC), `curated_clean_unseen` `80.59%` F1 (`72.60%` recall, `5.63%` FPR, `0.9341` AUROC), `PDMFC` `87.04%` F1 (`20.05%` FPR, `0.8968` AUROC). Superseded by `data_repair_v3` (`coverage_v6`) above for leak-free `test` vs `unseen_test` separation and full retraining with `fwd_packet_fraction -> NaN` and `max_weight_ratio=2500.0`.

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

### How to Reproduce Prior Baselines

Use `model/neural/tree_baseline.py` (CPU streaming XGBoost baseline on `data_repair_v2` features) or `model/xgb_study/train_xgb_study.py` (GPU study) from the repository root rather than standalone scratch scripts.

And evaluate exported `load_detector()` bundles with `model/neural/inference.py` (`predict_flows()` / `predict_features()`).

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
    ├── best.ubj             # ← CURRENT CHAMPION (round 200 selected on filtered selection.parquet)
    ├── model_400.ubj        # Full 400-round checkpoint
    ├── evaluation_results.json # Full 7-threshold evaluation + novelty_metrics across all splits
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

