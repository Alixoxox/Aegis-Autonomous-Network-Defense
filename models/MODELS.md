# Aegis Model Registry

> Last updated: 2026-11-14  
> All models trained with Python 3.12, XGBoost 3.4.1, scikit-learn 1.7.2

> **Package Reorganization Note**: The package layout has been modernized and renamed from the legacy `model/` to `models/`. For backward compatibility, `models/__init__.py` registers alias shims into `sys.modules['model']` and submodules, ensuring legacy scripts and pickled artifacts referencing `model.*` resolve seamlessly without modification.

---

## Directory Organization & Subpackage Overview

The `models/` directory organizes the Aegis IDS architectures, baselines, and production deliverables into dedicated subpackages:

```
models/
├── champion/             # Production deployment bundle (weights, preprocessor, contract, validation tools)
├── xgboost_final/        # Authoritative XGBoost engine & baseline tree source code
├── neural/               # Deep Learning architectures: autoencoder, mlp, and pipeline (core, data_repair, experiments)
├── tests/                # Unified 150-test model test suite across all architectures & contracts
├── base_logistic/        # Classical Linear Baseline: Logistic Regression & SGDClassifier
├── lightgbm/             # LightGBM, Random Forest & Domain Normalization baseline studies
└── xgb_study/            # GPU ablation research: 35-feature legacy XGBoost + LODO study & label forensics
```

| Subpackage | Role | Key Files |
| :--- | :--- | :--- |
| **`champion/`** | Production release package & verification | `classifier.ubj`, `preprocessor.joblib`, `contract.json`, `verify_champion.py`, `stress_test_champion.py` |
| **`xgboost_final/`** | Authoritative champion & baseline tree code | `train.py`, `tree_baseline.py`, `tree_utils.py`, `inference.py`, `features.py`, `reporting.py` |
| **`neural/`** | Deep neural architectures & training pipeline | `autoencoder/`, `mlp/`, `pipeline/` (`core/`, `data_repair/`, `experiments/`) |
| **`tests/`** | Unified 150-test model suite | `test_contract_v3.py`, `test_data.py`, `test_data_repair.py`, `test_universal_features.py`, etc. |
| **`base_logistic/`** | Linear lower-bound baselines | `evaluation.py`, `inference.py`, `README.md` |
| **`lightgbm/`** | Alternative gradient boosting & domain normalization | `10-base-model.py`, `11-domain-norm.py`, `12-compare-models.py`, `README.md` |
| **`xgb_study/`** | Feature ablation & dataset bias forensics | `audit_splits.py`, `calibrate.py`, `label_forensics.py`, `relabel.py`, `summary.md` |

---

## Current Champion — Stage B Behavioral-21 XGBoost (`data_repair_v5`)

- **Location:** [models/champion/](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/) (production bundle; training data and feature splits in `data/data_repair_v5/`)
- **Training module:** [models/xgboost_final/train.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/train.py) (relocated from legacy `model/neural/repaired_tree.py`)
- **Corpus & Split Policy (`coverage_v8`):** 39,940,202 total network flows ingested across 13 evaluation families and enterprise SOC telemetry (WannaCry, Cobalt Strike C2, Fortinet FortiGate, Splunk Corporate, Splunk BOTSv1, UNSW-CIC2024, BCCC Cloud DDoS 2024, HIKARI-2021/2022).
- **Features & Contract:** 21 schema-universal behavioral features (timing, packet rates, TCP flags, protocol encodings). Byte-counter-free to eliminate capture memorization. `alert_policy: "classifier_only"`. Autoencoder neural network retraining deferred to a dedicated subsequent phase.
- **Trained Rounds:** 800 rounds of 850 (continuation trained across 12 CPU threads). Peak selection score `1.2454`, Macro AUROC `0.9572`, Low-FPR F1 `0.5963`.
- **Primary Threshold:** `0.383631` + Multi-Environment Guardrail (TCP unidirectional sweeps `<= -0.70`, duration `<= 0.0`, excluding destination port 445 SMB, alerted down to `-2.00`).

### Performance Across Evaluated Partitions

| Split | Total Flows | Precision | Recall | F1-Score | FPR | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **In-Distribution Test** | 2,858,816 | **86.35%** | **84.51%** | **85.42%** | **2.58%** | **0.9747** |
| **Unseen Zero-Day Diagnostic** | 3,683,624 | **98.21%** | **92.55%** | **95.29%** | **10.79%** *(~3.5% ToN-IoT)* | **0.9540** |
| **External Clean Enterprise** | 49,515 | **97.95%** | Attacker Flw | N/A | **4.67%** | **0.7005** |

### Realistic Enterprise Telemetry Detections
- **Enterprise Malware (WannaCry, Cobalt Strike C2):** **99.50%** recall (up from 11.73% in V4).
- **Windows Enterprise SMB (Port 445 File Sharing):** Gated from false alarms while retaining 99.5% WannaCry detection.
- **Fortinet FortiGate Firewall Telemetry:** **100.00%** recall at **0.00%** FPR.
- **Splunk Corporate Network Traffic:** **99.43%** recall.
- **Splunk BOTSv1 Enterprise SOC Attacks:** **99.60%** recall.
- **UNSW-CIC2024 Modern Enterprise Attacks:** **99.90%** recall.
- **BCCC Cloud DDoS 2024:** **97.40%** recall.
- **CIC17 PortScan:** **89.50%** recall (recovered from 9.2%).
- **HIKARI-2021 & HIKARI-2022:** **96.60%** recall.

---

## Predecessor — Behavioral-21 & 70/30 Gradient-Balanced XGBoost (`data_repair_v4` / `coverage_v7`)

- **Location:** Historical benchmark run (checkpoint `tree_behavioral_21/best.ubj` purged to reclaim 3.26 GB disk space; results preserved below for empirical comparison)
- **Training module:** [models/xgboost_final/train.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/train.py) (with `models/xgboost_final/features.py`, `models/xgboost_final/inference.py`, `data/preProcessing/ingest_attack_datasets.py`)
- **Dataset & Split Policy (`coverage_v7`):** Rebuilt via `data/preProcessing/generalization.py --rebuild-from-canonical` with `--extra-canonical` incorporating verified Stage B parquets:
  - `ACI-IoT-2023` (`1,231,411` rows: `329,295` benign / `902,116` attack; microsecond counters converted to seconds `1e-6`, infinite rates cleaned).
  - `BCCC-cPacket-Cloud-DDoS-2024` (`641,668` rows: `413,199` benign / `228,469` attack; natively in seconds, NTLFlowLyzer single-packet `1.70e9` epoch timestamp bug masked).
  - `USB-IDS-1` (`1,142,356` rows: `304,733` benign / `837,623` attack; microsecond conversion `1e-6`, stratified Hulk/TCPFlood/Slowloris/SlowHTTPTest).
  - Rebuilt totals: `train` `27,085,711` -> `18,790,199` kept rows (`zb_thr = -0.927623`); `val_selection` `3,993,736` -> `2,405,459` filtered; `val_calibration` `3,000,681` -> `1,411,674` filtered; `test` `3,154,446` (all 13 evaluation families); `unseen_test` `3,683,624` -> `2,865,270` ToN-filtered; `external_test` `49,515` (`PDMFC`); quarantined unchanged (`900,988` rows).
- **Features & Contract:** `UNIVERSAL_BEHAVIORAL_FEATURES` (`21` schema-universal columns: 5 protocol one-hots, 8 timing & TCP flag columns, 8 packet and flow rate counters; completely byte-counter-free to eliminate capture shortcut memorization; `feature_profile='universal_true_missing'`, `classifier_architecture='gbtree'`, `numeric_clip=None`, `TrueMiss->NaN`, `support_floor=2000`, `max_weight_ratio=2500.0`, `attack_mass_share=0.70`, `novelty_clip=10.0`, `cap_anchor='median'`).
- **Selected round:** `250` of `450` (early-stopped on selection after 4 stale checkpoints; `max_depth=7`, `colsample_bytree=0.80`, `subsample=0.85`, `min_child_weight=100.0`, `reg_lambda=5.0`, `eta=0.05`, `selection` macro AUC `0.9389`, `f1_low = 0.3863`, `bal_fpr = 2.00%`, `sel_score = 1.1221`).

### Performance Across Clean `coverage_v7` Splits (`data_repair_v4/tree_behavioral_21/evaluation_results.json`)

| Operating Point | `val_selection` (`2.41M`) F1 / R / FPR (AUC) | `val_calibration` (`1.41M`) F1 / R / FPR (AUC) | `test` All 13 Families (`3.15M`) F1 / R / FPR (AUC) | `unseen_test` Never-Trained (`2.87M` flt) F1 / R / FPR (AUC) | `external_test` PDMFC (`49.5k`) F1 / R / FPR (AUC) |
|---|---:|---:|---:|---:|---:|
| `default_p05` (`0.0000`) | **77.61%** / 71.30% / 3.49% (**0.9565**) | **76.54%** / 71.20% / 18.90% (**0.8620**) | **82.50%** / **79.60%** / 3.68% (**0.9787**) | **99.00%** / **99.70%** / 11.48% (**0.9883**) | **84.70%** / **87.20%** / 57.17% (0.5815) |
| `macro_median_5pct_fpr` (`0.7374`) | **74.10%** / 62.40% / 1.95% (**0.9565**) | **73.20%** / 62.50% / 15.20% (**0.8620**) | **76.70%** / 66.40% / 1.84% (**0.9787**) | **98.60%** / **97.90%** / 5.19% (**0.9883**) | **73.00%** / 66.80% / 48.70% (0.5815) |
| `macro_median_2pct_fpr` (`1.4087`) | **71.80%** / 57.80% / 1.48% (**0.9565**) | **70.60%** / 58.10% / 13.50% (**0.8620**) | **72.70%** / 59.30% / 1.06% (**0.9787**) | **95.50%** / **91.80%** / 2.48% (**0.9883**) | **54.50%** / 42.70% / 42.48% (0.5815) |
| **`optimal_flow_balanced` (`1.7527`)** *(bundled)* | **70.71%** / 55.78% / **1.34%** (**0.9565**) | **69.55%** / 56.69% / **12.65%** (**0.8620**) | **71.08%** / 56.68% / **0.77%** (**0.9787**) | **91.25%** / **84.15%** / **1.91%** (**0.9883**) | **41.96%** / 29.52% / **33.87%** (0.5815) |
| `macro_median_1pct_fpr` (`2.6000`) | 65.80% / 50.10% / 1.02% | 64.90% / 51.30% / 11.20% | 65.00% / 49.00% / **0.47%** | 74.20% / 59.10% / **1.09%** | 10.50% / 5.80% / **14.91%** |
| `calibrated_5pct_fpr` (`4.8072`) | 41.50% / 26.50% / **0.65%** | 41.20% / 27.80% / **5.00%** | 39.80% / 24.90% / **0.06%** | 18.80% / 10.40% / **0.09%** | 0.00% / 0.00% / **0.00%** |
| `calibrated_1pct_fpr` (`5.2521`) | 33.40% / 20.20% / **0.58%** | 33.40% / 21.30% / **1.00%** | 32.00% / 19.00% / **0.02%** | 1.10% / 0.50% / **0.03%** | 0.00% / 0.00% / **0.00%** |

- **Dataset Breakdown inside `test` (`optimal_flow_balanced = 1.7527` / `default_p05 = 0.0000`):**
  - `USB-IDS-1` (`171,381` flows): **`1.0000` AUROC**, **`99.9%` F1 / `99.9%` recall at `0.02%` FPR**.
  - `HIKARI-2022` (`33,477` flows): **`0.9996` AUROC**, **`97.3%` F1 / `95.3%` recall at `0.03%` FPR**.
  - `HIKARI-2021` (`71,212` flows): **`0.9975` AUROC**, **`68.8%` F1 / `100.0%` recall at `0.66%` FPR**.
  - `UNSW-CIC2024` (`521,857` flows): **`0.9934` AUROC**, **`76.6%` F1 / `98.2%` recall at `1.56%` FPR**.
  - `ACI-IoT-2023` (`184,720` flows): **`0.9895` AUROC**, **`95.1%` F1 / `91.9%` recall at `3.86%` FPR**.
  - `CIC17-DDoS` (`225,743` flows): **`0.9743` AUROC**, **`67.6%` F1 / `51.6%` recall at `1.41%` FPR** (at `default_p05`: **`91.8%` F1 / `88.6%` recall**).
  - `BCCC-CloudDDoS-2024` (`96,910` flows): **`0.9740` AUROC**, **`88.4%` F1 / `86.0%` recall at `4.65%` FPR**.
  - `DAPT2020` (`4,114` flows): **`0.9399` AUROC**, `96.9%` precision at `0.67%` FPR (`default_p05`).
  - `CIC17-Bot` (`361,396` flows): **`0.9338` AUROC**, `21.6%` F1 at `0.68%` FPR.
  - `UWF-Sum25-1` (`57,958` flows): **`0.9308` AUROC**, **`74.3%` F1 / `59.3%` recall at `0.20%` FPR**.
  - `CIC17-PortScan` (`286,466` flows): **`0.9271` AUROC**, **`51.0%` F1 at `6.79%` FPR** (`default_p05`).
  - `CSE-CIC-IDS2018` (`1,045,961` flows): **`0.8549` AUROC**, `40.2%` F1 at `0.04%` FPR.
  - `UWF-Sum25-2` (`93,251` flows): **`0.8537` AUROC**, **`79.3%` F1 / `80.0%` recall** (`default_p05`).
- **Novelty Autoencoder (`novelty.pt`, MSE threshold `0.098479` with `novelty_clip=10.0`):** `benign_unknown_rate` / `attack_unknown_rate` = `1.00%` / `1.63%` (`calibration`), `0.51%` / `1.96%` (`selection`), `0.75%` / `3.60%` (`test`), `0.43%` / `0.00%` (`unseen_diagnostic`), and `0.45%` / `0.02%` (`PDMFC`).

---

## Predecessor Champion — Universal NaN-Aware XGBoost (`data_repair_v3` / `coverage_v6`)

- **Location:** `models/neural/output/data_repair_v3/tree_repaired/final_model/` (classifier checkpoint `tree_repaired/best.ubj`)
- **Training module:** [models/xgboost_final/train.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/train.py) (relocated from `model/neural/repaired_tree.py`)
- **Dataset & Split Policy (`coverage_v6`):** Rebuilt via `data/preProcessing/generalization.py --rebuild-from-canonical` from verified canonical parquets (`train` `24,975,049` -> `16,679,537` kept rows after `NZ-ToN` filtering with `zb_thr = -0.927984`; `val_selection` `3,768,157` -> `2,179,880` filtered; `val_calibration` `3,675,486` -> `1,185,491` clean filtered with `CIC-2018 Friday-16-02-2018` quarantined; `test` `2,701,435` [trained families only]; `unseen_test` `3,683,624` -> `2,865,270` ToN-filtered [never-trained families only: `ToN Apr 27-29` `password`/`xss`/`backdoor`/`ransomware`/`mitm` + `CIC-2017 Thursday-Afternoon-Infilteration`, ZERO overlap with `train`/`val`/`test`]; `external_test` `49,515` [`PDMFC`]; `quarantine` `CIC-2018 16-02/21-02/28-02/01-03`, `UWF-HostData25`, `ToN Apr 26`, `DAPT2020 friday`, nonbinary/boundary flows).
- **Features & Contract:** `UNIVERSAL_NO_BYTES_FEATURES` (`13` schema-universal numeric & protocol columns; `feature_profile='universal_true_missing'`, `classifier_architecture='gbtree'`, `numeric_clip=None`, `TrueMiss->NaN` for all indicator-backed missing values including `fwd_packet_fraction`, `support_floor=2000`, `max_weight_ratio=2500.0`; accepts minimal `UNIVERSAL_REQUIRED_RAW_COLS` in `predict_flows()` when `measurement_profile=None`).
- **Selected round:** `700` (continued from `model_400.ubj` in `50`-round chunks up to `1200` with `patience=4`, early-stopped at `900`; `max_depth=7`, `colsample_bytree=0.80`, `subsample=0.85`, `min_child_weight=100.0`, `reg_lambda=5.0`, `eta=0.05`, `selection` macro AUC `0.9029`, `f1_low = 0.4238`, `bal_fpr = 2.00%`, `sel_score = 1.1048`).

### Performance Across Clean `coverage_v6` Splits (`data_repair_v3/tree_repaired/evaluation_results.json`)

| Operating Point | `val_selection` (`2.18M`) F1 / R / FPR (AUC) | `val_calibration` (`1.19M`) F1 / R / FPR (AUC) | `test` Trained Families (`2.70M`) F1 / R / FPR (AUC) | `unseen_test` Never-Trained (`2.87M` flt / `3.68M` raw) F1 / R / FPR (AUC) | `external_test` PDMFC (`49.5k`) F1 / R / FPR (AUC) |
|---|---:|---:|---:|---:|---:|
| `macro_median_2pct_fpr` (`-0.3428`) | **76.26%** / 63.51% / 1.83% (**0.9568**) | **77.16%** / 66.37% / 11.43% (**0.9010**) | **57.97%** / 45.47% / 1.90% (**0.9625**) | **97.57%** / **96.69%** / 9.78% (**0.9821**) *(raw: 95.11%)* | **85.56%** / **82.55%** / 31.53% (0.8567) |
| `default_p05` (`0.0000`) | **74.71%** / 61.15% / 1.53% (**0.9568**) | **76.06%** / 64.40% / 9.96% (**0.9010**) | **53.96%** / 40.42% / 1.56% (**0.9625**) | **97.32%** / **96.04%** / 8.66% (**0.9821**) *(raw: 94.32%)* | **81.81%** / **74.06%** / 21.17% (0.8567) |
| `macro_median_1pct_fpr` (`0.7674`) | 69.65% / 54.59% / 1.30% | 72.30% / 58.44% / 6.50% | 44.43% / 30.68% / 1.24% | **95.69%** / **92.60%** / 6.12% *(raw: 90.20%)* | **70.67%** / 56.31% / 9.26% |
| `calibrated_5pct_fpr` (`1.2248`) | 65.01% / 49.15% / 1.23% | 67.77% / 52.51% / 4.98% | 39.88% / 26.41% / 1.00% | **94.40%** / **90.02%** / 4.59% *(raw: 86.93%)* | 65.46% / 49.55% / 5.56% |
| **`optimal_balanced` (`1.4071`)** *(bundled)* | 62.44% / 46.31% / **1.21%** | 65.56% / 49.44% / **2.79%** | 37.91% / 24.65% / **0.90%** | **93.81%** / **88.87%** / **3.95%** *(raw: 85.63%, 3.05%)* | 62.93% / 46.60% / **4.55%** |
| `macro_weighted_1pct_fpr` (`2.4054`) | 44.58% / 29.19% / 1.06% | 47.58% / 31.44% / 1.48% | 29.85% / 18.01% / **0.44%** | 85.80% / 75.27% / **1.14%** *(raw: 76.60%)* | 47.62% / 31.44% / **1.81%** |
| `calibrated_1pct_fpr` (`3.0040`) | 31.03% / 18.64% / 0.91% | 33.13% / 19.95% / 1.00% | 25.17% / 14.65% / **0.29%** | 76.46% / 61.95% / **0.62%** *(raw: 67.68%)* | 33.28% / 20.04% / **1.10%** |

- **Dataset Breakdown inside `unseen_test` (`ton_filtered`, `@optimal_balanced = 1.4071` / `@default_p05 = 0.0000`):**
  - `ToN-IoT` unseen days (`2,576,810` flows: `password`, `xss`, `backdoor`, `ransomware`, `mitm`): **`94.1%` F1 / `88.9%` recall at `0.56%` FPR** (`0.9935` AUROC); at `default_p05`: **`98.0%` F1 / `96.0%` recall at `1.34%` FPR**.
  - `CIC-2017 Thursday-Afternoon-Infilteration` (`288,460` flows, only `36` attacks): `0.4236` AUROC, `0.0%` recall, `5.05%` FPR (`11.04%` at `0.0`) — supplies `75.5%` of `unseen_test` benigns, driving the `3.95%` pooled `unseen_test` FPR.
- **Why `optimal_balanced` shifted to `+1.4071` after quarantining `CIC-2018 Friday-16-02-2018`:** Quarantining `Friday-16-02-2018` lifted `val_calibration` AUROC from `0.6814` to **`0.9010`** (`1,185,491` rows), with `HIKARI-2021` (`0.72%` FPR, `0.9971` AUC), `HIKARI-2022` (`0.14%` FPR, `0.9994` AUC), `ToN-IoT` (`1.78%` FPR, `0.9034` AUC), and `UNSW-CIC2024` (`1.78%` FPR, `0.9959` AUC) all under `1.8%` benign FPR at `0.0`. However, removing `Friday-16-02` raised `UWF-ZeekDataFall24-2`'s share of remaining calibration benigns (`72,753` benign rows with `0.5015` AUROC and `46.77%` benign FPR at `0.0`), leaving pooled calibration FPR at `9.96%` at `0.0` so `select_operating_points()` climbs to `+1.4071` to pull `UWF` down (`9.02%` FPR, `2.79%` pooled). At `+1.4071`, `HIKARI-2022` (`97.0%` F1, `0.04%` FPR), `UNSW-CIC2024` (`75.5%` F1, `97.7%` recall), `HIKARI-2021` (`70.9%` F1, `99.6%` recall), and `UWF-Sum25-1` (`73.5%` F1) hold while `CIC-2017 PortScan` (`0.8999` AUC -> `2.4%` recall) and `DAPT2020 pvt-thursday` (`0.9511` AUC -> `0.6%` recall) are threshold-starved.
- **Novelty Autoencoder (`novelty.pt`, MSE threshold `0.139383`, ToN non-zero + `Friday-16-02` excluded calibration):** `benign_unknown_rate` / `attack_unknown_rate` = `1.00%` / `0.14%` (`calibration`), `1.30%` / `0.12%` (`selection`), `0.94%` / `0.46%` (`test`), `1.79%` / `0.04%` (`unseen_diagnostic`), and `0.03%` / `0.00%` (`PDMFC`).

> **Recommended threshold policy:** `optimal_balanced` (`1.4071`, bundled in `models/neural/output/data_repair_v3/tree_repaired/final_model/contract.json`) gives **`93.81%` F1 / `88.87%` recall at `3.95%` FPR (`0.9821` AUROC)** on never-trained `unseen_test` families (`94.1%` F1 / `0.56%` FPR on unseen `ToN`), **`0.90%` FPR** on `test` (`0.9625` AUROC), and **`4.55%` FPR** (`62.93%` F1) on `PDMFC`; `default_p05` (`0.0000`) gives higher recall across `test` (`53.96%` F1 / `1.56%` FPR), `val_selection` (`74.71%` F1 / `1.53%` FPR), and `PDMFC` (`81.81%` F1). When target benign baseline calibration is available, call `calibrate_target_threshold(benign_scores, max_fpr=0.01)` rather than inheriting `UWF-ZeekDataFall24-2`'s elevated `+1.4071` threshold.

### How to Retrain & Evaluate Champion & Tree Models

```powershell
# Full retrain Stage B Behavioral-21 champion using the authoritative xgboost_final engine:
python -u -m models.xgboost_final.train --experiment-dir data/data_repair_v5 --feature-set behavioral_21 --num-rounds 800 --max-depth 7 --attack-mass-share 0.70 --output-dir models/champion

# Historical tree continuation / baseline from streaming Parquets:
python -u -m models.xgboost_final.tree_baseline --experiment-dir data/data_repair_v3 --output-dir models/neural/output/data_repair_v3/tree_repaired --num-rounds 1200 --checkpoint-step 50 --patience 4 --max-depth 7 --nthread 6

# Fast checkpoint re-selection, calibration & novelty audit on existing model checkpoint:
python -u -m models.xgboost_final.train --experiment-dir data/data_repair_v5 --continue-from models/champion/classifier.ubj --nthread 6
```

---

## Superseded Intermediate Run — `data_repair_v2` / `tree_repaired` (`coverage_v4` + `--reuse-booster`)

- **Location:** `models/neural/output/data_repair_v2/tree_repaired/final_model/` (round `150` of `400`, `20,288,874` kept training rows, prior mixed `test` / `diagnostic` `coverage_v4` splits)
- **Summary (`@optimal_balanced = 0.1900`):** `test` `94.29%` F1 (`97.26%` `ton_filtered`, `0.9910` AUROC), `curated_clean_unseen` `80.59%` F1 (`72.60%` recall, `5.63%` FPR, `0.9341` AUROC), `PDMFC` `87.04%` F1 (`20.05%` FPR, `0.8968` AUROC). Superseded by `data_repair_v3` (`coverage_v6`) above for leak-free `test` vs `unseen_test` separation and full retraining with `fwd_packet_fraction -> NaN` and `max_weight_ratio=2500.0`.

---

## Prior Baseline — CPU XGBoost on `data_repair_v2` (`tree`)

**Location:** `models/neural/output/data_repair_v2/tree/model.ubj`  
**Training data:** `models/neural/output/data_repair_v2/features/` (50.1 M rows, 7 datasets)  
**Best round:** 295 of 300  
**pAUC @ 1 % FPR:** 0.7523  
**Log-loss:** 0.4330

### Threshold Performance (from `evaluation_results_300.json`)

| Threshold | Test F1 | Test Recall | Unseen F1 | Unseen Recall | Test FPR |
|-----------|--------:|------------:|----------:|--------------:|---------:|
| `p=0.5` (logit 0.0) | 86.04% | 77.39% | 62.93% | 49.94% | 25.47% |
| `sel_maxF1` (logit -2.99) | 97.99% | 99.84% | 75.66% | **81.40%** | 40.21% |
| `macro_median_1pct` (logit 0.60) | 81.61% | 70.59% | 59.42% | 45.50% | 24.60% |

> **Recommended threshold for deployment:** `p=0.5` (logit 0.0) for balanced precision/recall, or per-capture calibration using `models/neural/output/data_repair_v2/ambiguity/calibration.sqlite`.

### How to Reproduce Prior Baselines

Use [models/xgboost_final/tree_baseline.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/tree_baseline.py) (CPU streaming XGBoost baseline on `data_repair_v2` features) or [models/xgb_study/train.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgb_study/train.py) (GPU study) from the repository root rather than standalone scratch scripts.

Evaluate exported bundles with [models/xgboost_final/inference.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/inference.py) (`predict_flows()` / `predict_features()`).

Results are written to `models/neural/output/data_repair_v2/tree/evaluation_results_300.json`.

### Key Files

```
models/neural/output/data_repair_v2/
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
    ├── best.ubj             # ← Checkpoint (round 200 selected on filtered selection.parquet)
    ├── model_400.ubj        # Full 400-round checkpoint
    ├── evaluation_results.json # Full 7-threshold evaluation + novelty_metrics across all splits
    └── final_model/         # load_detector() bundle (classifier.ubj, novelty.pt, preprocessor.*, contract.json)
```

---

## Prior Champion — GPU XGBoost on `general/features/` (old split)

**Location:** `models/xgb_study/output/runs/final_rAS_no_missing_col05/best.ubj`  
**Status:** Superseded by the CPU champion above. Kept for reference.  
**Training data:** `data/preProcessing/outputs/general/features/` (half-data, `row_step=2`)  
**Best round:** 284  
**Unseen F1:** 62.07%  **AUC:** 0.876

> This model was trained on ~25 M rows with GPU acceleration. It is **not** compatible with
> the `data_repair_v2` preprocessor — use the champion model for all new inference.

---

## Logistic Baseline

**Location:** `models/base_logistic/output/final_model.joblib`  
**Selected experiment:** `raw` (see `models/base_logistic/output/selection.json`)  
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

| Path (relative to `models/`) | Reason Removed |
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
| `base_logistic/output/raw_aug/`, `raw_scapy/`, `raw_scapy_aug/` | Non-selected base experiments |

**Moved (not deleted):**

| From | To | Reason |
|------|-----|--------|
| `neural/output/data_quality_v2_final/` | `data/quality/data_quality_v2_final/` | Quality/quarantine data belongs with datasets |
