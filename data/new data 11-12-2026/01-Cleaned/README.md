# `01-Cleaned/` — Ready-to-Run Cleaned & Processed Data (~4.54 GB)

This directory contains every **cleaned, canonical, and feature-engineered** artifact that is **not** stored in Git (either gitignored inside the repo or stored externally under `FYDP_DATA_ROOT`).

---

## Contents

### 1. `repo-overlay/` (~4.36 GB)
Mirrors the exact folder hierarchy inside the `fydp` repository so you can copy it straight into your cloned repo root:

| Path inside `repo-overlay/` | Size | Purpose & Consumers |
| :--- | ---: | :--- |
| `data/data_repair_v5/features/` | 1,629.56 MB | Scaled/engineered feature Parquets (`train`, `selection`, `calibration`, `test`, `diagnostic`, `external_test`). Used by `aegis-verify`, `models/xgboost_final/train.py`, `models/hybrid/evaluate.py`, `models/neural/train_gpu.py`, `models/neural/evaluate.py`. |
| `data/data_repair_v5/canonical/` | 1,344.66 MB | Canonical 36-column split Parquets (`train`, `selection`, `calibration`, `test`, `diagnostic`, `external_test`, `quarantine`). Used for PDMFC attacker-IP attribution (`external_test.parquet`), Scapy adaptive flow generation (`data/scapy/utils/adaptive.py`), `data/preProcessing/8-augment-train.py`, and `--rebuild-from-canonical`. **Note:** This is also the only on-disk copy containing `HIKARI2022` and `PDMFC` split rows. |
| `data/data_repair_v5/tree_behavioral_21/` | 35.06 MB | `best.ubj`, `model_450..850.ubj`, `evaluation_results.json`, and `final_model/` (includes `novelty.pt` and `novelty_improved_30epoch.pt` required by `models/hybrid/evaluate.py`, alongside `classifier.ubj`, `contract.json`, `preprocessor.*`). |
| `data/data_repair_v5/*` (root metadata) | 0.04 MB | `preparation.json`, `preprocessor.joblib`, `preprocessor.json`, `split_counts.csv`. |
| `data/preProcessing/outputs/cleaning/` | 1,060.06 MB | Stage A cleaned legacy pool (`cleaned.parquet`: CIC-2017, CIC-2018, UNSW-CIC2024, UWF-ZeekData) + summary CSVs/MD. Required by `dataset_pool.py` and `cic_audit.py`. |
| `data/preProcessing/outputs/cleaning-new/` | 389.73 MB | Stage A cleaned newer pools (`DAPT2020`, `HIKARI-2021`, `LITNET-2020`, `ToN-IoT`). Required by `dataset_pool.py` and `source_quality.py`. |
| `data/preProcessing/outputs/general/` | 0.09 MB | Split plan CSVs (`split_plan/`) and legacy preprocessor (`features/preprocessor.*`). |
| `data/preProcessing/reports/` | 0.67 MB | Validation, split plan, and generalization v2/v3 audit reports. |
| `models/xgb_study/output/runs/final_rAS_no_missing_col05/` | 1.21 MB | Preserved legacy 35-feature GPU XGBoost study run (`best.ubj` + logs/metrics). |

### 2. `dataset-root/` (~185.16 MB)
Cleaned Stage B canonical Parquets originally stored in `C:\Materials\FYDP - Datasets`:

| Folder | Size | Files & Purpose |
| :--- | ---: | :--- |
| `canonical_extra/` | 37.89 MB | `cloud_ddos_2024.parquet`, `enterprise_malware_ransomware.parquet`, `splunk_botsv1.parquet`, `splunk_corporate_streams.parquet`, `splunk_enterprise_ad_firewall.parquet`, `ingestion_audit.json`. Used by `generalization.py --extra-canonical` and integrity tests in `data/preProcessing/tests/test_ingest_enterprise.py` (which look for `C:\Materials\FYDP - Datasets\canonical_extra\...` or skip if absent). |
| `excluded_academic/` | 147.27 MB | `aci_iot_2023.parquet`, `insdn.parquet`, `usb_ids_1.parquet`. Used by `aegis-stress` (`models/champion/stress_test_champion.py`), which reads `<FYDP_DATA_ROOT>/excluded_academic/`. |

*(Note: `pdmfc_external_test.parquet` from the old `Pure-Raw\new-datasets-clean-canonical\` folder is byte-for-byte identical [SHA-256 `D810B656F0B19BBC32EA15EC0E8F0B18A7868FAB96D9B9B18FD9194F1F8690F6`] to `repo-overlay/data/data_repair_v5/canonical/external_test.parquet`, so it was not duplicated here.)*

---

## How to Use

### Step 1 — Copy `repo-overlay/` into your cloned repo
Run from the root of your cloned `fydp` repository:

```powershell
robocopy "PATH\TO\Aegis-FYDP-Final-Data\01-Cleaned\repo-overlay" "." /E /MT:8
```

### Step 2 — Place `dataset-root/` and configure `.env`
Option A (recommended — matches all hardcoded script/test defaults too):
Copy `dataset-root\*` into `C:\Materials\FYDP - Datasets\`:

```powershell
robocopy "PATH\TO\Aegis-FYDP-Final-Data\01-Cleaned\dataset-root" "C:\Materials\FYDP - Datasets" /E /MT:8
```
Then in your repo root:
```powershell
Copy-Item .env.example .env
# .env already defaults to FYDP_DATA_ROOT='C:/Materials/FYDP - Datasets'
```

Option B (custom folder):
Keep `dataset-root/` wherever you like, set `FYDP_DATA_ROOT` in `.env` to that path (used by `config.py`-based scripts), and either set `$env:FYDP_DATA_ROOT` in PowerShell or pass `--data-root "PATH\TO\dataset-root"` when running `aegis-stress` (`stress_test_champion.py` reads `os.getenv`, not `.env`). Note: `test_ingest_enterprise.py`'s 3 optional Parquet integrity tests check `C:\Materials\FYDP - Datasets\canonical_extra\...` and will skip cleanly if not at that path.

### Step 3 — Common Commands from Here

```powershell
# 1. Verify production champion (uses data/data_repair_v5/ + models/champion/)
aegis-verify

# 2. Run OOD stress test (uses dataset-root/excluded_academic/)
aegis-stress

# 3. Evaluate Hybrid Dual-Head (XGBoost + Autoencoder)
python models/hybrid/evaluate.py --detector-dir data/data_repair_v5/tree_behavioral_21/final_model --alert-policy hybrid_full

# 4. Retrain Stage B Behavioral-21 XGBoost from data_repair_v5
python -m models.xgboost_final.train --experiment-dir data/data_repair_v5 --feature-set behavioral_21 --num-rounds 800 --max-depth 7 --attack-mass-share 0.70 --output-dir models/champion

# 5. Train GPU Neural models (Residual MLP / Tabular Transformer / SNN / Autoencoder)
python models/neural/train_gpu.py --architecture residual_mlp --train
```
