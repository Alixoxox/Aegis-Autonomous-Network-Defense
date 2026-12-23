# Aegis: Autonomous Network Defense

Aegis is an autonomous network-defense intrusion detection system (IDS) that detects attacks from completed network-flow records. The system features a production-ready **Stage B Behavioral-21 XGBoost Champion** with multi-environment guardrails, alongside deep learning and anomaly detection research pillars.

## Current Architecture & Components

The repository has been reorganized to cleanly separate the production XGBoost inference engine from experimental neural pipelines:

| Component | Status | Location | Description |
| :--- | :--- | :--- | :--- |
| **Production Champion** | Release Bundle | `models/champion/` | Stage B Behavioral-21 XGBoost (800 rounds, 4.18 MB) with multi-environment guardrails |
| **XGBoost Engine** | Production Package | `models/xgboost_final/` | Pure Python package (PyTorch-free, native C++ margin inference, 21 universal features) |
| **Data Repository** | Active Splitting | `data/data_repair_v5/` | Canonical Parquets and 21-feature behavioral splits (`train`, `val`, `test`, `diagnostic`) |
| **Operational Tools** | Console CLI Tools | `models/champion/` | Standalone verification (`aegis-verify`) and out-of-distribution stress testing (`aegis-stress`) |
| **Defense Pillar 1** | Baseline | `models/base_logistic/` | Classical Linear Baseline (Logistic Regression / SGDClassifier) |
| **Defense Pillar 2** | Ablation Study | `models/xgb_study/` | GPU XGBoost ablation study (35 legacy features, LODO cross-validation) |
| **Defense Pillar 3** | Deep Learning IDS | `models/neural/` | PyTorch Residual MLP Classifier & Unsupervised Novelty Autoencoder |
| **Unified Test Suite** | 280 Automated Tests | `models/tests/` & `data/` | 150 model tests, 104 data tests, 22 feature engineering tests, 4 scapy tests |
| **Master Defense Guide**| Thesis Documentation | `models/README.md` | Comparative roadmap and benchmark leaderboard across all defense paradigms |

The evaluation pool includes CIC-IDS2017, CSE-CIC-IDS2018, UNSW-NB15 CIC version 2024, UWF-ZeekData, DAPT2020, HIKARI-2021, ToN-IoT, and LITNET-2020. Original UNSW-NB15, BoT-IoT, and CIC-DDoS2019 are excluded. See the [data guide](data/README.md) for counts, split rules, and limitations.

## Repository Map

```
aegis-ids/
├── pyproject.toml              # Project metadata, CLI console scripts (aegis-verify, aegis-stress)
├── requirements.txt            # Runtime dependencies (numpy, pandas, xgboost, pyarrow, torch)
├── config.py                   # Environment paths and configuration resolver
├── readme.md                   # Repository overview and quickstart guide
├── PROJECT_MEMORY.md           # Architectural state, evaluation memory, and diagnostic notes
├── models/                     # Renamed from legacy model/
│   ├── champion/               # Production champion bundle (booster, metadata, verification)
│   │   ├── champion_booster.ubj        # Frozen 800-round Universal XGBoost (4.18 MB)
│   │   ├── champion_metadata.json      # Production operating thresholds & guardrails
│   │   ├── verify_champion.py          # Standalone verification runner (aegis-verify)
│   │   └── stress_test_champion.py     # OOD stress testing runner (aegis-stress)
│   ├── xgboost_final/          # Pure Python production tree package (PyTorch-free)
│   │   ├── train.py                    # Streaming XGBoost training pipeline
│   │   ├── inference.py                # Fast flow/feature inference routines
│   │   ├── features.py                 # 21 universal behavioral features & rate clamping
│   │   ├── guardrails.py               # Duration & SMB port-445 inference guardrails
│   │   └── tree_utils.py               # Native C++ margin scoring & ToN thresholding
│   ├── neural/                 # Defense Pillar 3: Deep learning IDS & anomaly detection
│   │   ├── mlp/                        # PyTorch residual multi-layer perceptron
│   │   ├── autoencoder/                # Unsupervised benign novelty autoencoder
│   │   └── pipeline/                   # Neural training, calibration, and evaluation
│   ├── base_logistic/          # Defense Pillar 1: Classical linear baseline
│   ├── xgb_study/              # Defense Pillar 2: Feature ablation & LODO cross-validation
│   ├── lightgbm/               # LightGBM benchmarks & domain normalization
│   └── tests/                  # Unified model test suite (150 tests)
├── data/                       # Ingestion, cleaning, splits, and features
│   ├── data_repair_v5/         # Canonical 21-feature splits (train, selection, calibration, test, diagnostic)
│   ├── preProcessing/          # Ingestion pipelines and normalization
│   │   ├── adapters/           # Stage B enterprise ingestion adapters (ingest_*.py)
│   │   ├── generalization.py   # Multi-dataset coverage & zero-day split orchestrator
│   │   ├── 1-structure-Analysis.py ... 8-augment-train.py # Stage A historical sequential pipeline
│   │   ├── feature_engineering/# 65-feature pipeline (tests/, 22 tests)
│   │   ├── utils/              # Intake, cleaning, dataset pool, ambiguity, and CIC audit
│   │   └── tests/              # Data intake and pipeline test suite (104 tests)
│   └── scapy/                  # Synthetic flow generator & adaptive supplement (tests/, 4 tests)
```

## Quickstart & Entry Points

### 1. Installation

From the repository root, create and activate a project-local environment. Run the remaining IDS commands from `IDS/`.

```powershell
python -m venv .venv
. ./.venv/Scripts/Activate.ps1
Set-Location IDS
python -m pip install -e ".[backend,dev]"
```

For raw-data preprocessing, copy the environment template to `IDS/.env` and set `FYDP_DATA_ROOT`. Relative values resolve from `IDS/`.
```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

### 2. Operational CLI Entry Points

Aegis registers modern console script entry points configured via `pyproject.toml`:

- **Model Verification (`aegis-verify`):**
  Validates champion booster integrity, metadata contracts, feature schema alignment, and executes automated verification checks:
  ```powershell
  aegis-verify --experiment-dir data/data_repair_v5
  # Equivalent direct invocation
  python -m models.champion.verify_champion --experiment-dir data/data_repair_v5
  ```

- **Out-of-Distribution Stress Testing (`aegis-stress`):**
  Evaluates champion robustness across unseen zero-day attack families, external enterprise networks (PDMFC), and commercial telemetry:
  ```powershell
  aegis-stress
  # Equivalent direct invocation:
  python -m models.champion.stress_test_champion
  ```

- **XGBoost Engine Training:**
  Train the streaming 21-feature XGBoost model on canonical splits:
  ```powershell
  python -m models.xgboost_final.train --help
  ```

Run `aegis-benchmark --help` for the model evaluation CLI. See [IDS operations](docs/AEGIS_OPERATIONS.md) for loopback backend startup.

## Automated Test Suite

Run the backend tests from `IDS/`. The tests construct synthetic flows and exercise the Champion bundle and in-process HTTP handlers.

```powershell
python -m pytest demo/backend/tests -q
```

Aegis includes a comprehensive test suite of **280 automated tests** across four modular test suites:

- **150 tests in `models/tests/`:** Covers production champion integrity, `xgboost_final` inference/features/guardrails, `neural` architectures/autoencoders, tree recovery, contract verification, and ablation studies.
- **104 tests in `data/preProcessing/tests/`:** Covers enterprise adapters (`ingest_*.py`), dataset intake, coverage policies (`coverage_v5`-`v8`), rate clamping, ambiguity tracking, and split planning.
- **22 tests in `data/preProcessing/feature_engineering/tests/`:** Covers feature pipeline, streaming fit/transform, context sidecars, and Parquet serialization.
- **4 tests in `data/scapy/tests/`:** Covers adaptive synthetic flow generation and profile matching.

Run the combined suite from `IDS/`.
```powershell
pytest
```

Or run individual sub-suites using `unittest`:
```powershell
python -m unittest discover -s models/tests -t .                         # 150 model tests
python -m unittest discover -s data/preProcessing/tests -t .              # 104 data tests
python -m unittest discover -s data/preProcessing/feature_engineering/tests # 22 feature tests
python -m unittest discover -s data/scapy/tests                          # 4 scapy tests
```

## Evaluation Boundaries & Benchmark Results

Under `data_repair_v5`, validation (`selection` / `calibration`) chooses checkpoints and thresholds, `test` (`2.86M` rows) evaluates held-out captures of **trained attack families**, `unseen_test` (`diagnostic.parquet`, `3.68M` rows) evaluates **never-trained attack families** (`ToN Apr 27-29` `password`/`xss`/`backdoor`/`ransomware`/`mitm` + `CIC-2017 Infilteration`, zero attack-family overlap with `train`/`val`/`test`), and `external_test` (`PDMFC`, `49.5k`) evaluates an independent enterprise network:

- **Stage B Behavioral-21 Champion (`models/champion/`, 800 rounds, 4.18 MB):**
  - **In-Distribution Test (`2.86M` flows):** **86.35%** Precision, **84.51%** Recall, **85.42%** F1-Score, **2.58%** FPR, **0.9747** AUROC.
  - **Unseen Zero-Day Diagnostic (`3.68M` flows):** **98.21%** Precision, **92.55%** Recall, **95.29%** F1-Score, **10.79%** FPR, **0.9540** AUROC.
  - **External Enterprise PDMFC (`49.5k` flows):** **97.95%** Precision, **4.67%** FPR, **0.7005** AUROC.
  - **Commercial Enterprise Telemetry:** 99.5% Enterprise Malware (WannaCry / Cobalt Strike C2), 100.0% Fortinet Firewall, 99.6% Splunk Enterprise SOC, 99.8% Commercial Suricata IDS alerts. See [models/README.md](models/README.md) and [models/MODELS.md](models/MODELS.md) for full breakdown.
- **Earlier pre-repair baselines:** The saved legacy MLP gets `93.65%` F1 on test and `42.01%` on unseen. The later selected-XGBoost comparison gets `94.50%` test F1 / `90.04%` recall and `60.70%` unseen F1 / `52.78%` recall at `5.96%` FPR. The `models/xgb_study/` GPU run reaches `95.23%` test F1 / `91.37%` recall and `62.07%` unseen F1 / `54.71%` recall at `6.08%` FPR.

Known corrupted/mixed captures (`CIC-2018 16-02/21-02/28-02/01-03`, `UWF-HostData25`, `ToN Apr 26`, and `DAPT2020 friday`) are quarantined out of development and evaluation in `coverage_v6`. Even after quarantining `CIC-2018 Friday-16-02` (`AUC = 0.2314`, improving `val_calibration` AUROC to `0.9010`), `UWF-ZeekDataFall24-2` (`0.5015` AUROC, `46.77%` benign FPR at `0.0`) still pulls global calibration cutoffs up to `+1.4071`, depressing `test` recall (`CIC-2017 PortScan`, `DAPT2020`). These results do not establish zero-day detection across arbitrary networks without per-target benign calibration.

The autoencoder supplies an independent suspicious/unknown flag. That flag is neither a confirmed attack nor an instruction to block traffic. Scapy patterns and interpolation are training supplements and remain outside real evaluation partitions. See the [models guide](models/README.md) and [neural guide](models/neural/README.md) for full metrics and known limitations.
