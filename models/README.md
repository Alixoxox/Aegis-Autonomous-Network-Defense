# Aegis Model Architecture & Defense Directory (`models/`)

This directory contains the evolutionary progression of machine learning and deep learning models developed for the **Aegis Network Intrusion Detection System (IDS)**. Each folder represents a distinct experimental approach designed to test specific defense hypotheses and provide rigorous comparative analysis for the FYDP capstone defense.

> **Package Reorganization Note**: The package layout has been modernized and renamed from the legacy `model/` to `models/`. For complete backward compatibility, `models/__init__.py` registers alias shims into `sys.modules['model']` and submodules, ensuring legacy scripts and pickled artifacts referencing `model.*` resolve seamlessly without modification.

---

## The Model Paradigms (Defense Roadmap)

```
models/
├── champion/             # Final 4.18 MB deployable production package (weights, contract, preprocessor, verification tools)
├── xgboost_final/        # Authoritative XGBoost engine & baseline tree source code (clean Python API)
├── neural/               # Deep Learning architectures & modular training pipeline:
│   ├── mlp/              #   PyTorch Multi-Layer Perceptron (MLP) Classifier
│   ├── autoencoder/      #   PyTorch Benign Traffic Autoencoder (Reconstruction Anomaly Detection)
│   └── pipeline/         #   Consolidated dataset repair & neural training pipeline:
│       ├── core/         #     Active data, feature schemas, inference & reporting infrastructure
│       ├── data_repair/  #     Controlled data repair & contradictory label audit engine
│       └── experiments/  #     Pure neural ablations (baseline.py, combined.py, raw_only.py)
├── tests/                # Unified 150-test model test suite across all architectures & contracts
├── lightgbm/             # LightGBM, Random Forest & Domain Normalization baseline studies
├── xgb_study/            # Ablation Research: 35-feature legacy XGBoost + LODO study & label forensics
└── base_logistic/        # Classical Linear Baseline: Logistic Regression & SGDClassifier
```

---

## Subpackages Overview

### 1. Production Champion ([models/champion/](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/README.md))
- **Release Artifacts**: Standalone 4.18 MB deployment bundle containing `classifier.ubj`, `preprocessor.joblib`, `preprocessor.json`, and deployment contract `contract.json`.
- **Validation Suite**: Contains self-contained verification and out-of-distribution stress testing scripts ([verify_champion.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/verify_champion.py), [stress_test_champion.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/stress_test_champion.py)).
- **Documentation**: [models/champion/README.md](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/README.md).

### 2. Standalone XGBoost Engine ([models/xgboost_final/](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/README.md))
- **Role**: The authoritative, self-contained home for the Stage B Behavioral-21 XGBoost Champion IDS and tree baselines.
- **Key Modules**:
  - `train.py`: Authoritative training engine for the Stage B Behavioral-21 model from streaming Parquet splits.
  - `tree_baseline.py`: Standalone CPU streaming tree baseline implementation and reproduction tooling (relocated from neural experiments).
  - `tree_utils.py`: Booster loading (`load_tree()`), batch scoring (`score_tree()`), and tree parameter resolution.
  - `inference.py`: High-performance flow scoring (`load_detector()`, `predict_flows()`, `predict_features()`) and behavioral guardrail enforcement.
  - `features.py`: Schema-universal Behavioral-21 feature definitions, true missingness masking, and protocol one-hot mappings.
  - `reporting.py`: Metrics generation, operating threshold selection, and confusion matrix formatting.
- **Documentation**: [models/xgboost_final/README.md](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/README.md).

### 3. Deep Learning & Anomaly Detection ([models/neural/](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/README.md))
- **Role**: Neural architectures and modular pipeline exploring supervised deep classification, reconstruction anomaly detection, and data repair:
  - `architectures/`: Focused tabular neural architecture suite (`ResidualMLPClassifier`, `TabularTransformerClassifier`, `SNNClassifier`, `BenignAutoencoder`).
  - `train_gpu.py`: High-throughput RTX 3090 GPU execution and offline fine-tuning runner with AMP FP16 and Focal Loss.
  - `evaluate.py`: Unified benchmark evaluation engine across in-distribution test, unseen zero-day diagnostic, and external enterprise splits.
  - `pipeline/`: Refactored three-tier architecture:
    - `core/`: Active streaming data loader, feature schemas, inference wrappers, and metrics reporting.
    - `data_repair/`: Controlled data repair algorithms, counter-evidence census, and diagnostic false-positive audits.
    - `experiments/`: Exclusively pure neural ablations (`baseline.py`, `combined.py`, `raw_only.py`) after tree models were relocated to `xgboost_final/`.
- **Documentation**: [models/neural/README.md](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/README.md) and [models/neural/pipeline/README.md](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/README.md).

### 4. Unified Model Test Suite (`models/tests/`)
- **Role**: Comprehensive 150-test test suite verifying models, feature contracts, streaming data loaders, data repair, diagnostics, and tree recovery across all subpackages.
- **Coverage**: Includes unit and integration tests for contract validation (`test_contract_v3.py`), neural architectures (`test_architectures.py`, `test_mlp_and_autoencoder.py`), data ingestion (`test_data.py`), feature engineering (`test_universal_features.py`), tree inference (`test_xgboost.py`, `test_tree_recovery.py`), and study modules (`test_xgb_study_*.py`).

### 5. Classical Linear Baseline ([models/base_logistic/](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/base_logistic/README.md))
- **Role**: Logistic Regression and SGDClassifier serving as the lower-bound linear baseline on 65-feature contracts.
- **Key Finding**: Linear decision boundaries achieve poor attack recall (<50%) and high false positive rates (>15%), failing to capture complex non-linear protocol interactions.
- **Documentation**: [models/base_logistic/README.md](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/base_logistic/README.md).

### 6. LightGBM & Domain Studies ([models/lightgbm/](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/lightgbm/README.md))
- **Role**: Explores LightGBM, Random Forest baselines, and domain-normalization experiments across network environments.
- **Documentation**: [models/lightgbm/README.md](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/lightgbm/README.md).

### 7. Ablation Research & Label Forensics ([models/xgb_study/](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgb_study/summary.md))
- **Role**: Explores 35-feature legacy XGBoost models, Leave-One-Dataset-Out (LODO) cross-validation, and label forensics/relabeling heuristics.
- **Key Finding**: Identified capture shortcut memorization caused by raw byte counters, leading directly to the design of the 21 universal behavioral features.
- **Documentation**: [models/xgb_study/summary.md](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgb_study/summary.md).

---

## Comparative Performance Summary Across Approaches

| Approach | Model Architecture | In-Dist Recall | In-Dist FPR | Unseen Zero-Day Recall | Enterprise Malware Recall | Primary Defense Takeaway |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Approach 1** | Logistic Regression (`models/base_logistic/`) | ~42.3% | > 15.0% | < 30.0% | < 10.0% | Linear boundaries fail on multi-modal flow distributions. |
| **Approach 2** | 35-feat XGBoost (`models/xgb_study/`) | ~79.6% | ~3.68% | ~84.1% | ~11.7% | Byte counters cause capture shortcut memorization. |
| **Approach 3** | PyTorch Autoencoder (`models/neural/`), 66-feat raw+scapy | 26.8% | 2.37% | 1.73% | ~0.01% | Reconstruction-error novelty fails to separate zero-day attacks; rejected as a standalone detector. |
| **Approach 4** | **Behavioral-21 Champion (`models/champion/`)** | **84.51%** | **2.58%** | **92.55%** | **99.50%** | **Optimal balance of ultra-low FPR and zero-day detection.** |

Approach 3 is the measured frozen matrix result (`models/neural/output/.../raw_scapy`, threshold `0.049171` = selection-benign 99th percentile, test AUROC 0.8481). The previous ~71.2% / ~8.45% / ~68.4% / ~45.0% figures were never produced by any run.

Every model family (XGBoost, autoencoder, residual MLP, transformer, champion, XGB+AE hybrid, LSTM) with full per-variant stats and protocol caveats is tabulated in [`reports/README.md`](../reports/README.md).

---

## Self-Contained Verification & Reproduction

The production champion in `models/champion/` contains self-contained verification tools:

```bash
# Verify against official test, diagnostic, and enterprise splits
python models/champion/verify_champion.py

# Stress test against external out-of-distribution benchmarks (InSDN, USB-IDS)
python models/champion/stress_test_champion.py

# Run the complete 150-test unified model test suite
pytest models/tests
```
