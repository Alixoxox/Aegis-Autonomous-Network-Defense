# Aegis Neural Pipeline & Data Repair Architecture (`models/neural/pipeline/`)

This package contains the data engineering, neural architectures, data repair algorithms, and pure neural research experiments developed during the Aegis IDS project.

---

## Directory Organization

```
models/neural/pipeline/
├── core/                  # Active Data, Features & Neural Infrastructure
│   ├── data.py                # Batch streaming, parquet loading, split management
│   ├── inference.py           # PyTorch MLP / Autoencoder architectures & scoring
│   ├── universal_features.py  # Universal feature schema & true missingness masking
│   ├── reporting.py           # Evaluation metrics & threshold operating points
│   ├── host_tracker.py        # Sliding-window host tracking
│   └── training.py            # PyTorch training loops, Focal Loss, AdamW
│
├── data_repair/           # Controlled Data Repair & Audit Engine
│   ├── data_repair.py         # Core dataset repair synthesis engine
│   ├── counter_evidence.py    # Contradictory-label census scanner
│   ├── repair_inputs.py       # Canonical schema & batch preparation
│   ├── repair_selection.py    # Selection gate evaluating candidate repairs
│   └── repair_diagnosis.py    # Diagnostic false positive audits
│
└── experiments/           # Pure Neural Ablations & Historical Experiments
    ├── baseline.py            # Frozen logistic vs neural comparison
    ├── combined.py            # Hybrid MLP + AE alerting study
    └── raw_only.py            # Raw neural ablation training (historical research)
```

> **Tree Model Relocation Note**: Earlier tree-based models (`tree_baseline.py` and `repaired_tree.py`) that originally resided here have been relocated to the dedicated [models/xgboost_final/](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/README.md) package. As a result, `models/neural/pipeline/experiments/` now contains **exclusively pure neural ablations** (`baseline.py`, `combined.py`, `raw_only.py`).

---

## Component Roles & Status

| Subpackage | File | Status | Description |
| :--- | :--- | :--- | :--- |
| **`core/`** | [data.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/core/data.py) | Active | Streaming Parquet ingestion, validation datasets, and sample weighting |
| **`core/`** | [inference.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/core/inference.py) | Active | `ResidualMLPClassifier` and `BenignAutoencoder` PyTorch model definitions & scoring |
| **`core/`** | [universal_features.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/core/universal_features.py) | Active | Universal behavioral feature schemas, true missingness indicators |
| **`core/`** | [reporting.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/core/reporting.py) | Active | Comprehensive evaluation metrics, AUROC, log-loss, FPR thresholding |
| **`core/`** | [host_tracker.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/core/host_tracker.py) | Active | Host-level window tracker for live multi-flow contextual tracking |
| **`core/`** | [training.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/core/training.py) | Active | PyTorch training loops, Focal Loss, AdamW optimizer, learning rate schedulers |
| **`data_repair/`** | [data_repair.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/data_repair/data_repair.py) | Reference | Dataset repair workflow that synthesized `data_repair_v1` through `v5` |
| **`data_repair/`** | [counter_evidence.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/data_repair/counter_evidence.py) | Reference | Multi-dataset census resolving contradictory and flipped flow labels |
| **`data_repair/`** | [repair_inputs.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/data_repair/repair_inputs.py) | Reference | Deterministic parquet batching and schema normalization |
| **`data_repair/`** | [repair_selection.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/data_repair/repair_selection.py) | Reference | Pilot gate and validation constraints for repair verification |
| **`data_repair/`** | [repair_diagnosis.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/data_repair/repair_diagnosis.py) | Reference | Per-capture and pooled false-positive audit tooling |
| **`experiments/`** | [baseline.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/experiments/baseline.py) | Historical | Pure neural baseline vs logistic detector comparison |
| **`experiments/`** | [combined.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/experiments/combined.py) | Historical | Pure neural hybrid MLP + Autoencoder experiment |
| **`experiments/`** | [raw_only.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/neural/pipeline/experiments/raw_only.py) | Historical | Raw neural ablation experiment on un-repaired flow features |

---

## Backward Compatibility & Aliasing

The root packages `models/neural/__init__.py` and `models/neural/pipeline/__init__.py` automatically register all submodules into `sys.modules`. Legacy imports such as:
- `from model.neural import data`
- `from models.neural.pipeline.data import prepare`
- `from models.neural.pipeline.core import data`

resolve seamlessly to their organized locations.
