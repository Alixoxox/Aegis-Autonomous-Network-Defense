# Neural Flow IDS (`models/neural/`)

This directory contains deep learning architectures, GPU acceleration runners, and benchmark evaluation engines for network intrusion detection across the 25.7M-row Aegis dataset.

The neural codebase is organized into dedicated, decoupled modules:

- **[architectures/](architectures/README.md)**: The focused **Neural Architecture Suite**, structured into 3 high-value tabular paradigm subpackages:
  - **`feedforward/`**: Deep `ResidualMLPClassifier` (ResNet style) and `SNNClassifier` (Self-Normalizing SELU), superseding vanilla MLP.
  - **`attention/`**: Feature Tokenizer Transformer (`TabularTransformerClassifier` / FT-Transformer).
  - **`anomaly/`**: Unsupervised bottleneck reconstruction detector (`BenignAutoencoder`).
  - **`factory.py`**: Dynamic instantiation factory, GPU hyperparameter presets, and backbone freezing utilities.
- **`train_gpu.py`**: High-performance RTX 3090 GPU execution and offline fine-tuning runner (supporting large-batch scaling, Automatic Mixed Precision FP16, and Class-Balanced Focal Loss).
- **`evaluate.py`**: Unified benchmark evaluation runner across all 3 canonical Aegis evaluation partitions (In-Distribution Test, Unseen Zero-Day Diagnostic, and External Clean Enterprise).
- **[pipeline/](pipeline/README.md)**: Modular streaming data ingestion (`core/data.py`), feature extraction (`universal_features.py`), model inference definitions (`inference.py`), and historical experiments (`experiments/`).
- **Backward-Compatibility Aliases**: Legacy imports `from models.neural.mlp import ...` and `from models.neural.autoencoder import ...` are automatically routed through `sys.modules` to `architectures.feedforward` and `architectures.anomaly`.

> **Tree Model Relocation**: Tree-based gradient boosting models (`tree_baseline.py` and `repaired_tree.py`) that originally resided under neural experiments have been relocated to the dedicated, standalone [models/xgboost_final/](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/README.md) package. `models/neural/pipeline/experiments/` is strictly reserved for pure neural network architectures and ablations.

---

## Status and Scope

- The saved development experiment is raw only, seed 42, using real-data splits and all training rows.
- The saved legacy run completed training, validation, test, unseen-test evaluation and model export under `output/main/`.
- The completed comparison under `output/generalization_combined/` uses `reliable_log_bytes` and selected XGBoost; its MLP candidate was also trained.
- The new CSV-only workflow is documented in [data/README.md](../../data/README.md) and keeps data preparation under `data/preProcessing/`.
- Packet-time detection, LSTM/Transformer models, DRL mitigation and a detector-to-response bridge are deferred.

---

## Setup

Run commands from the repository root in the Python environment:

```powershell
python -m pip install -r requirements.txt
```

The environment includes PyTorch 2.10+, psutil, XGBoost, and scikit-learn.

The established linear baseline helpers are located under [models/base_logistic/](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/base_logistic/README.md).

---

## Focused Preprocessing Repair (`log_bytes`)

`log_bytes` derives canonical numeric features first, then applies `log1p` to observed forward/backward byte counts, byte rate, total bytes, bytes per packet and forward/backward byte ratio before fitting streaming means and scaling. Missingness indicators and 65-feature order are preserved.

The repair addresses extreme-counter scaling. Preparation streams cleaned inputs through split rules and recreates model-local feature files without overwriting established feature outputs. A new autoencoder is fitted with the same transform.

---

## Combined Reliability and Model Comparison (`reliable_log_bytes`)

The `reliable_log_bytes` experiment replays the original ToN-IoT CSVs to attach recorded directional IP-byte evidence to cleaned rows. It marks contradictory payload-byte measurements missing, invalidates dependent byte rates and derived ratios, then applies six logged byte features.

Run the isolated comparison from the repository root:

```powershell
python -u -m models.neural.pipeline.experiments.combined --prepare-only
python -u -m models.neural.pipeline.experiments.combined
```

The first command prepares feature files. The second resumes full-row training in `output/generalization_combined/`: CPU XGBoost with external-memory histogram caching, a benign autoencoder, and the raw MLP at learning rate 0.0003.

---

## Models and Feature Contract

| Component | Architecture | Role |
| :--- | :--- | :--- |
| **MLP** | 65 -> 128 -> 64 -> 32 -> 1; LayerNorm, ReLU, dropout 0.1 | Supervised binary attack decision |
| **Autoencoder** | 65 -> 64 -> 16 -> 64 -> 65; ReLU hidden layers | Reconstruction-error novelty flag, trained on benign rows only |

The preprocessor supplies 30 scaled numeric features, 30 missingness indicators, and five protocol columns. Numeric model inputs are clipped to `[-10, 10]` during training and inference.

The MLP and autoencoder are trained independently. The autoencoder neither feeds embeddings into the MLP nor changes its binary predictions. `attack_score` is an uncalibrated logit; `novelty_score` is reconstruction MSE.

---

## Training and Resuming

### Standalone Tree Models

All tree model training and reproduction has been centralized in [models/xgboost_final/](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/README.md):

```powershell
# Train Stage B Behavioral-21 production champion
python -u -m models.xgboost_final.train --experiment-dir data/data_repair_v5 --feature-set behavioral_21 --num-rounds 800 --max-depth 7 --attack-mass-share 0.70 --output-dir models/champion

# Run CPU streaming tree baseline
python -u -m models.xgboost_final.tree_baseline --experiment-dir data/data_repair_v3 --output-dir models/neural/output/data_repair_v3/tree_repaired --num-rounds 300 --threads 4
```

### Pure Neural / `raw_only` CLI

For `raw_only` MLP/autoencoder experiments (`FEATURE_PROFILE = 'log_bytes'`, output under `output/repair_log_bytes/`):

```powershell
python -u -m models.neural.pipeline.experiments.raw_only --feature-profile log_bytes
```

This prepares repair inputs, trains or resumes both neural models, evaluates partitions, and exports the selected raw classifier with its novelty model.

| Setting | MLP | Autoencoder |
| :--- | :--- | :--- |
| Epoch ceiling | 100 | 50 |
| Early-stopping patience | 10 | 10 |
| Checkpoint criterion | Macro dataset attack recall at validation FPR budget | Lowest benign validation MSE |

---

## Evaluation Snapshot

Saved `output/main/comparison.csv` binary MLP metrics:

| Partition | Rows | Accuracy | Precision | Attack Recall | F1 | False-Positive Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 6,702,074 | 90.85% | 99.32% | 86.02% | 92.19% | 1.00% |
| Test | 6,702,720 | 92.78% | 99.37% | 88.55% | 93.65% | 0.84% |
| Unseen Test | 1,117,007 | 82.44% | 76.52% | 28.95% | 42.01% | 2.50% |

---

## Scoring with Exported Bundles

From the repository root, score a batch of features:

```python
import pyarrow.parquet as pq
from models.neural.pipeline.core.inference import load_detector, predict_features

detector = load_detector("models/neural/output/main/final_model")
batch = next(pq.ParquetFile(
    "data/preProcessing/outputs/general/features/test.parquet"
).iter_batches(batch_size=4096))
predictions = predict_features(batch.to_pandas(), detector)
```

For production flow scoring with the Behavioral-21 Champion, use [models/xgboost_final/inference.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/inference.py).

---

## Verification & Tests

Run the unified model test suite covering neural architectures, contracts, streaming loaders, and inference:

```powershell
pytest models/tests
```
