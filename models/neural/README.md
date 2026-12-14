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
| **MLP** | 66 -> 128 -> 2 residual blocks -> 1; LayerNorm, ReLU, dropout 0.1 | Supervised binary attack decision |
| **Autoencoder** | 66 -> 64 -> 16 -> 64 -> 66; ReLU hidden layers, linear output | Reconstruction-error novelty flag, trained on benign rows only |

The preprocessor supplies 30 scaled numeric features, 30 missingness indicators, and six protocol columns. Numeric model inputs are clipped to `[-10, 10]` during training and inference.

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

Measured on the frozen `data_repair_v5` splits with the bundled XGBoost classifier and the trained 66-feature autoencoder. The earlier 92%/93% MLP snapshot is not reproduced by the frozen matrix (see `docs/verification_report.md` §13.3).

### Autoencoder head (`raw+scapy`, threshold `0.049171`, selection benign 99th percentile)

| Partition | Rows | Precision | Recall | F1 | FPR | AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| In-Distribution Test | 2,858,816 | 68.63% | 26.80% | 38.55% | 2.37% | 0.8481 |
| Unseen Zero-Day Diagnostic | 3,683,624 | 79.10% | 1.73% | 3.39% | 2.93% | 0.7046 |
| External Enterprise | 49,515 | 2.90% | 0.01% | 0.02% | 1.09% | 0.1216 |

The standalone evaluable autoencoder bundle is `models/neural/output/autoencoder_raw_scapy/`: `novelty.pt`, a 66-feature contract with `evaluation_head=novelty`, and the preprocessor, with no classifier artifact. `load_detector` returns `classifier=None` for it, and `evaluate.py --score-head novelty` reproduced the test row above exactly on 2026-12-14.

### Dual head XGBoost + autoencoder (`hybrid_full`; behavioural-21 XGB threshold `1.206652`)

| Partition | Rows | Precision | Recall | F1 | FPR | AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| In-Distribution Test | 2,858,816 | 80.65% | 89.94% | 85.04% | 4.17% | 0.9740 |
| Unseen Zero-Day Diagnostic | 3,683,624 | 98.49% | 88.12% | 93.02% | 8.66% | 0.9494 |
| External Enterprise | 49,515 | 70.51% | 50.88% | 59.11% | 64.47% | 0.5168 |

### XGBoost classifier only (guardrail included)

| Partition | Rows | Precision | Recall | F1 | FPR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| In-Distribution Test | 2,858,816 | 89.67% | 83.30% | 86.36% | 1.85% |
| Unseen Zero-Day Diagnostic | 3,683,624 | 98.89% | 88.01% | 93.13% | 6.33% |
| External Enterprise | 49,515 | 70.83% | 50.87% | 59.21% | 63.47% |

External rows use the inverted author labels; non-attacker enterprise FPR is 5.51% for the autoencoder, 8.56% for `hybrid_full`, and 3.23% for classifier-only. `hybrid_conservative` matches classifier-only within 0.05 pp. The `residual_mlp` and `transformer` bundles are queued for retraining; their earlier headline numbers are not reproduced by the frozen matrix.

---

## Scoring with Exported Bundles

From the repository root, score a batch of features:

```python
import pyarrow.parquet as pq
from models.neural.pipeline.core.inference import load_detector, predict_features

detector = load_detector("models/neural/output/autoencoder_raw_scapy")
batch = next(pq.ParquetFile(
    "data/data_repair_v5/features/test.parquet"
).iter_batches(batch_size=4096))
predictions = predict_features(batch.to_pandas(), detector)

# Autoencoder-only contract: score with reconstruction error, not the zeroed attack_score.
anomaly = predictions["novelty_score"] >= detector["contract"]["novelty_threshold"]
```

For production flow scoring with the Behavioral-21 Champion, use [models/xgboost_final/inference.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/xgboost_final/inference.py).

---

## Verification & Tests

Run the unified model test suite covering neural architectures, contracts, streaming loaders, and inference:

```powershell
pytest models/tests
```
