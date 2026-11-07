# Aegis: Autonomous Network Defense

Aegis is a final-year network-defense project. The MVP detects attacks from completed
network-flow records using a neural classifier and a separate benign-traffic autoencoder.
Live packet ingestion, temporal models, automated mitigation, DRL, and a telemetry
dashboard are future work.

## Current implementation

| Component | Status |
| --- | --- |
| Data preparation | Canonical schema, validation, resumable cleaning, split writing, family labels, and feature engineering |
| Real data | Eight datasets; 35,166,326 training rows, without a row cap |
| Training supplements | Separate augmentation and offline Scapy flow files |
| Logistic baseline | Saved results from four training configurations, with evaluation and reload helpers |
| Neural IDS | Raw-only MLP and benign-only autoencoder trained and evaluated, seed 42 |
| Generalization comparison | Reliability-aware logged features, an MLP, shared autoencoder, and XGBoost comparator trained; selected XGBoost scored on test and unseen |
| Unseen generalization study | GPU XGBoost feature/weight ablations, LODO, MLP and autoencoder comparisons with frozen test/unseen evaluation |
| Neural supplement experiments | Implemented options; not trained in the current run |
| Mitigation | Deferred; no current IDS-to-DRL integration |

The real pool includes CIC-IDS2017, CSE-CIC-IDS2018, UNSW-NB15 CIC version 2024,
UWF-ZeekData, DAPT2020, HIKARI-2021, ToN-IoT, and LITNET-2020. Original UNSW-NB15,
BoT-IoT, and CIC-DDoS2019 are excluded. See the [data guide](data/README.md) for counts,
split rules, and limitations.

## Setup

Run commands from the repository root in your Python environment:

```powershell
python -m pip install -r requirements.txt
```

This includes the data-processing and neural-model dependencies, including PyTorch. Use a
Jupyter-capable environment to open the notebooks. Copy `.env.example` to `.env` if you do
not already have a local configuration, then set `FYDP_DATA_ROOT` to your dataset
directory. Optional path overrides are documented in the data guide.

Parquet datasets, baseline outputs, and neural experiment artifacts and logs are ignored
by Git. Audit reports under neural `output/audit/` are not covered by those output rules;
inspect Git status before adding them. A fresh clone needs separately supplied artifacts
or a rebuild; committing the code does not share the trained models.

## Workflow and documentation

1. Follow the [data guide](data/README.md) for normalization, validation, cleaning, split
   writing, label merge, and training-only augmentation.
2. Use the [feature guide](data/preProcessing/feature_engineering/README.md) to fit
   preprocessing on real training rows and apply it unchanged elsewhere.
3. Use the [Scapy guide](data/scapy/README.md) for the optional synthetic supplement.
4. Open [the neural notebook](model/neural/ids.ipynb) and follow the
   [neural guide](model/neural/README.md) for training, evaluation, and inference.

The isolated generalization comparison is implemented in `model/neural/combined.py`. It
preserves the saved legacy model and selects a new classifier from validation only. Its
selected XGBoost is saved under `model/neural/output/generalization_combined/`. A separate
GPU study under `model/xgb_study/` explores feature sets, class weights,
leave-one-dataset-out, and MLP/autoencoder variants; see its
[summary](model/xgb_study/summary.md).

Existing feature Parquets and the trained neural export are available locally. The
intermediate `splits/` and `splits_labeled/` directories have been removed; they must be
regenerated only if rebuilding downstream features. Do not refit preprocessing to use the
existing model: its saved feature contract must match.

The saved [logistic baseline](model/base/README.md) retains its established evaluation and
inference helpers. Its comparison always uses the original feature files and verifies the
matching preprocessing hashes, even when a new neural experiment uses different scaling.
The original logistic training notebook is not included in this checkout.

## Evaluation boundaries

Validation selects checkpoints and thresholds; test and reserved unseen captures report
performance. The saved legacy MLP gets 93.65% F1 on test and 42.01% on unseen. The later
selected-XGBoost comparison gets 94.50% test F1 / 90.04% recall and 60.70% unseen F1 /
52.78% recall at 5.96% FPR. The final `model/xgb_study/` run reaches 95.23% test F1 /
91.37% recall and 62.07% unseen F1 / 54.71% recall at 6.08% FPR — only marginally above
the earlier XGBoost, not a fix.

The unseen gap is concentrated: CIC18 Wednesday-28 ranks at chance (AUROC ~.50) and
produces most false alarms; CIC17 DDoS is threshold-limited and CIC17 bot has weak low-FPR
separation. Model or hyperparameter changes did not resolve these. These results do not
establish reliable zero-day detection.

The autoencoder supplies an independent suspicious/unknown flag. That flag is neither a
confirmed attack nor an instruction to block traffic. Scapy patterns and interpolation are
training supplements and remain outside real evaluation partitions. See the neural guide
for the full metrics and known limitations.
