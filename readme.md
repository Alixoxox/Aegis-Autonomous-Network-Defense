# Aegis: Autonomous Network Defense

Aegis is a final-year network-defense project. The current MVP detects attacks
from completed network-flow records using a neural classifier and a separate
benign-traffic autoencoder. Live packet ingestion, temporal models, automated
mitigation, DRL, and a telemetry dashboard are future work.

## Current implementation

| Component | Status |
| --- | --- |
| Data preparation | Canonical schema, validation, resumable cleaning, split writing, family labels, and feature engineering |
| Real data | Eight datasets; 35,166,326 training rows, without a row cap |
| Training supplements | Separate augmentation and offline Scapy flow files |
| Logistic baseline | Saved results from four training configurations; source helpers are currently missing |
| Neural IDS | Raw-only MLP and benign-only autoencoder trained and evaluated, seed 42 |
| Neural supplement experiments | Implemented options; not trained in the current run |
| Mitigation | Deferred; no current IDS-to-DRL integration |

The real pool includes CIC-IDS2017, CSE-CIC-IDS2018, UNSW-NB15 CIC version 2024,
UWF-ZeekData, DAPT2020, HIKARI-2021, ToN-IoT, and LITNET-2020. Original UNSW-NB15,
BoT-IoT, and CIC-DDoS2019 are excluded. See the [data guide](data/README.md)
for counts, split rules, and limitations.

## Setup

Run commands from the repository root in your Python environment:

```powershell
python -m pip install -r model/neural/requirements.txt
```

This includes the root data-processing dependencies and PyTorch. Use a
Jupyter-capable environment to open the notebooks. Copy `.env.example` to `.env`
if you do not already have a local configuration, then set `FYDP_DATA_ROOT` to
your dataset directory. Optional path overrides are documented in the data guide.

Parquet datasets, baseline outputs, and neural `output/main/` artifacts and logs
are ignored by Git. Audit reports under neural `output/audit/` are not covered
by those output rules; inspect Git status before adding them.
A fresh clone needs separately supplied artifacts or a rebuild; committing the
code does not share the trained models.

## Workflow and documentation

1. Follow the [data guide](data/README.md) for normalization, validation, cleaning,
   split writing, label merge, and training-only augmentation.
2. Use the [feature guide](data/preProcessing/feature_engineering/README.md) to
   fit preprocessing on real training rows and apply it unchanged elsewhere.
3. Use the [Scapy guide](data/scapy/README.md) for the optional synthetic supplement.
4. Open [the neural notebook](model/neural/ids.ipynb) and follow the
   [neural guide](model/neural/README.md) for training, evaluation, and inference.

Existing feature Parquets and the trained neural export are available locally.
The intermediate `splits/` and `splits_labeled/` directories have been removed;
they must be regenerated only if rebuilding downstream features. Do not refit
preprocessing to use the existing model: its saved feature contract must match.

**Current rerun dependency:** the saved [logistic baseline](model/base/README.md)
remains, but `model/base/evaluation.py` and `model/base/inference.py` are absent.
Neural evaluation and finalization import these helpers, so those stages require
the matching source files to be restored. Loading the existing neural export
through `model.neural.inference` does not require them.

## Evaluation boundaries

Validation selects checkpoints and thresholds; test and reserved unseen captures
report performance. The current MLP achieves 93.65% F1 on ordinary test data and
42.01% F1 on unseen captures. These results show a substantial generalization gap;
they do not establish reliable zero-day detection.

The autoencoder supplies an independent suspicious/unknown flag. That flag is
neither a confirmed attack nor an instruction to block traffic. Scapy patterns
and interpolation are training supplements and remain outside real evaluation
partitions. See the neural guide for the full metrics and known limitations.
