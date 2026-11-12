# Aegis: Autonomous Network Defense

Aegis is a final-year network-defense project. The MVP detects attacks from completed
network-flow records using a neural classifier and a separate benign-traffic autoencoder.
Live packet ingestion, temporal models, automated mitigation, DRL, and a telemetry
dashboard are future work.

## Current implementation

| Component | Status |
| --- | --- |
| Data preparation | Canonical schema, validation, resumable cleaning, split writing, family labels, and feature engineering |
| Real data | Eight datasets (`data_repair_v2` curated corpus: `50.11M` retained rows across 7 training/eval sources + excluded LITNET); opt-in `coverage_v5` split policy quarantines broken CIC-2018 & UWF-HostData25 captures |
| Repaired Universal Champion | Behavioral-21 streaming XGBoost (`model/neural/repaired_tree.py`, `model/neural/output/data_repair_v4/tree_behavioral_21/final_model/`) with `optimal_flow_balanced` (`1.7527`), 70/30 attack weighting, and calibrated novelty AE |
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
4. Follow the [neural guide](model/neural/README.md) and [model registry](model/MODELS.md)
   for repaired streaming XGBoost training (`model/neural/repaired_tree.py`), evaluation,
   and inference (`predict_flows()` / `predict_features()`).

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

Under `coverage_v6` (`data_repair_v3`), validation (`selection` / `calibration`) chooses checkpoints and thresholds, `test` (`2.70M` rows) evaluates held-out captures of **trained attack families**, `unseen_test` (`diagnostic`, `2.87M` ToN-filtered / `3.68M` raw) evaluates **never-trained attack families** (`ToN Apr 27-29` `password`/`xss`/`backdoor`/`ransomware`/`mitm` + `CIC-2017 Infilteration`, zero attack-family overlap with `train`/`val`/`test`), and `external_test` (`PDMFC`, `49.5k`) evaluates an independent enterprise network:

- **Latest repaired champion (`data_repair_v3/tree_repaired`, early-stopped peak round `700` of `900`, `UNIVERSAL_NO_BYTES_FEATURES`):**
  At `@optimal_balanced` (`1.4071`), achieves **`93.81%` F1 / `88.87%` recall at `3.95%` FPR (`0.9821` AUROC)** on never-trained `unseen_test` families (`94.1%` F1 / `0.56%` FPR on unseen `ToN-IoT`), **`62.93%` F1 / `46.60%` recall at `4.55%` FPR** (`0.8567` AUROC) on external `PDMFC`, and **`37.91%` F1 / `24.65%` recall at `0.90%` FPR (`0.9625` AUROC)** on trained-family `test`. At `@default_p05` (`0.0000`), F1 rises to **`97.32%` unseen (`96.04%` recall, `8.66%` FPR)**, **`81.81%` `PDMFC` (`74.06%` recall)**, **`74.71%` `val_selection` (`1.53%` FPR)**, and **`53.96%` `test` (`1.56%` FPR)**; `@macro_weighted_1pct_fpr` (`2.4054`) tightens FPR to **`0.44%` `test`**, **`1.14%` unseen** (`85.80%` F1), and **`1.81%` `PDMFC`**. See [model/MODELS.md](model/MODELS.md) for full tables.
- **Earlier pre-repair baselines:** The saved legacy MLP gets `93.65%` F1 on test and
  `42.01%` on unseen. The later selected-XGBoost comparison gets `94.50%` test F1 / `90.04%`
  recall and `60.70%` unseen F1 / `52.78%` recall at `5.96%` FPR. The `model/xgb_study/` GPU
  run reaches `95.23%` test F1 / `91.37%` recall and `62.07%` unseen F1 / `54.71%` recall at
  `6.08%` FPR.

Known corrupted/mixed captures (`CIC-2018 16-02/21-02/28-02/01-03`, `UWF-HostData25`, `ToN Apr 26`, and `DAPT2020 friday`) are quarantined out of development and evaluation in `coverage_v6`. Even after quarantining `CIC-2018 Friday-16-02` (`AUC = 0.2314`, improving `val_calibration` AUROC to `0.9010`), `UWF-ZeekDataFall24-2` (`0.5015` AUROC, `46.77%` benign FPR at `0.0`) still pulls global calibration cutoffs up to `+1.4071`, depressing `test` recall (`CIC-2017 PortScan`, `DAPT2020`). These results do not establish zero-day detection across arbitrary networks without per-target benign calibration.

The autoencoder supplies an independent suspicious/unknown flag. That flag is neither a
confirmed attack nor an instruction to block traffic. Scapy patterns and interpolation are
training supplements and remain outside real evaluation partitions. See the neural guide
for the full metrics and known limitations.
