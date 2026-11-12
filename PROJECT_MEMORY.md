# Project memory

Working context for Aegis, kept so later sessions do not have to rediscover it.
This is orientation material, not a results report. Authoritative numbers live in
`model/xgb_study/summary.md` and `model/xgb_study/output/final_eval/results.csv`.

## What the project is

Aegis is an FYDP network-defense MVP. It detects attacks from **completed network-flow
records** (CSV/Parquet), using a neural classifier plus a separate benign-traffic
autoencoder. Live packet ingestion, temporal models, automated mitigation, DRL and a
telemetry dashboard are future work. The phase described here is the **flow-based IDS MVP**.

## Data

- Eight datasets, 35,166,326 training rows, no row cap: CIC-IDS2017, CSE-CIC-IDS2018,
  UNSW-NB15 (CIC 2024 version), UWF-ZeekData, DAPT2020, HIKARI-2021, ToN-IoT, LITNET-2020.
- Original UNSW-NB15, BoT-IoT and CIC-DDoS2019 are excluded.
- Data root is set with `FYDP_DATA_ROOT` (see `.env.example`).
- Raw CSVs/Parquet are **not committed**. A fresh clone needs separately supplied
  artifacts or a rebuild; committing code does not share trained models or data.
- Detailed counts, split rules and limitations: `data/README.md`.

## Pipeline stages (data preparation)

Order matters: normalise -> validate -> clean -> **split** -> label merge -> augment ->
**feature engineering**. Cleaning and feature engineering are separate stages, both under
"Data preparation".

| Stage | Entry point | Notes |
| --- | --- | --- |
| Cleaning | `data/preProcessing/4-cleaning.py`, `data/preProcessing/utils/cleaning.py` | Source-aware cleaning, nullable values, unit conversion, streaming resume; emits nullable 32-column Parquet. Removes exact raw duplicates **within** each source only. |
| Split | `data/preProcessing/` split stage | Row-grouped, **not** capture-grouped. |
| Label merge | label merge stage | Family labels for unseen-family experiments. |
| Augmentation | training-only | Scapy synthetic flows and interpolation; kept out of real evaluation partitions. |
| Feature engineering | `data/preProcessing/5-features.py`, `data/preProcessing/feature_engineering/` | Imputation, scaling, missing indicators, protocol encoding. Fit on real training rows only, then applied unchanged elsewhere. |

Cleaning explicitly does **not** merge distinct raw records with identical projected
features (`data/README.md`). So the CIC18 Wednesday near-twin label conflict was never a
cleaning bug; it is handled by the separate label-audit/relabel work (`label_audit`,
`relabel/`, `ambiguity.py`).

## Models

- Current champion: `model/neural/output/data_repair_v4/tree_behavioral_21/final_model/`
  (Stage B Behavioral-21 XGBoost, 70% attack / 30% benign gradient weighting, round 250 of 450,
  `coverage_v7` policy with audited ACI-IoT-2023, BCCC-CloudDDoS-2024, and USB-IDS-1;
  `optimal_flow_balanced = 1.7527`, test AUROC 0.9787, unseen AUROC 0.9883).
- Predecessor champion: `model/neural/output/data_repair_v3/tree_repaired/final_model/` (Stage A universal 13-feature XGBoost, round 700 of 900, `coverage_v6`).
- Legacy neural IDS: raw-only MLP + benign-only autoencoder, seed 42.
- Logistic baseline: saved results and inference helpers in `model/base/`.
- Generalization comparison: `model/neural/combined.py`; reliability-aware features, MLP,
  shared autoencoder, XGBoost comparator. Selected XGBoost in
  `model/neural/output/generalization_combined/`.
- Unseen study: `model/xgb_study/` (GPU XGBoost feature/weight ablations, LODO, MLP and
  autoencoder comparisons, frozen test/unseen evaluation). Final model is XGBoost,
  R+A+S, legacy `no_missing` (35 features), `scale_pos_weight` 0.76,
  `colsample_bytree` 0.5, no autoencoder, threshold from validation (pooled benign
  FPR <= 1%), seed 42.

## Evaluation design

- Validation selects checkpoints and thresholds; test and reserved unseen captures report.
- **Test** is in-distribution but row-grouped: validation and test share 100% of their
  source files, and 90.1% of training rows come from sources also in validation. Treat
  test numbers as optimistic.
- **Unseen** is the only capture-disjoint split: UWF Sum25-2, CIC17 Fri DDoS, CIC17 Fri
  Morning (bot), CIC18 Wednesday-28.
- LODO (leave-one-dataset-out) measures transfer; validation macro-F1 ~0.87 vs ~0.25 mean
  F1 on a new dataset.
- The unseen split has now been **used**. Further tuning needs a genuinely fresh holdout.

## Current results (final run)

| Split | P | R | F1 | FPR | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test | 99.42 | 91.37 | 95.23 | 0.80 | .9952 |
| Unseen | 71.71 | 54.71 | 62.07 | 6.08 | .8756 |

Goal was P and R >= 85-90% with FPR <= 1%; it was not met. Model/hyperparameter changes
barely move unseen metrics (all-run F1 61.1-62.8, recall 53.5-56.1, FPR 5.3-6.3). The
`rAS_no_missing` run has the best unseen F1 (62.84) but was not selected because selecting
on unseen would be leakage.

## Known issues (ranked)

1. **CIC18 Wednesday labels are self-contradictory in the source dataset.** Exact
   65-feature vectors appear under both labels (16,981 attack / 40,644 benign rows);
   86.5% of attack rows have a 6-decimal near-identical benign twin; `src_ip`/`dst_ip`
   are 100% null. Capture AUROC ~.50 and ~97% of unseen false alarms. Removing duplicates
   does not fix it (AUROC stays ~.49); this is label remediation or capture exclusion.
2. **CIC17 Friday is threshold-limited, not label-broken.** Bot 1/1,966 detected
   (AUROC .855); DDoS recall .638 despite AUROC .989.
3. **Dataset shift** overall (LODO).
4. **Test split is optimistic** (row-grouped, shared source files).
5. HIKARI-2021 test P/R/F1 ~44% with FPR 4.1% — weak but not the main unseen driver.

See `model/xgb_study/DIAGNOSIS.md` for the full diagnosis, caveats and what not to claim.

## Vocabulary (from `CONTEXT.md`)

Unseen attack family, unseen-network evaluation, false-positive rate (benign flows flagged /
all benign flows; a flow counts once), early intrusion detection, flow-based IDS MVP,
suspicious or unknown traffic.

## Repository / operations notes

- Repo: `Alixoxox/Aegis-Autonomous-Network-Defense`; Graphify repo id
  `e5c9da3c-9ba1-4fb5-ae90-74f77cf70163` (workspace `aegis-workspace`).
- AGENTS.md requires Graphify-first codebase exploration, with local files as fallback.
- Entire Git history is under the single identity `Alixoxox`; Git cannot attribute work
  to individual teammates, and no ownership notes exist in the repo.
- Outputs (Parquet, baseline outputs, neural artifacts/logs) are gitignored; audit reports
  under `model/neural/output/audit/` are not. Check `git status` before adding artifacts.
