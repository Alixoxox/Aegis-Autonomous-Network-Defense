# Project memory

Working context for Aegis, kept so later sessions do not have to rediscover it.
This is orientation material, not a results report. Authoritative numbers live in
`models/xgb_study/summary.md` and `models/xgb_study/output/final_eval/results.csv`.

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

- Current champion: `models/champion/`
  (Stage B Behavioral-21 XGBoost, 800 rounds, 4.18 MB standalone production release bundle, empirical peak selection score 1.2454, 70% attack / 30% benign gradient weighting, 21 universal features with true missingness and rate clamping; primary threshold `0.3836` + multi-environment guardrail with duration and port-445 gating, test recall 84.51% / precision 86.35% / F1 85.42% / FPR 2.58% / AUROC 0.9747, unseen zero-day diagnostic recall 92.55% / precision 98.21% / F1 95.29% / AUROC 0.9540; external PDMFC clean background FPR 4.67% / precision 97.95%; commercial enterprise recall: 99.5% Malware, 100% Fortinet, 99.6% Splunk, 99.9% UNSW, 100% HIKARI). Includes self-contained `verify_champion.py` and `stress_test_champion.py` (exposed as console scripts `aegis-verify` and `aegis-stress`).
- Clean separation of neural and xgboost_final:
  - **Production XGBoost Engine (`models/xgboost_final/`):** Pure Python package completely free of PyTorch runtime dependencies. Implements 21 universal behavioral features (`features.py`), native C++ margin inference (`tree_utils.py`), multi-environment inference guardrails (`guardrails.py`), and high-performance streaming training (`train.py`, `inference.py`).
  - **Deep Learning Research & Autoencoder IDS (`models/neural/`):** Preserved as Defense Pillar 3 for thesis/defense (`architectures/`, `train_gpu.py`, `evaluate.py`, and `pipeline/`). Contains PyTorch-based residual MLP classifiers, tabular transformers, self-normalizing neural nets, and unsupervised novelty autoencoders for benign anomaly detection. Strictly isolated from production tree deployment.
- Master defense guide: `models/README.md` and `models/MODELS.md` (detailed thesis/defense roadmap mapping all 5 approaches: `base_logistic/`, `xgb_study/`, `neural/`, `lightgbm/`, and `champion/`).
- Unified test suite: `models/tests/` (150 unit and regression tests spanning all models; 280 tests project-wide across models, data, feature engineering, and scapy).
- Data repository: `data/data_repair_v5/` (canonical splits and 21-feature parquets for training, selection, calibration, test, and unseen diagnostic).
- Scratch directory: `scratch/` eliminated completely; all reproduction scripts live inside `models/champion/`.
- Purged obsolete runs & large scratch files: `data_repair_v2`, `data_repair_v3`, `data_repair_v4`, and `safe_champion_v4_pre_enterprise` purged (reclaiming ~9.8 GB total disk space). Model release bundle decoupled from experimental autoencoder and live packet engine.
- Classical Logistic baseline (preserved for defense): `models/base_logistic/` (linear classification baseline).
- Unseen feature ablation study (preserved for defense): `models/xgb_study/` (GPU XGBoost feature/weight ablations, LODO, MLP and autoencoder comparisons).
- LightGBM & Domain Normalization (preserved for defense): `models/lightgbm/` (group-mate benchmarks and ablation results).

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

1. **CIC17 Friday PortScan & DDoS volume imbalance:** Together they make up 62% of test attack flows (286,957 flows). While the model separates them cleanly (AUROC 0.9653 on PortScan, 0.9821 on DDoS), their raw scores land between -0.5 and +1.0; they require a balanced threshold (+0.384) to avoid low recall.
2. **CIC17 PortScan missing flags in original CSV:** 2017 CICFlowMeter recorded 0 for SYN and RST flags on Friday-PortScan. The tree detects them via destination port patterns and packet timing, but single flows score near -0.42.
3. **PDMFC ground-truth inversion defect:** Dataset author defaulted non-web flows to label 0. Attacker host `192.168.61.51` executed thousands of Nmap SYN sweeps correctly flagged by Aegis as attacks, causing an artificial inverted AUROC (0.1730). When attacker IP is properly attributed, AUROC jumps to 0.7005.
4. **UWF-Sum25-2 credential theft (zero flow signal):** Attackers used legitimate credentials at normal user packet rates. Attack and benign flows both score -1.18 to -1.20 (AUROC 0.4200); pure flow headers carry no discriminative signal without payload inspection.
5. **Windows SMB false positive collision:** WannaCry SMB propagation signatures share RST flags with benign Windows file sharing. Balanced threshold (+0.384) keeps test FPR at 1.80%.
6. **Autoencoder underfitting (5 epochs):** Deferred to separate phase. The 5-epoch baseline was under-trained; 30-epoch prototype showed 1,000x loss reduction and AUROC jump to 0.8634.

See `models/xgb_study/DIAGNOSIS.md` for the full diagnosis, caveats and what not to claim.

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
  under `models/neural/output/audit/` are not. Check `git status` before adding artifacts.
