# Data

This directory houses the raw, normalized, and finalized datasets used by **Aegis** for **Deep Reinforcement Learning (DRL)** model training, validation, and evaluation.

## Datasets

1. **CIC IDS2017 & CIC IDS2018**
   Standardized benchmark network intrusion datasets.

2. **UNSW NB15**
   Comprehensive network packet and flow level intrusion datasets.

3. **CAGE Challenge 2**
   Cyber autonomous machine learning challenge datasets.

4. **UWF Zeek**
   Connection oriented network telemetry and Zeek logs.

5. **Synthetic Traffic**
   Locally generated, mathematically interpolated, such as SMOTE, or adversarially perturbed traffic profiles used to address class imbalance and improve training diversity.

## Structure & Storage

> **Note:** Due to GitHub's 100 MB file size limit, raw, normalized, and processed datasets are stored locally and are not committed to the repository.

Raw and processed datasets are strictly isolated throughout the pipeline. Finalized ML ready datasets are stored **out of core** as heavily compressed, columnar **Parquet** files to reduce memory consumption and improve data throughput during model training.

## Local Path Setup

Install dependencies with `python -m pip install -r requirements.txt`.
Copy the repository's `.env.example` to `.env` if it does not already exist, then set:

```dotenv
FYDP_DATA_ROOT='C:/Materials/FYDP - Datasets'
```

Stages 1–4 share these settings through the repository-root `config.py`. Raw and normalized data default to `raw/` and `normalized-wo/` under this root. Stage 1 scans normalized data. Optional `FYDP_RAW_DIR`, `FYDP_NORMALIZED_DIR`, `FYDP_VALIDATION_OUTPUT_DIR`, and `FYDP_CLEANING_OUTPUT_DIR` overrides are shown in `.env.example`. Relative paths resolve from the repository root; existing environment variables take precedence over `.env`. The local `.env` is ignored by Git.

## Data Pipeline & Architecture

Run scripts as modules from the repository root so they can import `config.py`:

```powershell
python -m data.preProcessing.1-structure-Analysis
python -m data.preProcessing.2-nomalize
python -m data.preProcessing.3-validation
python -m data.preProcessing.4-cleaning
python -m data.scapy.utils.analysis
```

These are separate stage commands; run the stage you need. The Scapy notebook
locates the repository root in its first code cell before importing configuration.

Aegis follows a strict sequential pipeline that transforms heterogeneous network traffic logs into structured data streams suitable for GPU accelerated DRL environments.

```text
Raw CSVs
   ↓
Schema Normalization
   ↓
Data Validation
   ↓
Cleaning
   ↓
Feature Engineering
   ↓
Train / Validation / Test Split
   ↓
Training Data Augmentation
   ↓
Numerical Scaling
   ↓
ML Baseline
   ↓
DRL Environment
   ↓
PPO / DRL Agent
```

### 1. Raw CSVs

Ingest heterogeneous network datasets while preserving their original structures and source specific formats.

### 2. Schema Normalization

Automatically extract, map, and transform dataset specific fields into a unified [32 column canonical schema](./preProcessing/utils/README.md).

### 3. Data Validation

[`3-validation.py`](./preProcessing/3-validation.py) checks normalized CSVs for schema, missing values, invalid types, ranges, and label issues.

```powershell
python -m pip install -r requirements.txt
python -m data.preProcessing.3-validation
```

Input defaults to the configured normalized directory. CSV and Markdown reports default to `data/preProcessing/reports/validation/`. Configure paths in `.env`; command-line path options have been removed. Timestamp validation uses the editable `DATE_ORDER = "day-first"` constant in the script.

### 4. Cleaning

Run `python -m data.preProcessing.4-cleaning` to recover raw source fields, remove empty/header records and confirmed duplicates, standardize units and labels, and combine all 32 columns into one nullable DataFrame. The final Parquet dataset and CSV/Markdown reports go to `data/preProcessing/outputs/cleaning/`.

Use `data.preProcessing.utils.cleaning.load_clean_dataframe()` in Python, or reload the result with `pd.read_parquet(path, dtype_backend="pyarrow")` to preserve compact storage. Binary labels are `0` (benign), `1` (attack), or missing (unknown). Attack categories preserve source taxonomies; multiple tactics/techniques use semicolons. Missing values are recovered or derived where supported. Statistical imputation, splitting, encoding, and scaling are deferred; fit them on training data only. The report includes notes for supervised models and DRL preparation.

### 5. Feature Engineering

Person 1's reusable profiling, training-only fitting, and batch transformation
commands are documented in
[feature_engineering/README.md](./preProcessing/feature_engineering/README.md).
Run `python data/preProcessing/5-features.py --help` from the repository root.

Derive meaningful statistical and temporal features from network traffic, including:

1. Flow inter arrival times
2. Payload statistics
3. Traffic volume characteristics
4. Connection level statistics
5. Other features relevant to network attack detection

### 6. Train / Validation / Test Split

Split by capture/source and time where possible. Keep related captures, including original UNSW-NB15 and its CIC re-extraction, in the same partition to prevent leakage.

#### Current uncapped real-data split

Use the completed base master plus DAPT2020, HIKARI-2021, ToN-IoT and LITNET-2020
Parquets. CIC-DDoS2019 and BoT-IoT remain excluded. No cleaning rerun is needed.
There is no training-row cap, class quota or downsampling.

```powershell
python data/preProcessing/6-split-write.py --profile general-full --stage split
```

Outputs go to `data/preProcessing/outputs/general-full/`. Rerun the same command
after an interruption to reuse completed batch checkpoints. The old `general-v1`
profile flag is a compatibility alias for this uncapped workflow; the superseded
5-million-row pilot is no longer the active experiment dataset.

| Partition | Rows | Benign | Attack | Unknown |
| --- | ---: | ---: | ---: | ---: |
| Real training | 34,723,385 | 8,881,115 | 25,842,270 | 0 |
| Validation | 7,542,463 | 5,857,428 | 1,685,035 | 0 |
| Test | 7,913,358 | 7,024,143 | 889,215 | 0 |
| Quarantine | 11,847 | 0 | 0 | 11,847 |

The full collection is roughly 57% attack / 43% benign. The training partition is
74.4% attack because whole CIC2017, CIC UNSW 2024 and UWF sources are held out for
testing. CIC2018's 20 February and 1 March captures and the four new datasets form
training; its other eight captures form validation. All original cleaned rows
are accounted for across these partitions.

Current execution is **split only**. Scapy, augmentation and feature processing
are deferred. Keep the original full Scapy dataset under the configured
`SCAPY_OUTPUT_DIR`; do not replace it with the small exfiltration pilot.
`split_counts.csv` and `split_summary.md` report completed output counts.
Source/family/provenance annotations are metadata, not predictive inputs.

#### Restored normalization, validation and cleaning commands

Stages 2 and 4 retain the established workflow and recognize the six new download
folders explicitly. Their original new-dataset code was recovered from retained
Git objects after the restore. Stage 3 additionally supports bounded validation:

```powershell
python data/preProcessing/2-nomalize.py --input-dir "NEW_RAW_FOLDER" --output-dir "NEW_NORMALIZED_FOLDER"
python data/preProcessing/3-validation.py --input-dir "NEW_NORMALIZED_FOLDER" --output-dir "REPORT_FOLDER" --streaming
python data/preProcessing/4-cleaning.py --input-dir "NEW_NORMALIZED_DATASET_FOLDER" --raw-dir "MATCHING_RAW_DATASET_FOLDER" --output-dir "NEW_CLEANING_OUTPUT" --streaming --resume
```

Use these only when rebuilding a dataset; the general-v1 preparation reuses the
existing cleaned Parquets. New normalization refuses to overwrite completed
outputs. Streaming cleaning requires matching raw records for exact deduplication
and publishes a final Parquet only after completed source parts are merged.

### 7. Training Data Augmentation

First measure class imbalance and establish a baseline. Compare class weighting or training-only undersampling with carefully constrained augmentation. Fit or generate augmented examples using training data only; never augment validation or test data. Preserve valid relationships between network features and labels. For DRL, keep episode boundaries and temporal order intact rather than treating sequential traffic as independent rows.

### 8. Numerical Scaling

Standardize numerical features using parameters fitted **exclusively on the training set**, ensuring that validation and test data simulate unseen real world inference data.

### 9. ML Baseline

Establish baseline detection performance using traditional supervised machine learning architectures before introducing the reinforcement learning agent.

### 10. DRL Environment

Define the reinforcement learning environment, including:

1. **State Space**
   Network telemetry and engineered features.

2. **Action Space**
   Available defensive actions.

3. **Reward Function**
   Rewards for successful mitigation and penalties for attacks, disruption, or undesirable actions.

### 11. PPO / DRL Agent

Train the final **Proximal Policy Optimization (PPO)** agent using the finalized, ML ready Parquet datasets within the Aegis reinforcement learning environment.
