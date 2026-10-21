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

#### Combined pool using the established workflow

Stages 5-8 use commit `b091f3b0423efe8712299219b2555dfb1bf581e5` as their
base. The shared input/split helper is `utils/dataset_pool.py`: it reads the
base master plus DAPT2020, HIKARI-2021, ToN-IoT and LITNET-2020 in bounded
batches, reconciles their canonical column types, and keeps planning and writing
on the same split rules. No new merged input copy
is needed. CIC-DDoS2019, BoT-IoT and Scapy remain excluded; there is no row cap.

```powershell
python data/preProcessing/5-split-planning.py
python data/preProcessing/6-split-write.py
python data/preProcessing/7-label-merge.py
python data/preProcessing/8-augment-train.py
python data/preProcessing/5-features.py fit --train data/preProcessing/outputs/general/splits_labeled/train.parquet --artifact data/preProcessing/outputs/general/features/preprocessor.joblib --streaming
```

Use `5-features.py transform --input INPUT --artifact ARTIFACT --output OUTPUT`
for train, validation, test, unseen_test and train_augmented separately. All
reuse the preprocessor fitted only on real training rows. Use the manifest's
ordered `model_features` as predictors and retain other columns as metadata.

Outputs are under `data/preProcessing/outputs/general/`:

- `split_plan/`: counts from the same block/override rules used by the split
  writer, including `category_split_counts.csv` for attack coverage by source.
- `splits/`: train, validation, test, unseen_test and unknown Parquets, with actual
  counts in `split_counts.csv`.
- `splits_labeled/`: the same splits with attack families; training augmentation
  is a separate `train_augmented.parquet` and `augmentation_report.csv`.
- `features/`: fitted preprocessor, its feature manifest and transformed splits.

The original datasets retain their source-order split: 40 blocks, source-specific
CRC32 offsets, 1% boundary gaps, UNSW-in-training override and four reserved
unseen capture names. The four new datasets apply the same pattern within each
`(source_dataset, attack_category, label)` group in stored row order. This avoids
putting an entire class-sorted attack category into only one partition. Labels
are used for partition stratification and retained as metadata, never predictors.
Additional verified whole-source holdouts can be supplied through
`FYDP_UNSEEN_SOURCES` as semicolon-separated exact `source_dataset` values;
unmatched selectors are rejected. New-dataset files are not automatically
treated as independent captures: HIKARI has one source file, ToN exports are
numbered chunks, and LITNET files each represent an attack category.
Boundary gap rows are excluded and counted in the split report. Exact overall
ratios can differ from 70/15/15 because of the original overrides. Blocks follow
stored row order; chronological/session independence is not established by
this pattern alone. The augmentation policy remains MIN_N=30, CAP=5000,
MULT=20; that cap applies only to sparse-family augmentation, not real training.
Within-category blocks still do not prove event/session independence, especially
when timestamps or capture provenance are missing. Very small categories can
remain absent from a partition; inspect the coverage report. Completed outputs
are not overwritten. Normalization and cleaning are unchanged.
The abandoned custom profile outputs and helpers have been removed.

#### Restored normalization, validation and cleaning commands

Stages 2 and 4 retain the established workflow and recognize the six new download
folders explicitly. Their original new-dataset code was recovered from retained
Git objects after the restore. Stage 3 additionally supports bounded validation:

```powershell
python data/preProcessing/2-nomalize.py --input-dir "NEW_RAW_FOLDER" --output-dir "NEW_NORMALIZED_FOLDER"
python data/preProcessing/3-validation.py --input-dir "NEW_NORMALIZED_FOLDER" --output-dir "REPORT_FOLDER" --streaming
python data/preProcessing/4-cleaning.py --input-dir "NEW_NORMALIZED_DATASET_FOLDER" --raw-dir "MATCHING_RAW_DATASET_FOLDER" --output-dir "NEW_CLEANING_OUTPUT" --streaming --resume
```

Use these only when rebuilding a dataset; this workflow reuses the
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
