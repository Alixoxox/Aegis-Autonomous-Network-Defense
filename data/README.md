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

## Data Pipeline & Architecture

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

Automatically extract, map, and transform dataset specific fields into a unified [32 column canonical schema](./pre-processing/utils/README.md).

### 3. Data Validation

[`3-validation.py`](./pre-processing/3-validation.py) checks normalized CSVs for schema, missing values, invalid types, ranges, and label issues.

```powershell
python -m pip install -r data/pre-processing/requirements.txt
python data/pre-processing/3-validation.py
```

Default input: `C:\Materials\FYDP - Datasets\normalized-wo`. CSV and Markdown reports are saved to `data/pre-processing/reports/validation/`. Override paths with `--input-dir` and `--output-dir`.

### 4. Cleaning

Remove duplicate records and safely handle `NaN`, `inf`, and invalid values across potentially millions of records.

### 5. Feature Engineering

Derive meaningful statistical and temporal features from network traffic, including:

1. Flow inter arrival times
2. Payload statistics
3. Traffic volume characteristics
4. Connection level statistics
5. Other features relevant to network attack detection

### 6. Train / Validation / Test Split

Perform a global dataset split into training, validation, and test partitions while maintaining strict test set isolation to prevent data leakage.

### 7. Numerical Scaling

Standardize numerical features using parameters fitted **exclusively on the training set**, ensuring that validation and test data simulate unseen real world inference data.

### 8. ML Baseline

Establish baseline detection performance using traditional supervised machine learning architectures before introducing the reinforcement learning agent.

### 9. DRL Environment

Define the reinforcement learning environment, including:

1. **State Space**
   Network telemetry and engineered features.

2. **Action Space**
   Available defensive actions.

3. **Reward Function**
   Rewards for successful mitigation and penalties for attacks, disruption, or undesirable actions.

### 10. PPO / DRL Agent

Train the final **Proximal Policy Optimization (PPO)** agent using the finalized, ML ready Parquet datasets within the Aegis reinforcement learning environment.
