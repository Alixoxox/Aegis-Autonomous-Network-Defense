# Data

This directory houses the raw, normalized, cleaned, split, augmented, and feature-ready data used by **Aegis** for supervised baselines and **Deep Reinforcement Learning (DRL)** experiments.

## Datasets

The current real-data pool combines the legacy cleaned master with four newer network-flow datasets:

1. **Legacy master**
   CIC-IDS2017, CIC-IDS2018, the UWF Zeek captures, and the UNSW-NB15 CIC re-extraction.

2. **DAPT2020**
   Capture-level reconnaissance, foothold, lateral-movement, and exfiltration activity.

3. **HIKARI-2021**
   Encrypted-traffic export containing probing, brute-force, XML brute-force, and cryptominer categories.

4. **ToN-IoT**
   A large network-flow export covering scanning, denial of service, injection, backdoor, password, man-in-the-middle, ransomware, and related categories.

5. **LITNET-2020**
   Attack-only flow exports covering HTTP, TCP, UDP, ICMP, SMTP, fragmentation, LAND, and named-worm categories.

The current split contains 50,191,053 rows from 72 source export names. The real training partition has 35,166,326 rows; validation has 6,702,074; test has 6,702,720; the reserved unseen-test partition has 1,117,007; 11,847 rows have unknown labels; and 491,079 boundary-gap rows are counted but not written. These values describe the present output files and will change if the inputs or split policy change.

Synthetic data is kept separate from the real pool:

- **Training-only interpolation**
  Generated additions for sparse attack families, written as a separate training supplement.

- **Scapy scenario traffic**
  Offline-generated flow patterns and context derived from observable traffic, written under the Scapy output directory with explicit provenance.

CIC-DDoS2019, BoT-IoT, and the original UNSW-NB15 export are excluded from the current combined pool. DoHBrw is outside the current Scapy coverage review.

## Structure and Storage

Raw and normalized datasets are stored outside Git because of their size. Cleaned, split, augmented, and transformed Parquet datasets are also not committed. Summaries, manifests, split-plan reports, and validation reports may be committed where useful. Parquet remains the storage format for ML-ready data because it is compressed, columnar, and can be read in bounded batches without loading an entire dataset into memory.

The main generated locations are:

- `data/preProcessing/outputs/cleaning/cleaned.parquet` for the legacy cleaned master.
- `data/preProcessing/outputs/cleaning-new/<dataset>/<dataset>.parquet` for the four newer cleaned datasets.
- `data/preProcessing/outputs/general/split_plan/` for split audits, source assignments, category coverage, and summary reports.
- `data/preProcessing/outputs/general/splits/` for the unlabeled written partitions.
- `data/preProcessing/outputs/general/splits_labeled/` for partitions with attack families and the separate augmented training file.
- `data/preProcessing/outputs/general/features/` for the fitted preprocessor, its JSON manifest, and transformed partitions.
- `data/scapy/output/` for offline scenario runs, manifests, and synthetic Parquet output.

## Local Path Setup

The repository reads dataset locations from the repository-root `.env` file through `config.py`. The required setting is the dataset root, `FYDP_DATA_ROOT`. The example file currently documents that root only.

`config.py` also recognizes optional overrides for the raw directory, normalized directory, validation output, cleaning output, and Scapy output: `FYDP_RAW_DIR`, `FYDP_NORMALIZED_DIR`, `FYDP_VALIDATION_OUTPUT_DIR`, `FYDP_CLEANING_OUTPUT_DIR`, and `FYDP_SCAPY_OUTPUT_DIR`. Raw and normalized data default to `raw/` and `normalized-wo/` under the configured data root. Validation and cleaning reports default to their respective folders under `data/preProcessing/`.

Relative paths resolve from the repository root. Existing environment variables take precedence over values in `.env`, and the local `.env` is ignored by Git. Python dependencies are listed in `requirements.txt`.

Stages 1 through 4 and the split and Scapy tooling read their paths through `config.py`. The feature-engineering command takes explicit input, artifact, and output paths instead of reading dataset locations from configuration.

## Data Pipeline and Architecture

Aegis follows a sequential pipeline that turns heterogeneous network-traffic exports into structured feature data suitable for supervised baselines and GPU-accelerated DRL environments:

1. Raw CSV and Parquet inputs
2. Schema normalization
3. Data validation
4. Cleaning and canonical-column consolidation
5. Split planning and split writing
6. Attack-family label merge
7. Training-only augmentation
8. Feature engineering with train-fitted numerical scaling
9. ML baseline
10. DRL environment
11. PPO / DRL agent

The numeric prefixes on the scripts are historical and do not fully match execution order. In particular, `5-features.py` runs on the labeled splits after `8-augment-train.py` has created the separate augmented training file. The Scapy generator is an independent synthetic supplement; it is not part of the real split sequence.

### 1. Raw Inputs

The pipeline ingests heterogeneous network datasets while preserving their original structures and source-specific formats. The real inputs include CSV exports and the existing cleaned Parquet master. Synthetic Scapy runs are handled separately.

### 2. Schema Normalization

`2-nomalize.py` extracts, maps, and transforms dataset-specific fields into the unified 32-column canonical schema documented in `preProcessing/utils/README.md`. It scans the configured raw directory, writes normalized CSVs under the configured normalized directory, and explicitly recognizes the newer download families. Legacy and new inputs retain source-specific aliases and field handling.

The command accepts input and output directory overrides; otherwise it uses the configured raw and normalized locations. For recognized new downloads, it refuses to overwrite an existing completed output and publishes a file only after successful processing.

### 3. Data Validation

`3-validation.py` checks normalized CSVs for schema compliance, missing values, invalid types, out-of-range quantities, timestamp syntax, and label issues. It writes CSV reports and a Markdown summary to the configured validation-report directory.

The command accepts input and output directory overrides, plus bounded streaming validation and a configurable batch size. Defaults come from `config.py`; the default batch size is 65,536 rows. Timestamp parsing uses the editable day-first policy constant in the script.

### 4. Cleaning

`4-cleaning.py` recovers source fields, removes empty and header records, removes confirmed duplicates, standardizes units and labels, and combines all 32 canonical columns into one nullable dataset. The legacy cleaned master and its CSV/Markdown reports are written under `outputs/cleaning/`. New datasets processed in streaming mode are written under `outputs/cleaning-new/<dataset>/`.

Streaming mode processes bounded batches and can resume completed source parts. The base-Parquet reuse and resume options require streaming mode. A final Parquet is published only after completed source parts are merged. The current workflow reuses the existing cleaned Parquets instead of rebuilding them.

Binary labels are `0` for benign, `1` for attack, and missing for unknown. Attack categories preserve their source taxonomies; multiple tactics or techniques are separated with semicolons. Missing measurements are recovered or derived only where the source supports them. Statistical imputation, splitting, encoding, and scaling are deferred and must be fitted on real training data only. The cleaned data can be reloaded with PyArrow-backed nullable types or through the helper in `preProcessing/utils/cleaning.py`.

### 5. Split Planning and Writing

`5-split-planning.py` audits the assignments for every input row using the same block rules as the writer. It reports source assignments, split counts, and attack-category coverage without writing the split Parquets. `6-split-write.py` applies those rules and writes the actual partitions.

The split reads the legacy cleaned master plus DAPT2020, HIKARI-2021, ToN-IoT, and LITNET-2020 through the shared helper in `utils/dataset_pool.py`. The helper reconciles canonical column types, batches the inputs, and keeps planning and writing on the same rule path.

The legacy inputs keep their established source-order split: 40 contiguous blocks per source, source-specific CRC32 offsets, a 70/15/15 pattern, 1% boundary gaps, and no row shuffle. The four newer datasets apply the same pattern within each source, attack-category, and label group in stored row order. This prevents a class-sorted attack category from being placed entirely into one partition.

UNSW-NB15 and its CIC re-extraction remain together in training to prevent leakage between related captures. Four whole captures are reserved for unseen testing: CIC-2017 Friday morning, CIC-2017 Friday afternoon DDoS, CIC-2018 Wednesday 28-02, and UWF-ZeekDataSum25-2. Additional verified whole-source holdouts can be supplied through `FYDP_UNSEEN_SOURCES` as semicolon-separated exact source names; unmatched names are rejected.

Boundary-gap rows are excluded from the written partitions but counted in the reports. Rows with unknown labels are written to `unknown.parquet`. Exact overall ratios can differ from 70/15/15 because of the UNSW training override and unseen captures. Stored row order does not by itself prove event or session independence, and very small categories can be absent from one or more partitions; the category-coverage report must be inspected.

Outputs are organized under `outputs/general/`:

- `split_plan/` contains the audit, source assignment table, category counts, and summary.
- `splits/` contains train, validation, test, unseen-test, and unknown Parquets, with actual counts in `split_counts.csv`.
- `splits_labeled/` contains the same partitions with attack families, plus the separate augmented training file and its report.
- `features/` contains the fitted preprocessor, its manifest, and the transformed partitions.

Scapy traffic is not part of this real-data split.

### 6. Attack-Family Label Merge

`7-label-merge.py` adds an `attack_family` column to every split. The mapping is name-based and therefore causes no data leakage. CIC DoS and DDoS categories are grouped, brute-force and web-attack categories are consolidated, UNSW attacks keep their established families, newer dataset namespaces map to their own families, and UWF MITRE tactics remain separate. Benign rows become `benign`, missing labels become `unknown`, and unmapped attack categories are rejected rather than silently relabeled.

The labeled partitions are written to `splits_labeled/`; per-family counts are reported alongside the split outputs. Labels and attack metadata remain metadata and never become model predictors.

### 7. Training-Only Augmentation

`8-augment-train.py` operates only on the real training partition. It targets attack families with at least 30 and fewer than 5,000 training rows and attempts to raise each to the smaller of 5,000 rows or 20 times its original count. Donors are selected only from compatible real rows with the same source, protocol, category, technique, and missing-value pattern. Selected numeric flow measurements are interpolated between two distinct real donors; labels, identifiers, protocol, source, timestamps, and other metadata are copied from a real parent. Flow rates are recomputed where the required counts and duration are available.

`train_augmented.parquet` contains generated additions only, all marked `is_synthetic = True`. It must be combined with the real `train.parquet`; it is not a replacement for the real training data. Validation, test, and unseen-test partitions remain real and untouched. The before/after counts and skipped additions are recorded in the augmentation report.

Interpolation does not add new protocols, attack behaviors, campaign context, or independent evidence. Heavily multiplied families may overfit, and the augmentation file is not part of the real split. Compare a baseline with and without the supplement, and filter on `is_synthetic` when constructing training mixtures.

### 8. Feature Engineering and Numerical Scaling

`5-features.py` profiles cleaned data, fits one preprocessing artifact on the original real training partition, and transforms every partition with that same artifact. It does not fit on the master dataset, validation, test, unseen test, augmented rows, or Scapy rows.

The feature contract uses 24 base numeric measurements plus six derived ratios: total packets, total bytes, bytes per packet, forward/backward packet ratio, forward/backward byte ratio, and forward packet fraction. The resulting 30 numeric features each receive a separate unscaled missingness indicator. Protocol is a trimmed lowercase category with a training-fitted one-hot vocabulary and an explicit missing category. The current artifact contains 65 model features: 30 scaled numeric features, 30 missingness indicators, and five protocol columns.

Numeric values are validated before engineering: non-finite or negative measurements become missing, ports must be integral and within range, and ratios with zero denominators remain missing rather than receiving an artificial epsilon. Derived arithmetic is performed after conversion to floating point so unsigned integer overflow cannot occur.

Two fitting modes are supported. The in-memory mode uses median imputation followed by scikit-learn standard scaling; it is guarded against accidentally loading more than 500,000 training rows unless the limit is explicitly raised. The streaming mode processes every real training row in batches, collects complete protocol vocabulary, merges numeric moments, uses mean imputation, and applies the equivalent z-score transformation. The JSON manifest records the training file, row count, imputation policy, fitting mode, dependency versions, ordered model features, and any training features that were entirely missing.

Numerical scaling is therefore part of feature engineering, not a later standalone stage. Both fitting modes standardize with parameters fitted exclusively on the real training partition. The saved artifact is applied unchanged to train, validation, test, unseen test, and augmented train; no evaluation partition is used to refit the scaler. In the current artifact, every scaled numeric feature in the real training output has mean approximately zero and standard deviation approximately one. Validation and test outputs retain non-zero means and non-unit standard deviations, which confirms that the training-fitted scaling was reused rather than refitted.

An optional context mode can add nine capture-local context measurements for Scapy or reference-capture experiments: recent connection count, distinct destination hosts, distinct destination ports, recent connection-gap mean and standard deviation, recent outbound bytes, unanswered fraction, ARP conflicts, and fragment packets. Context fitting is allowed only when those measured columns are present on real training data. The current real-only artifact does not include them; unavailable real context must remain null and must not be replaced with synthetic zeroes.

Transformed outputs preserve timestamps, IP addresses, raw ports, labels, source identity, attack category, attack technique, attack family, synthetic provenance, and other capture metadata for integration, evaluation, and DRL episode construction. Model consumers must select only the ordered `model_features` from the artifact manifest, not every numeric column.

### Scapy Synthetic Supplement

The Scapy notebook constructs offline scenario traffic targeting the current real training gaps and existing augmentation additions. It writes flows, feature-processed training rows, a scenario manifest, and settings under `data/scapy/output/general_train/`. Packets are processed in memory without saving PCAPs; see `scapy/README.md` for the four experiment file lists.

Scapy rows retain scenario provenance, source identity, capture and parent-capture identifiers, target attack family, coverage level, context requirements, training eligibility, and `is_synthetic`. The extractor also supports causal capture-local context for separate context experiments. The current baseline keeps its existing 65 predictors.

Scapy rows are a synthetic training supplement. They are never used to fit the preprocessing artifact, must be transformed with the real-training artifact, and must stay out of validation and test. Scenario names and equal row counts do not establish attack fidelity or model improvement, and generated proxies are not a substitute for missing real attack evidence.

### 9. ML Baseline

Establish baseline detection performance with traditional supervised machine-learning models before introducing the reinforcement-learning agent. Use only the manifest's model features as predictors, keep evaluation partitions real, and report performance by source and attack family where possible. Sparse families and unseen captures should be treated as descriptive evidence rather than stable estimates of improvement.

### 10. DRL Environment

Define the reinforcement-learning environment, including:

1. **State Space**
   Network telemetry and engineered features, with sequence or window context where episodes require it.

2. **Action Space**
   Available defensive actions.

3. **Reward Function**
   Rewards for successful mitigation and penalties for attacks, disruption, or undesirable actions.

Flows must not be shuffled independently when episode order or campaign context matters. Preserve capture, session, and temporal boundaries when constructing observations.

### 11. PPO / DRL Agent

Train the final **Proximal Policy Optimization (PPO)** agent using the finalized feature-ready Parquet datasets within the Aegis reinforcement-learning environment.
