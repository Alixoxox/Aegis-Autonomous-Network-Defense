# Data pipeline

This directory prepares completed network-flow records for the Aegis intrusion detector,
covering canonical normalization, validation, cleaning, fixed data splits, attack-family
metadata, training-only augmentation, feature engineering, and an independent offline
Scapy supplement. DRL mitigation and live packet integration are deferred; these files
define no actions, rewards, or a working reinforcement-learning environment.

## Current datasets

Eight real datasets are combined through five cleaned Parquet inputs.

| Cleaned input | Included datasets |
| --- | --- |
| `preProcessing/outputs/cleaning/cleaned.parquet` | CIC-IDS2017, CSE-CIC-IDS2018, UNSW-NB15 CIC version 2024, UWF-ZeekData |
| `preProcessing/outputs/cleaning-new/DAPT2020/DAPT2020.parquet` | DAPT2020 |
| `preProcessing/outputs/cleaning-new/HIKARI-2021/HIKARI-2021.parquet` | HIKARI-2021 |
| `preProcessing/outputs/cleaning-new/ToN-IoT/ToN-IoT.parquet` | ToN-IoT |
| `preProcessing/outputs/cleaning-new/LITNET-2020/LITNET-2020.parquet` | LITNET-2020 |

The original UNSW-NB15 2015 export, BoT-IoT, and CIC-DDoS2019 are excluded from the
current pool. DoHBrw has not been incorporated. LITNET inputs are attack-only; ToN-IoT
is a large contributor. Retaining every training row does not imply equal loss
contribution: the neural trainer applies dataset, class, and family weights.

The retained split-plan report and feature outputs describe this local snapshot
(2026-11-01).

| Partition/accounting group | Rows |
| --- | ---: |
| Real train | 35,166,326 |
| Validation | 6,702,074 |
| Test | 6,702,720 |
| Reserved unseen test | 1,117,007 |
| Unknown labels, excluded from supervised modeling | 11,847 |
| Boundary gaps, counted but not written | 491,079 |
| Total cleaned pool | 50,191,053 |

There are 72 source export names; a source export is not necessarily an independent
capture or session. These counts describe existing artifacts, not a promise for a fresh
download or a changed split policy. Training supplements remain separate: 54,701
augmented rows and 630,040 Scapy feature rows in the current local outputs.

## Setup and paths

Run commands from the repository root and install the data dependencies.

```powershell
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Create `.env` only if it does not already exist, then set `FYDP_DATA_ROOT` to your local
dataset directory. [config.py](../config.py) also accepts `FYDP_RAW_DIR`,
`FYDP_NORMALIZED_DIR`, `FYDP_VALIDATION_OUTPUT_DIR`, `FYDP_CLEANING_OUTPUT_DIR`, and
`FYDP_SCAPY_OUTPUT_DIR`. Relative paths resolve from the repository root; existing
environment variables take precedence over `.env`. Defaults use `raw/` and
`normalized-wo/` under the dataset root, with reports and cleaned outputs under this
repository.

Raw datasets and most Parquet splits are not shared through Git. Committed for
reproducibility: the frozen model bundles (`models/champion/`,
`models/xgboost_final/bundle/`, `models/neural/output/autoencoder_raw_scapy/`,
`models/hybrid/bundle/`), each with its preprocessor copies, and the 30,768-row Scapy
supplement below. Transfer other raw and feature artifacts separately.

## Processing order: Stage A vs Stage B

The Aegis data pipeline consists of two distinct generations:

### Stage A: Historical Sequential Pipeline (Scripts 1-8)

Script numbering reflects the original linear batch pipeline for academic datasets:

| Step | Entry point | Result |
| --- | --- | --- |
| Inspect | `preProcessing/1-structure-Analysis.py` | Inspect source layout before mapping |
| Normalize headers | `preProcessing/2-nomalize.py` | Canonical CSV columns; spelling is the actual filename |
| Validate | `preProcessing/3-validation.py` | Schema/value reports |
| Clean | `preProcessing/4-cleaning.py` | Nullable 32-column Parquet |
| Audit split plan | `preProcessing/5-split-planning.py` | Counts using the same rules as the writer |
| Write splits | `preProcessing/6-split-write.py` | Train, validation, test, unseen test, unknown |
| Merge families | `preProcessing/7-label-merge.py` | `attack_family` metadata |
| Augment train | `preProcessing/8-augment-train.py` | Separate generated additions |
| Fit/transform features | `preProcessing/5-features.py` | Shared train-fitted artifact and 65-feature Parquets (30 numeric, 30 missingness, 5 protocol) |
| Train/evaluate IDS | [Models guide](../models/README.md) / [Neural workflow](../models/neural/README.md) | Detector, novelty model, metrics and export |

Existing cleaned and feature-ready outputs can be reused. Do not rerun earlier stages
merely to load or evaluate a saved detector.

### Stage B: Enterprise Ingestion Adapters & Generalization Pipeline

Stage B replaces manual sequential execution with modern, high-throughput enterprise adapters and automated generalization orchestration:

1. **Enterprise Telemetry Adapters (`preProcessing/adapters/`):**
   - `ingest_enterprise_datasets.py`: Universal adapter for commercial enterprise network telemetry (NetFlow v9/IPFIX, Zeek `conn.log`, LANL authentication traces). Features schema-invariant mapping, TCP flag bitmask unpacking (`0x02` SYN, `0x10` ACK, `0x04` RST, `0x01` FIN, `0x08` PSH), Zeek connection state decoding (`S0`, `SF`, `REJ`, `RSTO`), RFC 1918 private address and East-West lateral movement classification, and microsecond rate clamping (`sanitize_flow_rates`).
   - `ingest_company_telemetry.py`: Ingests commercial Fortinet FortiGate enterprise firewall traffic (`botsv1.fgt_traffic.csv.gz`), Splunk Active Directory protocol streams (LDAP, SMB, HTTP), and live Windows enterprise malware captures (WannaCry SMB 445 sweeps, Trickbot C2 & reconnaissance).
   - `ingest_attack_datasets.py`: Audited canonical adapters for non-overlapping Stage B attack datasets (ACI-IoT, InSDN, USB-IDS, Cloud-DDoS).
   - `ingest_splunk_bots.py`: Enterprise parser and adapter for Splunk BOTSv1 datasets.
2. **Generalization Pipeline (`preProcessing/generalization.py`):**
   - Unifies canonical Parquets across academic, enterprise, and malware sources.
   - Enforces coverage policies (`coverage_v5` through `coverage_v8`) with strict zero-day attack family isolation (`diagnostic.parquet`).
   - Implements role policies (`selection_calibration_v3`) for disjoint threshold selection and calibration.
   - Extracts the 21 universal behavioral features (`data/data_repair_v5/`) used directly by the production champion (`models/champion/`) and XGBoost engine (`models/xgboost_final/`).

### Normalization, validation, and cleaning

Normalization maps source-specific fields to the
[canonical schema](preProcessing/utils/README.md). New-source normalization refuses to
replace an existing completed output. Cleaning standardizes supported units, preserves
missing measurements, and resolves source-supported labels and duplicate identities.
Streaming new-source cleaning removes exact raw-record duplicates within each source;
distinct source records with identical projected features remain distinct.

For a new dataset folder, adapt these paths to its actual normalized and raw locations
and use a fresh output directory.

```powershell
python data/preProcessing/2-nomalize.py --input-dir "PATH_TO_RAW_DATASET" --output-dir "PATH_TO_NORMALIZED_DATASET"
python data/preProcessing/3-validation.py --input-dir "PATH_TO_NORMALIZED_DATASET" --streaming
python data/preProcessing/4-cleaning.py --input-dir "PATH_TO_NORMALIZED_DATASET" --raw-dir "PATH_TO_RAW_DATASET" --output-dir "PATH_TO_CLEAN_OUTPUT" --streaming --resume
```

`--resume` reuses completed source-file parts and requires `--streaming`. An interrupted
incomplete source file is replayed; a partial single-file Parquet is not itself a resume
checkpoint. The legacy workflow defaults to in-memory cleaning, while large new inputs
should use the streaming path. Inspect the published filename before wiring a new
cleaned output into the five-input pool.

Binary labels are `0` benign, `1` attack, and null unknown. Duration and IAT use
seconds. Missing data stays null until model preparation. Shared column names do not
make source measurement semantics identical: byte counters can represent payload or IP
totals, and directional IAT statistics can differ from whole-flow statistics. Review
source mappings before making cross-source claims.

### Split policy

The planner and writer share [utils/dataset_pool.py](preProcessing/utils/dataset_pool.py).
Legacy sources use 40 ordered blocks, source-specific CRC32 offsets, the established
70/15/15 pattern, and 1% boundary gaps at split changes. The four newer datasets use
the same pattern within `(source_dataset, attack_category, label)` groups in stored row
order. Rows are not randomly shuffled during splitting.

The retained UNSW CIC2024 data is training-only. The original UNSW data is excluded; the
code also protects related UNSW exports from crossing evaluation boundaries if supplied
in future. Four capture-name patterns are reserved for `unseen_test`:

- `Friday-WorkingHours-Morning`
- `Friday-WorkingHours-Afternoon-DDos`
- `Wednesday-28-02-2018`
- `UWF-ZeekDataSum25-2`

Optional `FYDP_UNSEEN_SOURCES` accepts semicolon-separated exact source names; unmatched
names and UNSW overrides are rejected. Unknown-label rows go to their own partition, and
gap rows are excluded. These overrides change the exact global 70/15/15 ratio. Reserved
captures measure transfer to those captures; they do not establish universal zero-day
detection or session independence.

### Labels and training supplements

Label merge uses explicit source category mappings. It keeps newer dataset families
namespaced, maps benign to `benign` and null labels to `unknown`, and rejects unmapped
attack categories. Annotation columns are metadata, never IDS predictors.

Augmentation targets attack families with at least 30 and fewer than 5,000 real training
rows, aiming for the smaller of 5,000 total rows or 20 times the original count. It
interpolates compatible training donors and writes additions only to
`train_augmented.parquet`. This supplement does not replace real train and adds no new
independently observed attack behavior.

The [Scapy notebook](scapy/README.md) generates selected packet-pattern candidates and
benign controls offline, then transforms their flows with the same real-training
artifact. No synthetic rows enter validation, test, unseen test, or preprocessor fitting.

The frozen `data_repair_v5` Scapy supplement is committed:

| Artifact | Rows | Notes |
| --- | ---: | --- |
| `data/variants/scapy_supplement/synthetic.parquet` | 30,768 | Canonical flows, 15,384 benign / 15,384 attack, seed 42; `adaptive_manifest.json` and `adaptive_state.json` record provenance |
| `data/variants/supplements/scapy_features.parquet` | 30,768 | 66-feature training form, SHA-256 `7524ad4282f6ca0907680b8a291f4754a2f7f8a6a9e95088171a9b4fc9ae306d`; `scapy_features.report.json` records label/source/family counts |

Regenerate the canonical flows with `python experiments/make_scapy_supplement.py`
(uses `data/data_repair_v5/canonical/train.parquet`) and transform them with
`python -m experiments.supplements transform --input data/variants/scapy_supplement/synthetic.parquet --output <out.parquet> --preprocessor <data_repair_v5/preprocessor.joblib>`. Historical
saved neural runs used raw training; the v2 workflow below supports the requested
combined real + augmentation + Scapy experiment. Full v2 training is currently paused.

### Feature engineering

See the [feature engineering README](preProcessing/feature_engineering/README.md) for
commands and the exact input contract. The retained streaming artifact fits mean
imputation and standard scaling on all 35,166,326 real training rows. It emits 65
predictors: 30 numeric features, 30 missingness indicators, and five protocol columns.
Only the manifest's ordered `model_features` may enter a model. Raw IPs, timestamps,
source identities, and attack annotations remain metadata.

The same artifact transforms every partition and supplement without refitting. Changing
feature semantics or scaling requires a new artifact and retraining; existing model
weights depend on their original transformation. Optional measured context requires a
separate artifact and matching real training/evaluation context.

## Generated folders and current local state

Under `preProcessing/outputs/general/`, the scripts generate:

| Folder | Purpose | Current local state |
| --- | --- | --- |
| `split_plan/` | Source/category assignments and coverage reports | Retained |
| `splits/` | Canonical partitions before family merge | Removed after downstream export |
| `splits_labeled/` | Family-labeled partitions and augmentation additions | Removed after feature export |
| `features/` | Fitted preprocessor, manifest and transformed partitions | Retained and used by models |

The deleted intermediate folders are reproducible from the cleaned inputs, but are
required again to refit feature preprocessing or rebuild the labeled partitions. A
manifest may retain their historical training-input path. Existing feature files suffice
for training with the saved transformation. Older reports under `preProcessing/reports/`
and `split_notes.md` describe earlier runs; use `outputs/general/split_plan/` and the
current feature manifest for this combined pool. Generated outputs may be absent in a
fresh checkout.

## CSV-only neural generalization workflow

New CLI runs default to `--family-policy guarded_equal --support-floor 100`. Within each
dataset's fixed attack budget, a family's relative share is
`min(1, real_training_rows / support_floor)`, normalized over its families. All real rows
remain available, including families larger than 5,000 rows. The historical `sqrt` and
strict `equal` policies remain explicit comparisons.

Augmentation uses distinct compatible donors rather than raw donor row count. It requires
at least 30 eligible distinct observations, permits at most one addition per distinct
donor, and caps the target at the smaller of the largest real attack family and
`--augmentation-cap` (default 5,000). It excludes known training-conflict donors and
rejects duplicate model observations. These are generation safeguards, not evidence of
new independent attack behavior.

`preProcessing/generalization.py` prepares an isolated grouped split from the existing
cleaned pool plus the downloaded HIKARI2022 and PDMFC CSVs. Intake, split rules, and the
CIC audit live in `preProcessing/utils/`; data tests live in `preProcessing/tests/`, with
feature tests beside feature engineering. Architectures and training pipelines live under
`models/` (specifically `models/neural/` for neural IDS, `models/xgboost_final/` for the
production tree engine, and `models/tests/` for the unified model test suite).

The CLI defaults to `--role-policy selection_calibration_v3`: original validation groups
are assigned approximately 50:50 to checkpoint selection and final calibration using seed
42. HIKARI uses observation groups, ToN uses UTC days with boundary embargoes, and other
sources stay together by source export. Source exports are not necessarily independent
physical captures. Selection must contain both binary classes and calibration must
contain benign traffic; insufficient coverage fails preparation rather than splitting
rows. The Python `prepare()` default remains `role_policy='legacy'` for compatibility.

`category_coverage.csv`, `coverage.json`, `quarantine.csv`, and
`missingness_by_source_class.csv` expose family/category gaps, excluded labels, and
canonical missingness. Unknown labels remain outside binary metrics with their counts
visible. `--leave-unsw-out` reserves all UNSW rows as a development source-transfer
diagnostic, never a new independent final test.

Independent feature experiments use `--drop-ports`, `--no-missing-indicators`,
`--scaling robust`, and `--numeric-clip none`. Robust preprocessing estimates median/IQR
on a seed-42 uniform reservoir capped at 100,000 real training rows; its quantiles are
approximate. Defaults retain standard scaling, both ports, numeric missingness
indicators, and clipping at 10. These options invalidate incompatible preprocessing
caches and exports.

Run from the repository root.

```powershell
python -u -m data.preProcessing.generalization --output data/preProcessing/outputs/generalization_v2/combined --experiment raw+scapy+aug
```

Preparation artifacts and fitted transforms stay in that data output directory; model
checkpoints/exports go under `models/neural/output/generalization_v2/`. The command
prepares data only; add `--train` when full training is wanted. Preparation uses bounded
batches and verified existing ToN byte evidence. Reuse the same command to resume;
changed inputs, code, or settings require a fresh output directory. One writer is allowed
at a time. Original downloads are preserved.

PDMFC is external evaluation only. HIKARI years share observation groups, not proven
independent captures. Whole CIC Friday captures and both CIC18 infiltration days are
diagnostic; UWF22 trains, UWF24 validates, and UWF25 is diagnostic. ToN uses global
calendar-day boundaries and an embargo. DAPT stays together; LITNET attack-only data is
excluded from the primary run. Tests keep native proportions.

For controlled comparisons, use separate output directories and `--include-context`,
`--old-only`, `--weighting legacy`, `--attack-share 0.7`, `--feature-set common`,
`--protocol credentials_holdout`, `--architecture residual_mlp`, or seeds 43/44.
`equal_dataset` also equalizes source-export contributions inside each
dataset/class/family classifier group, preserving that group's total weight.
`capture_weights.csv` records the multipliers; an export is not necessarily an
independent physical capture. Novelty fitting retains separate benign weights. Optional
`--experiment raw+aug`, `raw+scapy`, and `raw+scapy+aug` transform only training
supplements with the real-trained preprocessor and cap their combined expected loss
contribution at 10%. Scapy is generated offline from the real training profile with
paired benign controls and resumable capture chunks. After all development choices are
frozen, explicitly add `--evaluate-external` with the selected run settings to score
PDMFC; it is never used for tuning.

The CIC audit is report-only: `python -m data.preProcessing.utils.cic_audit`. Reports are
in `preProcessing/reports/generalization_v2/`, `generalization_v3/`, and
`generalization_v4/`. Prepared data and fitted transforms under
`preProcessing/outputs/generalization_*/` are Git-ignored. The preparation helpers live in
`preProcessing/utils/intake.py`, `splits.py`, and `ambiguity.py` and are covered by
`preProcessing/tests/`. The original CIC18 exports lack endpoint IPs, so the published
IP-based labeling correction cannot be verified from these CSVs alone. Labels remain
`publisher_original_unverified`; corrected releases/PCAPs were not downloaded. Each
preparation writes `label_policy.json` with per-source status and retains it in the
exported detector contract. No improved recall/FPR is established by preparation or
passing tests.

Optional `--include-context` builds bounded disk sidecars from earlier completed flows
within verified DAPT per-PCAP, PDMFC, and Scapy captures. Context stays null for
unverified boundaries or missing inputs, including HIKARI, and for interpolated
augmentation; packet-only context stays null. `context_availability.json` reports
partition availability. Context can expose source-specific missingness, so its benefit
requires held-out evaluation.

Add `--feature-diagnostics` to the CIC audit for disk-backed exact feature/label conflict
counts and bounded univariate AUROC diagnostics. Labels remain original; conflicts
concern the recorded representation, and poor sample separation does not prove that all
possible flow representations lack signal. Missing endpoint and attack-window evidence
remains an explicit limitation.

```powershell
# Run individual test suites (280 tests total across repository):
python -m unittest discover -s models/tests -t .                         # 150 model tests
python -m unittest discover -s data/preProcessing/tests -t .              # 104 data tests
python -m unittest discover -s data/preProcessing/feature_engineering/tests # 22 feature tests
python -m unittest discover -s data/scapy/tests                          # 4 scapy tests

# Or run all 280 tests unified via pytest:
pytest
```
