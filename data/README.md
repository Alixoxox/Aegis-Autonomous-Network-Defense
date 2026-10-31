# Data pipeline

This directory prepares completed network-flow records for the Aegis intrusion
detector. It includes canonical normalization, validation, cleaning, fixed data
splits, attack-family metadata, training-only augmentation, feature engineering,
and an independent offline Scapy supplement. DRL mitigation and live packet
integration are deferred; these files do not define actions, rewards, or a
working reinforcement-learning environment.

## Current datasets

Eight real datasets are combined through five cleaned Parquet inputs:

| Cleaned input | Included datasets |
| --- | --- |
| `preProcessing/outputs/cleaning/cleaned.parquet` | CIC-IDS2017, CSE-CIC-IDS2018, UNSW-NB15 CIC version 2024, UWF-ZeekData |
| `preProcessing/outputs/cleaning-new/DAPT2020/DAPT2020.parquet` | DAPT2020 |
| `preProcessing/outputs/cleaning-new/HIKARI-2021/HIKARI-2021.parquet` | HIKARI-2021 |
| `preProcessing/outputs/cleaning-new/ToN-IoT/ToN-IoT.parquet` | ToN-IoT |
| `preProcessing/outputs/cleaning-new/LITNET-2020/LITNET-2020.parquet` | LITNET-2020 |

The original UNSW-NB15 2015 export, BoT-IoT and CIC-DDoS2019 are excluded from
the current pool. DoHBrw has not been incorporated. LITNET inputs are attack-only;
ToN-IoT is a large contributor. Retaining every training row does not imply equal
loss contribution: the neural trainer applies dataset, class and family weights.

The retained split-plan report and feature outputs describe this local snapshot
(2026-11-01):

| Partition/accounting group | Rows |
| --- | ---: |
| Real train | 35,166,326 |
| Validation | 6,702,074 |
| Test | 6,702,720 |
| Reserved unseen test | 1,117,007 |
| Unknown labels, excluded from supervised modeling | 11,847 |
| Boundary gaps, counted but not written | 491,079 |
| Total cleaned pool | 50,191,053 |

There are 72 source export names. A source export is not necessarily an independent
capture or session. These counts describe existing artifacts, not a promise for a
fresh download or changed split policy. Training supplements remain separate:
54,701 augmented rows and 630,040 Scapy feature rows in the current local outputs.

## Setup and paths

Run commands from the repository root. Install the data dependencies:

```powershell
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Create `.env` only if it does not already exist, then set `FYDP_DATA_ROOT` to your
local dataset directory. [config.py](../config.py) also accepts
`FYDP_RAW_DIR`, `FYDP_NORMALIZED_DIR`, `FYDP_VALIDATION_OUTPUT_DIR`,
`FYDP_CLEANING_OUTPUT_DIR`, and `FYDP_SCAPY_OUTPUT_DIR`. Relative paths resolve
from the repository root; existing environment variables take precedence over
`.env`. Defaults use `raw/` and `normalized-wo/` under the dataset root, with
reports and cleaned outputs under this repository.

Raw data, Parquet files, Scapy outputs, and model exports are not shared through
Git. Transfer the required artifacts separately. Keep the saved preprocessor and
its JSON manifest with any trained model.

## Processing order

Script numbering is historical. Feature engineering runs after splitting,
label merging, and optional training augmentation:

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
| Fit/transform features | `preProcessing/5-features.py` | Shared train-fitted artifact and model-ready Parquets |
| Train/evaluate IDS | [Neural workflow](../model/neural/README.md) | Detector, novelty model, metrics and export |

The existing cleaned and feature-ready outputs can be reused. Do not rerun earlier
stages merely to load or evaluate a saved detector.

### Normalization, validation and cleaning

Normalization maps source-specific fields to the [canonical schema](preProcessing/utils/README.md).
New-source normalization refuses to replace an existing completed output. Cleaning
standardizes supported units, preserves missing measurements, and resolves
source-supported labels and duplicate identities. Streaming new-source cleaning
removes exact raw-record duplicates within each source; distinct source records
with identical projected features remain distinct.

For a new dataset folder, adapt these paths to its actual normalized and raw
locations and use a fresh output directory:

```powershell
python data/preProcessing/2-nomalize.py --input-dir "PATH_TO_RAW_DATASET" --output-dir "PATH_TO_NORMALIZED_DATASET"
python data/preProcessing/3-validation.py --input-dir "PATH_TO_NORMALIZED_DATASET" --streaming
python data/preProcessing/4-cleaning.py --input-dir "PATH_TO_NORMALIZED_DATASET" --raw-dir "PATH_TO_RAW_DATASET" --output-dir "PATH_TO_CLEAN_OUTPUT" --streaming --resume
```

`--resume` reuses completed source-file parts and requires `--streaming`.
An interrupted incomplete source file is replayed. A partial single-file Parquet
is not itself a resume checkpoint. The legacy workflow defaults to in-memory
cleaning; large new inputs should use the streaming path. Inspect the published
filename before wiring a new cleaned output into the five-input pool.

Binary labels are `0` benign, `1` attack, and null unknown. Duration and IAT use
seconds. Missing data stays null until model preparation. Shared column names do
not make source measurement semantics identical: byte counters can represent
payload or IP totals, and directional IAT statistics can differ from whole-flow
statistics. Review source mappings before making cross-source claims.

### Split policy

The planner and writer share [utils/dataset_pool.py](preProcessing/utils/dataset_pool.py).
Legacy sources use 40 ordered blocks, source-specific CRC32 offsets, the established
70/15/15 pattern, and 1% boundary gaps at split changes. The four newer datasets use
the same pattern within `(source_dataset, attack_category, label)` groups in stored
row order. Rows are not randomly shuffled during splitting.

The retained UNSW CIC2024 data is training-only. The original UNSW data is excluded;
the code also protects related UNSW exports from crossing evaluation boundaries if
supplied in future. Four capture-name patterns are reserved for `unseen_test`:

- `Friday-WorkingHours-Morning`
- `Friday-WorkingHours-Afternoon-DDos`
- `Wednesday-28-02-2018`
- `UWF-ZeekDataSum25-2`

Optional `FYDP_UNSEEN_SOURCES` accepts semicolon-separated exact source names;
unmatched names and UNSW overrides are rejected. Unknown-label rows go to their
own partition, and gap rows are excluded. These overrides change the exact global
70/15/15 ratio. Reserved captures measure transfer to those captures; they do not
establish universal zero-day detection or session independence.

### Labels and training supplements

Label merge uses explicit source category mappings. It keeps newer dataset
families namespaced, maps benign to `benign` and null labels to `unknown`, and
rejects unmapped attack categories. Annotation columns are metadata, never IDS
predictors.

Augmentation targets attack families with at least 30 and fewer than 5,000 real
training rows, aiming for the smaller of 5,000 total rows or 20 times the original
count. It interpolates compatible training donors and writes additions only to
`train_augmented.parquet`. This supplement does not replace real train. It adds
no new independently observed attack behavior.

The [Scapy notebook](scapy/README.md) generates selected packet-pattern candidates
and benign controls offline, then transforms their flows with the same real-training
artifact. Use its `features.parquet` for model experiments. No synthetic rows enter
validation, test, unseen test, or preprocessor fitting. The neural development run
currently uses raw real training data only; optional supplement experiments are
disabled by default.

### Feature engineering

See the [feature engineering README](preProcessing/feature_engineering/README.md)
for commands and the exact input contract. The retained streaming artifact fits
mean imputation and standard scaling on all 35,166,326 real training rows. It emits
65 predictors: 30 numeric features, 30 missingness indicators and five protocol
columns. Only the manifest's ordered `model_features` may enter a model. Raw IPs,
timestamps, source identities and attack annotations remain metadata.

The same artifact transforms every partition and supplement without refitting.
Changing feature semantics or scaling requires a new artifact and retraining;
existing model weights depend on their original transformation. Optional measured
context requires a separate artifact and matching real training/evaluation context.

## Generated folders and current local state

Under `preProcessing/outputs/general/`, the scripts generate:

| Folder | Purpose | Current local state |
| --- | --- | --- |
| `split_plan/` | Source/category assignments and coverage reports | Retained |
| `splits/` | Canonical partitions before family merge | Removed after downstream export |
| `splits_labeled/` | Family-labeled partitions and augmentation additions | Removed after feature export |
| `features/` | Fitted preprocessor, manifest and transformed partitions | Retained and used by models |

The deleted intermediate folders are reproducible from the cleaned inputs, but
are required again if you need to refit feature preprocessing or rebuild the
labeled partitions. A manifest may retain their historical training-input path.
Existing feature files suffice for training with the saved transformation.
Older reports under `preProcessing/reports/` and `split_notes.md` describe earlier
runs; use `outputs/general/split_plan/` and the current feature manifest for this
combined pool. Generated outputs may be absent in a fresh checkout.
