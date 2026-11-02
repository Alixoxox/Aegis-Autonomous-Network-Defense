# Feature engineering and preprocessing

This module audits cleaned canonical Parquet, defines model inputs, and provides
one fitted transformation for real, augmented and Scapy flow data. Splitting and
label merging happen before fitting. The combined master and
DAPT2020, HIKARI-2021, ToN-IoT, and LITNET-2020 use the same canonical inputs;
unavailable measurements must be null.

## Current artifacts

The retained outputs are under `../outputs/general/features/`: real train,
validation, test and unseen-test Parquets, separate `train_augmented.parquet`,
`preprocessor.joblib` and `preprocessor.json`. The saved artifact was fitted on
all **35,166,326 real training rows** with streaming mean imputation and standard
scaling. It produces **65 predictors**: 30 numeric, 30 missing indicators and
five protocol columns. It has no context predictors.

The intermediate `splits/` and `splits_labeled/` folders have been removed from
the current local outputs after feature export. Existing feature files can be
used directly for training; they must not be passed to `fit` as canonical input.
To rebuild features, first recreate canonical labeled splits with stages 6 and
7, and the augmentation supplement with stage 8. See the [data workflow](../../README.md).

## Rebuild commands from the repository root

These commands are for an intentional rebuild, not a prerequisite for using the
existing trained models. Keep old model exports with their original preprocessing;
a changed artifact requires newly transformed data and retraining.

Install the repository dependencies with `python -m pip install -r requirements.txt`.

```powershell
python data/preProcessing/5-features.py profile --input "PATH_TO_CLEANED.parquet" --output data/preProcessing/outputs/general/features/profile
```

The profile scans every row in batches and writes `inspection.json`,
`missing_overall.csv`, `missing_by_source.csv`, and `labels_by_source.csv`.
Missing counts describe stored nulls; they do not claim that non-null values are
valid. This is a descriptive audit. Decisions based on feature distributions or
model performance must use training data only.

After creating the **original real training partition**:

The CLI refuses existing artifacts and transform outputs. The paths below show
the standard layout; choose fresh `--artifact` and `--output` paths for a new
experiment while preserving the current model's matching files.

```powershell
python data/preProcessing/5-features.py fit --train data/preProcessing/outputs/general/splits_labeled/train.parquet --artifact data/preProcessing/outputs/general/features/preprocessor.joblib --streaming
python data/preProcessing/5-features.py transform --input data/preProcessing/outputs/general/splits_labeled/validation.parquet --artifact data/preProcessing/outputs/general/features/preprocessor.joblib --output data/preProcessing/outputs/general/features/validation.parquet
```

Repeat `transform` for original train, `train_augmented`, test, and unseen_test.
The synthetic output remains a separate training supplement. Empty augmentation
inputs produce valid zero-row output with the same feature and metadata schema.
Never refit on these additional files. The artifact's JSON manifest lists the
exact ordered model columns, dependency versions, training file and row count,
and measurements that were entirely missing in training. Keep the same package
versions when loading; load joblib artifacts only from trusted teammates.

`--streaming` fits **mean imputation** and standard scaling on every training row
in batches. It collects the complete training protocol vocabulary and merges
numeric moments without loading the whole file. Missing values are imputed with
training means before scaling; scaling variance includes these imputed rows.
Entirely missing training measurements receive zero placeholders and indicators.
The JSON manifest records the fitting mode and imputation policy.

The default median option uses an in-memory training frame. A 500,000-row guard
prevents accidentally loading the master file. For larger training partitions,
use streaming fitting, or increase `--max-fit-rows` explicitly after checking RAM.
A documented training-only sample can be used for a separate experiment; it defines the
statistics for the saved pipeline; it is not equivalent to fitting all training
rows. Prefer `--streaming` for large files. Profiling and transformation remain batched. Never fit on the unsplit
master dataset. The CLI cannot independently verify partition provenance.

## Feature schema, version 1

All input measurements use the cleaned canonical units: seconds for duration and
IAT, bytes for byte counts and packet lengths, packets/second and bytes/second
for rates. Forward/backward direction must match the cleaning convention.
Every required column must exist; unavailable values must be null.

| Input group | Columns / policy |
| --- | --- |
| Ports | `src_port`, `dst_port`; numeric baseline, integers 0-65535 |
| Flow size | `duration`, `fwd_packets`, `bwd_packets`, `fwd_bytes`, `bwd_bytes` |
| Rates | `flow_bytes_per_sec`, `flow_packets_per_sec`; reuse cleaned values |
| Packet lengths | `fwd_packet_len_mean`, `bwd_packet_len_mean`, `packet_len_min`, `packet_len_max`, `packet_len_mean`, `packet_len_std` |
| Interarrival times | `flow_iat_mean`, `flow_iat_std`, `flow_iat_max`, `flow_iat_min` |
| TCP flags | `syn_flag`, `ack_flag`, `rst_flag`, `fin_flag`, `psh_flag`; retain counts |
| Protocol | Trimmed lowercase category; 6/17/1/58 map to tcp/udp/icmp/icmpv6 |

The initial selection includes all 24 numeric measurements above. This is a
documented baseline, not a claim of optimal selection. Source-specific missing
patterns and numeric port representations should be evaluated on training data.

| Derived feature | Definition |
| --- | --- |
| `total_packets` | fwd_packets + bwd_packets |
| `total_bytes` | fwd_bytes + bwd_bytes |
| `bytes_per_packet` | total_bytes / total_packets |
| `fwd_bwd_packet_ratio` | fwd_packets / bwd_packets |
| `fwd_bwd_byte_ratio` | fwd_bytes / bwd_bytes |
| `fwd_packet_fraction` | fwd_packets / total_packets |

Missing operands propagate. Ratios with zero denominators are missing; no
arbitrary epsilon is added. Zero duration remains valid. Invalid/nonfinite or
negative numeric values become missing before engineering; arithmetic overflow
becomes missing. Numeric conversion occurs before sums to prevent unsigned wrap.

Numeric features use training medians (default) or training means (`--streaming`)
followed by training-fitted standard scaling. An entirely missing training column receives a placeholder zero before
scaling; its missing indicator remains available. This does not recover an
unmeasured quantity. Review these columns in the manifest before model training.
Each of the 30 numeric features always has a separate unscaled missing indicator.
Protocol uses a `missing` category and training-fitted one-hot encoding; numeric
IDs also accept floating representations such as `6.0`. Unseen
protocols produce all-zero protocol vectors without changing output shape.

`label`, `attack_category`, `attack_technique`, `attack_family`, `is_synthetic`, `source_dataset`, raw IPs, and
timestamps never enter model observations. Transform outputs preserve those
columns and raw ports separately for evaluation and possible later integration. Model consumers
must select **only `model_features` from the artifact JSON**, rather than all
numeric columns (which would accidentally include the label).

Unknown labels are retained by profiling and transformation. Fitting rejects
unknown/invalid binary labels; keep these rows outside model training.
When `is_synthetic` exists, fitting requires every row to be explicitly false/0;
synthetic or unknown provenance is rejected. The manifest records whether this
check was possible. This check does not establish that the input is the correct
training split; supply only the original real training partition.
Related captures must stay in the same split. The current pool excludes original
UNSW-NB15 and retains the CIC2024 re-extraction in training only. Validation and test stay real and
unaugmented. This module does not manufacture episodes, defensive actions,
rewards, or labels from flow records.

## Verification

```powershell
python -m unittest discover -s data/preProcessing/feature_engineering/tests
```

Tests cover zero denominators, missing measurements, annotation exclusion,
unseen protocols, training-only statistics, and artifact reload consistency.
`TRAINING_REVIEW.md` records an older supplied partition; it does not establish
counts or vocabulary for the current combined pool. Read the current artifact
manifest for its training row count and ordered feature columns. Output has 60
numeric and missing-indicator columns plus the training protocol vocabulary;
the final width can change when the training pool changes.

If dependencies were installed into the project-local `.local-deps` directory,
set `$env:PYTHONPATH = Join-Path (Get-Location) '.local-deps'` before running the
commands. This folder and generated feature outputs are ignored by Git; share
the artifact and its JSON manifest separately with teammates. Parquet files are
also ignored; cloning the repository does not supply training data or artifacts.

## Logged-byte repair experiment

The neural raw-only workflow also supports `feature_profile="log_bytes"`.
It reconstructs the same partitions from cleaned inputs in bounded batches,
fits new training-only statistics, and writes separate model-local inputs.
The existing artifacts documented above remain unchanged.

The optional preprocessor setting `log_byte_features=True` applies `log1p`
to `fwd_bytes`, `bwd_bytes`, `flow_bytes_per_sec`, `total_bytes`,
`bytes_per_packet`, and `fwd_bwd_byte_ratio`, after deriving totals and ratios
and before imputation/scaling. Nulls and zero values retain their meanings.
The 65 feature names stay unchanged, but their numerical representation differs:
never feed logged features to the original models or legacy features to repaired
models. Keep the artifact, profile manifest and trained networks together.
See the [neural workflow](../../../model/neural/README.md) for the launch command.

## Optional network context

Scapy exports nine causal `ctx_*` measurements plus capture, stage, coverage and
eligibility metadata. `transform` preserves these beside the existing model
observations; it does not silently add predictors to an existing artifact.

`fit --include-context --streaming` enables context inputs and missing indicators
in a new artifact. Supply matching observed real training/evaluation context
first. All-null placeholder context is rejected. Scapy source paths are rejected
during fitting even for older exports without `is_synthetic`. The existing
65-feature artifact remains usable through the default path.

See [the Scapy workflow](../../scapy/README.md) for offline generation and fidelity
limits. Coverage and annotation fields remain metadata. The current neural IDS
uses the same 65-feature contract, then clips standardized numeric predictors to
`[-10, 10]` in its own input preparation. That clipping is not part of this saved
preprocessor. Neither context nor temporal sequence modeling is enabled in the
completed raw neural experiment.
