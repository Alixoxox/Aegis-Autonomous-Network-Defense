# Neural Flow IDS

This module provides an offline binary intrusion detector and a separate benign
autoencoder for novelty monitoring. Saved results cover completed flows only.

## Status and Scope

- The saved development experiment is raw only, seed 42, using the existing real-data
  splits and all training rows.
- The saved legacy run completed training, validation, test, unseen-test evaluation and
  model export under `output/main/`.
- The later completed comparison under `output/generalization_combined/` uses
  `reliable_log_bytes` and selected XGBoost; its MLP candidate was also trained.
- The separate `log_bytes` repair is incomplete.
- The new CSV-only workflow is documented in [data/README.md](../../data/README.md) and
  keeps data preparation under `data/preProcessing/`. Its results must be distinguished
  from both saved experiments.
- Scapy/augmentation variants and additional holdout training remain disabled by the
  notebook defaults; their code is available for later experiments.

Packet-time detection, LSTM/Transformer models, DRL mitigation and a detector-to-response
bridge are deferred. These completed-flow results do not establish reliable zero-day
detection.

## Setup

Run commands from the repository root in the Python environment used for the data
pipeline:

```powershell
python -m pip install -r requirements.txt
```

The root requirements include PyTorch, psutil and the data-processing dependencies. The
recorded run used CPU PyTorch 2.10 and two Torch threads. Keep compatible package versions
when loading the saved preprocessing artifact.

The established baseline evaluation and inference helpers are restored under `model/base/`.
Neural metrics reuse them. The frozen logistic comparison always uses its original feature
files and original preprocessing contract, even when the new neural experiment uses a
different preprocessing profile.

## Focused Preprocessing Repair (`log_bytes`)

`log_bytes` derives the canonical numeric features first, then applies `log1p` to observed
forward/backward byte counts, byte rate, total bytes, bytes per packet and the
forward/backward byte ratio before fitting streaming means and scaling. Missingness
indicators and the existing 65-feature order are preserved.

All real training rows, the established split assignments, seed 42, architecture and loss
weights remain unchanged. The repair addresses extreme-counter scaling; it does not
resolve identical opposite-label HIKARI measurements or guarantee generalization.

Preparation streams the cleaned inputs through the existing split rules and recreates
model-local feature files. It does not require deleted canonical intermediate split
folders or overwrite the established feature outputs. The repair supports only the raw
experiment. A new autoencoder is fitted with the same transform; old network weights must
not consume the new feature values.

## Combined Reliability and Model Comparison (`reliable_log_bytes`)

The `reliable_log_bytes` experiment replays the original ToN-IoT CSVs to attach recorded
directional IP-byte evidence to cleaned rows. It marks contradictory payload-byte
measurements missing, invalidates their dependent byte rate and derived ratios, then
applies the six logged byte features described above. Rows without valid recorded evidence
remain unassessed.

All real rows and the existing train/validation/test/unseen assignments are retained.
Evidence and source metadata never become predictive inputs.

Run the isolated comparison explicitly from the repository root:

```powershell
python -u -m model.neural.combined --prepare-only
python -u -m model.neural.combined
```

The first command prepares feature files only. The second resumes full-row training in
`output/generalization_combined/`: CPU XGBoost with external-memory histogram caching, a
benign autoencoder, and the raw MLP at learning rate 0.0003. XGBoost runs a two-round
memory/disk pilot before its 300-round ceiling.

The MLP and tree are compared by validation macro dataset F1, then macro recall, at the
same pooled benign FPR limit of 1%. Only the selected backend is scored on test and unseen
test. Candidate validation reports are under `candidates/`; selected metrics and
per-source breakdowns are under `selected/`. The exported bundle under `final_model/`
contains `classifier.ubj` if XGBoost wins or `classifier.pt` if the MLP wins, alongside
the shared autoencoder and matching preprocessor. Re-running the command resumes verified
steps. No accuracy gain is claimed until the full run completes.

## Models and Feature Contract

| Component | Architecture | Role |
| --- | --- | --- |
| MLP | 65 -> 128 -> 64 -> 32 -> 1; LayerNorm, ReLU, dropout 0.1 | Supervised binary attack decision |
| Autoencoder | 65 -> 64 -> 16 -> 64 -> 65; ReLU hidden layers | Reconstruction-error novelty flag, trained on benign rows only |

The frozen real-training preprocessor supplies 30 scaled numeric features, 30 missingness
indicators and five protocol columns. Numeric model inputs are clipped to [-10, 10]
consistently during training and inference. Use the ordered `model_features` in the export
contract; IP addresses, timestamps, labels, source identity and attack annotations are
metadata, never predictive inputs.

The MLP and autoencoder are trained independently. The autoencoder neither feeds
embeddings into the MLP nor changes its binary predictions. `attack_score` is an
uncalibrated logit; `novelty_score` is reconstruction MSE. An unknown flag is a monitoring
signal and does not confirm an attack or authorize blocking.

## Training and Resuming

### Champion Universal XGBoost (`repaired_tree.py`)

For the curated `data_repair_v2` corpus (`UNIVERSAL_NO_BYTES_FEATURES`, NaN-aware streaming
`ExtMemQuantileDMatrix`, `NZ-ToN` zero-byte filtering, and filtered `selection`/`calibration`):

```powershell
# Full streaming training (400 rounds, depth 7):
python -u -m model.neural.repaired_tree --experiment-dir model/neural/output/data_repair_v2 --num-rounds 400 --max-depth 7 --nthread 6

# Fast re-selection, calibration, and novelty audit on an existing checkpoint:
python -u -m model.neural.repaired_tree --experiment-dir model/neural/output/data_repair_v2 --reuse-booster model/neural/output/data_repair_v2/tree_repaired/model_400.ubj --nthread 6
```

### Legacy Neural / `raw_only` CLI

The historical `ids.ipynb` notebook has been retired; use the CLI equivalent for `raw_only`
MLP/autoencoder experiments (`FEATURE_PROFILE = 'log_bytes'`, output under
`output/repair_log_bytes/` without overwriting `output/main/`):

```powershell
python -u -m model.neural.raw_only --feature-profile log_bytes
```

This prepares the repair inputs, trains or resumes the two raw models, evaluates all three
real evaluation partitions and exports the selected raw classifier with its novelty model.
It does not queue the three supplementary experiments. `--follow-pid PID` is available
only for handing off an already running compatible all-experiments launcher after its raw
training finishes; it is unnecessary for a normal run.

Training reads bounded buffers with no dataset row cap. Loss weights temper source size,
balance available binary classes within each source and temper attack-family size. They
change loss contributions rather than physically downsampling ToN-IoT or deleting real
training rows. The autoencoder uses only benign rows and source weights. AdamW defaults
are learning rate 0.001, weight decay 0.0001 and minibatch size 2,048.

| Setting | MLP | Autoencoder |
| --- | --- | --- |
| Epoch ceiling | 100 | 50 |
| Early-stopping patience | 10 | 10 |
| Significant-improvement tolerance for new runs | 0.0001 | 0.000001 |
| Checkpoint criterion | Macro dataset attack recall at the validation FPR budget; ties use lower log loss | Lowest benign validation MSE |
| Completed epochs in saved legacy run | 36 | 24 |
| Selected epoch in saved legacy run | 26 | 22 |

Any better checkpoint can be saved even if its gain is too small to reset patience. The
saved legacy autoencoder used tolerance 0.0001, which was large relative to its final MSE.
New runs use the separate `novelty_min_delta=0.000001`; the MLP's tolerance is unchanged.
Because the repair also changes AE inputs, any novelty improvement cannot be attributed
solely to the tolerance correction.

Checkpoints contain optimizer state, random states and the completed-buffer cursor. An
interrupted unsaved buffer is replayed. Input, settings and code fingerprints protect
resuming; changed experiments need a fresh output directory. Source changes intentionally
invalidate legacy training-checkpoint resumption; the original frozen export remains
loadable. Do not bypass these checks or point the repair at `output/main/`.

Do not run two writers against the same output directory. `output/main/run_status.json` is
the original run-status record; the repair has its own `run_status.json`. Histories and
completion markers are stored under `raw/` and `novelty/`.

## Evaluation Snapshot

The saved `output/main/comparison.csv` reports the following binary MLP metrics. Values
are percentages. The threshold was selected using validation only, with at most 1% pooled
benign validation false positives; that budget is not guaranteed on test or unseen
traffic.

| Partition | Rows | Accuracy | Precision | Attack recall | F1 | False-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 6,702,074 | 90.85 | 99.32 | 86.02 | 92.19 | 1.00 |
| Test | 6,702,720 | 92.78 | 99.37 | 88.55 | 93.65 | 0.84 |
| Unseen test | 1,117,007 | 82.44 | 76.52 | 28.95 | 42.01 | 2.50 |

These are the recorded raw run's results, not a prediction for a changed model. Ordinary
pooled metrics are influenced by large datasets; inspect per-source and per-family
breakdowns alongside macro recall. Reserved unseen captures test capture transfer, not
guaranteed unseen attack families or universal zero-day detection. The additional
HIKARI-domain and credential-group holdout protocols are implemented but have not been
trained in this development run.

Novelty and combined monitoring rates are separate report fields. Counting `MLP attack OR
autoencoder unknown` measures monitoring coverage, not the binary detector's attack recall.
Audit reports under `output/audit/` describe feature ambiguity, extreme counters and
operating-point limits. The preprocessing and stopping corrections are implemented for new
runs; they have not been applied to the saved legacy model, and no accuracy gain has yet
been measured.

## Reuse the Export

Keep these five files together in `output/main/final_model/` for the saved model, or in
`output/repair_log_bytes/final_model/` after the repair completes:

- `classifier.pt` and `novelty.pt`: selected network weights.
- `contract.json`: ordered features, thresholds, architectures and artifact hashes.
- `preprocessor.joblib` and `preprocessor.json`: matching real-training transform.

From the repository root, score a bounded batch of existing feature rows:

```python
import pyarrow.parquet as pq
from model.neural.inference import load_detector, predict_features

detector = load_detector("model/neural/output/main/final_model")
batch = next(pq.ParquetFile(
    "data/preProcessing/outputs/general/features/test.parquet"
).iter_batches(batch_size=4096))
predictions = predict_features(batch.to_pandas(), detector)
```

Use `predict_flows(canonical_frame, detector)` for canonical rows that have not yet been
feature-transformed. Do not transform existing feature rows twice.

For a `reliable_log_bytes` export, ToN-IoT rows need valid `fwd_ip_bytes` and
`bwd_ip_bytes` from the matching flow record. Flows without `source_dataset` also need both
counters because their origin cannot be checked. Identified non-ToN rows can omit the
counters. The scorer rejects missing or invalid required evidence rather than changing
ToN's saved feature representation. These evidence fields and `source_dataset` are not
model predictors.

For the `tree_repaired` bundle (`feature_profile='universal_true_missing'`,
`classifier_architecture='gbtree'`, `true_missing_to_nan=True`), `predict_flows()` accepts
the 7 `UNIVERSAL_REQUIRED_RAW_COLS` (`src_port`, `dst_port`, `duration`,
`fwd_packets`, `bwd_packets`, `flow_packets_per_sec`, `protocol`) when
`measurement_profile=None` (default) and automatically fills unreferenced legacy
`BASE_NUMERIC` schema columns with `np.nan`; passing an explicit `measurement_profile`
(for example `'sequence_payload_v1'`) enforces `validate_measurements()`. When adapting
to a new target network with benign baseline flows, call
`calibrate_target_threshold(benign_scores, max_fpr=0.01)` from
`model.neural.universal_features`.

Predictions contain `attack_score`, binary `label`, `novelty_score`, `is_unknown` and
`status` (`attack`, otherwise `suspicious` or `benign`). Load trusted artifacts only. The
original main run artifacts and output logs are ignored by Git and must be shared
separately. Audit files under `output/audit/` are not covered by that blanket rule; check
Git status before adding diagnostic outputs.

## Verification

```powershell
python -m unittest discover -s model/neural/tests -t .
```

The tests cover metadata/weighting, independent stopping tolerances, training and
checkpoint resumption for both networks, export/reload consistency, raw-only profile
selection, counter-evidence replay and handoff behavior. End-to-end evaluation tests reuse
the restored baseline helpers. Running tests does not rerun the full-data experiment. See
[the data workflow](../../data/README.md) and
[feature preprocessing](../../data/preProcessing/feature_engineering/README.md) for input
and split policies.

## Reporting Completed Generalization Runs

The versioned v3 workflow separates checkpoint-selection and calibration data. Checkpoint
ranking uses macro source partial AUROC over 0-1% FPR; the selected neural model receives
one global cutoff fitted once on separate calibration benign observations. Calibration-
source limits are empirical and do not guarantee unseen-network FPR. XGBoost uses the same
selection rule as a comparator.

New contracts declare classifier-only operational alerts and keep AE novelty flags
separate. Reliable raw-flow scoring uses an explicit measurement profile; changing a
dataset name cannot waive required byte-counter evidence. Existing contracts retain their
historical interpretation. Full v3 training is paused; small fixture tests do not establish
a performance improvement.

The selected XGBoost comparator saved under `output/generalization_combined/selected/`
scores as follows:

| Split | Precision | Recall | F1 | FPR | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test | 99.43 | 90.04 | 94.50 | 0.78 | 0.9946 |
| Unseen | 71.39 | 52.78 | 60.70 | 5.96 | 0.8607 |

The newer MLP reached unseen recall 36.43 and logistic regression 4.71 at their saved
operating points, so neither replaced the XGBoost comparator. The separate GPU study in
[`../xgb_study/summary.md`](../xgb_study/summary.md) reports unseen F1 62.07 and recall
54.71 at 6.08% FPR — only marginally above these numbers.

Versioned runs write data preparation under
`data/preProcessing/outputs/generalization_v2|v3|v4/` and model outputs under
`model/neural/output/generalization_v2|v3|v4/`; the data outputs are Git-ignored.

Generate reports without training or changing model selection:

```powershell
python -m model.neural.reporting --root model/neural/output/generalization_v2 --output model/neural/output/generalization_v2/report.json --markdown model/neural/output/generalization_v2/report.md --alternate-fpr
```

The default experiment is `raw+scapy+aug`; use `--experiment` to select another. Missing
or incomplete seeds are reported explicitly. Source and family breakdowns include
confusion counts, precision, recall, F1, false-positive rate, and false alerts per million
benign flows. Across-seed summaries separate data signatures, protocols, and
architectures. Per-group PR-AUC is unavailable unless separately computed from scores.
Wilson intervals describe individual flows and can be optimistic when flows are
correlated.

`--alternate-fpr` is optional. For v3 it reads the already frozen 0.1% cutoff from
independent calibration, verifies the calibration artifact, and validates saved score and
ordered input hashes. It never fits a cutoff on selection or test data. Legacy runs retain
the historical validation-only diagnostic cutoff; their score checks establish
confusion-count and label-order agreement, not full row identity. Neither reporting mode
trains a model or changes the primary cutoff.

V3 exports include `calibration.json` and `calibration.freeze.json` in the hashed artifact
contract. Epoch histories include mean/max weights, effective sample size, pre-clipping
gradient norms and clipping frequency. These are diagnostics; the optimizer continues
using a global, experiment-normalized weighted loss.
