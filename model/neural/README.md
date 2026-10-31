# Neural flow IDS

This module provides an offline binary intrusion detector and a separate benign
autoencoder for novelty monitoring. The current development experiment is
**raw only, seed 42**, using the existing real-data splits and all training rows.
The saved run completed training, validation, test, unseen-test evaluation and
model export. Scapy/augmentation variants and additional holdout training remain
disabled by the notebook defaults; their code is available for later experiments.

Packet-time detection, LSTM/Transformer models, DRL mitigation and a detector-to-
response bridge are deferred. These completed-flow results do not establish
reliable zero-day detection.

## Setup and current dependency gap

Run commands from the repository root in the Python environment used for the
data pipeline:

```powershell
python -m pip install -r model/neural/requirements.txt
```

The requirements add PyTorch and psutil to the root dependencies. The recorded
run used CPU PyTorch 2.10 and two Torch threads. Keep compatible package versions
when loading the saved preprocessing artifact.

**Current checkout limitation:** `model/base/` contains saved output artifacts,
but `evaluation.py` and `inference.py` are absent. Neural evaluation imports
metrics from `model.base.evaluation`; the logistic comparison also imports its
inference helper. Restore those established source files before rerunning neural
evaluation, finalization, the complete notebook or the raw-only launcher. Saved
reports remain available, and exported neural inference through this module's
`inference.py` does not require those baseline helpers. Documentation changes do
not restore the missing code.

## Models and feature contract

| Component | Architecture | Role |
| --- | --- | --- |
| MLP | 65 -> 128 -> 64 -> 32 -> 1; LayerNorm, ReLU, dropout 0.1 | Supervised binary attack decision |
| Autoencoder | 65 -> 64 -> 16 -> 64 -> 65; ReLU hidden layers | Reconstruction-error novelty flag, trained on benign rows only |

The frozen real-training preprocessor supplies 30 scaled numeric features,
30 missingness indicators and five protocol columns. Numeric model inputs are
clipped to [-10, 10] consistently during training and inference. Use the ordered
`model_features` in the export contract; IP addresses, timestamps, labels, source
identity and attack annotations are metadata, never predictive inputs.

The MLP and autoencoder are trained independently. The autoencoder neither feeds
embeddings into the MLP nor changes its binary predictions. `attack_score` is an
uncalibrated logit; `novelty_score` is reconstruction MSE. An unknown flag is a
monitoring signal and does not confirm an attack or authorize blocking.

## Training and resuming

Open [ids.ipynb](ids.ipynb). It separates preparation, benign autoencoder
training, raw classifier training, evaluation/export and reload examples.
`EXPERIMENTS = ['raw']` and `RUN_HOLDOUTS = False` define the current scope.

After restoring the baseline helpers described above, the command-line
equivalent for the current scope is:

```powershell
python -u -m model.neural.raw_only
```

This trains or resumes the two raw models, evaluates all three real evaluation
partitions and exports the selected raw classifier with its novelty model.
It does not queue the three supplementary experiments. `--follow-pid PID` is
available only for handing off an already running compatible all-experiments
launcher after its raw training finishes; it is unnecessary for a normal run.

Training reads bounded buffers with no dataset row cap. Loss weights temper
source size, balance available binary classes within each source and temper
attack-family size. They change loss contributions rather than physically
downsampling ToN-IoT or deleting real training rows. The autoencoder uses only
benign rows and source weights. AdamW defaults are learning rate 0.001, weight
decay 0.0001 and minibatch size 2,048.

| Setting | MLP | Autoencoder |
| --- | --- | --- |
| Epoch ceiling | 100 | 50 |
| Early-stopping patience | 10 | 10 |
| Absolute significant-improvement tolerance | 0.0001 | 0.0001 |
| Checkpoint criterion | Macro dataset attack recall at the validation FPR budget; ties use lower log loss | Lowest benign validation MSE |
| Completed epochs in saved run | 36 | 24 |
| Selected epoch | 26 | 22 |

Any better checkpoint can be saved even if its gain is too small to reset
patience. The audit found that the autoencoder's absolute tolerance is large
relative to its final MSE; the saved best checkpoint is valid, but its stopping
policy needs a separate controlled review before a future run.

Checkpoints contain optimizer state, random states and the completed-buffer
cursor. An interrupted unsaved buffer is replayed. Input, settings and code
fingerprints protect resuming; changed experiments need a fresh output directory.
Do not run two writers against the same output directory. `output/main/run_status.json`
is the run-status record; histories and completion markers are stored under
`raw/` and `novelty/`.

## Evaluation snapshot

The saved `output/main/comparison.csv` reports the following **binary MLP**
metrics. Values below are percentages. The threshold was selected using
validation only, with at most 1% pooled benign validation false positives; that
budget is not guaranteed on test or unseen traffic.

| Partition | Rows | Accuracy | Precision | Attack recall | F1 | False-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 6,702,074 | 90.85 | 99.32 | 86.02 | 92.19 | 1.00 |
| Test | 6,702,720 | 92.78 | 99.37 | 88.55 | 93.65 | 0.84 |
| Unseen test | 1,117,007 | 82.44 | 76.52 | 28.95 | 42.01 | 2.50 |

These are the recorded raw run's results, not a prediction for a changed model.
Ordinary pooled metrics are influenced by large datasets; inspect per-source
and per-family breakdowns alongside macro recall. Reserved unseen captures test
capture transfer, not guaranteed unseen attack families or universal zero-day
detection. The additional HIKARI-domain and credential-group holdout protocols
are implemented but have not been trained in this development run.

Novelty and combined monitoring rates are separate report fields. Counting
`MLP attack OR autoencoder unknown` measures monitoring coverage, not the binary
detector's attack recall. Audit reports under `output/audit/` describe feature
ambiguity, extreme counters and operating-point limits; proposed fixes have not
been applied to this saved model.

## Reuse the export

Keep these five files together in `output/main/final_model/`:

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

Use `predict_flows(canonical_frame, detector)` for canonical rows that have not
yet been feature-transformed. Do not transform existing feature rows twice.
Predictions contain `attack_score`, binary `label`, `novelty_score`, `is_unknown`
and `status` (`attack`, otherwise `suspicious` or `benign`). Load trusted artifacts
only. The main run artifacts and output logs are ignored by Git and must be
shared separately. Audit files under `output/audit/` are not covered by that
blanket rule; check Git status before adding diagnostic outputs.

## Verification commands

```powershell
python -m unittest model.neural.test_data model.neural.test_training model.neural.test_raw_only
```

The tests cover metadata/weighting, training and checkpoint resumption,
export/reload consistency and raw-only handoff behavior. End-to-end evaluation
tests also need the missing baseline helpers noted above. Running tests does not
rerun the full-data experiment. See [the data workflow](../../data/README.md) and
[feature preprocessing](../../data/preProcessing/feature_engineering/README.md)
for input and split policies.
