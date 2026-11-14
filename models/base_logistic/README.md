# Saved Logistic Baseline (`models/base_logistic/`)

This directory holds generated artifacts under `output/` and the `evaluation.py` and
`inference.py` helpers restored from commit `4544ebb`. They support neural evaluation and
reuse of the saved logistic detector.

The original training notebook is not included in this checkout. Reproducing the original
logistic training runs requires that notebook from the matching history.

## Retained Artifacts

Four supervised binary logistic-regression configurations were trained on the same
65-feature contract:

| Output folder | Training inputs |
| --- | --- |
| `output/raw/` | Real training data |
| `output/raw_scapy/` | Real + Scapy |
| `output/raw_aug/` | Real + augmentation |
| `output/raw_scapy_aug/` | Real + Scapy + augmentation |

`output/final_model.joblib` contains the selected logistic detector. Keep its matching
`preprocessor.joblib` and `preprocessor.json` with it. The output also contains comparison
tables, per-configuration metrics, settings, and selection metadata.

These generated artifacts are ignored by Git and must be shared separately. Load only
trusted joblib files with compatible package versions.

## Operating Threshold

The original baseline selected its operating threshold using validation F1. The
[neural pipeline](../neural/README.md) also saved a comparison of the frozen raw logistic
model at a validation benign false-positive budget of 1%. These are different operating
points of the same trained model; compare reports only after checking the threshold policy.

## Comparison Provenance

The frozen logistic comparator always uses the original feature Parquets and checks both
preprocessing artifact hashes. A neural candidate's logged or otherwise rescaled columns
must never be fed to the old logistic weights, even if the feature names are unchanged.

Cached comparison provenance includes the original evaluation-file footers, preprocessing
hashes, detector hash and helper code hashes. A mismatch requires a fresh experiment output
directory.

## Reload the Detector

From the repository root, reload the existing detector without retraining:

```python
from models.base_logistic.inference import load_detector, predict_features

detector = load_detector("models/base_logistic/output/final_model.joblib")
# feature_frame contains rows transformed with the matching original artifact.
predictions = predict_features(feature_frame, detector)
```

## Scope

New detector development lives in [models/xgboost_final/](../xgboost_final/README.md) and [models/neural/](../neural/README.md). Neither baseline implements live packet
ingestion or defensive actions.
