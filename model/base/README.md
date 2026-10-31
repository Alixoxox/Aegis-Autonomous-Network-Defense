# Saved logistic baseline

This directory currently retains generated artifacts under `output/`. The
original training notebook and the `evaluation.py` and `inference.py` source
helpers are absent from this checkout. Restore the matching source revision
before attempting to reproduce the original runs or the neural pipeline's
evaluation and logistic comparison.

## Retained artifacts

Four supervised binary logistic-regression configurations were trained on the
same 65-feature contract:

| Output folder | Training inputs |
| --- | --- |
| `output/raw/` | Real training data |
| `output/raw_scapy/` | Real + Scapy |
| `output/raw_aug/` | Real + augmentation |
| `output/raw_scapy_aug/` | Real + Scapy + augmentation |

`output/final_model.joblib` contains the selected logistic detector. Keep its
matching `preprocessor.joblib` and `preprocessor.json` with it. The output also
contains comparison tables, per-configuration metrics, settings, and selection
metadata. These generated artifacts are ignored by Git and must be shared
separately. Load only trusted joblib files with compatible package versions.

The original baseline selected its operating threshold using validation F1.
The [neural pipeline](../neural/README.md) also saved a comparison of the frozen
raw logistic model at a validation benign false-positive budget of 1%. These
are different operating points of the same trained model; compare reports only
after checking the threshold policy.

New detector development lives in `model/neural/`. Neither baseline implements
live packet ingestion or defensive actions.
