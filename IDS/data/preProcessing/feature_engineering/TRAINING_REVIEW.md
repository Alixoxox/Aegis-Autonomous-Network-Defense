# Training partition review — 2026-10-17

Verified directly against `C:\Users\moizh\Downloads\train.parquet` using
`5-features.py profile`. The file is 844,599,819 bytes and contains 18,843,764 rows,
25 row groups, and the canonical 32-column schema.

## Labels and sources

- Benign (0): 16,604,492 rows.
- Attack (1): 2,239,272 rows, approximately 11.88%.
- Unknown/other labels: none.
- Source identifiers present: 23.

Counts match Person 2's final split report. No validation, test, unseen-test,
unknown-label, or augmented files were used for fitting. The training file's split
membership relies on Person 2's assignment logic; this audit does not establish
cross-partition duplicate or capture independence.

## Missing inputs

| Training measurements | Missing percentage |
| --- | ---: |
| Protocol and directional packet counts | 0% |
| Duration and directional bytes | About 0.39% |
| Flow rates | About 0.75% |
| Source port | 27.47% |
| Destination port | 0.97% |
| Directional packet length means | 5.58% |
| Packet length statistics, IAT statistics, TCP flags | About 16.50–16.51% |

Source-level profiling confirms structural gaps: the UWF source groups lack directional
packet length means and several statistics/flags; original UNSW lacks several
statistics/flags; the CIC-2018 sources lack source ports. These missing values are not
interpreted as measured zeros. Raw IPs are 26.80% missing and excluded from observations;
attack technique is 99.30% missing, is a target annotation, and is also excluded.

Keep the documented baseline of 24 numeric inputs, six deterministic derived features,
protocol encoding, and 30 missing indicators. This selection has not been optimized using
model performance. Source-specific missingness may reveal collection identity; assess
generalization with the held-out sources and capture boundaries, and compare a reduced
common-feature baseline during modeling.

## Fitting and handoff

Use the full-training `--streaming` method: mean imputation, standard scaling, and
training-fitted one-hot protocol encoding. It reads all training rows and does not
approximate medians or sample the training partition.

Generated outputs, ignored by Git:

- `outputs/features/train_profile/`: inspection, overall missing values, source-level
  missing values, and labels by source.
- `outputs/features/preprocessor.joblib`: reusable fitted transformation.
- `outputs/features/preprocessor.json`: ordered model features, fitting policy, dependency
  versions, row count, and all-missing feature list.
- `outputs/features/artifact_validation.json`: save/reload validation results.

Fitting completed on all 18,843,764 training rows. The artifact outputs 196 columns: 30
scaled numeric features, 30 missing indicators, and 136 protocol categories. None of the
numeric features was entirely missing across training. All seven automated tests passed.
After reloading the actual artifact, 51,200 rows (the first 2,048 from each of 25 row
groups) produced finite outputs of the expected shape. This validates a sample across row
groups, not every transformed row. Full transformed dataset export remains Person 2's
integration step.

The artifact requires the accompanying `feature_engineering` Python package to be
importable. Use the documented CLI for transformations. Give Person 2 both artifact files
and the feature schema. Validation/test and Scapy data must be transformed using the
saved artifact without calling `fit` again. Retained raw metadata and labels must never be
included among model observation columns.
