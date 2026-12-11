# Stage 4 cleaning

Summary of the cleaned dataset produced by the Stage 4 cleaning pipeline. The output contains
25,806,855 rows and 32 columns.

## Dataset

| Metric | Value |
| --- | ---: |
| Rows | 25,806,855 |
| Columns | 32 |
| Unknown binary labels | 11,847 |

- Binary label: 0 = benign, 1 = attack; missing = unknown.
- Attack categories use `cic:`, `unsw:`, or `mitre:` prefixes to preserve different taxonomies.
- Multiple verified tactics or techniques are separated by semicolons.

## Units and conventions

- Duration and flow IAT values use seconds.
- Rates use bytes/second and packets/second.
- Source-specific byte and packet accounting remains documented by source identity.
- Timestamps retain source offsets; local timestamps have no invented timezone.
- Missing measurements are recovered or derived only where the source supports them.
- Invalid values become missing; absent measurements are not filled with zero.

## Loading

Load with `pd.read_parquet(path, dtype_backend="pyarrow")` to retain compact nullable columns,
or call `utils.cleaning.load_clean_dataframe()` directly in Python.

## Obtaining the parquet

The cleaned parquet is not tracked in git since it is about 1.1 GB. Run the pipeline through
`4-cleaning.py`, which writes it to `data/preProcessing/outputs/cleaning/cleaned.parquet`.
Alternatively, contact me for a direct copy.

## Later modeling

- Split by capture/source and time where possible before fitting imputation, encoders, scalers,
  feature selection, or resampling.
- Original UNSW and its CIC re-extraction share captures and must not leak across evaluation
  splits.
- Exclude unknown labels for supervised targets.
- Exclude label, attack_category, attack_technique, and source_dataset from model observations.
- Retain identifiers/timestamps for DRL episode construction; define actions, rewards, and
  transitions in the environment.
- Train statistical imputers on training rows only.
- Fields never measured by a source need an explicit feature policy or missingness indicators;
  means cannot recreate packet distributions or TCP flag counts.

### Augmentation plan

- Measure imbalance and establish a baseline first.
- Compare class weighting or training-only undersampling with constrained augmentation.
- Split before resampling or generating synthetic rows, and use training data only.
- Preserve valid feature relationships and labels; do not augment validation or test data.
- For DRL, preserve episode boundaries and time order instead of generating independent rows.
