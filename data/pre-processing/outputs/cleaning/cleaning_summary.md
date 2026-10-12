# Stage 4 cleaning

Rows: 25,806,855. Columns: 32.

Unknown binary labels: 11,847.

Reload with `pd.read_parquet(path, dtype_backend="pyarrow")` to retain compact nullable columns. Or use `utils.cleaning.load_clean_dataframe()` directly in Python.

Binary label: 0 = benign, 1 = attack; missing = unknown. Attack categories use cic:, unsw:, or mitre: prefixes to preserve different taxonomies. Multiple verified tactics/techniques are separated by semicolons.

Duration and flow IAT values use seconds. Rates use bytes/second and packets/second. Source-specific byte and packet accounting remains documented by source identity. Timestamps retain source offsets; local timestamps have no invented timezone.

Missing measurements are recovered or derived only where the source supports them. Invalid values become missing; absent measurements are not filled with zero.

## Getting the parquet

The cleaned parquet is not tracked in git since it is about 1.1 GB. To get it, run the pipeline through `4-cleaning.py`, which writes it to `data/pre-processing/outputs/cleaning/cleaned.parquet`. Or contact me and I'll share the file directly.

## Later modeling

Split by capture/source and time where possible before fitting imputation, encoders, scalers, feature selection, or resampling. Original UNSW and its CIC re-extraction share captures and must not leak across evaluation splits. Exclude unknown labels for supervised targets. Exclude label, attack_category, attack_technique, and source_dataset from model observations. Retain identifiers/timestamps for DRL episode construction; define actions, rewards, and transitions in the environment.

Train statistical imputers on training rows only. Fields never measured by a source need an explicit feature policy or missingness indicators; means cannot recreate packet distributions or TCP flag counts.

### Augmentation plan

Measure imbalance and establish a baseline first. Compare class weighting or training-only undersampling with constrained augmentation. Split before resampling or generating synthetic rows, and use training data only. Preserve valid feature relationships and labels; do not augment validation or test data. For DRL, preserve episode boundaries and time order instead of generating independent rows.
