# Label Noise Investigation and Conflict Cleaning

Branch: `person2-completion`
Date: 11 November 2026

## 1. Why We Did This

A colleague's Gemini analysis claimed that CIC-IDS2018 (Wednesday/Thursday) and HIKARI-2021 contain contradictory labels: rows with identical features labelled as attack in one place and benign in another.

Before adding datasets or building the DRL agent, we verified these claims using the raw CSV files and cleaned only confirmed conflicts, preserving as much data as possible.

Earlier symptoms:
- HIKARI attack recall was approximately 13% to 17%.
- CIC-2018 Wed-28 in `unseen_test` had approximately 10% recall and a high false-positive rate.

## 2. Raw Data Investigation and Cleaning Steps

1. Raw data: `Pure-Raw.zip` (3.0 GB) was inspected using Python `zipfile`. Only the required files were extracted to `v2/pure_raw_extracted/`: CIC-2018 Wed-14, Wed-21, Wed-28, Thu-22, Thu-01-03 and HIKARI.
2. Raw columns: CIC-2018 raw data does not contain `Src IP`, `Dst IP` or `Src Port`, so duplicate flows cannot be separated by host. HIKARI raw data contains IP addresses and ports.
3. Raw conflict checks (`conflict_check.py`, `conflict_check_thu01.py`) hashed rows using all available features, including Timestamp for CIC-2018 and IPs/ports for HIKARI. Groups containing both benign and attack labels were counted.

### Raw Conflict Check Results

| File | Attack Rows | Attack Rows with an Exact Benign Twin |
|---|---:|---:|
| CIC-2018 Wed-14 | 380,949 | 0% |
| CIC-2018 Wed-21 | 687,742 | 0% |
| CIC-2018 Wed-28 | 68,871 | 9.6% (6,602) |
| CIC-2018 Thu-22 | 362 | 0% |
| CIC-2018 Thu-01-03 | 93,063 | 0.0% (5 rows) |
| HIKARI-2021 | 37,696 | 91.1% (34,341) |

For Thursday-01-03, a relaxed check without Timestamp found 17.5%. This mostly captures genuinely different flows and must not be interpreted as confirmed label noise.

4. Equivalent checks were performed on the parquet files using 28 numeric features plus source information. Cleaning was performed using:
   - Wed-28: `17b-clean-wed28.py` (Timestamp included).
   - HIKARI: `16c-clean-hikari-exact.py`.

Original files in `v2/features/` were kept untouched. Cleaned data was saved in `v2/features_clean/`.

## 3. Mistake Found and Corrected: Rounding in the Hash

The first parquet conflict check used `.round(6)` on scaled features. Values in large-range columns such as IAT and duration differed by small amounts. Rounding caused genuinely different flows to appear identical.

### Wed-28 Comparison

| Check (28 Features + Timestamp) | Conflicting Rows | Attack Rows |
|---|---:|---:|
| With `.round(6)` | 118,988 | 59,441 |
| Without rounding | 13,251 | 6,612 |
| Raw reference (all 78 features) | 13,204 | 6,602 |
| Raw, only our 22 base columns | 13,233 | 6,603 |

Conclusion:
- The 28 features are sufficient to identify approximately the same conflicts as the raw data.
- Without rounding, the parquet result matches the raw reference within approximately 0.4%.
- Model training and evaluation never used this rounding operation, so earlier model results are unaffected.

### Corrected HIKARI Result

HIKARI was rechecked without rounding:
- Corrected conflicting attack rows: 33,536.
- Raw reference: 34,341.
- Difference: approximately 2.3%, because Stage-4 cleaning had already removed some duplicates.
- The earlier rounded version incorrectly removed 35,025 attack rows, meaning 1,489 extra rows were removed.
- HIKARI was rewritten using the corrected exact check.

## 4. What Was Removed

| Source | Cleaning Rule | Rows Removed |
|---|---|---|
| HIKARI | Attack rows whose exact benign twin exists; benign rows kept | Train: 23,684; Validation: 4,933; Test: 4,919; Total: 33,536 |
| HIKARI | `train_augmented` | 1 |
| CIC-2018 Wed-28 (`unseen_test`) | All rows in conflicting groups, including attack and benign rows | 13,251 (6,612 attacks) |

HIKARI is highly problematic for attack detection because approximately 91.1% of its original attack rows had exact benign twins. It is retained mainly as a benign source after cleaning.

## 5. Per-Source Diagnostic on Unseen Test

The diagnostic was performed using `18-per-source.py` and the saved LightGBM model with 28 features.

| Capture | Attacks | Recall@0.5 | False Positives | AUC | Share of Unseen False Alarms |
|---|---:|---:|---:|---:|---:|
| UWF Sum25-2 | 46,580 | 1.000 | 3,884 | 0.975 | 6.4% |
| CIC-2017 Fri DDoS | 128,027 | 0.635 | 666 | 0.857 | 1.1% |
| CIC-2017 Fri Morning (Bot) | 1,966 | 0.000 | 2,692 | 0.674 | 4.4% |
| CIC-2018 Wed-28, before cleaning | 68,857 | 0.107 | 53,684 | 0.526 | 88.1% |
| CIC-2018 Wed-28, after cleaning | 62,245 | 0.043 | 49,021 | 0.493 | 87.1% |

### Findings

- Wed-28 contributes approximately 87% to 88% of all unseen-test false alarms.
- Cleaning did not improve Wed-28 detection. Recall decreased because some removed attack rows were previously detected by the model.
- Only 9.6% of Wed-28 attack rows had exact benign twins. Therefore, the claim that every attack row has a benign twin is incorrect.
- Even without exact conflicting twins, the 28 features do not effectively separate Wed-28 attacks from benign traffic.
- CIC-2017 DDoS has AUC 0.857 but recall 0.635, indicating that the fixed 0.5 threshold may need further investigation.
- Bot has weak AUC (0.674) and only 1,966 attack rows.

## 6. Limitations

- The Thursday claim of 60.8% conflict with Liu et al.'s corrected labels could not be verified because the corrected label file was unavailable.
- The cause of Wed-28's near-chance AUC has not been established.
- Cleaning changed `unseen_test`; its scores should not be directly compared with earlier scores on the original dataset.
- The original file was retained as `unseen_test_before_wed28.parquet`.
- HIKARI cleaning removed conflicting attack rows but kept their benign twins. Whether to remove entire conflicting groups requires confirmation from Sufyan.
- Per-attack thresholds require target-network labels and are diagnostic, not directly deployable.
- Further investigation is required before using these datasets in the DRL environment.

## 7. Final Baseline on Cleaned Data

### Model Configuration

| Setting | Value |
|---|---|
| Model | LightGBM |
| Script | `data/models/10b-base-clean.py` |
| Features | 28 |
| Configuration | `--no-ports --no-missing` |
| Augmentation | Disabled |
| Data | Cleaned HIKARI and Wed-28 |
| Threshold | 0.5 |

Command executed:

`python data/models/10b-base-clean.py --no-ports --no-missing`

### Overall Evaluation Results

| Metric | Validation | Test | Unseen Test |
|---|---:|---:|---:|
| Rows | 6,697,141 | 6,697,801 | 1,103,756 |
| Attack Percentage | 62.7% | 60.1% | 21.6% |
| Precision | 0.9833 | 0.9832 | 0.6979 |
| Recall | 0.9935 | 0.9934 | 0.5473 |
| F1-score | 0.9884 | 0.9883 | 0.6135 |
| False Positive Rate | 0.0284 | 0.0255 | 0.0654 |
| AUC | 0.9970 | 0.9970 | 0.7659 |

### Unseen-Test Source-Level Results

| Source | Attack Rows | Attack Recall | Benign FPR | Benign Rows |
|---|---:|---:|---:|---:|
| CIC-2017 | 129,993 | 0.6257 | 0.0117 | 286,781 |
| CIC-2018 | 62,245 | 0.0447 | 0.0928 | 531,486 |
| UWF | 46,580 | 1.0000 | 0.0834 | 46,671 |

### Attack-Family Findings

On the unseen test:

| Attack Family | Recall | Attack Rows |
|---|---:|---:|
| DDoS | 0.6353 | 128,027 |
| Infiltration | 0.0447 | 62,245 |
| MITRE Discovery | 1.0000 | 23,720 |
| MITRE Reconnaissance | 1.0000 | 22,860 |
| Bot | 0.0000 | 1,966 |

### Baseline Interpretation

- Validation and test F1-scores are approximately 0.988, showing strong performance on these evaluation splits.
- Unseen-test F1-score is 0.6135, showing a substantial generalization gap.
- CIC-2018 unseen attack recall is only 0.0447 (4.47%).
- UWF unseen attack recall is 1.0000 (100%).
- Infiltration remains the major detection challenge, with 4.47% recall on unseen data.
- The model achieves AUC 0.7659 on unseen data, compared with 0.9970 on validation and test.

These results establish the cleaned-data baseline. They do not establish that the generalization problem has been solved. The cleaned unseen-test results must be interpreted separately from results on the earlier uncleaned dataset.

## 8. Next Steps

1. Preserve these results as the cleaned-data baseline.
2. Discuss with Sufyan whether Wed-28 should be reported separately.
3. Confirm whether entire conflicting HIKARI groups should be removed.
4. Ask whether Liu et al.'s corrected label file can be obtained.
5. Run leave-one-dataset-out evaluation.
6. Perform a `flow_iat_*` feature ablation.
7. Run the augmentation experiment (`--aug`).
8. Investigate CIC-2018 Infiltration generalization.
9. Continue dataset expansion and DRL environment development after the baseline investigation.

## 9. Relevant Project Files

### Conflict Checking and Cleaning

- `data/preProcessing/conflict_check.py`
- `data/preProcessing/conflict_check_thu01.py`
- `data/preProcessing/16-clean-conflicts.py`
- `data/preProcessing/16b-clean-hikari.py` (rounded version, superseded)
- `data/preProcessing/16c-clean-hikari-exact.py`
- `data/preProcessing/17-clean-wed28.py` (rounded version, superseded)
- `data/preProcessing/17b-clean-wed28.py`

### Model and Diagnostics

- `data/models/10b-base-clean.py`
- `data/models/18-per-source.py`

### Data Directories

- `v2/pure_raw_extracted/`
- `v2/features/`
- `v2/features_clean/`

Raw and processed datasets are not included in Git.

