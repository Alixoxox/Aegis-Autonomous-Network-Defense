# Verification Report (branch fix/eval, Part 02)

Reviewer: Sania. Scope: commits 9dfa8ba and 9f96fda on `fix/eval`, `docs/evaluation-benchmark-protocol.md`, `reports/benchmark_v1` and `v2`, `models/evaluation/` (thresholds, overlap, metrics, test-access ledger), `data/preProcessing/utils/splits.py`, `PROGRESS.md`.

Not reviewed yet: `models/xgboost_final/train.py`, `models/neural/` training code, `models/hybrid/engine.py`, augmentation and Scapy generation code.

Tests: `pytest models/evaluation/tests` gave 14 passed and 1 failed. The failure (`test_guardrail_alerts_below_threshold_and_excludes_port_445`) is an environment error: `decisions.py` imports `models.xgboost_final.features`, whose package `__init__` imports `inference.py`, which imports `torch`; torch is not installed on the reviewer machine. It is not evidence of a logic bug. Re-run in the GPU environment.

## 1. What is sound

- Protocol design: separate train, selection, calibration, test, diagnostic and external splits; threshold chosen on calibration only; exact full-row overlap gate (0 for all 15 split pairs); mandatory per-source reporting.
- The report discloses its own weaknesses (near-duplicates, label conflicts, observation-grouped sources, guardrail informed by test misses).
- Within-split label-conflict check hashes the exact feature vector without rounding.
- `metrics.py` uses standard `roc_auc_score`.
- Independent check on HIKARI-2021: our raw CSV check found 34,341 of 37,696 attack rows with an exact benign twin. `capture_map.json` lists 3,355 HIKARI2021 attack rows in total (2,371 + 271 + 244 + 469), and 37,696 - 34,341 = 3,355, so the conflicting attack rows were removed by design: `splits.py` documents a HIKARI raw-conflict quarantine driven by QualityReader (quality_manifest) in `generalization.prepare()`.

## 2. Discrepancies

| # | Issue | Evidence | Severity |
|---|---|---|---|
| 1 | Test is documented as read once, but was read repeatedly | `test_access.json` has 4 entries, all `allow_reread: true`; the documented CLI command itself passes `--allow-reread`, which bypasses the check at `evaluate.py` line 298 | High |
| 2 | Benchmark content hash of the first ledger entry differs from the later ones | first entry hash `c209...`, later entries `b91b...`; the reason is not documented | Medium (question) |
| 3 | Guardrail cutoffs were informed by test misses; threshold origin not verified | report states guardrail cutoffs were informed by earlier test miss autopsies; threshold 0.3836 is frozen (`external_frozen`) and said to follow `macro_median_5pct_fpr`, but the harness does not re-derive it from calibration | High (guardrail) |
| 4 | Test is not a fresh holdout | `PROGRESS.md`: "Test and unseen have already been scored once"; report: "a fresh capture-disjoint holdout is still required" | High |
| 5 | Headline recall gain is a policy change, not retraining | report: 39.2% to 84.5% recall came from threshold policy plus guardrail; AUROC unchanged at 0.9747 | High |
| 6 | Per-source AUROC differs between benchmark v1 and v2 while pooled AUROC and per-source recall/FPR are identical | e.g. CIC17 DDoS 0.882 to 0.982, UWF Sum25-2 0.651 to 0.420, DAPT 0.625 to 0.887; `metrics.py` is standard, so scores or grouping changed; unexplained | Medium |
| 7 | Pooled F1 hides weak sources | pooled F1 85.4%, macro F1 67.1%, CIC18 Fri-23 F1 4.6%; CIC17 PortScan+DDoS is 62.0% of test attacks | Medium |
| 8 | Test is not capture-disjoint for observation-grouped sources | 14 shared sources (HIKARI, UNSW, BCCC, enterprise), 783,927 test rows; 12.66% test rows have a 21-feature match in train | Medium |
| 9 | Split policy changed many times | `_VALID_POLICIES`: legacy, coverage_v4 to v8 | Medium |
| 10 | CIC-2018 Wed-21, Fri-16 and Thu-01-03 are quarantined; our raw check found 0% exact conflict in Wed-21 and Thu-01-03 | `splits.py` `_source_split`; `conflict_check.py`; reason not documented | Question |
| 11 | External labels manually corrected | attacker IP 192.168.61.51 inverted; the older 97.95% precision result is not reproduced by the corrected view | Low |
| 12 | `PROGRESS.md` status is stale | dated 2026-11-05, says comparison with teammate data pending | Info |
| 13 | `decisions.py` imports the whole `xgboost_final` package (and torch) only for `apply_true_missingness` | traceback of failed test | Low |
| 14 | `col05` chosen among 8 settings on 6 LODO folds | `PROGRESS.md`; margin small, author notes it is not definitive | Info |

## 3. Independent checks by the reviewer

- CIC-2018 Wed-28 (raw CSV, exact match including Timestamp): 13,204 conflicting rows, 6,602 attack rows (9.6% of attacks). Relaxed match without Timestamp: 22.5%. `PROGRESS.md` reports 24.66% of attack rows with exact 65-feature vectors under both labels (no timestamp), which is consistent with our relaxed figure.
- Parquet hash without rounding reproduces the raw result (13,251 rows, 6,612 attacks). A hash with `.round(6)` on scaled features over-counted (118,988 rows), so rounding must not be used in conflict checks.
- A LightGBM model trained on our split scores Wed-28 at AUC 0.526 (0.493 after removing exact twins) and Wed-28 causes about 87 to 88% of unseen false alarms. The author's own audit states that 85 to 90% recall at 1% FPR is impossible on this capture.
- Our models (LightGBM, XGBoost, Random Forest) all reach unseen F1 about 0.61; threshold tuning and per-dataset normalization did not help. This agrees with the author's leave-one-dataset-out result (mean F1 0.25, mean recall 20%, mean AUROC 0.73).

## 4. Claim versus evidence

The pipeline diagram claims that an autoencoder guard detects zero-day attacks. The author's own study (`PROGRESS.md`, Step 6) rejected the XGBoost-or-autoencoder rule: AE mean AUROC 0.635 versus XGBoost 0.726, DAPT2020 AE AUROC 0.3555 (below chance), HIKARI-2021 FPR 100%, and the combined rule raised mean FPR to 25 to 27%. The zero-day claim is therefore not supported by current results and should be presented as a design goal, not a result.

## 5. Questions for the author

1. Why was the test split read repeatedly and why did the manifest hash change after the first read?
2. On which data was the threshold 0.3836 chosen, and can it be re-derived from the calibration split?
3. Why do per-source AUROC values differ between benchmark v1 and v2?
4. Why are CIC-2018 Wed-21, Fri-16 and Thu-01-03 quarantined?
5. Which dataset will be the fresh zero-day holdout (it needs a large number of both benign and attack rows; PDMFC has only 49,515)?
6. Does the LSTM use sequences, and how are they built given missing IPs and unreliable timestamps?

## 6. Next review steps

`xgboost_final/train.py`, `models/neural/pipeline/core/training.py` and `data.py` (scaler fit on train only, augmentation only on train, checkpoint selection on the selection split), and the Scapy generation code.

## 7. Round 2: training code (grep-level review only)

Reviewed by pattern search in `models/xgboost_final/train.py` and `models/neural/pipeline/core/training.py`; files were not read in full.

Sound:
- XGBoost best round is chosen on `selection.parquet` only; early stopping uses `selection_score` with `min_delta` and patience; thresholds are calibrated on `calibration.parquet` only; the autoencoder error cutoff is calibrated on benign calibration flows.
- Selection score is source-balanced (macro AUROC plus low-FPR F1), not pooled.
- Neural training states it never receives test or unseen-test data; checkpoint resume verifies a SHA-256 of `best.pt`.

Open points:
1. Neural code uses the `selection` split under `low_fpr_v3`/`shared_cutoff_v4` but a `validation` split otherwise, with default metric `macro_recall`, which needs a threshold built from benign validation data. Confirm that file is disjoint from test and unseen.
2. Under `shared_cutoff_v4` the checkpoint score is recall at a threshold derived from the same selection data (role `selection_diagnostic_only`). Not test leakage, but checkpoint selection may be optimistic.
3. `numeric_clip` is still a parameter of `train.py` although the report says numeric clipping was removed. Check its default.
4. Scaler/imputer fitting and augmentation are not in these files; not yet verified.

These checks do not remove findings 1 to 5 of section 2: the test split was read repeatedly and threshold/guardrail choices were informed by test misses.

## 8. Round 2b: scaling and augmentation (grep-level)

Closed:
- `numeric_clip` defaults to `None` in `train.py` (lines 77, 176, 351), consistent with the claim that clipping was removed.
- Imputer/scaler fitting is streamed over real training rows only (`pipeline.py` line 156, `data.py` lines 391 and 397, `preprocessor.json` policy).
- Training files (R, A = `train_augmented.parquet`, S = Scapy) are separate from evaluation files, which exclude `train` (`data.py` line 457); training weights use real counts only (line 87).
- The experiment grid in `data.py` (raw, raw+scapy, raw+aug, raw+scapy+aug) matches the planned runs.

Still open:
1. `data/preProcessing/8-augment-train.py` was rewritten (224 lines, previously 65). Confirm synthetic rows are generated only from real training rows.
2. Confirm `splits.py` (line 356, `is_synthetic`) keeps synthetic rows out of selection, calibration and test.
3. `raw+aug+scapy` and `raw+scapy+aug` are duplicate keys for the same experiment.
4. Neural `learning_rate` is 0.0003 (line 492); relevant when resuming checkpoints.
5. `pipeline.py` has both a mean/std scaler and a median/IQR variant; confirm which is the default.

## 9. Round 2c: augmentation donors and quarantine rules (grep-level)

Closed:
- `8-augment-train.py` only accepts real training donors (binary label, not synthetic, no pdmfc/scapy/synthetic source, partition equals train) and rejects input paths named validation, selection, calibration, test, unseen or external. Output contains additions only.
- Synthetic rows are excluded in the family protocol and routed to train by the coverage source policy.
- HIKARI raw-conflict quarantine is documented in `splits.py` and matches our independent raw check by count (3,355 HIKARI attack rows remain).

New observations:
1. CIC-2018 20-Feb attack rows with zero forward and backward bytes are quarantined because they are indistinguishable from benign handshakes. This removes hard attacks from train and should be disclosed.
2. ToN flows within 300 seconds of a day boundary, or with missing or negative duration, are quarantined (good leakage hygiene).
3. `augment_train` defaults to `numeric_clip=10.0` while `train.py` defaults to `None`; confirm what the augmentation clip affects.
4. The NOTE in `splits.py` lists three quarantine paths but only two were visible; the third is still to be read.
5. If synthetic rows keep the donor `source_dataset`, they follow that source's split; confirm they inherit `train` only.

## 10. Round 2d: quarantine paths (grep-level)

Closed:
- The three quarantine paths in `splits.py` are: (1) HIKARI raw-conflict via `QualityReader`, (2) UWF non-binary labels, (3) ToN masking, which masks payload/rate fields and does not quarantine rows.
- HIKARI quarantine uses exact within-export full-raw-field matches (IPs and ports included), the same criterion as our independent raw check. Relaxed or cross-export matches are diagnostic only. The manifest is verified by SHA-256 signature, policy and canonical file hash, and ambiguous row ordinals stay unresolved instead of being quarantined.

Open:
1. UWF quarantine depends on a single line; the code comment warns it silently disappears if moved. Check that a test covers it.
2. `curation_manifest.json` is audit-only and is never passed to `prepare()` or `QualityReader`, so its totals are not checked against enforcement.
3. `prepare()` defaults `quality_manifest=None`; HIKARI quarantine applies only when a manifest is passed. Verify the default pipeline passes it and that the final manifest (`data_quality_v2_final`, not v1) is used.

## 11. Round 2e: reproducibility of HIKARI quarantine

- `prepare()` and the CLI default `quality_manifest`/`--quality-manifest` to `None`, so HIKARI raw-conflict quarantine only applies when the flag is passed.
- `quality_manifest.json` is not in the repository, and no doc (`docs/`, `PROGRESS.md`, `CONTEXT.md`, `AGENTS.md`) mentions the flag or the command used to build `data_repair_v5`.
- The existing `data_repair_v5` data is consistent with the quarantine having been applied (3,355 HIKARI attack rows, matching our raw check), so current results are not affected.
- Anyone rebuilding the data without the flag would silently get about 34,341 conflicting HIKARI attack rows back. Severity: medium (reproducibility, not leakage).
- Requested: commit or link the final manifest, document the exact build command, and warn or fail when the flag is missing.

## 12. LSTM (branch `ammar`), first pass (notebook cells exported, pattern search only)

Findings:
- The model is a `TabularBiLSTMClassifier` over the 21 canonical features of a single flow (feature tokens, BiLSTM, head). It is not a temporal model. The notebook explicitly rejects cross-flow sliding windows (they leak across capture boundaries, fail when `src_ip` or `timestamp` are null, e.g. CIC-2018 Wed, and break the stateless `(B, 21) -> (B, 1)` inference contract). Window-overlap and history-reset concerns therefore do not apply, but it should be described as a feature-token BiLSTM, not as sequence modelling.
- The notebook contains 10 architecture and runtime self-tests (gradients, save/reload, `freeze_backbone`); they are stated to pass and were not re-run.
- It supports the Stage B layout (`data_repair_v5/features`) and the Stage A/V2 layout. Docs state test and diagnostic are never used for early stopping or threshold selection; not yet confirmed in code.

Open:
1. Stage A/V2 layout reuses `validation` for both checkpoint selection and calibration.
2. Fallback derives validation and calibration from `train.parquet` row groups, or by row-index hashing when fewer than 5 row groups exist; row groups do not align with sources and row hashing splits adjacent flows. Verify which path runs.
3. In Stage A, `unseen_test` is given the `diagnostic` role.
4. Hard-coded Drive/Colab paths reduce reproducibility.
5. Packaging: other architectures are `.py` modules in the pipeline, this one is a notebook; the branch adds 60 files and about 53,900 lines (training outputs and reports) unrelated to the LSTM.
6. Not yet reviewed: training loop, checkpoint selection rule, threshold calibration, class-weight source, shuffle buffer.

## 13. LSTM round 2: splits, checkpointing and calibration (pattern search of exported notebook cells)

Consistent with the benchmark protocol:
- Checkpoint selection and early stopping use the selection/validation split (patience from CONFIG); the best checkpoint is reloaded afterwards; the selection metric includes macro AUROC across dataset families.
- Operating points (pooled 1% and 5% FPR, optimal F1, macro-median 5% FPR) are computed on the calibration split only, and the docstring states test and diagnostic are never used. The macro-median 5% FPR point matches the champion contract and the protocol default for new architectures.

Open:
1. Fallback when only train and test exist: validation and calibration are carved from `train.parquet` by random row-group permutation (7.5% each), or by a Knuth hash of the row index (85/8/7) when fewer than 5 row groups exist. Row groups are not source-aligned and the hash scatters adjacent flows, so selection and calibration scores would be optimistic. Confirm this path did not produce reported results; it should fail or warn loudly.
2. Without a calibration split, operating points silently default to 0.0 (`calibrate_operating_points`); depending on whether scores are probabilities or logits this flags every flow or equals 0.5. It should raise an error.
3. The Stage A/V2 layout reuses validation for both selection and calibration.
4. `ton_nonzero_mask` (ToN zero-byte filter) is applied in the streaming reader; confirm it is not applied to evaluation splits.
5. The notebook computes its own thresholds, while the protocol says adapters must not apply their own threshold or guardrail under the harness. An adapter wrapper is needed for benchmark comparison.
6. Training weights come from (source_dataset, label) counts; confirm they use training rows only.

## 13. LSTM round 2: data path, calibration and results (from the notebook's saved outputs)

Closed:
- The saved run used the Stage B layout (`01-Cleaned.zip`, `data_repair_v5`): train 25,738,740 rows in 786 row groups plus separate selection, calibration, test, diagnostic and external_test files. The random row-group and hash fallbacks did not run.
- Calibration used `calibration.parquet` (2,853,150 rows). Row counts of test (2,858,816), diagnostic (3,683,624) and external (49,515) equal benchmark_v2, so the ToN zero-byte filter was not applied to evaluation.

Findings:
1. The selected threshold (`macro_median_5pct_fpr`, +1.2617) gives a pooled calibration FPR of 19.58% (recall 67.58%) but a test FPR of 2.48%. The "5% FPR" label does not describe the pooled operating point, and the calibration and test benign mixes appear to differ strongly.
2. The notebook evaluates test, diagnostic and external itself, outside the harness, so `test_access.json` has no entry for these reads.
3. The comparison table hard-codes approximate values for Pillars 1 to 3 (for example ~42.30%, ~79.60%, ~71.20%, >15.00%). They are not computed here and come from other splits; they must not be presented as measurements.
4. The "Zero-Day" columns use the `diagnostic` split, which the protocol defines as development-exposed and not a fresh zero-day holdout.
5. The "+ Guardrail" rows use the champion guardrail whose cutoffs were informed by test misses; they are not clean.
6. `NUMERIC_CLIP` is 10.0 in the notebook config, while the data repair is documented as having removed clipping and `train.py` defaults to `None`.
7. Validation loss swings between 0.27 and 0.60 and stays well above training loss; the best epoch is chosen by macro AUROC, which varies between 0.79 and 0.88.
8. Each epoch prints 17,443,228 rows, while the selection split has 3,855,369 rows; confirm what is counted.

Results (single run, threshold from calibration):

| Split | Metric | LSTM | Champion |
| --- | --- | --- | --- |
| test | AUROC | 0.9168 | 0.9747 |
| test | recall / FPR | 50.33% / 2.48% | 84.51% / 2.58% |
| test | F1 | 61.68% | 85.42% |
| diagnostic | AUROC | 0.8534 | 0.9540 |
| diagnostic | recall / FPR | 88.32% / 12.25% | 92.55% / 10.79% |
| external (author labels) | AUROC | 0.3699 | 0.1730 |

AUROC is threshold-free and therefore comparable. Recall and F1 are not strictly comparable because the champion threshold and guardrail were informed by test misses. The LSTM is clearly below the champion in AUROC on test and diagnostic, so it does not address the zero-day gap. One run, one seed.

### Section 13 addendum (points 7 and 8 resolved)

- Point 8 is a labelling matter only: the per-epoch figure (17,443,228 rows) is the number of training rows seen that epoch (`train_rows`), not the validation size. Validation is computed separately by `evaluate_validation_epoch` on the `val` role (the selection split), so there is no leakage. The gap to the 25,738,740-row train file is likely due to the ToN zero-byte filter and other row filtering in the streaming reader (not recomputed here).
- Point 7: validation loss is unweighted (`weight_lookup=None`, `filter_ton_zero_bytes=False`) while training loss is weighted, so the two are not comparable and the gap between them is expected, not a sign of a defect. The best-epoch criterion (macro AUROC across dataset families) still varies between 0.79 and 0.88 across epochs, so the chosen epoch is noisy; report it with that caveat.
