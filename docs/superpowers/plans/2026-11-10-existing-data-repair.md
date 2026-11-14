# Existing IDS Data Repair Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task by task. Checkboxes distinguish completed work from proposed work.
>
> **Status 2026-11-11:** Task 1 diagnosis complete and Task 2 curation is final. The SQLite v1 output remains historical/provisional and must not drive training. Final full-raw-field HIKARI decisions are in `data_quality_v2_final/quality_manifest.json`; combined source evidence and counts are in `curation_manifest.json`, `source_audit.json`, and `quality_report.md`. Task 3 integration tests pass; full preparation remains pending.

**Goal:** Improve attack recall under a 1% benign false-positive budget using defensible repairs to existing data, without manufacturing labels or concealing excluded attacks.

**Architecture:** Preserve original inputs and frozen experiments. Diagnose first, produce a versioned curation policy and audit sidecars, then prepare independent training, model-selection and calibration roles. Evaluate XGBoost and MLP on the same cohorts; publish original-diagnostic and curated results separately.

**Tech stack:** Python, pandas, PyArrow, SQLite, scikit-learn, XGBoost, PyTorch; bounded-memory Windows execution.

**Spec:** The accepted conversation requirements are recorded in Global Constraints and Dataset Decisions below. Evidence: `reports/FYDP_Aegis_IDS_Report.docx`, `model/neural/output/audit/REPORT.md`, `model/xgb_study/DIAGNOSIS.md`, and `model/neural/output/data_repair_v1/comparison.json`. These reports contain hypotheses as well as measurements; the plan does not assume every causal claim is established.

## Global constraints

- Existing local files only. Search for supplementary data comes after repair and training results.
- Preserve the existing 32 canonical columns, with consistent meanings and units. Derived model features must come from those columns. No optional CIC-only extra measurements in this experiment.
- Preserve original files, labels, frozen models and exposed benchmarks. Write new outputs under a separate versioned directory.
- Correct proven mapping/unit errors; mask demonstrably unreliable measurements and dependent derived values. Preserve valid zeros. Do not relabel from predictions, feature appearance, majority voting, or zero payload alone.
- Quarantine is reversible exclusion with reason and row provenance, not deletion. Report source/class/family counts before and after it.
- Fit preprocessing, weights and any augmentation only on training data. Selection, calibration and evaluation remain real and unaugmented.
- Choose models on development data and cutoffs on independent benign calibration. Never optimize against Friday or other exposed evaluation scores.
- Primary alert policy is classifier-only. An anomaly/unknown flag is not a malicious verdict or justification to block; any combined alert policy needs its own measured FPR budget.
- Report pooled and per-capture FPR, source/family recall, precision, F1, low-FPR ROC performance, benign sample sizes and uncertainty. A 1% empirical calibration budget does not guarantee unseen-network FPR.
- No universal 85% recall promise. Failed gates are reported, not repaired by deleting difficult test examples or weakening the budget.
- No automatic commits of the existing dirty working tree. Changes remain reviewable in place; do not overwrite unrelated edits.

## Dataset decisions

| Source | Action | Required evidence / limitation |
| --- | --- | --- |
| HIKARI 2021 and local related exports | Quarantine both labels in confirmed raw-measurement conflict groups; separately audit collisions introduced by canonical projection. Compare retained-HIKARI vs no-HIKARI training. | Recheck raw fields excluding identifiers and annotations, preserve family counts and group identity across exports. The saved 2021 audit implies 3,355 attacks remain before other checks. Do not call that remainder representative of all HIKARI attacks. |
| CIC2018 28-Feb and 1-Mar | Diagnostic-only, excluded from primary training/calibration/headline curated metrics. | Local exports lack endpoint context needed for authoritative relabeling. Preserve original diagnostic results. |
| CIC2018 20-Feb LOIC | Reproduce the reported 284,127 zero-payload attack rows, then verify protocol/endpoints/time and attempted-attack interpretation. Quarantine only supported suspect groups. | Missing proof means an unresolved issue, not permission to automatically mark zero-byte flows benign. |
| CIC2017 Friday | Preserve labels and rows; diagnose DDoS cutoff transfer and bot low-FPR ranking separately. | High overall AUROC does not establish good recall at 1% FPR. Friday cannot choose a deployed cutoff. |
| ToN-IoT | Align existing raw counter evidence before filtering; mask unreliable payload bytes and dependent rates; preserve labels and other fields. | Payload and observed IP bytes are different measurements. An anomalous ratio is not proof that an attack label is wrong. Audit across capture days, not CSV shards. |
| UWF | Audit raw annotation mapping and duplicate/conflicting annotations before normalization. Quarantine unresolved nonbinary targets. | Existing cleaner can normalize away category disagreements; normalized agreement alone is insufficient evidence. |
| DAPT / UNSW / LITNET | Audit raw label/category mappings, units, duplicate export lineage and canonical feature collisions. | UNSW remains training-only without independent provenance; attack-only LITNET cannot establish benign FPR. Do not add LITNET by default merely to increase attack counts. |

## Review focus

1. Filtering changes row ordinals: counter evidence must attach before filtering; integration tests must reject shifted alignment.
2. Opposite labels occur in later chunks or another export: conflict discovery must precede curation and use stable group keys.
3. A constant/tied score or tiny benign group forces a high cutoff: diagnostics must expose the binding group, ties and resulting recall, without bypassing the budget.
4. An output/resume directory has stale input/code hashes: fail closed rather than silently reuse a different cohort.
5. A dataset disappears from curated evaluation: show excluded counts and unsupported attack families alongside retained-cohort metrics.

## Task 1: Reproduce operating-point failures and inventory false alarms

**Files:** Add `model/neural/repair_diagnosis.py` and `model/neural/tests/test_repair_diagnosis.py`; read the existing `data_repair.py`, `training.py`, `tree_baseline.py` and frozen output reports.

**Interface:** `operating_points(labels, scores, captures, budget=.01) -> dict` reports pooled and per-capture thresholds, the binding groups, tie mass and count metrics. `diagnose(output, destination)` streams frozen calibration/model inputs and writes a fingerprinted diagnostic, without training or rewriting cutoffs.

- [x] Test a tied high-scoring benign group that makes a shared cutoff miss attacks; assert the reported driver, FPR and recall.
- [x] Test finite scores, binary targets, missing benign support and consistent float64 threshold comparisons.
- [x] Implement the report and run `python -m unittest model.neural.tests.test_repair_diagnosis`.
- [x] Run it against both `data_repair_v1` arms; inspect selection history, score scale, stop reason and calibration drivers. Do not assume the cutoff is the only cause.
- [x] Record classifier-only versus combined benign flags and source-specific FPR from the frozen experiments. Distinguish measured contributions from suspected causal mechanisms.

**Task 1 result (2026-11-10):** `model/neural/output/data_quality_v1/operating_points.json`, 4,889,427 calibration rows, budget 1%, both arms.

- Frozen thresholds reproduce exactly (`frozen_threshold_matches=true`), so the loss is not a cutoff-recompute artifact.
- Both arms stopped at **21 of 300 rounds** with `stale=20` (patience 20). Baseline best round 17; candidate best round 21.
- Selection metric was degenerate from round 1: baseline `macro_recall` 2.1e-5 falling to 0.0 at round 18; candidate 5.4e-4 flat. `macro_partial_auc` 0.52-0.62 throughout, i.e. near chance.
- Shared cutoff is bound by `UWF-ZeekData/UWF-ZeekDataFall24-2` (72,753 benign rows) at 1.2906 (baseline) and 1.5355 (candidate). At that cutoff every other capture has recall 0.0; the CIC-2018 capture retains 4.3% recall only because its local threshold is lower.
- Pooled calibration: baseline recall 0.462%, FPR 1.5e-6, tp 19,528, fp 1; candidate recall 0.463%, FPR 0, tp 19,541, fp 0.
- Conclusion: checkpoint selection is uninformative because `macro_recall` at a shared cutoff is ~0, so early stopping halts at 21 rounds. The UWF capture sets a high shared cutoff and suppresses recall elsewhere, even though observed pooled FPR is far below the 1% budget. The budget was not consumed.
- This satisfies the Task 4 trigger: "If tied-score recall makes checkpoint selection uninformative, evaluate an already-supported partial-AUC selection policy on development data." It does not authorize selecting on calibration or evaluation scores.
- The earlier ledger claim stands: `data_repair_v1` is not a successful repair (151/245,430 detected attacks, 0.0615% recall; 843/871,577 benign false positives, 0.0967% FPR).

## Task 2: Build the curation audit and reversible policy

**Files:** Add `data/preProcessing/utils/data_quality.py` and `data/preProcessing/tests/test_data_quality.py`; reuse `utils/schema.py`, `utils/ambiguity.py`, existing raw-audit evidence and cleaning readers.

**Interfaces:** A versioned quality manifest records input hashes, original row identity, group keys, decision/reason, label/category coverage, canonical measurement issues and unresolved evidence. Quarantine decisions preserve the 32-column records and put audit metadata in sidecars.

- [x] Test cross-chunk/cross-export conflicting labels, identical benign-only groups, valid zero measurements and projection-only collisions.
- [x] Reproduce raw HIKARI conflicts and audit the retained family distribution; exact-check candidate matches before acting on hashes.
- [x] Reproduce the LOIC count and audit all source label mappings before normalization. Record unavailable verification explicitly.
- [x] Stream all current canonical inputs for schema, label/category consistency, missingness, unit/range constraints and unknown-label census; avoid claiming this alone validates raw labels.
- [x] Test count conservation: input = retained + quarantined, no unrequested label modifications, idempotent restart and mutation rejection.
- [x] Run `python -m unittest data.preProcessing.tests.test_data_quality`; generate the audit before publishing curated inputs.

**Task 2 result (2026-11-10):** `data/preProcessing/utils/data_quality.py` plus 10 passing tests; audit in `model/neural/output/data_quality_v1/`.

**Correction (2026-11-11):** The preceding v1 counts are historical provisional output, not accepted curation. Its 23-column canonical key omitted raw HIKARI measurements and overexcluded 43,684 benign HIKARI2021 rows. Its decision sidecar was SQLite, and its manifest did not bind the decision contents. The new `utils/hikari_quality.py` streams exact full raw measurement tuples, verifies ordered raw/canonical rows, and writes a hashed manifest plus compact Parquet row-ordinal decisions. `data_quality_v2` finds 34,246 conflicting HIKARI2021 groups: 34,324 benign and 34,341 attack rows (68,665 total). The remaining 3,355 attacks are unchanged. HIKARI2022 has 228,253 rows and zero exact within-export conflicts. Cross-export equivalence remains unverified. HIKARI2022 intake also had a mixed fractional precision bug: 14,208 durations were 1,000 times too small; `utils/intake.py` now parses each duration independently, and `data_repair_v2/intake` contains the corrected 32-column Parquet. Do not reuse v1 HIKARI2022 features.

**Task 2 final audit (2026-11-11):** `utils/source_quality.py` streams the remaining raw sources and reconciles them to canonical rows. CIC2018 20-Feb has 7,948,748 raw vs 7,948,746 canonical rows (two duplicate benign rows consolidated); attacks are 576,191 in both, zero-payload attacks are 286,105 in both, and the reported 284,127 differs by +1,978 as an upstream release discrepancy, not canonical filtering. UWF raw captures carry nonbinary targets (canonical 11,847) and annotation conflicts; only nonbinary targets are quarantined. DAPT2020 has 86,691 canonical rows (63,712 benign, 22,979 attacks); `Stage` is the canonical category source. UNSW `Data.csv` has 447,915 rows aligned to `Label.csv`; `CICFlowMeter_out.csv` is the retained lineage. LITNET has 5,254,529 canonical rows, all attacks, and remains excluded by default. Combined final counts: 50,191,053 input, 50,110,541 retained, 80,512 quarantined, 152,755 masked, 286,105 unresolved, labels modified = 0. Signature `aafa43de…`.

- Inputs: 50,191,053 canonical rows from the five current pool parquets. Counts: retained 50,066,857; quarantined 124,196; masked 152,755; unresolved 286,105; `labels_modified=0`.
- HIKARI-2021: 555,278 rows, 34,245 raw-conflict groups, 112,349 rows quarantined (78,008 benign, 34,341 attack). Retained attacks 3,355 = 3,075 `hikari2021:xmrigcc_cryptominer` + 280 `hikari2021:bruteforce`, matching the saved 2021 audit. Exact within-key check over all 23 raw measurement columns found 0 collisions/defects in 343,281 groups. 10,550 same-label duplicate groups retained.
- CIC-2018 20-Feb: 286,105 zero-payload attack rows in 285,189 groups recorded as unresolved, never relabeled or quarantined. The previously reported 284,127 differs by 1,978 rows; the local export contains more such rows. Verification that these are LOIC/attempted attacks remains unavailable locally.
- ToN-IoT: 152,755 rows masked for unreliable payload/rate counters (23 source-level decisions); no rows quarantined. UWF: 11,847 nonbinary labels quarantined. CIC-2017, DAPT2020, UNSW and LITNET audited only.
- Limitations recorded: HIKARI-2022 CSV path is recorded but not scanned by this manifest; raw CSV label/category mappings are not fully audited; the census validates the canonical projection, not raw labels.
- Performance fix: vectorized 128-bit row keys and targeted key storage (HIKARI, CIC 20-Feb, nonbinary) with a separate totals table. Full audit now completes in minutes with a 2.08 GB SQLite database instead of the cancelled 15.3 GB full-corpus version.
- `verify_manifest` was corrected to accept the stored counter-evidence record; the manifest code hash/signature and quarantine sidecar hash were refreshed after that edit.

## Task 3: Apply verified decisions before fitting preprocessing

**Files:** Modify `data/preProcessing/generalization.py`, `utils/splits.py` only where needed, and integration tests in `data/preProcessing/tests/test_generalization.py`.

**Interfaces:** `prepare(..., quality_manifest=None)` consumes only a verified curation manifest. Existing default behavior remains reproducible; the new recipe explicitly supplies the policy. A no-HIKARI arm must exclude both local years from training, while retaining diagnostic evaluation.

- [x] Test evidence enrichment before any row exclusion; test both HIKARI years and CIC diagnostic exclusions.
- [x] Reject noncanonical extra features for this recipe and prevent quarantined rows from training, selection, calibration or fitting statistics.
- [x] Preserve grouped HIKARI observations, ToN chronological embargoes, physical CIC dates and source-disjoint development roles.
- [x] Run preprocessing integration tests and verify train-only fitted row counts (79 unit tests pass).
- [ ] Execute full 50M-row preparation run to publish row/family coverage, split overlap checks and canonical `quality_quarantine.parquet`.

## Task 4: Decide the training recipe from development evidence

**Files:** Reuse `model/neural/combined.py`, `training.py`, `tree_baseline.py` and `benchmark.py`; change model selection/early stopping only if Task 1 demonstrates a failure requiring it.

- [x] Task 4A pilot: Cheap selection-policy pilot on existing v1 cohorts (`repair_selection.py` + 2 tests). Evaluated on `selection_pilot_v1`; gate diagnosed (early stopping triggered at round 10 with patience 10; macro partial AUC 0.50). Full matrix run safely halted pending recipe alignment.
- [ ] Task 4B: Matched-intervention matrix on curated cohorts. Compare each supported intervention against a matched baseline.
- [ ] Compare retained-HIKARI and no-HIKARI using identical development/evaluation cohorts.
- [ ] Check family coverage, missingness/source shortcuts, pooled versus per-capture cutoff tradeoffs, and low-FPR ranking on held-out development captures.
- [ ] Gate a long run on passing data/provenance checks and a nondegenerate development result.

## Task 5: Train, calibrate and report

- [ ] Train resumable XGBoost and MLP candidates on the accepted existing-data cohort; same splits and feature contract, no new data or extra model stages.
- [ ] Choose a checkpoint/backend using development results; freeze it, then calibrate at 1% FPR. Report the 0.1% operating point as a secondary diagnostic.
- [ ] Evaluate once per frozen recipe on original diagnostics and curated cohorts; report original scope, retained scope and exclusions explicitly.
- [ ] Report binding calibration groups, actual FPR by capture and uncertainty, attack-family recall, uncovered families, and any unsupported FPR estimates.
- [ ] Treat already-inspected captures as exposed diagnostics. Fresh unseen-network claims require a later untouched evaluation source.

## Task 6: Review and handoff

- [ ] Correct report interpretations: 0.017 is a narrow model comparison, Liu correction results are external/unreproduced, and the CIC17 calibration table combines Friday captures.
- [ ] Run relevant tests, `git diff --check`, and `graphify update .` after code changes.
- [ ] Obtain a fresh review of the actual changes and data decisions; address correctness/leakage findings before claiming completion.
- [ ] Only after repair/training results identify remaining coverage gaps, move to supplementary dataset discovery under the 32-column requirement.

## Execution ledger

- 2026-11-10: User authorized the updated plan and execution. Work continues in the existing dirty checkout to preserve uncommitted pipeline work and local artifacts; no automatic git commits or model replacement.
- 2026-11-10: Existing `data_repair_v1` is an optional-CIC-feature experiment, not this curation plan: zero labels changed and zero rows removed. Its candidate has 151/245,430 detected attacks (0.0615% recall) and 843/871,577 benign false positives (0.0967% FPR). It must not be represented as a successful repair.
- 2026-11-10: Task 1 complete. `repair_diagnosis.py` + 4 unit tests added; diagnostic written to `model/neural/output/data_quality_v1/operating_points.json`. Frozen cutoffs reproduce, but both arms stopped at round 21/300 with a degenerate `macro_recall` selection metric and near-chance partial AUC; the shared cutoff is bound by UWF-ZeekDataFall24-2. Details in the Task 1 result block.
- 2026-11-10: Task 2 complete. `data_quality.py` + 10 passing tests; manifest, 56,645 audit decisions, 124,196-row quarantine sidecar and report written under `model/neural/output/data_quality_v1/`. HIKARI raw-conflict policy reproduces the saved 3,355 retained attacks exactly; CIC 20-Feb zero-payload rows remain unresolved (286,105 locally vs 284,127 reported); ToN masks 152,755 rows; UWF quarantines 11,847 nonbinary labels; labels modified = 0. No commits.
- 2026-11-10: Open decision resolved by continuing in plan order. Task 3 is next; Task 4's partial-AUC pilot remains required before any long training run.
- 2026-11-11: Task 2 final audit complete. `source_quality.py` + 2 tests; `data_quality_v2_final/quality_manifest.json` (HIKARI2021 68,665 quarantined, 3,355 retained attacks; HIKARI2022 0 exact conflicts), `source_audit.json/md`, `curation_manifest.json` (50,191,053 input; 50,110,541 retained; 80,512 quarantined; 152,755 masked; 286,105 unresolved; labels modified 0), `quality_report.md`. 16 focused tests pass (hikari_quality, data_quality, source_quality); 25 generalization tests pass. No commits.
- 2026-11-11: Task 3 integration complete & verified (provenance binding, sidecars, tests passing). Task 4A pilot complete & diagnosed (`selection_pilot_v1` early-stopped at round 10). Next: Task 3 full 50M-row preparation and Task 4B matched matrix.
- 2026-11-11: Independent review complete. Verdict: Sound with Important Issues. Confirmed fixes: (1) Task 5 CLI manifest path corrected from `data_quality_v1` to `data_quality_v2_final`; (2) three-path quarantine architecture documented in code and plan (HIKARI via quality manifest, UWF via `assign_splits` label check, ToN via counter-evidence); (3) pilot gate failure reclassified as budget artifact — rerun with `max_rounds=100, patience=10` required before Task 4A. Open risks: cross-export HIKARI conflict count unquantified; 286K LOIC rows unverified; no truly unseen holdout. Per-source recall reporting required in all evaluation tables. Full findings in `docs/superpowers/plans/2026-11-10-existing-data-repair-tasks-2-6.md` review section.
- 2026-11-11: Cross-export HIKARI and CIC-2018 20-Feb LOIC quarantine complete & verified. (1) Cross-export scan found 2,517 conflicting canonical groups between HIKARI-2021 and 2022 (including 2,021 pure opposite groups where 2021 labeled flows benign and 2022 labeled identical flows as cryptominer); quarantined 74,677 rows in 2021 and 3,531 rows in 2022 via updated and signed `quality_manifest.json`. (2) Feature audit on 20-Feb LOIC revealed 882,056 benign flows (12% of benign corpus) sharing the exact 2-packet ACK signature with zero-payload attacks; quarantined all 286,105 zero-payload attacks in `splits.assign_splits()`, while retaining 290,086 genuine LOIC attacks with payload bytes and all 7.37M benign flows in `train`. (3) Verified: all 188 unit tests pass (80 preprocessing + 108 model/neural), `graphify update .` clean. Pipeline ready for full 50M preparation.
