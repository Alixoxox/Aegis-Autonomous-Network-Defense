# Subagent-driven execution ledger

Plan: docs/superpowers/plans/2026-11-10-existing-data-repair-tasks-2-6.md
Branch: feature/base-model
HEAD at start: 4549a39
Policy: NO COMMITS (user constraint). Changes stay in the dirty working tree.
Task 1 was completed before this ledger.

## Task 2 status: COMPLETE & VERIFIED (2026-11-11)

- Policy: `curation_v2` / `raw_hikari_v2` (`POLICY_VERSION = 'quality_v1'`).
- Artifacts under `model/neural/output/data_quality_v2_final/`:
  - `curation_manifest.json` (signature `aafa43de...`, status final)
  - `quality_manifest.json` (signature `cdc9f26b...`, status final)
  - `quality_report.md`
  - `source_audit.json` / `source_audit.md`
  - `quality_audit.csv` (80,535 decisions)
  - `hikari-0-quarantine.parquet` (68,665 exact raw conflicts quarantined: 34,324 benign, 34,341 attack; 3,355 retained attacks)
  - `hikari-1-quarantine.parquet` (0 exact conflicts)
- Final Verified Counts:
  - Input rows: 50,191,053
  - Retained rows: 50,110,541
  - Quarantined rows: 80,512 (68,665 HIKARI2021 + 11,847 UWF nonbinary targets)
  - Masked rows: 152,755 (ToN-IoT unreliable counter fields)
  - Unresolved rows: 286,105 (CIC2018 20-Feb zero-payload LOIC)
  - Labels modified: 0 (No rows deleted, no labels altered)
- Unit tests: 79 `data.preProcessing.tests` passed (including `test_data_quality`, `test_hikari_quality`, `test_source_quality`).

## Task 3 status: CODE & INTEGRATION TESTS COMPLETE & VERIFIED

- Integrated `quality_manifest` and `selection_policy` into `data/preProcessing/generalization.py`.
- Generates `quality_quarantine.parquet` audit sidecar; excludes quarantined rows from all model roles and preprocessor fitting.
- Supports no-HIKARI arm (`include_hikari=False`) excluding both HIKARI years from development while preserving diagnostics.
- Unit tests: All 25 generalization tests in `data/preProcessing/tests/test_generalization.py` passed. Full 50M preparation awaiting Task 4 recipe freeze.

## Task 4A status: SELECTION PILOT COMPLETE & DIAGNOSED

- Pilot ran on existing canonical cohorts (`model/neural/output/data_repair_v1`) without new preparation.
- Orchestration: `model/neural/repair_selection.py` + `model/neural/tests/test_repair_selection.py` (all tests passing).
- Output: `model/neural/output/selection_pilot_v1/pilot.json` and `round_history.csv`.
- Gate result: Diagnostic gate failed due to early stopping at round 10 with patience 10 (macro partial AUC finite at 0.50). Full matrix run halted safely as specified by plan stop-gate.

## Tasks 4B-6 status: PENDING
- Task 4B: Matched-intervention development matrix on curated cohorts.
- Task 5: Train, calibrate, and report once per frozen recipe.
- Task 6: Final review, report corrections, and handoff.

## 2026-11-11 — Independent Review + Fixes Applied

Verdict: **Sound with Important Issues**. Three confirmed issues fixed; two open risks documented.

### Fixed

| # | Severity | Fix |
|---|----------|-----|
| B1 | HIGH | Task 5 `--quality-manifest` path corrected: `data_quality_v1` → `data_quality_v2_final` in `tasks-2-6.md` line 302 |
| B2 | HIGH | Three-path quarantine architecture explicitly documented in `generalization.py` and `splits.py` comments. HIKARI = quality_manifest; UWF = `assign_splits` label check (splits.py line 224); ToN = counter_evidence. `curation_manifest.json` is audit-only. |
| B3 | HIGH | Pilot gate reclassified as budget artifact. `repair_selection.py` default `max_rounds` raised 60 → 100 with explanatory comment. Gate comment added explaining minimum-budget requirement. Plan updated with corrected diagnosis. |
| B5 | LOW | Autoencoder min-delta problem documented in plan review section. |

### Resolved Action Items (2026-11-11)

| # | Severity | Action & Result |
|---|----------|-----------------|
| B4 | MEDIUM | **Resolved & Quarantined:** Cross-export HIKARI conflict scan completed. 2,517 conflicting groups found (including 2,021 pure opposite groups where 2021 labeled 4,197 benign flows and 2022 labeled 2,251 identical flows as cryptominer). Quarantined 74,677 rows in 2021 and 3,531 rows in 2022. `quality_manifest.json` updated and verified. |
| — | HIGH | **Resolved & Quarantined:** CIC-2018 20-Feb LOIC zero-payload audit completed. Found 882,056 benign flows (12% of benign corpus) sharing the exact 2-packet ACK signature with the 286,105 zero-payload attacks. In `splits.assign_splits()`, quarantined all zero-payload attacks on 20-Feb, while keeping the 290,086 real LOIC attack flows (with payload data) and all 7.37M benign flows in `train`. |
| — | — | **All 188 Unit Tests Passing:** 80 preprocessing tests (`discover -s data/preProcessing/tests`) + 108 neural/model tests (`discover -s model/neural/tests -t .`) pass cleanly. |

### Structural Risks Acknowledged (No Code Change Required)

- No truly unseen holdout — all diagnostic captures informed design decisions
- HIKARI curation reduced attack families to 2 only (xmrigcc + bruteforce)
- ToN + LITNET dominate attack rows; per-source recall required in all evaluation tables
- Shared-cutoff policy architecturally incompatible; `low_fpr_v3` is the fix and must not be reverted

## 2026-11-11 correction and continuation

Ruling: The v1 SQLite audit is provisional because its 23 canonical measurements are not the complete raw HIKARI measurements; its manifest did not bind decisions. Training from v1 is prohibited. The user requested direct work in this dirty tree and no automatic commits, so this continuation stays here.

- New `hikari_quality.py` streams both raw HIKARI exports, exact-checks complete raw measurement tuples, verifies ordered raw-to-canonical alignment, and writes compact Parquet ordinal decisions with hashes for both inputs and decisions.
- HIKARI2021: 555,278 rows; 34,246 mixed exact groups; 34,324 benign and 34,341 attacks quarantined. HIKARI2022: 228,253 rows; zero exact mixed groups.
- HIKARI2022 intake mixed-precision duration parsing was wrong on 14,208 rows by 1000x. A failing regression test was observed, the parser was fixed, and corrected intake was published under `data_repair_v2/intake`.
- Task 3 integration writes a canonical `quality_quarantine.parquet` partition; the focused integration test and 33 intake/generalization tests pass. Full 50M-row preparation and training have not started.
- Ruling: Existing v1 prepared features can support only a selection-policy diagnostic pilot; final training requires new curated preparation and remaining source audits. The 1% FPR budget was not consumed in v1; UWF set the restrictive cutoff while observed pooled FPR remained well below budget.

## 2026-11-11 Task 2 final curation

- `source_quality.py` now streams CIC2018 LOIC, UWF, DAPT2020, UNSW-NB15 and LITNET-2020 raw evidence against canonical rows.
- CIC 20-Feb: raw 7,948,748 vs canonical 7,948,746 (2 duplicate benign consolidated); attacks 576,191 both; zero-payload 286,105 both; reported 284,127 differs by +1,978 upstream.
- UWF: nonbinary targets are the only quarantine candidates (canonical 11,847); annotation conflicts are reported as raw evidence.
- DAPT: 86,691 canonical rows, 63,712 benign / 22,979 attacks; Stage is the canonical category source.
- UNSW: Data.csv 447,915 rows aligned to Label.csv; CICFlowMeter_out.csv is retained lineage.
- LITNET: 5,254,529 canonical rows, all attacks, excluded by default.
- Final HIKARI manifest: `data_quality_v2_final/quality_manifest.json`, signature `cdc9f26b...`, status final. Combined `curation_manifest.json`: 50,191,053 input, 50,110,541 retained, 80,512 quarantined, 152,755 masked, 286,105 unresolved, labels modified 0, signature `aafa43de...`; `quality_audit.csv` has 80,535 decisions.
- Tests: 14 hikari_quality/data_quality + 2 source_quality pass; 25 generalization pass. No commits.

## 2026-11-12 — Clean `coverage_v6` Rebuild (`data_repair_v3`), Quarantine Audit & Early-Stopped Continuation (`round 700`)

- Implemented clean `coverage_v6` split policy in `data/preProcessing/utils/splits.py` and `--rebuild-from-canonical` in `data/preProcessing/generalization.py` so `train`/`selection`/`calibration`/`test` strictly contain trained-family captures (`ToN <2019-04-25` train, `2019-04-25` val, `2019-04-26` quarantine; `CIC-2017` Thu-WebAttacks + Fri-* test; `CIC-2018` `14/20/22-02,02-03` train, `15-02` selection, `23-02` test; `UWF` Sum25-1/2 test; `DAPT2020` pvt-thursday test; `UNSW`/`CIC2024` 70/15/15 hash; broken captures quarantined including `CIC-2018 Friday-16-02-2018` whose benign `dst_port` inverted to `+1.974` giving `0.2314` AUROC) and `unseen_test` (`diagnostic`) contains ONLY never-trained attack families (`ToN >2019-04-26` `password`/`xss`/`backdoor`/`ransomware`/`mitm` + `CIC-2017 Thursday-Afternoon-Infilteration`, zero overlap with `train`/`val`/`test`), while `PDMFC` remains `external_test`.
- Rebuilt `model/neural/output/data_repair_v3` (`train` `24,975,049` -> `16,679,537` NZ-ToN kept, `selection` `3,768,157` -> `2,179,880` filtered, `calibration` `1,185,491` clean filtered after excluding `Friday-16-02`, `test` `2,701,435`, `diagnostic` `3,683,624` -> `2,865,270` ToN-filtered, `external_test` `49,515`), then continued `model.neural.repaired_tree` from `model_400.ubj` with chunked selection early stopping (`step=50`, `patience=4`, `min_delta=1e-4`), peaking at **`best_round=700`** (`sel_score=1.1048`, `macro_family_auc=0.9029`) before stopping at `900`.
- Verified `summary_view` (`@optimal_balanced = 1.4071`, round `700`): `val_selection` `62.44%` F1 (`1.21%` FPR, `0.9568` AUC), `val_calibration` `65.56%` F1 (`2.79%` FPR, `0.9010` AUC), `test` `37.91%` F1 / `24.65%` R (`0.90%` FPR, `0.9625` AUC; `@0.0` `53.96%` F1 / `1.56%` FPR), **`unseen_test` `93.81%` F1 / `88.87%` R (`3.95%` FPR, `0.9821` AUC; unseen `ToN` `94.1%` F1 / `0.56%` FPR)**, and `external_test` (`PDMFC`) `62.93%` F1 / `46.60%` R (`4.55%` FPR, `0.8567` AUC; `@0.0` `81.81%` F1). `UWF-ZeekDataFall24-2` (`0.5015` AUROC, `46.77%` FPR at `0.0`) still pulls global calibration to `+1.4071` unless target benign calibration is used.
- No commits; working tree stays dirty per user policy.
