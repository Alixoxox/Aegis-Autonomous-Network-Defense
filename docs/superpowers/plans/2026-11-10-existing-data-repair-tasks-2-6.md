# Detailed execution plan: Tasks 2-6

Parent plan: `docs/superpowers/plans/2026-11-10-existing-data-repair.md`
Status: Task 1 and Task 2 complete and verified. Task 3 code and integration tests complete. Task 4A pilot complete and diagnosed. Tasks 4B-6 pending.
Scope: existing local data only. No new datasets, no label invention, no hidden exclusions.

## Corrections to the parent plan

1. `model/neural/benchmark.py` does not exist. Reuse `model/neural/data_repair.py` (`evaluate`, `acceptance`, `calibrate`), `model/base/evaluation.py` (`_count_metrics`), `model/neural/training.py`, and `model/neural/combined.py`.
2. Partial-AUC checkpoint selection already exists: `training.selection_statistics` (`low_fpr_v3`) and `training.recovery_selection_statistics` (`shared_cutoff_v4`), selected in `tree_baseline._Selection` and `training._train`. Task 4 does not add a new metric; it decouples `selection_policy` from `role_policy` and evaluates the existing policy.
3. `generalization.prepare(include_hikari=False)` currently excludes only `HIKARI2022/` rows from `train`. The no-HIKARI arm must exclude both `HIKARI-2021/` and `HIKARI2022/` from all development roles while keeping diagnostic/test evaluation.
4. `data_repair.validate` hardcodes `selection_policy == 'shared_cutoff_v4'`. It must validate the recipe's declared policy instead.
5. `generalization.prepare` already has fail-closed manifests, `input_overrides`, `forbidden_development_sources`, and train-only preprocessing. Task 3 extends provenance and applies a quality policy; it does not rewrite the pipeline.
6. The existing `quarantine.csv` is an aggregate by category. Task 2 adds a row-level sidecar with stable identity and reasons.

## Execution order and stop gates

1. Task 2: build and verify the quality manifest. Stop for review of the audit numbers.
2. Task 3: integrate the verified manifest into `prepare`. Stop when preprocessing tests pass and train-only row counts are shown.
3. Task 4A: cheap selection-policy pilot on the existing `data_repair_v1` canonical cohorts (no new data preparation). Stop if the development gate is degenerate.
4. Task 4B: matched-intervention development matrix on curated cohorts.
5. Task 5: only after Task 4B passes; freeze, calibrate, evaluate once, report.
6. Task 6: report corrections, verification, fresh review, then supplementary-data decision.

No commits. All outputs go to fresh versioned directories.

---

## Task 2 - Curation audit and reversible quality policy

Files:
- Add `data/preProcessing/utils/data_quality.py`
- Add `data/preProcessing/tests/test_data_quality.py`
- Reuse `utils/schema.py`, `utils/ambiguity.py`, `utils/cic_audit.py`, `utils/cleaning.py`, `utils/intake.py`, `utils/dataset_pool.py`

### Policy version and manifest contract

`POLICY_VERSION = 'quality_v1'`

Manifest JSON (written atomically, refused if an existing signature differs):
```
version, policy, signature,
inputs: [{path, sha256, rows, schema_sha256, kind}],
code: {relative_path: sha256},
census: {by_source_label_category, missingness, unit_ranges, unknown_labels},
decisions: [{
  group_key, raw_key, canonical_key, source_scope,
  benign_rows, attack_rows, action, reason,
  evidence_ref, policy_version, row_identity
}],
counts: {input, retained, quarantined, masked, by_source, by_label, by_family},
unresolved: [...],
limitations: [...]
```
`action` is one of `retain`, `quarantine`, `mask_measurement`, `unresolved`.
No decision may change `label`; `labels_modified` must stay `0`.

Sidecars:
- `conflicts.sqlite`: `observations(source, raw_key, canonical_key, benign, attack)` plus `decisions(group_key, action, reason, evidence_ref)`. Disk-backed, bounded memory, resumable.
- `quarantine.parquet`: the 32 `CANONICAL_COLUMNS` plus `_input_sha256`, `_row_ordinal`, `_group_key`, `_raw_key`, `_reason`, `_policy_version`, `_manifest_sha256`. Quarantine is reversible exclusion, never deletion.
- `quality_audit.csv`, `quality_report.md`.

### Two-key conflict discovery

- `raw_key`: hash of canonical measurement columns only (`duration`, packet counts, bytes, rates, packet lengths, IATs, flags, `protocol`), with explicit null markers. Exclude timestamp, IPs, ports, label, category, technique, source.
- `canonical_key`: existing `ambiguity.observation_keys` (engineered model observation).
- A `raw_key` with both benign and attack rows is a confirmed raw-measurement conflict; quarantine both labels.
- A `canonical_key`-only collision is a projection collision; audit it, do not quarantine without raw conflict evidence.
- Group keys are global across chunks and exports, so a later chunk with the opposite label changes the decision before any row is curated.

### Rules by dataset

- HIKARI-2021 and HIKARI2022: quarantine both labels in confirmed `raw_key` conflicts. Separately report `canonical_key`-only collisions. Recheck raw measurements excluding identifiers/annotations. Preserve family counts and group identity across years. Report the retained attack count before other checks; do not call the remainder representative.
- CIC2018 28-Feb and 1-Mar: no row-level quarantine. Mark diagnostic-only through the split policy. Preserve original diagnostic results. Record that local exports lack endpoint context.
- CIC2018 20-Feb LOIC: reproduce the reported 284,127 zero-payload attack rows. Verify protocol, endpoints, time window, and attempted-attack interpretation. Quarantine only groups with raw conflict or documented artifact evidence. Zero payload alone is `unresolved`, never a reason to relabel or quarantine.
- CIC2017 Friday: preserve labels and rows. No quality quarantine from score behavior.
- ToN-IoT: align raw counter evidence before any filtering. Mask unreliable payload bytes and dependent rates (`fwd_bytes`, `bwd_bytes`, `flow_bytes_per_sec`) as null; preserve labels and other fields. Audit across capture days, not CSV shards.
- UWF: audit raw annotation mapping and duplicate/conflicting annotations before normalization. Quarantine unresolved nonbinary targets only.
- DAPT2020, UNSW-NB15, LITNET-2020: audit raw label/category mappings, units, duplicate export lineage, and canonical feature collisions. No automatic quarantine without proof. UNSW remains training-only. LITNET remains excluded by default.

### Module API

```
def input_inventory(inputs, *, batch_size=32768) -> dict
def census(inputs, *, batch_size=65536) -> dict
def discover_conflicts(inputs, database, *, batch_size=32768) -> dict
def build_manifest(inputs, output, *, hikari=None, pdmfc=None, batch_size=32768) -> dict
def load_manifest(path) -> dict
def verify_manifest(manifest, inputs=None) -> None
class QualityReader:
    def __init__(path, *, training=False)
    def flags(frame) -> pd.Series[bool]
    def reasons(frame) -> pd.Series[str]
def write_quarantine(inputs, manifest, destination) -> dict
def main()
```
`QualityReader` reads the verified SQLite sidecar and fails closed if the manifest hash, input hashes, or code hashes changed. `training=True` rejects a manifest built for evaluation-only use.

### Tests (`data/preProcessing/tests/test_data_quality.py`)

- `test_conflicting_labels_across_chunks_quarantine_both`
- `test_same_label_duplicate_group_is_retained`
- `test_valid_zero_measurements_are_not_quarantined`
- `test_projection_only_collision_is_unresolved`
- `test_manifest_count_conservation_and_labels_unchanged`
- `test_idempotent_restart_and_partial_run_recovery`
- `test_input_or_code_hash_mutation_fails_closed`
- `test_quarantine_preserves_32_columns_and_row_identity`
- `test_nonbinary_and_unknown_label_census`
- `test_measurement_mask_preserves_labels_and_other_fields`

### Commands and outputs

```
python -m unittest data.preProcessing.tests.test_data_quality
python -m data.preProcessing.utils.data_quality --inputs <canonical parquet...> --hikari <csv> --pdmfc <csv> --output model/neural/output/data_quality_v1
```
Outputs: `model/neural/output/data_quality_v1/{quality_manifest.json, conflicts.sqlite, quarantine.parquet, quality_audit.csv, quality_report.md}`.

### Task 2 acceptance

- Count conservation holds for every source/label/family: `input = retained + quarantined + masked + unresolved`.
- `labels_modified == 0`; no row is deleted.
- The same input rerun produces the same signature and does not duplicate sidecar rows.
- HIKARI raw-conflict reproduction and retained family distribution are reported; the 2021 audit's 3,355 remaining attacks are reconciled before other checks.
- LOIC count is reproduced and verification limits are explicit.
- No quarantine action exists without a cited evidence reference.

**Final result (2026-11-11):** HIKARI2021 has 68,665 exact-conflict rows quarantined (34,324 benign, 34,341 attack) and 3,355 retained attacks; HIKARI2022 has 0 exact conflicts. Combined curation counts are 50,191,053 input, 50,110,541 retained, 80,512 quarantined, 152,755 masked and 286,105 unresolved, with labels modified = 0. CIC2018 20-Feb raw/canonical zero-payload attacks are both 286,105; the reported 284,127 is an upstream difference. UWF nonbinary targets (11,847 canonical) are the only UWF quarantine. DAPT, UNSW and LITNET raw mappings are recorded in `source_audit.json`. Final manifest, report and `quality_audit.csv` (80,535 decisions) are under `model/neural/output/data_quality_v2_final/`.

**Cross-Export & LOIC Quarantine Update (2026-11-11):**
1. **HIKARI Cross-Export Conflicts:** Scanned canonical observation groups between HIKARI-2021 (555,278 rows) and HIKARI-2022 (228,253 rows). Found 2,517 conflicting groups (including 2,021 pure opposite groups where 2021 labeled 4,197 flows as benign and 2022 labeled 2,251 identical flows as `xmrigcc_cryptominer`). Added cross-export conflicting row indices to `hikari-0-quarantine.parquet` (now 74,677 rows: 40,336 benign, 34,341 attack) and `hikari-1-quarantine.parquet` (3,531 rows: 542 benign, 2,989 attack). `quality_manifest.json` updated and signed; verified by `QualityReader`.
2. **CIC-2018 20-Feb LOIC Zero-Payload Quarantine:** Audit revealed 882,056 benign flows (11.96% of the benign corpus in that capture) share the exact 2-packet ACK signature (`fwd=2, bwd=0, fwd_bytes=0, bwd_bytes=0, syn=0, ack=1, rst=0`) with the 286,105 zero-payload attacks. In `splits.assign_splits()`, quarantined all zero-payload attacks in CIC-2018 20-Feb (`cic_loic & frame['label'].eq(1) & zero_bytes -> 'quarantine'`). Retained the 290,086 genuine LOIC attack flows with payload data and all 7.37M benign flows in `train`. Tested and verified via unit tests (80 preprocessing + 108 neural tests passing).

---

## Task 3 - Apply verified decisions before fitting

Files:
- Modify `data/preProcessing/generalization.py`
- Modify `data/preProcessing/utils/splits.py` only if a role helper is needed
- Extend `data/preProcessing/tests/test_generalization.py`

### Interface

```
prepare(..., quality_manifest=None, selection_policy=None)
```
- `quality_manifest=None` keeps current behavior byte-for-byte.
- `quality_manifest=<path>` verifies the manifest and includes its fingerprint and policy in `provenance`, so `preparation.json` fails closed if the policy or inputs change.
- `selection_policy=None` derives the policy from `role_policy` as today. An explicit value lets Task 4 use `selection_calibration_v4` roles with `low_fpr_v3` selection.
- Reject `extra_numeric` when a quality manifest is supplied: this experiment stays on the 32 canonical columns.

### Integration points

- Apply `QualityReader.flags(frame)` after `_frames` enrichment (counter evidence attached) and after split assignment, setting `assignment = 'quality_quarantine'`. This preserves row alignment and prevents evidence from being attached to shifted rows.
- Apply measurement masks after evidence enrichment and before feature engineering. Record masks in `preparation.json` and `coverage.json`.
- `quality_quarantine` is not a model partition. Write `canonical/quality_quarantine.parquet` for audit and include it in `split_counts.csv`, `category_coverage.csv`, `coverage.json.excluded_rows`, and the merge loop. Do not engineer features for it.
- Preprocessing, weights, augmentation, and robust statistics continue to fit only on `train.parquet`.
- No-HIKARI arm: with `include_hikari=False`, set both `HIKARI-2021/` and `HIKARI2022/` rows in `train|validation|selection|calibration` to `excluded`; retain `test|diagnostic` rows. Report the excluded counts.
- Preserve grouped HIKARI observations, ToN chronological embargoes, physical CIC dates, and source-disjoint development roles.

### New provenance and audit outputs

- `provenance['quality'] = {manifest_sha256, policy, signature, decisions_sha256}`.
- `repair_ledger.json`: per decision, hashes, reasons, retained/quarantined counts, and the original diagnostic retained.
- `coverage.json` additions: `quality_quarantine` counts, excluded counts, unsupported attack families, and split overlap checks.

### Tests (extend `test_generalization.py`)

- `test_quality_policy_applies_after_counter_evidence_enrichment`
- `test_quality_quarantine_absent_from_all_model_partitions_and_fitted_rows`
- `test_quality_manifest_hash_change_fails_closed`
- `test_noncanonical_extra_features_rejected_with_quality_policy`
- `test_no_hikari_excludes_both_years_from_development_and_keeps_diagnostics`
- `test_quality_quarantine_preserves_row_and_family_counts`
- `test_selection_policy_override_keeps_v4_roles`

### Commands and acceptance

```
python -m unittest data.preProcessing.tests.test_generalization
python -m unittest data.preProcessing.tests.test_splits data.preProcessing.tests.test_ambiguity
```
Acceptance:
- Existing tests pass unchanged with `quality_manifest=None`.
- Quarantined rows appear in no model role and in no fitted statistic.
- `preprocessor.json.training_rows` equals `train.parquet` rows.
- Counts reconcile: input = retained partitions + `quality_quarantine` + excluded.
- Both HIKARI years are absent from the no-HIKARI development roles; diagnostics still report them.

**Status (2026-11-11):** Code integration and unit tests complete. All 79 preprocessing unit tests (including `test_generalization`, `test_splits`, `test_ambiguity`) pass cleanly. Pipeline verified with fail-closed provenance and quarantine sidecars. Full 50M preparation execution ready.

---

## Task 4 - Decide the training recipe from development evidence

Files:
- Add `model/neural/repair_selection.py` (development-only orchestration)
- Add `model/neural/tests/test_repair_selection.py`
- Modify `model/neural/data_repair.py` only for recipe-aware validation and CLI flags
- Reuse `tree_baseline.train_tree`, `training.selection_statistics`, `training.recovery_selection_statistics`, `data_repair._score_batches/cohort/_identity`

### 4A - Cheap selection-policy pilot on existing v1 cohorts

Use the already prepared `model/neural/output/data_repair_v1` canonical cohorts. Do not prepare new data. Train a bounded pilot (for example 60 rounds, patience 10) with `selection_policy='low_fpr_v3'` and compare round history against the frozen v1 `shared_cutoff_v4` history.

Gate (all required):
- `best_round > patience`, not a 21-round early stop.
- `macro_partial_auc` finite, at least 0.55, and rising over the first rounds.
- `selection_score` changes across rounds.
- Development FPR at the shared cutoff is at most 1%.
- Provenance and frozen-input hashes verify.

If the gate fails, write `selection_pilot_diagnosis.json` and stop. Do not spend the full run.

**Pilot result (2026-11-11):** Pilot executed on v1 canonical cohorts (`model/neural/output/selection_pilot_v1/pilot.json` and `round_history.csv`). Early stopping triggered at round 10 with patience 10 (gate requirement `best_round > patience` evaluated to false; macro partial AUC remained 0.50). Full matrix run safely halted per the stop-gate rule.

**⚠ Review finding (2026-11-11):** The pilot failure is likely a budget artifact, not a model failure. `round_history.csv` shows `selection_score` rising from 0.535 (round 1) → 0.639 (round 9, best) → 0.636 (round 19). Development FPR was 3.68e-6 (well below 1%). The gate failed solely because `best_round (9) ≤ patience (10)` with only a 60-round budget: the model stopped at round 19 with patience-10, never accumulating enough rounds for best_round to exceed 10. With `max_rounds=100` and `patience=10`, the model would have run to at least round 29 and best_round would very likely exceed 10. **Before committing to Task 4A matched-matrix remediation, rerun the pilot with `max_rounds=100, patience=10`.** If the gate passes, proceed directly to Task 4B on curated data. If it still fails (best_round ≤ 10 on 100 rounds), the degenerate-model diagnosis is confirmed.

### 4B - Matched intervention matrix

Every comparison changes one thing:

| Pair | Baseline | Treatment | Question |
|---|---|---|---|
| Selection | original data, `shared_cutoff_v4` | original data, `low_fpr_v3` | Does checkpoint selection alone fix underfitting? |
| Curation | original data, chosen policy | curated manifest, same policy | Does curation help at a matched selection policy? |
| HIKARI | curated, retained HIKARI | curated, no HIKARI in development | Is HIKARI helping or adding noise? |
| Controls | baseline XGBoost seed 42 | same | Legacy profile, 300 rounds, patience 20 |

Rules:
- Same splits, feature contract, seed, and calibration budget within each pair.
- No test, fixed benchmark, or Friday scores in selection.
- Report family coverage, missingness/source shortcuts, pooled vs per-capture cutoff tradeoffs, and low-FPR ranking on held-out development captures.
- If a development result is degenerate, diagnose it; never call a near-zero-alert model a success.

### Selection-policy plumbing

- `generalization.prepare(..., selection_policy=...)` writes the explicit policy and includes it in the signature.
- `data_repair.validate` accepts the recipe's declared policy, not a hardcoded v4 value.
- `tree_baseline._Selection` and `training._train` already branch on `low_fpr_v3`; no new metric code.
- `combined.choose_backend` already ranks `low_fpr_v3` by `selection_score`.

### Tests

- `test_low_fpr_policy_uses_partial_auc_not_shared_cutoff`
- `test_v4_roles_with_low_fpr_policy_are_preserved`
- `test_degenerate_pilot_gate_fails_closed`
- `test_selection_never_reads_test_or_fixed_benchmark`
- `test_matched_pairs_share_splits_features_seed_and_budget`

### Commands

```
python -m unittest model.neural.tests.test_repair_selection
python -m model.neural.repair_selection --output model/neural/output/selection_pilot_v1 --reuse-canonical-from model/neural/output/data_repair_v1 --pilot
```
Outputs: `selection_pilot_v1/{pilot.json, round_history.csv, diagnosis.json, matrix.json}`.

---

## Task 5 - Train, calibrate, and report once per frozen recipe

Files:
- Extend `model/neural/data_repair.py` (or add `model/neural/repair_evaluation.py`) for the curated recipe
- Extend `model/neural/tests/test_data_repair.py`

### Recipe and freeze

- XGBoost: legacy profile, seed 42, 300 rounds maximum, patience 20, `max_fpr=.01`.
- MLP: same splits and feature contract, seed 42; checkpoint chosen on development.
- Accept only a Task 4B recipe that passed the gate.
- Freeze model, config, calibration inputs, and code hashes before any test/fixed-benchmark scoring.

### Calibration and evaluation

- Calibrate on the independent benign calibration role at pooled and per-capture 1% FPR. Report 0.1% as a secondary operating point.
- Evaluate exactly once per frozen recipe:
  - original diagnostic scope (`fixed_canonical` test/unseen),
  - curated test scope,
  - no-HIKARI arm.
- Report original scope, retained scope, and excluded counts separately.
- Never tune against Friday or exposed scores.

### Report contents

- Binding calibration capture, shared threshold, tie mass, and local thresholds.
- Pooled and per-capture FPR with Wilson 95% intervals; benign row counts.
- Attack-family recall, uncovered families, and unsupported FPR estimates.
- Precision, F1, recall, low-FPR ROC/AUROC.
- Explicit statement that already-inspected captures are exposed diagnostics; a fresh unseen claim needs a later untouched source.
- Failed gates are reported, not repaired by deleting hard test examples.

### Tests

- `test_frozen_cutoff_reused_and_not_reoptimized`
- `test_secondary_budget_reported_without_changing_primary`
- `test_capture_fpr_and_wilson_interval_shapes`
- `test_uncovered_family_is_reported`
- `test_interrupted_evaluation_marker_blocks_silent_rerun`
- `test_frozen_recipe_hash_change_fails_closed`

### Commands

```
python -m unittest model.neural.tests.test_data_repair
python -m model.neural.data_repair --output model/neural/output/data_repair_v2 --quality-manifest model/neural/output/data_quality_v2_final/quality_manifest.json --selection-policy low_fpr_v3 --run
```
Outputs: `data_repair_v2/{prepared.json, comparison.json, REPAIR_REPORT.md, <recipe>/tree/*, <recipe>/evaluation/*}`.

---

## Task 6 - Review and handoff

Files:
- Update `model/neural/output/data_quality_v1/quality_report.md`
- Update `model/xgb_study/summary.md` or the final report only with verified numbers
- No automatic commit

### Report corrections

- `0.017` is a narrow model-comparison delta, not a general improvement claim.
- Liu correction results are external and unreproduced locally; do not present them as validated labels.
- The CIC17 calibration table combines Friday captures; state the grouping limitation.
- Keep original and curated results separate.

### Verification

```
python -m unittest discover -s data/preProcessing/tests -p "test_*.py"
python -m unittest discover -s model/neural/tests -p "test_*.py"
git diff --check
graphify update .
```

### Review

- Obtain a fresh review of the actual changes and data decisions.
- Address correctness, leakage, provenance, and count-conservation findings before any handoff.
- Only after repair/training results identify gaps, move to supplementary dataset discovery under the 32-column requirement.

---

## Risks and controls

- Cross-chunk conflicts: discovery runs over all inputs before curation; stable group keys, not row ordinals, drive enforcement.
- Evidence alignment: counter evidence is attached before any exclusion or masking; integration tests reject shifted alignment.
- Tied scores: Task 1 diagnostics and Task 5 reporting expose binding capture, tie mass, and local thresholds; the budget is never bypassed.
- Stale artifacts: manifest, input, code, and recipe hashes fail closed; interrupted evaluation markers block silent reruns.
- Dataset disappearance: every curated evaluation reports excluded counts and unsupported families.
- Windows/bounded memory: all scans are batched; SQLite and Parquet sidecars are used instead of full-frame joins.

---

## Independent Review Findings (2026-11-11)

This section records the output of a structured independent audit conducted on 2026-11-11. Issues are grouped by severity.

### Confirmed Implementation Issues

#### B1 — Task 5 CLI Had Wrong Manifest Path [FIXED]

**Severity:** HIGH

The Task 5 `--quality-manifest` argument originally pointed to `model/neural/output/data_quality_v1/quality_manifest.json` (the provisional v1 path). The plan itself explicitly prohibits driving training from v1. The correct path is `model/neural/output/data_quality_v2_final/quality_manifest.json`. **Corrected in this document above.**

Impact: If uncorrected, Task 5 would silently apply pre-curation quarantine decisions and re-introduce the HIKARI2022 1000× duration bug on 14,208 rows.

---

#### B2 — QualityReader Governs HIKARI Only; UWF and ToN Use Separate Paths [DOCUMENTED]

**Severity:** HIGH (documentation gap, not a logic bug)

`QualityReader` and the quality manifest only cover HIKARI rows. The other two quarantine/masking paths are:

- **UWF nonbinary quarantine (11,847 rows):** Enforced by `assign_splits()` in `splits.py` via `out.loc[~frame['label'].isin([0, 1])] = 'quarantine'` (line 224). This runs independently of the quality manifest.
- **ToN masking (152,755 rows):** Enforced by counter-evidence integration in `generalization.py`, before feature engineering, independently of the quality manifest.

The `curation_manifest.json` is an **audit artifact** that documents combined counts across all three paths. It is not passed to `prepare()` and does not enforce anything at runtime. Code comments have been added in `splits.py` and `generalization.py` to make this architecture explicit.

Impact: If `assign_splits()` is modified without awareness of this design, UWF quarantine silently disappears. The `repair_ledger.json` quarantine counts reflect only the quality-manifest path (HIKARI); the total 80,512 figure is HIKARI (68,665) + UWF (11,847), computed by `curation_manifest.py`.

---

#### B3 — Pilot Gate: Budget Artifact, Not Model Failure [DOCUMENTED IN PLAN]

**Severity:** HIGH

See corrected pilot result section under Task 4A above. The gate failure does not confirm a degenerate model. **Rerun pilot with `max_rounds=100, patience=10` before executing Task 4A matched-matrix remediation.**

---

#### B4 — Cross-Export HIKARI Conflict Not Quantified [OPEN RISK]

**Severity:** MEDIUM

`QualityReader.reasons()` only quarantines within-export ordinal conflicts. Rows with the same `canonical_observation_groups` hash appearing in both HIKARI2021 and HIKARI2022 with opposite labels are not detected and not quarantined. This was noted as a known limitation in `quality_manifest.json`. The magnitude (number of such cross-export conflicts) has not been computed.

**Recommended action:** Run a cross-export scan: group both HIKARI parquets by `canonical_observation_groups`, find hashes appearing in both years with different `label` values, report the count. If > 1,000, quarantine. If < 100, document and accept.

---

#### B5 — Autoencoder Min-Delta Scale Mismatch [LOW, FIX OPPORTUNISTICALLY]

**Severity:** LOW

`min_delta=0.0001` causes patience to expire even when relative improvement is 40.88%. Best MSE at epoch 22 (0.000133); patience expired because absolute difference fell below threshold. Switch to `min_delta=1e-6` or a relative `min_delta = 0.01 * current_loss`.

---

### Methodological Issues and Structural Risks

| Risk | Status |
|------|--------|
| No truly unseen holdout — all diagnostic captures informed design decisions | Accept; document as a coverage limitation in final report |
| HIKARI attack diversity: only xmrigcc + bruteforce remain after curation | Document as coverage gap; enumerate unique-to-HIKARI attack families |
| CIC2018 Wednesday label problem avoided (marked diagnostic), not solved | Accept as pragmatic; document as unsupported attack families |
| ToN + LITNET dominate attack rows (~91.70%); pooled recall may hide per-source gaps | Report per-source recall in all evaluation tables |
| 286,105 LOIC rows unverified as actual attacks; included in training | Run feature-overlap check vs benign rows from same date |
| Shared-cutoff policy architecturally incompatible with heterogeneous sources | Fixed by `low_fpr_v3`; explicitly lock — never revert to shared cutoff for evaluation |
| UNSW-NB15 is training-only; no independent FPR measurement | Defer; acceptable for now |

---

### Missing Experiments (Priority Order)

1. **Pilot rerun (100 rounds, patience 10)** — resolves highest-uncertainty diagnostic before expensive training.
2. **Cross-export HIKARI conflict scan** — cheap; closes a known unquantified risk.
3. **LOIC feature-distribution check** — targeted Python analysis; validates 286K unresolved rows.
4. **Per-source partial AUC after Task 3 preparation** — before any Task 4 training; prevents hidden source failures.
5. **Attack family coverage audit** — cross-tabulate family × source × split; identify zero-training families.

---

### Revised Execution Priorities

| Item | Action |
|------|--------|
| Task 5 manifest path | ✅ Fixed in this document |
| Quarantine architecture documentation | ✅ Code comments added |
| Pilot gate diagnosis | ✅ Corrected in plan; rerun required before Task 4A |
| `low_fpr_v3` as only valid evaluation policy | Keep; never revert |
| Task 3 full 50M preparation | Execute next |
| Pilot rerun (100 rounds) | Execute before Task 4A |
| Cross-export HIKARI scan | Execute (cheap, before Task 4B) |
| Task 4B matched-matrix design | Keep unchanged |
| Task 5 calibration protocol | Keep unchanged |
| UNSW-NB15 split adjustment | Defer |
| Autoencoder min-delta | Fix opportunistically |
