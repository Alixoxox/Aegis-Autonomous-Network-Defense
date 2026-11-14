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
