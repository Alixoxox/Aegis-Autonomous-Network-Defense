# Aegis — Data Preprocessing and Label Validation: Consolidated Report

**Status:** Evidence-based progress report; not a declaration that all datasets are final
**Evidence review date:** 2026-12-28

## 1. Purpose and scope

This document consolidates the available evidence for raw-data auditing, dataset cleaning, label normalization, Parquet generation, and validation.

It distinguishes:
- Raw-source audit findings from preprocessing results.
- Source-provided annotations from derived binary labels.
- Verified output read-back from independently verified ground truth.
- Completed work from unresolved or unverified work.

The original raw datasets and source labels are not to be modified. Unknown, missing, ambiguous, and unverified labels must not be converted to benign.

## 2. Label and evidence policy

The preparation workflow follows these safeguards:

- Binary label `0` represents benign only where the source evidence supports that interpretation.
- Binary label `1` represents attack only where an explicit source annotation or sufficiently specific, documented rule supports it.
- `null` represents unknown, missing, ambiguous, or unverified status.
- Capture names, filenames, malware-family names, absence of alerts, and scenario descriptions are not sufficient by themselves to establish row-level labels.
- Source categories, attack families, and technique/evidence strings remain distinct fields. A source signature or rule identifier is not automatically a MITRE ATT&CK technique ID.
- Missing source fields are not fabricated.
- Cleaning summaries and generated Parquets do not independently establish upstream provenance or ground truth.

## 3. Verified preprocessing outputs

The following counts were read back from the generated Parquet outputs during the 2026-12-28 verification. They establish output readability and the reported row/label distributions; they do not independently validate every source annotation.

| Dataset/output | Rows | Benign (0) | Attack (1) | Unknown |
|---|---:|---:|---:|---:|
| CIC-2017 | 2,830,540 | 2,272,895 | 557,645 | 0 |
| CIC-2018 | 15,822,236 | 13,467,970 | 2,354,266 | 0 |
| HIKARI2021 | 555,278 | 517,582 | 37,696 | 0 |
| DAPT2020 | 86,691 | 63,712 | 22,979 | 0 |
| LITNET-2020 | 5,254,529 | 0 | 5,254,529 | 0 |
| ACI-IoT 2023 | 1,231,411 | 329,295 | 902,116 | 0 |
| Cloud DDoS 2024 | 641,668 | 413,199 | 228,469 | 0 |
| InSDN | 343,889 | 68,424 | 275,465 | 0 |
| USB-IDS-1 | 4,813,066 | 304,733 | 4,508,333 | 0 |
| TON-IoT | 20,547,114 | 689,279 | 19,857,835 | 0 |
| UNSW-NB15 CIC Update 2024 | 3,480,335 | 3,390,752 | 89,583 | 0 |

**Interpretation limits:**
- These are output distributions, not a claim of independent ground-truth certification.
- LITNET-2020's output contains only attack labels; this distribution alone does not establish that every source record was correctly interpreted.
- HIKARI2022 and PDMFC original raw CSVs were absent from the inspected raw collection. Processed output cannot replace missing raw-source verification.
- Dataset-specific source semantics and unresolved findings remain governed by `MASTER_RAW_DATA_AUDIT.md` and `RAW_DATA_ISSUE_REGISTER.md`.

## 4. BOTSv1 and Stratosphere evidence-based ingestion

### 4.1 Splunk BOTSv1

Output: `data/preProcessing/outputs/cleaning/botsv1_stratosphere_final/splunk_botsv1.parquet`

- Rows: 3,189,626; columns: 36.
- Evidence-backed attack labels: 628.
- Unknown labels: 3,188,998.
- Benign labels inferred from absence of alerts: zero.
- Adapter validation indexed 1,360 alerts across 14 alert groups.
- Recognized alert categories among labeled flows: reconnaissance 455; multiple alert categories 99; web application attack 65; malware communication 7; suspicious anonymized traffic 2.

The adapter correlates recognized alerts with flows using available protocol, endpoint, port, direction, and time evidence. Unmatched or unrecognized flows remain unknown. Alert signatures are retained as evidence strings and are not automatically represented as MITRE technique IDs.

### 4.2 Stratosphere malware captures

Output directory: `data/preProcessing/outputs/cleaning/botsv1_stratosphere_final/`

Ten capture Parquets were read back. Combined capture totals:

- Rows: 1,099,583.
- Evidence-backed attack labels: 256.
- Unknown labels: 1,099,327.
- Benign labels inferred from capture names or missing matches: zero.

Applied row-level rules:
- Cobalt Strike 345: 250 flows matched the inspected `label.config` rule and required TCP/SSL service evidence.
- Qakbot 410: 6 of 17 flows matched the inspected command-and-control destination-IP rules.
- Emotet, NotPetya, Trickbot, and WannaCry captures have no applied row-level rules in this ingestion; their rows remain unknown.

The capture family name is not treated as proof that every flow is malicious. Unknown rows may retain capture-identifying family metadata; that metadata must not be interpreted as a positive binary label.

Detailed evidence and per-capture counts are in `STRATOSPHERE_MALWARE_CLEANING_REPORT.md`. BOTSv1 details are in `SPLUNK_BOTSV1_CLEANING_REPORT.md`.

## 5. USB-IDS-1 validation

The USB-IDS-1 output contains 4,813,066 rows across the preserved TRAIN, VALIDATION, and TEST identities. The reported distribution is 304,733 benign and 4,508,333 attack, with no null labels in the inspected source splits.

The adapter uses an explicit allowlist of 16 source attack labels. Fifty-three negative `flow_iat_min` values were converted to null. Source timestamp, IP, and port fields were unavailable and were not fabricated. `attack_technique` remains null because no MITRE mapping is implemented in this ingestion path.

The manifest records output and source hashes, row counts, and limitations. The report and manifest should be kept consistent with the actual output location. Cross-split overlap remains unverified.

## 6. TON-IoT and other cleaning summaries

Available cleaning summaries include CIC-2017, CIC-2018, DAPT2020, HIKARI2021, LITNET-2020, TON-IoT, UNSW-NB15 CIC Update 2024, and three UWF-ZeekData variants.

TON-IoT summary records 22,339,021 input rows and 20,547,114 output rows, with 1,791,907 exact duplicates removed. Its output label distribution is shown in Section 3. The raw audit separately records 869 non-numeric `src_bytes` values as unexplained; this limitation must not be silently discarded.

Cleaning summaries are execution evidence, not a substitute for source-level audit evidence or independent label validation.

## 7. UWF output conflict — unresolved

Three UWF-ZeekData outputs have the same reported 2,573,718 rows but conflicting label distributions:

| Output | Benign | Attack | Unknown |
|---|---:|---:|---:|
| `uwf_zeekdata/cleaned.parquet` | 191,488 | 263,051 | 2,119,179 |
| `uwf_zeekdata_final/cleaned.parquet` | 1,802,313 | 771,405 | 0 |
| `uwf_zeekdata_rerun/cleaned.parquet` | 1,729,560 | 769,713 | 74,445 |

No authoritative version is selected in this report. Matching row counts do not resolve the label conflict. The adapter/evidence lineage and transformation decisions must be reconciled before one version is declared authoritative.

UWF HostData25 has a separate corrected output with 87,493 rows: 50,177 benign and 37,316 attack. This read-back result does not resolve the broader UWF-ZeekData conflict.

## 8. Validation and test evidence

The following checks were reported during the work:

- Generated Parquet outputs listed in the verification run were readable.
- BOTSv1 and Stratosphere output row/label counts were read back.
- USB-IDS-1 output counts and split totals were read back and its manifest records hashes and limitations.
- Regression tests for `test_cleaning_labels.py`, `test_data_quality.py`, and `test_ingest_attack_datasets.py` passed: 17 tests.
- USB-IDS-1 ingestion test suite passed: 5 tests.
- Python syntax validation for the BOTSv1/Stratosphere adapter passed.
- `git diff --check` reported no whitespace errors in the inspected diff.

These checks do not establish full end-to-end model readiness, leakage-free splits, upstream dataset completeness, or independently verified ground truth for every row.

## 9. Outstanding work and limitations

The following remain open or require further evidence:

1. Resolve the three conflicting UWF-ZeekData outputs without selecting a version by timestamp or row count alone.
2. Obtain or formally record the absence of original HIKARI2022 and PDMFC raw CSVs.
3. Complete independent USB-IDS-1 cross-split overlap verification.
4. Preserve unresolved BOTSv1 journal, encryption-outcome, and process-identity findings.
5. Keep Stratosphere rows without source-backed row-level rules unknown.
6. Complete feature consistency and label-mapping verification across the full preparation pipeline.
7. Review train/validation/test split integrity and model-evaluation reliability.
8. Reconcile every dataset report, manifest, output path, and final documentation claim against its current local evidence.
9. Do not claim all dataset groups are fully complete while source gaps or unresolved verification tasks remain.

## 10. Documentation index and evidence hierarchy

- `MASTER_RAW_DATA_AUDIT.md`: raw-source inventory, dataset-specific audit findings, source annotation semantics, and limitations.
- `RAW_DATA_ISSUE_REGISTER.md`: issue identifiers, evidence, severity, status, and closure requirements.
- `RAW_DATA_AUDIT_CHECKLIST.md`: task-level audit progress.
- `SPLUNK_BOTSV1_CLEANING_REPORT.md`: BOTSv1 adapter and output evidence.
- `STRATOSPHERE_MALWARE_CLEANING_REPORT.md`: Stratosphere capture rules and output evidence.
- `USB_IDS_1_CLEANING_REPORT.md` and its manifest: USB-IDS-1 mapping, counts, hashes, and limitations.
- Dataset `cleaning_summary.md` files and generated manifests: execution-specific evidence.

When evidence conflicts, preserve the conflict and mark the conclusion unresolved. Do not replace a source finding with a preprocessing assumption. Do not mark an issue closed merely because an adapter ran or a Parquet file can be read.

## 11. Repository and data handling

Raw datasets must remain unchanged. Large generated Parquet outputs, temporary files, backups, and unrelated working-tree files must not be staged or pushed indiscriminately. Documentation and code should be reviewed separately from data artifacts. Any commit or push requires explicit authorization.

## DRL Temporal Data Integrity

For Deep Reinforcement Learning (DRL), preprocessing must preserve episode
boundaries and chronological event order. Do not treat temporally related
network flows as independent, randomly ordered rows.

- Preserve episode/session identifiers and their boundaries.
- Maintain chronological ordering within each episode.
- Keep state, action, reward, and next-state transitions temporally consistent.
- Do not create transitions across unrelated episodes.
- Do not claim DRL-ready sequential data unless these properties are verified.
- If source data lacks sufficient temporal or episode information, document
  the limitation rather than inventing sequence boundaries.
