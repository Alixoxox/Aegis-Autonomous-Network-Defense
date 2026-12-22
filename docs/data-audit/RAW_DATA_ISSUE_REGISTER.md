# Aegis — Raw Data Issue Register

**Scope:** Original/raw dataset collection
**Purpose:** Track verified findings, observations and unresolved risks.
**Rule:** An observation is not automatically a confirmed data defect.

## Status definitions

- **Verified:** Directly demonstrated by inspection or comparison.
- **Observed:** Measured in the source, but interpretation is not conclusive.
- **Unresolved:** Further evidence or source documentation is required.
- **Recommendation:** A proposed safeguard, not a claim that the source is defective.

## Issue register

| ID | Dataset | Finding | Status | Recommended handling |
|---|---|---|---|---|
| CIC17-01 | CIC-2017 | Duplicate `Fwd Header Length` columns at positions 40 and 61; inspected values identical. | Verified | Preserve source schema; document explicit column selection in derived data. |
| CIC17-02 | CIC-2017 | Non-finite values in `Flow Bytes/s` and `Flow Packets/s` associated with zero-duration records. | Verified | Preserve original values; handle non-finite rates explicitly during transformation. |
| CIC17-03 | CIC-2017 | TrafficLabelling and MachineLearningCVE paired comparison: 529,918 rows, zero label mismatches. | Verified | Retain comparison evidence; do not claim broader release equivalence beyond inspected files. |
| CIC18-01 | CIC-2018 | One Tuesday file has 84 columns versus the usual 80-column layout. | Verified | Use source-specific schema validation. |
| CIC18-02 | CIC-2018 | 59 embedded header rows observed. | Verified | Detect and report embedded headers before parsing/normalization. |
| CIC18-03 | CIC-2018 | 14 timestamps corresponding to 1970 observed. | Observed | Validate timestamp semantics; do not assume they are valid event times. |
| UNSW24-01 | UNSW-NB15 CIC Version Update 2024 | 497 feature groups have multiple labels. | Observed | Check event identity and source multiplicity before calling these label conflicts. |
| UNSW24-02 | UNSW-NB15 CIC Version Update 2024 | Nine features are constant zero. | Verified | Document feature utility; do not silently remove source columns. |
| UWF-01 | UWF-ZeekData | Labels may represent overlapping ATT&CK tactics. | Observed | Preserve multi-label semantics; do not force exclusive classes without a documented mapping. |
| HIKARI21-01 | HIKARI2021 | Label/category ambiguity in mixed feature vectors. | Observed | Validate annotation semantics against original documentation. |
| HIKARI21-02 | HIKARI2021 | No suitable timestamp available in the inspected source. | Observed | Do not infer chronology from row order. |
| HIKARI22-01 | HIKARI2022 | Original raw CSVs absent from inspected collection. | Unresolved | Obtain original raw release before claiming raw-source verification. |
| LITNET-01 | LITNET-2020 | No additional dataset-specific defect asserted in this report. | Unresolved | Retain as inventoried; complete source-level annotation review before final approval. |
| TON-01 | TON_IoT | Source-specific chronology and timestamp semantics require preservation. | Recommendation | Document timestamp parsing, ordering and split boundaries. |
| DAPT-01 | DAPT2020 | No additional source-level label correction established here. | Unresolved | Verify original annotation documentation before harmonization. |
| ACI-01 | ACI-IoT 2023 | Matching feature vectors and multi-label associations occur across distinct flows. | Observed | Distinguish feature similarity from identical event identity. |
| CLOUD-01 | cloud_ddos_2024 | Repeated headers observed. | Verified | Detect header rows and report their positions. |
| CLOUD-02 | cloud_ddos_2024 | Two missing timestamps observed. | Verified | Preserve missingness; do not fabricate timestamps. |
| CLOUD-03 | cloud_ddos_2024 | Payload-derived inconsistencies observed. | Observed | Preserve source payload and investigate derivation semantics. |
| INSDN-01 | InSDN | Flow IDs reused across different times. | Verified | Do not use flow ID alone as a globally unique key. |
| INSDN-02 | InSDN | ZIP packaging duplicate observed. | Observed | Distinguish packaging duplicates from duplicate traffic records. |
| BOTSV1-01 | Splunk BOTSv1 / FortiGate | All 7,675,023 records parsed by the inspected key-value parser. | Verified | Retain parser and validation evidence. |
| BOTSV1-02 | Splunk BOTSv1 / FortiGate | `start`, `deny`, `accept`, `close`, `ip-conn` and `timeout` are distinct action values. | Verified | Do not equate firewall action with attack ground truth. |
| BOTSV1-03 | Splunk BOTSv1 / FortiGate | `utmaction` is separate from the `action` field. | Verified | Preserve field distinction in any normalized schema. |
| BOTSV1-04 | Splunk BOTSv1 / Suricata | All 1,360 alerts have action `allowed`. | Verified | Do not describe these alerts as blocked traffic. |
| BOTSV1-05 | Splunk BOTSv1 / Suricata | 743 of 1,360 alerts have blank category. | Verified | Preserve blank category as missing; do not infer category from signature without a documented rule. |
| BOTSV1-06 | Splunk BOTSv1 / Suricata | 1,331 of 1,360 alerts matched flow tuple and time interval. | Verified | Preserve linkage method and exceptions. |
| BOTSV1-07 | Splunk BOTSv1 / Suricata | Four cross-protocol ICMP/UDP linkage cases. | Observed | Retain as exceptions; investigate Suricata association semantics. |
| BOTSV1-08 | Splunk BOTSv1 / Suricata | One alert matched tuple but fell outside the flow interval. | Observed | Do not force the association without further evidence. |
| BOTSV1-09 | Splunk BOTSv1 / Suricata | Twenty-four alerts had no matching flow ID among flow events. | Verified | Investigate event-type coverage and identifier reuse. |
| BOTSV1-10 | Splunk BOTSv1 / Suricata | Flow IDs are reused across distinct tuples/starts. | Verified | Use tuple, timestamp and protocol context for linkage. |
| BOTSV1-11 | Splunk BOTSv1 / Suricata | 808 fileinfo events share `tx_id=560`, with one corresponding HTTP event. | Observed | Preserve telemetry; investigate export/event semantics before classifying as corruption. |
| STRATO-01 | Stratosphere malware | Ten local Zeek logs exactly matched corresponding official CTU connection logs across 1,099,583 records. | Verified | Retain provenance comparison evidence. |
| STRATO-02 | Stratosphere malware | Per-flow malware labels not independently established. | Unresolved | Do not derive individual flow labels from capture/scenario names alone. |
| STRATO-03 | Stratosphere malware | Many records have duration and byte fields missing together while packet counts remain. | Observed | Preserve nulls; do not replace with zero without evidence. |
| STRATO-04 | Stratosphere malware | Timestamps are not globally chronological. | Verified | Sort only in a derived view; preserve original row order and timestamp. |
| USB-01 | USB-IDS-1 | 53 records have negative `Flow IAT Min`; all are TCP. | Verified | Preserve source values; investigate calculation and units. |
| USB-02 | USB-IDS-1 | Protocol value 0 occurs only with benign labels in inspected data. | Observed | Do not assume protocol 0 is universally benign outside this source. |
| USB-03 | USB-IDS-1 | Dtype variation observed across inspected Parquet files. | Verified | Apply explicit, reversible schema normalization. |
| USB-04 | USB-IDS-1 | Cross-split overlap not independently verified. | Unresolved | Perform independent record and feature-level overlap checks. |
| PDMFC-01 | PDMFC | Original raw CSVs absent from inspected collection. | Unresolved | Obtain original raw source before raw-level claims. |

## Cross-dataset governance risks

| ID | Risk | Status | Required safeguard |
|---|---|---|---|
| GOV-01 | Treating every alert as confirmed malicious ground truth. | Recommendation | Keep detection telemetry separate from verified labels. |
| GOV-02 | Treating firewall deny as an attack label. | Recommendation | Preserve action semantics separately from attack classification. |
| GOV-03 | Flattening multi-label tactics into exclusive classes. | Recommendation | Preserve source taxonomy and explicit mappings. |
| GOV-04 | Converting missing labels into benign labels. | Recommendation | Keep missing, unknown, ambiguous and benign distinct. |
| GOV-05 | Using flow IDs alone as unique event identifiers. | Recommendation | Use source, tuple, protocol and time context. |
| GOV-06 | Silently replacing missing/non-finite values. | Recommendation | Record every transformation and retain original values. |
| GOV-07 | Assuming scenario names establish per-flow ground truth. | Recommendation | Require row-level annotation evidence. |
| GOV-08 | Assuming documented split methodology proves no leakage. | Recommendation | Independently test overlap across splits. |

## Evidence and closure requirements

An issue should only be marked resolved when the audit record contains:

1. Dataset and exact source file.
2. Reproducible command or script used for verification.
3. Relevant row count, record identifiers or a representative evidence sample.
4. Source documentation or independent reference where needed.
5. Explicit conclusion and remaining uncertainty.
6. Any proposed transformation recorded separately from the immutable raw source.

## Important limitation

This register summarizes findings established in the current audit work. It is not proof that all possible defects in all source datasets have been discovered. Unresolved items must remain unresolved until supporting evidence is collected.

**Raw-data integrity:** No raw source files were modified as part of this documentation work.
