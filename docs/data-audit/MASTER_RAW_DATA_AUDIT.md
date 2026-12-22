# Aegis — Master Raw Data Audit

**Status:** Working audit report
**Scope:** Original/raw dataset files only
**Repository branch:** `docs/raw-data-audit`
**Audit principle:** Preserve source data; document findings without modifying raw files.

## 1. Purpose and scope

This report records structural, provenance, label, category, timestamp, duplication and data-quality observations from the collected raw datasets for Aegis.

The audit distinguishes:
- **Verified:** directly checked against the available source files or an independent reference.
- **Observed:** directly measured, but interpretation or source-level meaning is not established.
- **Unresolved:** evidence is insufficient for a reliable conclusion.

A dataset's presence in the collection does not by itself establish that every row has a trustworthy ground-truth label.

## 2. Raw collection inventory

The collected raw directory contains the following 14 source groups:

1. CIC-2017 — 16 CSV files
2. CIC-2018 — 10 CSV files
3. UNSW-NB15 CIC Version Update 2024 — 3 files
4. UWF-ZeekData — 52 CSV files
5. HIKARI2021 — 1 CSV file
6. LITNET-2020 — 12 CSV files
7. TON_IoT — 23 CSV files
8. DAPT2020 — 10 CSV files
9. ACI-IoT 2023 — 1 CSV file
10. cloud_ddos_2024 — 1 CSV file
11. InSDN — 3 CSV files; ZIP packaging duplicate observed
12. Splunk BOTSv1 — 7 CSV exports plus an attack-only archive
13. Stratosphere malware — 10 Zeek connection logs
14. USB-IDS-1 — 3 Parquet files

**Collection limitation:** HIKARI2022 and PDMFC raw CSVs were not present in the inspected raw collection. Processed versions cannot substitute for independent verification of the missing original raw files.

## 3. Dataset-specific findings

### 3.1 CIC-2017

**Verified**
- TrafficLabelling and MachineLearningCVE WebAttacks files were compared across 170,366 rows; no differing rows were found.
- Across 529,918 paired rows, label mismatches were zero.
- The TrafficLabelling files contain duplicate `Fwd Header Length` columns at positions 40 and 61; their values were identical in the inspected files.
- Small numeric text/float representation differences were observed.

**Observed**
- `Infinity`/`NaN` values were found only in `Flow Bytes/s` and `Flow Packets/s`, associated with zero-duration rows.
- Examples included 34 DDoS rows, 371 PortScan rows and 1,297 Wednesday DoS Hulk rows. These counts describe affected rows, not necessarily incorrect labels.

**Audit note:** Do not silently replace non-finite rates with arbitrary values. Retain the original values and document any later transformation.

### 3.2 CIC-2018

**Observed**
- The file named `Thuesday-20-02-2018...` has 84 columns, while the usual inspected layout has 80.
- 59 embedded header rows were observed.
- 14 timestamps corresponding to 1970 were observed.

**Audit note:** Embedded headers, schema variation and timestamp anomalies require explicit handling and traceable row-level reporting. Do not assume that the anomalous timestamps are valid event times.

### 3.3 UNSW-NB15 CIC Version Update 2024

**Observed**
- `Data.csv` subset row ordering differs.
- 497 feature groups have multiple labels, consistent with source multiplicities that require careful interpretation.
- Nine features are constant zero.
- Inspected rate-consistency checks found zero mismatches.

**Audit note:** Multiple labels associated with a feature group do not prove a label conflict unless the underlying record identity and event context are also the same.

### 3.4 UWF-ZeekData

**Observed**
- Labels may represent overlapping ATT&CK tactics rather than mutually exclusive classes.

**Audit note:** Preserve multi-label semantics. Do not flatten overlapping tactics into a single exclusive class without a documented rule and evidence.

### 3.5 HIKARI2021

**Observed**
- Mixed feature vectors and label/category ambiguity require additional scrutiny.
- The inspected source does not provide a timestamp suitable for chronological ordering.

**Audit note:** Do not invent timestamps or infer event chronology from row order.

### 3.6 LITNET-2020

The source group was inventoried. No additional dataset-specific finding is asserted in this report beyond the checks recorded in the audit work. Label semantics and source-level annotation should be documented from the original source documentation before use as ground truth.

### 3.7 TON_IoT

The source group was inventoried. Chronological split and timestamp handling must preserve source chronology. Any split boundary, embargo or gap must be documented separately from raw-source findings.

### 3.8 DAPT2020

The source group was inventoried. No additional source-level label correction is asserted here without further evidence from the original annotations and documentation.

### 3.9 ACI-IoT 2023

**Observed**
- Feature-only duplicate records and multi-label associations occur across distinct flows.
- These observations do not establish that the same underlying flow has contradictory labels.

**Audit note:** Distinguish repeated feature vectors from repeated event identities. Do not delete records solely because their feature values match.

### 3.10 cloud_ddos_2024

**Observed**
- Payload-derived inconsistencies were observed.
- Repeated headers and two missing timestamps were found.

**Audit note:** Keep missing timestamps explicit. Repeated headers should be treated as file-structure issues, not automatically as duplicate traffic records.

### 3.11 InSDN

**Observed**
- Flow IDs can be reused across different times.
- A ZIP packaging duplicate was observed.

**Audit note:** Flow ID alone is not a globally unique event key. Use source identity and event context when checking duplicates or linking records.

### 3.12 Splunk BOTSv1

The inspected collection contains seven CSV exports with 14,545,668 rows in total:

| Export | Rows |
|---|---:|
| `botsv1.fgt_traffic.csv.gz` | 7,675,023 |
| `botsv1.stream_http.csv.gz` | 39,010 |
| `botsv1.stream_ip.csv.gz` | 1,435,025 |
| `botsv1.stream_ldap.csv.gz` | 115,625 |
| `botsv1.stream_smb.csv.gz` | 448,008 |
| `botsv1.stream_tcp.csv.gz` | 1,754,601 |
| `botsv1.suricata.csv.gz` | 5,078,376 |
| **Total** | **14,545,668** |

#### FortiGate export

**Verified**
- All 7,675,023 `_raw` records were parsed as key-value syslog; none were left unparsed by the inspected parser.
- The date range is 2016-08-01 to 2016-08-28.
- Event `action` counts include: `start` 5,608,038; `deny` 1,447,941; `accept` 493,490; `close` 119,170; `ip-conn` 6,188; `timeout` 196.
- `policyid=0` occurs on all 1,447,941 `deny` events; policy 3 occurs on all 5,608,038 `start` events.
- `utmaction=allow` is a separate field, observed on 129,301 records.

**Interpretation limitation**
- `start` does not mean a completed session.
- A firewall `deny` action is not, by itself, a ground-truth attack label.
- `utmaction` must not be conflated with the FortiGate `action` field.
- Application-control categories and risk fields describe the device's telemetry, not necessarily verified maliciousness.

#### Suricata export

**Verified**
- All 5,078,376 `_raw` values parsed as JSON; malformed JSON rows: zero.
- Event types: flow 2,569,240; DNS 1,824,312; TLS 619,048; fileinfo 33,125; HTTP 29,858; stats 1,431; alert 1,360.
- All 1,360 alert events have action `allowed`; the export does not show these alerts as blocked.
- Alert severity counts: severity 3 = 802; severity 1 = 392; severity 2 = 166.
- Alert category is blank on 743 records.
- There are 62 distinct signature-ID/name pairs.
- Exact duplicate alert `_raw` rows: zero.
- Alert-to-flow linkage produced 1,331 tuple-and-time-interval matches out of 1,360 alerts (97.87%).

**Linkage exceptions**
- Four alerts were cross-protocol ICMP errors associated with UDP flow records.
- One alert had a tuple match but its timestamp was outside the corresponding flow interval.
- Twenty-four alerts had no matching flow ID in the flow-event records.
- One flow ID with no flow-summary event did have related alert, HTTP and fileinfo telemetry for the same TCP tuple. This is not evidence that the underlying network activity was absent.
- Flow IDs are not unique identifiers by themselves: repeated IDs and distinct tuples/starts were observed in the flow telemetry.

**Additional observation**
- 808 fileinfo events shared `tx_id=560`, while only one corresponding HTTP event was found. These events had status 200; most reported length 6,823, with one 2,526. The pattern is unusual but is not sufficient evidence of corruption.

**Interpretation limitation**
- Suricata alerts are detection telemetry. An alert is not automatically a confirmed successful attack, and `allowed` must not be reported as blocked traffic.

### 3.13 Stratosphere malware

**Verified provenance**
- Ten local Zeek connection logs were compared with the corresponding official CTU `bro/conn.log` downloads.
- Across 1,099,583 records, all inspected UIDs matched; no local-only or official-only UIDs were found.
- The inspected records matched exactly across all ten files.
- Each file had 21 columns, with no malformed row widths, exact duplicate rows or repeated UIDs within that file.
- No invalid timestamps, negative inspected numeric fields or non-zero `missed_bytes` values were found.

**Observed**
- Many records have `duration`, `orig_bytes` and `resp_bytes` missing together while packet counts remain present. Preserve these nulls; they may represent incomplete or unanswered connections.
- Timestamps are not globally chronological.
- Separate matching PCAPs or flow-level annotation files were not found in the inspected local collection.
- The NotPetya 288 official Argus `.binetflow` reference contained 80 rows with empty `Label` values; the official Bro connection and HTTP logs inspected did not provide a per-flow malware label.

**Conclusion**
- Source provenance is verified; structural, numeric and duplicate checks were completed.
- Individual flow-level malware labels remain unverified. Do not assign malware labels to individual flows solely from scenario or capture names.

### 3.14 USB-IDS-1

**Observed**
- Three Parquet files were inspected.
- 53 records had negative `Flow IAT Min`; all were TCP.
- Records with protocol value 0 were benign in the inspected data.
- Dtype variation was observed.
- Source documentation describes stratified splits without replacement, but independent cross-split overlap verification was not completed.

**Audit note:** A documented split procedure is not a substitute for an independent overlap check.

## 4. Label and attack-category governance

The following rules should guide any later dataset integration:

1. Preserve original source label and category fields unchanged.
2. Keep a separate normalized label; never overwrite the source annotation.
3. Store source name, source file, original row identifier (where available), original label and normalized label.
4. Distinguish binary labels, multi-class labels, multi-label tactics, alert signatures, firewall actions and scenario-level labels.
5. Treat blank, unknown, missing and ambiguous labels as distinct states.
6. Do not convert an IDS alert, firewall deny, file name or capture name into a confirmed per-flow attack label without supporting annotation evidence.
7. Do not infer a benign label from missing attack annotation.
8. Preserve source-specific label taxonomies and maintain an explicit mapping table for any cross-source harmonization.
9. Record every exclusion, transformation and label mapping with a reason and reproducible rule.
10. Keep raw data immutable; perform any repair or normalization only in a separately versioned derived dataset.

## 5. Recommended audit metadata

For each raw record or derived record, retain as many of the following fields as the source permits:

- `source_dataset`
- `source_file`
- `source_record_id`
- `source_row_number`
- `source_timestamp`
- `source_label`
- `source_category`
- `normalized_label`
- `normalized_category`
- `label_status` (`verified`, `ambiguous`, `missing`, `unverified`)
- `timestamp_status`
- `duplicate_status`
- `audit_issue_ids`
- `transformation_version`

These are recommendations for a future data pipeline, not claims that all source files already contain these fields.

## 6. Overall conclusion

The raw collection contains multiple useful network-telemetry and intrusion-detection sources, but their annotations are not semantically interchangeable. The audit found concrete schema, timestamp, missing-value, repeated-header, identifier-reuse and label-interpretation issues. Some sources have strong provenance evidence; others require further source documentation or independent validation.

The most important safeguard is to avoid treating every alert, scenario name, firewall action or category string as verified per-flow ground truth. Preserve original annotations, document uncertainty, and make normalization explicit and reversible.

## 7. Limitations

- This report reflects the files and reference material actually inspected; it is not a claim that every upstream release or every record in every dataset has been independently re-audited.
- Missing raw HIKARI2022 and PDMFC files prevent direct raw-source verification for those datasets.
- USB-IDS-1 cross-split overlap remains unverified.
- Stratosphere per-flow malware labels remain unverified.
- Some dataset groups are inventoried without a detailed source-level finding in this report; absence of a finding is not proof of absence of issues.
- No raw source files were modified as part of this documentation work.
