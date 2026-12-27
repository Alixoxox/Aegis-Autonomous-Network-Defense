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

**Filesystem coverage reconciliation (Verified):** The inspected raw directory contains 158 files: 152 dataset files across the 14 source groups listed above, 4 documentation files, and 2 packaging archives (the InSDN ZIP and Splunk BOTSv1 TGZ). The per-group file counts reconcile with the directory inventory. This confirms filesystem-level coverage of the inspected collection only; it does not establish upstream release completeness, archive-internal completeness, or content-level correctness.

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

**Label inventory and cross-version checks (Verified):**
- The eight `TrafficLabelling` CSVs contain 2,830,743 populated records across 15 distinct labels: BENIGN 2,273,097; Bot 1,966; DDoS 128,027; DoS GoldenEye 10,293; DoS Hulk 231,073; DoS Slowhttptest 5,499; DoS slowloris 5,796; FTP-Patator 7,938; Heartbleed 11; Infiltration 36; PortScan 158,930; SSH-Patator 5,897; Web Attack – Brute Force 1,507; Web Attack – Sql Injection 21; Web Attack – XSS 652.
- The eight `MachineLearningCVE` CSVs contain 2,830,743 populated records. All 15 label-category counts match the populated `TrafficLabelling` records.
- In `TrafficLabelling/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`, 170,366 populated records are followed by 288,602 completely empty 85-field records at end-of-file. The paired `MachineLearningCVE` file contains exactly 170,366 populated records and no empty-label rows.
- In the `MachineLearningCVE` WebAttacks file, 2,180 label strings contain the Unicode replacement character U+FFFD: 1,507 Brute Force, 652 XSS and 21 SQL Injection. The corresponding `TrafficLabelling` labels decode under CP1252 to text containing an en dash. Do not infer or silently repair the original bytes from visual similarity alone.

**Taxonomy guidance:** Preserve the source labels. Broad provisional families are DoS/flooding (DDoS and DoS variants), reconnaissance (PortScan), credential attacks (FTP-Patator, SSH-Patator and Web Attack – Brute Force), web attacks (XSS and SQL Injection), bot activity (Bot), infiltration (Infiltration), and Heartbleed (retain as its own source category unless a documented taxonomy explicitly assigns it). BENIGN remains separate.

### 3.2 CIC-2018

**Verified structural and label inventory**
- All 10 CSV files were scanned in chunks using the original `Label` column.
- Total data rows: 16,233,002; populated labels: 16,232,943; blank labels: 0.
- Exactly 59 embedded header rows were identified: Friday-16-02 (1), Thursday-01-03 (25), and Wednesday-28-02 (33). These are literal repeated header records, not blank labels.
- The consolidated inventory contains 15 distinct original labels:

| Original label | Rows |
|---|---:|
| Benign | 13,484,708 |
| DDOS attack-HOIC | 686,012 |
| DDoS attacks-LOIC-HTTP | 576,191 |
| DoS attacks-Hulk | 461,912 |
| Bot | 286,191 |
| FTP-BruteForce | 193,360 |
| SSH-Bruteforce | 187,589 |
| Infilteration | 161,934 |
| DoS attacks-SlowHTTPTest | 139,890 |
| DoS attacks-GoldenEye | 41,508 |
| DoS attacks-Slowloris | 10,990 |
| DDOS attack-LOIC-UDP | 1,730 |
| Brute Force -Web | 611 |
| Brute Force -XSS | 230 |
| SQL Injection | 87 |
| **Total populated labels** | **16,232,943** |

**Observed schema and timestamp anomalies**
- The file named `Thuesday-20-02-2018...` has 84 columns, while the usual inspected layout has 80.
- 14 timestamps corresponding to 1970 were observed.

**Provisional taxonomy guidance**
- Preserve every original label and its spelling.
- Broad families: Benign; Bot; DoS/DDoS; credential attacks (FTP-BruteForce and SSH-Bruteforce); web attacks (Brute Force -Web, Brute Force -XSS and SQL Injection); and infiltration (`Infilteration`, original spelling).
- Keep individual DoS/DDoS subtype labels distinct in the source-label field. Family mapping is a separate derived annotation, not a replacement for source labels.
- The mapping of `Infilteration` to an infiltration family is provisional; do not silently correct its source spelling.

**Audit note:** Embedded headers, schema variation and timestamp anomalies require explicit handling and traceable row-level reporting. Do not assume that the anomalous timestamps are valid event times. The 59 embedded headers must be distinguished from genuinely blank labels.

### 3.3 UNSW-NB15 CIC Version Update 2024

**Verified structure and label inventory**
- `Data.csv` contains 447,915 rows and 76 feature columns; `Label.csv` contains 447,915 corresponding numeric labels across all 10 documented categories. No blank or unmapped labels were found.
- The source `Readme.txt` documents this exact numeric mapping: `0` Benign, `1` Analysis, `2` Backdoor, `3` DoS, `4` Exploits, `5` Fuzzers, `6` Generic, `7` Reconnaissance, `8` Shellcode, and `9` Worms. A direct count of `Label.csv` found all 10 IDs and 447,915 labels: 0 (358,332), 1 (385), 2 (452), 3 (4,467), 4 (30,951), 5 (29,613), 6 (4,632), 7 (16,735), 8 (2,102), and 9 (246). Counts sum to the complete file row count.
- The inspected README documents category names and numeric IDs, but does not define their detailed semantics. Repository `docs` and root `README*` searches found no additional UNSW category definitions; therefore, do not infer cross-dataset semantic equivalence from category names alone.
- `CICFlowMeter_out.csv` contains 3,540,241 rows and 84 columns: seven flow metadata columns, 76 feature columns and `Label`.
- The 76 feature names and order in `Data.csv` exactly match the corresponding 76 columns in the full file. All Data feature rows were found in the full file, and every Data feature-hash/label multiplicity was represented in the full file.
- `Data.csv` is not a sequential prefix of the full file; its row ordering/subset selection differs.
- The nine constant-zero features are `Bwd PSH Flags`, `Fwd URG Flags`, `Bwd URG Flags`, `URG Flag Count`, `CWR Flag Count`, `ECE Flag Count`, `Fwd Bytes/Bulk Avg`, `Fwd Packet/Bulk Avg`, and `Fwd Bulk Rate Avg`.
- Inspected rate-consistency checks found zero mismatches.

**Feature-vector label ambiguity (Verified)**
- Across 305,602 unique feature vectors in `Data.csv`, 497 feature groups were associated with multiple source labels, covering 8,909 rows.
- Of these, 156 groups (7,827 rows) contained both Benign and attack labels; 341 groups (1,082 rows) contained multiple attack labels only.
- A full-file identity check found zero shared `Flow ID` values across different labels within these 497 groups. Therefore, the observed multi-label feature groups do not establish same-flow label conflicts.
- A metadata inspection of 24 high-impact Benign/attack groups (6,532 Data rows) found distinct flow identities across labels. The inspected groups were UDP; Reconnaissance examples predominantly used destination port 111, while Fuzzers/Benign examples predominantly used destination port 520. These are observations from the inspected groups, not universal class rules.
- `Data.csv` omits all seven original metadata fields: `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, `Dst Port`, `Protocol`, and `Timestamp`. These fields remain present in `CICFlowMeter_out.csv`.

**Audit interpretation and handling**
- The evidence supports feature-level collisions / loss of discriminative context in the 76-column feature representation. It does not establish that the original labels are incorrect.
- Preserve all original labels and raw records. Do not automatically relabel, deduplicate or exclude rows solely because their 76-feature vectors match.
- Retain original metadata separately in derived datasets where available. Assess any proposed use of metadata as model inputs separately for leakage and generalization risk.
- Treat the 497 multi-label groups as an ambiguity flag for downstream preparation and evaluation, not as 497 confirmed annotation defects.

### 3.4 UWF-ZeekData

**Verified structural scan**
- The current raw directory contains 52 CSV files across seven subfolders, with 2,573,718 data rows in total.
- The full 52-file scan found zero blank rows, repeated header rows, malformed-width rows or read/parse errors.
- Observed schema widths vary by source folder: UWF-HostData25 (36 columns, 7 files); UWF-ZeekData22 (23 columns, 5 files); UWF-ZeekData24 (26 columns, 8 files); UWF-ZeekDataFall22 (25 columns, 13 files); UWF-ZeekDataFall24-2 (23 columns, 1 file; 27 columns, 8 files); UWF-ZeekDataSum25-1 (26 columns, 7 files); and UWF-ZeekDataSum25-2 (27 columns, 3 files).

**Label and annotation observations**
- Labels may represent overlapping ATT&CK tactics rather than mutually exclusive classes. Cross-file exact feature signatures can be associated with multiple tactic values; this alone does not establish an annotation error.
- UWF-HostData25 raw files use `Duplicate` in `label_binary` for some attack records. In the inspected files, these rows carry valid non-benign `label_tactic` values (for example, Collection, Credential Access, Persistence and Privilege Escalation). The cleaning rule therefore derives binary label 1 only for HostData25 rows whose `label_binary` is `Duplicate` and whose tactic maps to a valid non-benign MITRE category. `Duplicate` rows without such tactic evidence remain unknown; raw annotations are unchanged. This rule is scoped to HostData25 and is not generalized to other UWF subgroups.
- A 72,753-row file in UWF-ZeekDataFall24-2 identified as benign by its filename has no label columns. The filename alone is insufficient to establish row-level binary ground truth.
- The ZeekData22 source has a different schema from the other subgroups. In inspected cross-file exact matches, no conflicting non-empty tactic values were established.
- No local README or metadata documentation explaining the `Duplicate` annotation was found in the inspected collection.

**Audit note:** Preserve original annotations and multi-label semantics. Do not force exclusive classes or infer missing labels from filenames. The HostData25-specific binary correction uses the row's own valid non-benign ATT&CK tactic as evidence; unresolved `Duplicate` rows remain unknown. This rule does not establish the semantics of `Duplicate` in other UWF subgroups.

### 3.5 HIKARI2021

**Verified**
- The inspected CSV contains 555,278 rows and 88 columns. Its first two columns are unnamed/index fields; `uid` is unique across all rows.
- `traffic_category` and binary `Label` are internally consistent: Benign and Background map to 0; Bruteforce, Bruteforce-XML, Probing and XMRIGCC CryptoMiner map to 1. No category-to-binary mismatches were found.
- Numeric checks found no missing, non-numeric, non-finite or negative values among the 79 inspected numeric feature columns.
- Exact comparison across 83 feature columns found 491,248 unique feature vectors and 38,345 feature-vector groups with differing category and/or binary labels. This includes 34,246 binary-label-conflicting groups and 4,099 category-only conflicts.
- The inspected source contains no suitable timestamp for chronological ordering.

**Provenance limitation**
- Local file size is 302,425,555 bytes and its MD5 is `068a61235dfc51bbf8a0f6c24c7a8788`.
- Zenodo record 5196352 identifies release v1.3.0 with an official file size of 299,049,668 bytes and MD5 `7fcc27a4ab52b6cb7a9b957d0d3853e5`. The local file does not match those metadata values.
- The collection `SOURCE_README.md` identifies the filename as a raw legacy HIKARI-2021 capture, but does not identify its exact upstream release or checksum. The official comparison CSV was not available locally.

**Audit note:** Feature-vector label conflicts establish ambiguity in the inspected representation, not proof that an original label is wrong. Do not automatically relabel or delete these records. Preserve original categories and labels, do not infer chronology from row order, and treat the exact upstream release identity as unresolved. The checksum mismatch alone does not establish corruption.

### 3.6 LITNET-2020

**Verified raw structure and annotation consistency**
- The inspected attacker-only source contains 12 headerless CSV files and 5,254,529 records. Every record has exactly 85 fields; no malformed-width rows were found.
- Each file contains one distinct value in field 84, matching its attack scenario. The 12 observed signatures are `tcp_w32_w`, `udp_0`, `http_f`, `icmp_f`, `tcp_land`, `udp_reaper_w`, `tcp_red_w`, `tcp_udp_win_p`, `icmp_smf`, `smtp_b`, `tcp_syn_f`, and `udp_f`.
- Field 85 contains `1` in all 5,254,529 inspected records. This is internally consistent with the source paper's definition of `attack_a = 1` for network attack.
- The original LITNET-2020 paper (Damasevicius et al., 2020; DOI: [10.3390/electronics9050800](https://doi.org/10.3390/electronics9050800)) describes 85 attributes, 12 attack types, and two labeled attributes: `attack_t` (attack type) and `attack_a` (binary attack action). Its Table 5 lists the observed attack-identification signatures, while Table 8 defines the labeled attributes.
- Because the local CSVs are headerless, interpreting fields 84 and 85 as `attack_t` and `attack_a` is a paper-schema-aligned positional interpretation, not a direct header-name verification. Preserve the original field positions and values; do not silently add headers or rename fields in raw data.
- These files are explicitly stored under `*_ATTACKERS_ONLY` directories. Their all-attack value distribution does not represent the full dataset's benign/attack distribution and does not establish the semantics of any absent benign records.

**Source-document caveat**
- The paper's Table 8 says "nine types" but enumerates 12 attack types. The paper's abstract and dataset comparison table also state 12 attack types. Preserve this as a source-document wording inconsistency; do not reduce the taxonomy to nine types.
- The paper documents the source-level annotation semantics. The local structural and value checks establish consistency with that schema, but do not independently authenticate the upstream provenance of these local files.

### 3.7 TON_IoT

**Verified structure and labels**
- The inspected source contains 23 CSV files and 22,339,021 records. Files 1–22 contain 1,000,000 rows each; file 23 contains 339,021 rows.
- All data rows match their respective header widths. `Network_dataset_6.csv` has a 47-field schema including an additional `uid` field; the other 22 files use 46 fields. Named-column inspection confirms the field mapping.
- `label` and `type` are populated in all inspected records. The observed mapping is internally consistent: label 0 corresponds to `normal` (796,380 rows); label 1 corresponds to the nine attack categories (21,542,641 rows). This is an internal consistency finding, not external ground-truth validation.
- Exact original `type` inventory:

| Original `type` | Rows |
|---|---:|
| `normal` | 796,380 |
| `scanning` | 7,140,161 |
| `ddos` | 6,165,008 |
| `dos` | 3,375,328 |
| `xss` | 2,108,944 |
| `password` | 1,718,568 |
| `backdoor` | 508,116 |
| `injection` | 452,659 |
| `ransomware` | 72,805 |
| `mitm` | 1,052 |
- Full raw scan confirmed the exact mapping `0` → `normal` and `1` → the nine attack types. All 22,339,021 rows had the expected per-file width; no blank `label` or `type` values and no other label/type combinations were found.
- Preserve these original category names and counts. Any broader family grouping must be a separate derived mapping; internal consistency does not independently validate attack ground truth.

**Verified numeric audit**
- Eighteen numeric fields were checked across all 22,339,021 records. No non-finite or negative values were found.
- `src_bytes` contains 869 non-numeric values, all exactly `0.0.0.0`. Every affected record also has `src_ip=0`, `proto=icmp`, `label=0` and `type=normal`; these records occur in `Network_dataset_1.csv` (175), `Network_dataset_22.csv` (690) and `Network_dataset_23.csv` (4).
- The affected records comprise ICMP source/destination port combinations 135/136 (824), 133/134 (39) and 143/0 (6). The same combinations also occur with non-zero source IP values and numeric `src_bytes` (5,207, 142 and 4,575 records respectively). Header and raw-row inspection confirmed valid CSV field alignment.
- `http_trans_depth` is represented by missing/sentinel values in 22,314,692 records; this is recorded as sparse optional-field availability, not automatically treated as corruption.

**Audit note:** The reason for `src_ip=0` and `src_bytes=0.0.0.0` remains unresolved. Preserve original values; flag affected records and avoid silently coercing `src_bytes` to zero. Chronological split and timestamp handling must preserve source chronology. Any split boundary, embargo or gap must be documented separately from raw-source findings.

### 3.8 DAPT2020

**Source documentation and structure**
- The source README describes 76 CICFlowMeter features, seven flow-identification fields, and two annotation fields: `Activity` and `Stage` (85 columns total).
- The inspected source contains 10 Flow CSV files and 86,691 data rows.
- Nine files contain the expected 85-column header. `enp0s3-pvt-thursday.pcap_Flow.csv` has no header row; its 4,114 data rows nevertheless contain 85 fields and end with the `Activity` and `Stage` values. The schema was inferred from the other files and README; the raw file was not modified.

**Verified annotation and integrity checks**
- No blank `Activity` or `Stage` values were found across the 86,691 rows.
- No exact duplicate rows were found within any individual file. This does not establish cross-file uniqueness.
- All inspected timestamps parsed using `%d/%m/%Y %I:%M:%S %p`; each file's dates matched its named weekday, from 15 to 19 July 2019.
- `Activity` uses both `Normal` (44,258 rows) and `BENIGN` (19,454 rows); corresponding `Stage` values are `Benign` (44,258) and `BENIGN` (19,454). Preserve original spelling and casing unless source semantics justify harmonization.
- The README describes `Activity` as the malicious activity and `Stage` as the stage in which it falls. The observed Activity–Stage combinations include `Network Scan` / `Data Exfiltration` (9 rows) and `Data Exfiltration` / `Data Exfiltration` (6 rows). These combinations warrant source-level semantic review but are not, by themselves, proof of incorrect labels.

**Audit note:** Keep `Activity` and `Stage` as separate annotation dimensions. Do not automatically equate casing variants or reinterpret unusual pairs. Preserve the headerless source file unchanged; add the inferred schema only in a derived copy or loader.

### 3.9 ACI-IoT 2023

**Verified structure and repeated records**
- The inspected CSV contains 1,231,411 rows and 85 columns, including 77 numeric feature columns.
- Comparing the 77 feature columns found 1,172,394 unique feature vectors and 58,076 repeated feature-vector groups.
- No exact feature-vector group had multiple labels; no Benign/Attack feature-vector conflict was found.
- There are 865,406 unique Flow IDs and 366,005 rows belonging to reused Flow IDs. The 17,673 Flow IDs associated with multiple labels also have multiple timestamps; none had multiple labels at exactly one timestamp.

**Numeric and timestamp observations**
- `Flow Bytes/s` has 1,009 missing values.
- Positive infinity occurs 1,924 times in `Flow Packets/s` and 915 times in `Flow Bytes/s`; all inspected infinite-rate occurrences are associated with zero-duration flows.
- `Flow IAT Min` contains three negative values (-5, -6 and -7); one of these rows also has `Fwd IAT Min` equal to -7. This is four anomalous field occurrences across three rows.
- Timestamps use two formats: 1,069,361 ISO-formatted values and 162,050 DD/MM/YYYY values. No invalid timestamps were found in the inspected data.

**Label and collection observations**
- The original `Label` column contains 12 classes: Benign (329,295), ARP Spoofing (5), DNS Flood (46,935), Dictionary Attack (6,380), ICMP Flood (225,234), OS Scan (37,524), Ping Sweep (71,928), Port Scan (441,282), SYN Flood (13,857), Slowloris (18,643), UDP Flood (791) and Vulnerability Scan (39,537).
- The Aegis ingestion adapter derives a separate binary label (`Benign` = 0; every other original label = 1), plus `aci:`-prefixed attack categories and slugified attack families. This derived mapping does not replace the original multiclass `Label` values.
- Connection Type (wired/wireless) varies across categories and should be checked as a potential dataset confounder or shortcut feature, not treated as label corruption.
- No local README or metadata documentation for ACI-IoT was found in the inspected staging scope.

**Audit note:** Distinguish repeated feature vectors, reused Flow IDs and event identity. Preserve missing and non-finite rates and negative IAT values in the raw source; handle them explicitly in derived data. Normalize timestamp formats only in a derived representation while retaining original values. Do not delete or relabel records solely because their feature values or Flow IDs match.

### 3.10 cloud_ddos_2024

**Verified — raw annotation inventory**
- The raw `merged_CSVs.csv` contains 700,776 data rows, including two repeated header records at physical lines 294,767 and 615,298. Excluding those structural rows leaves 700,774 annotation records.
- The `label` inventory is: `Attack` 228,469; `Benign` 413,199; `Suspicious` 59,106.
- The `activity` inventory is: `Attack-Killall-v2` 6,033; `Attack-Killer-TCP` 6,254; `Attack-TCP-BYPass-V1` 138,368; `Attack-TCP-Control` 5,744; `Attack-TCP-Flag-ACK` 10,683; `Attack-TCP-Flag-ACK-PSH` 7,482; `Attack-TCP-Flag-MIX` 7,416; `Attack-TCP-Flag-OSYN` 867; `Attack-TCP-Flag-OSYNP` 890; `Attack-TCP-Flag-RST-ACK` 1,445; `Attack-TCP-Flag-SYN` 7,845; `Attack-TCP-Flag-SYN-ACK` 8,204; `Attack-TCP-Flag-SYN-TFO` 3,631; `Attack-TCP-Flag-SYN-TIME` 1,360; `Attack-TCP-IGMP` 7,251; `Attack-TCP-SYN` 6,953; `Attack-TCP-Valid-SYN` 8,043; `Benign` 302,284; `Benign-Email-Receive` 1,395; `Benign-Email-Send` 1,938; `Benign-FTP` 483; `Benign-SSH` 2,985; `Benign-Systemic` 48,074; `Benign-Telnet` 4,768; `Benign-Web_Browsing_HTTP-S` 51,272; `Suspicious` 59,106.
- All 17 `Attack-*` activities occur under `Attack`; all eight `Benign-*` activities occur under `Benign`; `Suspicious` occurs only with `Suspicious`. No other label–activity pairings, blank annotations, or malformed-width rows were found in the scan.
- The annotation fields are internally consistent, but this does not independently validate the dataset's ground truth or establish what `Suspicious` means operationally.

**Observed**
- Payload-derived inconsistencies were observed.
- Two timestamps are missing.
- Repeated header records occur at physical lines 294,767 and 615,298.

**Taxonomy guidance:** Preserve the original `label` and `activity` fields. Keep `Suspicious` separate from both `Attack` and `Benign`; do not automatically merge or relabel it. Retain individual activity names as source subcategories.

**Audit note:** Keep missing timestamps explicit. Repeated headers should be treated as file-structure issues, not automatically as duplicate traffic records.

### 3.11 InSDN

**Verified raw label inventory and structure**
- The three CSV files contain 343,889 non-header records: `Normal_data.csv` 68,424; `OVS.csv` 138,722; `metasploitable-2.csv` 136,743.
- `Normal_data.csv`: `Normal` 68,424.
- `OVS.csv`: `BFA` 1,110; `DDoS ` (trailing space) 48,413; `DoS` 52,471; `Probe` 36,372; `Web-Attack` 192; `BOTNET` 164.
- `metasploitable-2.csv`: `U2R` 17; `BFA` 295; `DDoS` 73,529; `DoS` 1,145; `Probe` 61,757.
- No blank labels, repeated header rows or malformed-width records were found in the three files.
- The raw total comprises 68,424 `Normal` and 275,465 attack-labelled records. These counts agree with the inspected collection's `SOURCE_README.md`.
- Preserve source labels exactly. Provisional broad families are DoS/DDoS, reconnaissance (`Probe`), brute force (`BFA`), web attack (`Web-Attack`), botnet (`BOTNET`) and U2R/exploitation (`U2R`). Do not collapse source subtypes without an explicit mapping policy.

**Published-source discrepancies**
- The original paper, Elsayed et al., *InSDN: A Novel SDN Intrusion Dataset* (IEEE Access, 2020; DOI: 10.1109/ACCESS.2020.3022633), Table 5 reports OVS total 138,772, but its six listed OVS class counts sum to 138,722. The inspected raw `OVS.csv` contains 138,722 records.
- The paper reports 343,939 total records and 275,515 attack records; the inspected raw CSVs contain 343,889 total and 275,465 attack-labelled records, a 50-record difference attributable to the OVS total discrepancy in Table 5.
- The paper's Table 3 calls the 17-record class `U2R (Exploitation)`, while Table 5 calls the same 17-record category `Exploitation (R2L)`. Preserve the raw `U2R` label; do not silently reinterpret it as R2L.

**Other observations**
- Flow IDs can be reused across different times.
- The ZIP archive is a packaging duplicate of the three extracted CSVs; it contains no additional dataset files.

**Audit note:** Flow ID alone is not a globally unique event key. Use source identity and event context when checking duplicates or linking records. Internal label consistency and published category descriptions do not independently prove every flow's ground truth.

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

**Ingestion implementation review**
- `parse_fortigate_traffic()` (`data/preProcessing/adapters/ingest_company_telemetry.py:47-180`) derives attack labels from two heuristics: actions `deny`, `block` or `drop` become `firewall_blocked_probe` / `fgt_perimeter_probe`; otherwise, a source classified as non-private accessing a selected sensitive destination port becomes `external_recon_exploit` / `fgt_external_recon`. All other accepted records are assigned benign labels.
- The parser does not use `utmaction`, `appact`, `apprisk`, `crscore` or `crlevel` to determine labels. These source fields, the original `action`, and a source event/row identifier are not retained in its canonical output. The resulting label decision therefore cannot be fully reconstructed from that output alone.
- In the inspected first 150,000 accepted records, 28,493 were labelled attack and 121,507 benign. All 28,493 attack labels in this sample came from the `deny` action rule; no separate external-sensitive-port labels were observed. These are parser-derived counts, not independently verified attack counts.
- The parser defaults an absent `dstport` to zero. The 137 inspected records with no `dstport` were ICMP PING events (`proto=1`), all with `action=deny` and `crlevel=high`; the absent port is consistent with ICMP not using TCP/UDP ports and is not, by itself, evidence of malformed records.
- The helper `is_rfc1918()` is named for RFC1918 classification but uses Python's broader `ipaddress.ip_address(...).is_private` property. That property also classifies some non-RFC1918 ranges (including loopback, link-local and documentation ranges) as private. No classification difference was observed in the inspected 150,000-record sample; broader dataset impact has not been established.
- The builder takes at most 150,000 FortiGate records and up to 30,000 records per LDAP/SMB/HTTP stream, concatenates them, sanitizes flow rates, then calls `enforce_minimum_attack_ratio()` (`ingest_company_telemetry.py:780-803`; `ingest_enterprise_datasets.py:159-200`). If the attack share is below the configured 50% target, this function retains all attack-labelled rows and downsamples benign rows; it does not validate label correctness. Consequently, the exported cohort's attack share is not the natural prevalence in the raw telemetry.
- A synthetic-fixture unit test now exercises the FortiGate parser's `deny`, benign `accept`, external-source/sensitive-port and ICMP-without-port rules. It verifies implementation behavior, not independent attack ground truth. `block`/`drop`, invalid IP and invalid port cases remain untested; existing Parquet integrity tests check aggregate properties rather than per-event label validity.

#### TCP/IP stream exports: label derivation review

**Ingestion implementation review**
- `stream_tcp_to_canonical_rows()` and `stream_ip_to_canonical_rows()` both call `classify_bots_flow()` to assign binary labels, attack categories and attack families from source/destination IP addresses.
- The classifier uses fixed sets in `data/preProcessing/adapters/ingest_splunk_bots.py`: five `EXTERNAL_ATTACKERS` IPs, one `COMPROMISED_INSIDERS` source IP, four `INTERNAL_SERVERS` destination IPs, and two directional `DNS_TUNNEL_COMM` host-pairs.
- A source or destination match against `EXTERNAL_ATTACKERS` is labelled attack (`external_recon_exploit`). A source match against `COMPROMISED_INSIDERS` is always labelled attack, with category selected according to whether the destination is in `INTERNAL_SERVERS`. Either configured DNS host-pair is labelled attack (`dns_malformed_tunnel`). Every other flow is assigned `label=0`, category `benign` and family `splunk_botsv1_benign`.
- `classify_bots_flow()` accepts `dst_port`, but does not use it. The inspected classification decision is therefore based on fixed IP/host-pair membership, not destination-port evidence or an independently checked per-event annotation.
- Both stream adapters set `attack_technique='none'` and `source_dataset='splunk_botsv1'`. The canonical rows do not retain a source event identifier or original source-row number, limiting direct traceability to the input record.
- Full-file inspection of the raw `stream_ip` export found 1,435,025 valid JSON records: 719,418 TCP, 711,563 UDP, 4,038 ICMP, 5 `IPV6-ICMP`, and 1 `HOPOPT`. The adapter recognises UDP and any protocol string containing `icmp`; consequently, all 719,418 TCP records and the one `HOPOPT` record become `protocol='other'`, while the five `IPV6-ICMP` records become `icmp`. It also sets both ports to null for every IP-stream record, including TCP.
- All 1,754,601 valid JSON records in `stream_tcp` contain `tcp_status`: values are `0` (1,730,902), `1` (14,464), and `2` (9,235). The adapter does not preserve this field. Its semantics were not established from the inspected repository or staging documentation, so these values must remain uninterpreted.
- The raw TCP records expose `ack_packets_in`, `ack_packets_out`, and `canceled`, but the inspected samples do not expose explicit SYN/FIN/RST/PSH packet-flag fields. The adapter hard-codes SYN=1 and PSH=0, derives ACK from ACK packet counts, derives RST from `canceled`, and infers FIN from packet count when RST is not set. These are derived proxies, not observed packet flags.
- The full-file JSON inspection found no malformed records in either stream export. This confirms parseability, not semantic correctness of the generated canonical features.

**Interpretation and limitations**
- These are deterministic, IP-based heuristic labels produced by the ingestion code. The inspected implementation does not independently establish that every flow involving a configured IP or host-pair is malicious, nor that every non-matching flow is benign.
- The authoritative origin and scope of the fixed IP/host-pair lists, and the correctness of their application to each raw flow, were not independently established in this audit. Do not present these generated labels as verified per-flow ground truth without source-backed validation.
- This finding concerns the TCP/IP stream adapter and is separate from the FortiGate action/external-source heuristics documented under BOTSV1-02.

#### LDAP, SMB and HTTP protocol streams: ingestion review

**Ingestion implementation review**
- `build_and_export_company_datasets()` calls `parse_splunk_protocol_streams()` for the raw LDAP, SMB and HTTP exports with `max_per_stream=30000`. The parser therefore accepts at most the first 30,000 eligible records in each stream, in file order; this is not a random or representative sample.
- Every accepted record from all three streams receives `label=0`, `attack_technique='none'`, and a source-specific category/family. The parser does not use HTTP status, method, URI, headers or content, nor LDAP message type, SASL indicators or nested `elements`, to validate benignness. These are parser-assigned labels, not independently verified per-flow ground truth.
- The parser retains selected flow metadata (timestamps, endpoints, transport, duration, bytes and packets) but discards application-layer evidence and the original Splunk event/row identifier. This limits semantic review and traceability after canonical export.
- Full raw scans found: HTTP 39,010 rows, of which 418 failed JSON decoding and 38,592 were valid JSON objects with both endpoint IPs; LDAP 115,625 rows, all valid JSON objects with both endpoint IPs; SMB 448,008 rows, all valid JSON objects with both endpoint IPs. No valid JSON records in these scans lacked either endpoint IP.
- The parser silently skips JSON decoding failures. With its 30,000-record cap, up to 30,000 rows from each stream (90,000 total) qualify before downstream processing. The actual final Parquet row counts may differ due to later concatenation, sanitization and attack-ratio balancing.
- The existing Parquet integrity test checks for `splunk_ldap` and `splunk_smb` source presence, but does not assert `splunk_http` presence or test per-record protocol-stream label assignments.

**Interpretation and limitations**
- The blanket benign assignment is not supported by independent per-flow ground truth in the inspected implementation. Protocol/application telemetry may contain security-relevant activity; accepting every parsed record as benign creates a material label-quality risk.
- The file-order cap excludes eligible records after the first 30,000 in each stream. Whether this prefix introduces temporal or scenario bias has not been assessed.
- This finding concerns the alternate protocol-stream adapter in `ingest_company_telemetry.py`; it is separate from the IP-based TCP/IP stream review under BOTSV1-20 and the FortiGate heuristics under BOTSV1-02.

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

#### HTTP stream export

**Verified**
- The export contains 39,010 rows. All five stream CSV exports have the expected eight-column structure, with no blank rows, repeated headers or malformed row widths.
- Of the 39,010 `_raw` records, 38,592 parsed as JSON and 418 failed with `Invalid \\escape`.
- All 418 JSON failures were diagnostically parseable after escaping the offending backslashes. This demonstrates syntactic recoverability of the outer JSON, not lossless recovery of embedded payload bytes.
- A byte-preserving UTF-8 scan found zero invalid UTF-8 byte sequences. It found 2,389,710 literal U+FFFD replacement characters in `_raw`.
- Marker counts reconcile exactly: 938,356 occur in the 418 invalid-JSON records; 1,451,354 occur in parsed fields of valid JSON records.
- In valid JSON, 11,607 records contain replacement characters in `src_content` or `dest_content`. `src_content` accounts for 1,115,636 markers across 11,187 records; `dest_content` accounts for 333,039 markers across 420 records. No valid record had both fields affected.
- Additional markers occur in `form_data` (2,601), `src_headers` (50), `accept_language` (6), `http_user_agent` (6), `http_referrer` (6), `site` (6) and `dest_headers` (4).
- No duplicate JSON keys were found in the inspected records.

**Interpretation and limitation**
- Sample payloads contain binary-like data, including null bytes and repeated replacement markers. This is consistent with binary HTTP content being represented in a text export.
- The literal U+FFFD characters indicate that replacement markers are already present in the inspected export. The available evidence does not establish which upstream stage introduced them or whether the original bytes can be recovered.
- Treat affected payloads as fidelity-limited. Do not silently remove replacement characters, infer original bytes, or use these payload strings as lossless packet evidence.
- The 418 malformed JSON records should remain separately flagged. Diagnostic backslash escaping is an investigative technique, not an approved source-data repair.

#### Windows event journals

**Inspected evidence**
- Two `rawdata/journal.gz` members inside `staging/splunk_botsv1/botsv1-attack-only.tgz` were inspected; both passed gzip integrity checks.
- Both journals contain `XmlWinEventLog:Microsoft-Windows-Sysmon/Operational` telemetry. Textual XML EventID occurrences were:
  - Bucket `db_1470868141_1470799731_28`: EventID 7 = 59,189; 3 = 42,507; 1 = 388; 5 = 357; 2 = 254; 6 = 8.
  - Bucket `db_1472063264_1472053148_48`: EventID 7 = 109,185; 3 = 56,813; 2 = 1,180; 1 = 379; 5 = 327; 6 = 10.
- The second bucket contains `source::WinRegistry` / `sourcetype::WinRegistry` records. Five registry fields (`registry_type`, `key_path`, `process_image`, `event_status`, `data_type`) each occurred 74,720 times in the decoded journal text.
- The 74,720 `registry_type` values comprised `CreateKey` 63,180; `SetValue` 10,170; and `DeleteKey` 1,370.
- Registry `data_type` values comprised `REG_NONE` 64,804; `REG_MULTI_SZ` 4,549; `REG_DWORD` 2,515; `REG_BINARY` 1,698; `REG_SZ` 1,068; `REG_EXPAND_SZ` 60; `UNKNOWN` 16; and `REG_QWORD` 10.
- The first bucket had zero occurrences of those five registry fields. A sample from the second bucket contained a successful `CreateKey` operation and a registry key path.

**Interpretation and limitations**
- The archive contains exactly two discovered `rawdata/journal.gz` members across two unique buckets; both were inspected. The findings therefore cover all journal members discovered in this archive, but do not establish equivalent coverage in other BOTSv1 exports or external Splunk collections.
- **Repository ingestion coverage:** Inspection of tracked Python preprocessing adapters and the relevant canonical ingestion paths found network-flow and protocol-stream parsers, but no identifiable Windows event journal, Sysmon or WinRegistry parser. Inclusion of these journal records in canonical Parquet output is therefore not demonstrated by the inspected code. This does not rule out external or untracked ingestion mechanisms.
- EventID and registry counts above are textual field/marker occurrence counts from decoded journal data, not independently reconstructed, deduplicated event totals.
- Journal metadata and binary framing can place control characters or adjacent record bytes next to extracted strings. Do not treat naïve source/sourcetype regex matches as exact event counts.
- Journal payloads were inspected using gzip decompression and `strings -a` extraction of embedded text/XML. This is heuristic recovery, not full Splunk journal parsing. Findings are limited to recovered and inspected records; absence of a recovered event does not establish that the event did not occur.
- Registry operations describe recorded system activity; they are not automatically malicious. Preserve operation type, key path, process context and status separately from attack labels.
- **Unresolved process-identity correlation (BOTSV1-19):** WinRegistry records associate PID 2572 with `c:\Windows\Sysmon.exe`, while a Sysmon EventID 7 record associates PID 2572 with `C:\Program Files\SplunkUniversalForwarder\bin\splunk-admon.exe`. No matching EventID 1 process-creation record or host-level correlation was established in the inspected evidence. These records must not be assumed to describe the same process instance; PID reuse, telemetry gaps or source-context differences remain possible. This discrepancy does not independently establish malicious activity. A separate PID 3828 review found 38 EventID 7 records for `splunk-powershell.exe` under ProcessGuid `{0F2D76F0-CBEA-57BD-0000-001013791500}`, but no EventID 1 record for that ProcessGuid in the inspected journal. The same PID appears in EventID 1 records for `121214.tmp` and `WmiPrvSE.exe` under different ProcessGuids, demonstrating why PID-only matching is unsafe. The missing creation event is a telemetry gap, not evidence of malicious activity.

#### Cerber ransomware: endpoint, registry and network investigation

**Scope and evidence source**
- The following findings were recovered from the inspected Sysmon and WinRegistry records in the two `rawdata/journal.gz` members described above, together with the BOTSv1 FortiGate and SMB telemetry.
- Host: `we8105desk.waynecorpinc.local`; user: `WAYNECORPINC\bob.smith`; host IP: `192.168.250.100`.
- Process identity was correlated using host, ProcessGuid, parent ProcessGuid and timestamps. PID alone is not a globally unique process identifier.

**Document-launched execution chain**
- Word PID 3756 was launched by Explorer at `2016-08-24 16:43:12.872 UTC`, opening `D:\Miranda_Tate_unveiled.dotm`. Its recorded SHA-256 was `8CFB55087FA8E4C1E7BCC580D767CF2C884C1B8C890AD240C1E7009810AF6736`.
- Word launched an obfuscated CMD process (PID 3884), which launched WScript (PID 3968) running an AppData VBS script. The subsequent recorded chain included temporary `121214.tmp` processes, fake `osk.exe` processes in a random AppData directory, and `AdapterTroubleshooter.exe` processes from that directory.
- The observed chain continued through fake OSK processes to PID 3588, which generated the network activity described below. A separate later process reused PID 3884; its different ProcessGuid and parent context show why PID-only correlation would be unsafe.
- The actual VBA macro source was not recovered. The evidence supports a document-launched execution chain, not a claim that the macro source itself was directly inspected.

**Destructive-command launches and process termination**
- Process telemetry records PID 3588 launching `vssadmin.exe delete shadows /all /quiet`, `WMIC.exe shadowcopy delete`, and two `bcdedit.exe` commands disabling recovery and changing boot-status policy.
- These are recorded process launches. The available evidence does not independently establish that shadow copies were successfully deleted or that the boot configuration changes took effect.
- PID 3588 terminated at `2016-08-24 17:15:29.055 UTC` (Sysmon EventID 5, EventRecordID 423803). Its runtime from the recorded process start was approximately 26 minutes and 17 seconds.
- The inspected process activity also included opening `# DECRYPT MY FILES #.txt` in Notepad and executing `# DECRYPT MY FILES #.vbs`. These observations are consistent with ransomware activity but do not, by themselves, prove the encryption outcome of individual files.

**Registry persistence and configuration changes**
- Five successful registry writes pointed to the fake AppData `osk.exe`: the user's `Run`, `RunOnce`, and `Policies\Explorer\Run` locations, `Command Processor\Autorun`, and the screensaver executable value under `Control Panel\Desktop`.
- The first observed writes were made by PID 3828; PID 3588 subsequently wrote or added the five entries. No matching DeleteValue or DeleteKey event for these five exact persistence paths was found in the inspected journal. This is bounded journal evidence, not proof of the final registry state.
- Eleven successful DeleteKey operations affected Internet Settings ZoneMap proxy-bypass/intranet entries and the `ProxyServer`, `ProxyOverride` and `AutoConfigURL` values. Related values including `ProxyEnable`, `UNCAsIntranet` and `AutoDetect` were also set. The purpose and security effect of these changes are not established; do not describe them as proven proxy evasion.
- OSK tracing configuration values were set with file and console tracing disabled. This is an observed configuration change, not proof that malware deliberately suppressed security logging.
- Additional printer, TCPIP and RegisteredApplications registry operations were observed, but their purpose was not established and they are not classified here as malicious persistence.

**File timestamp and wallpaper observations**
- PID 3588 generated 1,054 Sysmon EventID 2 records representing file creation-time changes across 1,035 unique paths. EventID 2 records timestamp changes; they do not prove file-content modification or encryption.
- Ten distinct `work_stuff` paths had their creation times changed to `1602-05-15 14:07:01.334`. Their previous creation times were on 2016-08-24. In the inspected journals, these paths had EventID 2 evidence but no matching EventID 11, 23 or 26 evidence; no matching paths were found in the second inspected journal.
- A further 32 affected paths were Office installation/configuration files, not identified as personal Office documents. Most affected Desktop paths were under `BootCamp5for7` and `BootCamp4for7`; this distribution should not be represented as proof that personal documents were encrypted.
- PID 3588 also successfully set the user's wallpaper registry value to `C:\Users\BOBSMI~1.WAY\AppData\Local\Temp\tmp8334.bmp`. The inspected journals contained one reference to this path; file existence and image content were not verified.
- The available journal evidence therefore confirms timestamp manipulation and a wallpaper registry change, but does not independently confirm file-content encryption or the contents of the affected files.

**Network and firewall correlation**
- Sysmon recorded 48,197 network-connection events for PID 3588: 48,196 UDP connections to destination port 6892 and one TCP connection to port 80. The UDP destinations fell within `85.93.0.0/18` across three observed bursts.
- FortiGate recorded 9,231 `Cerber.Botnet` application-control detections during the first burst, with action `pass`, critical risk, source `192.168.250.100:50720` and destination UDP port 6892. The destination IPs overlapped the corresponding Sysmon burst.
- A later FortiGate session summary contained 9,182 accept records. Of these, 2,031 had response bytes; all 2,031 response IPs were also present in Sysmon telemetry. A subset absent from the middle burst reappeared in the third burst under PID 3588's later source-port context.
- These independent telemetry sources provide strong correlation between the endpoint process and the Cerber.Botnet detections. They do not independently prove successful command-and-control, the meaning of the exchanged data, or successful compromise of each destination.

**SMB/network-share activity**
- SMB telemetry records activity from `192.168.250.100` to `192.168.250.20:445`, including a successful session/tree connection to `\\WE9041SRV\fileshare`.
- The SMB export contained 448,009 records. Within it, 160 records referenced `.cerber` filenames and 515 referenced ransom-note filenames. Directory-query records included `# DECRYPT MY FILES #` variants and `.cerber` entries.
- Across 252 `.cerber` create command/status entries, 141 had status `0` and 111 had `0xC0000034` (`STATUS_OBJECT_NAME_NOT_FOUND`). These are command/status observations, not counts of distinct successful file encryptions. The 125 unique filenames comprised 14 with success-only observations and 111 with both success and not-found observations; repeated records and mixed statuses prevent treating these as verified file outcomes.
- All 132 inspected `.cerber` create records had null `filesize`. Successful SMB create responses and directory listings support network-share ransomware activity, but do not prove file-data writes or encrypted file contents. The export's SMB read/write operations could not be attributed to specific file outcomes with sufficient confidence.

**Conclusion and limitations**
- The combined process, registry, file-timestamp, FortiGate, Sysmon and SMB evidence strongly supports a Cerber ransomware execution and network-activity investigation on the identified host.
- Confirmed observations must remain distinct from inferred outcomes: command launches do not prove successful system changes; timestamp changes do not prove content encryption; registry writes do not prove persistence remained active; and network detections do not prove successful C2.
- No per-file content comparison or independently verified encryption result is established by the inspected evidence. Preserve this limitation in any dataset label or attack-ground-truth decision.
- Treat the endpoint, firewall and SMB records as correlated security telemetry. Do not convert every associated event or flow into a confirmed malicious-flow label without an explicit, reproducible event-to-flow mapping.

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

**Ingestion implementation review**
- `parse_enterprise_malware_zeek()` assigns `label=1` to every accepted connection row. Its code comment calls this "100% ground-truth malware execution", but the parser does not establish row-level evidence supporting that assertion.
- `attack_family` and `attack_category` are assigned from filename substrings. The inspected parser does not use a per-flow malicious indicator, row-level annotation, IOC match or independently verified event-to-flow mapping.
- The parser reads the Zeek `uid` field but does not retain it in its output. It also omits the source filename and source row number. The 36-column `CANONICAL_SCHEMA` has no fields for these identifiers; `source_dataset` is only a generic dataset name. This prevents reliable direct traceability from a canonical row back to its original Zeek record.
- Per-file row caps select the first accepted records in file order: 25,000 for Cobalt Strike, 20,000 for Emotet, 15,000 for each Trickbot file and 15,000 for each WannaCry file; NotPetya and Qakbot are below their caps. This is file-order truncation, not a random or representative sample.
- `enforce_minimum_attack_ratio()` retains all rows labelled as attacks and downsamples benign rows only when the attack share is below its target. It does not validate attack labels, so unsupported `label=1` assignments survive this balancing step.
- No direct test of `parse_enterprise_malware_zeek()` was found in the inspected test tree. The enterprise malware Parquet integrity test checks schema, row count, attack share, selected family presence and feature bounds; these checks do not establish per-flow label correctness or source-record traceability.

**Conclusion**
- Source provenance is verified; structural, numeric and duplicate checks were completed.
- Individual flow-level malware labels remain unverified. The ingestion implementation currently promotes capture-level attribution into per-flow attack labels without independent row-level evidence. Do not use these labels as supervised ground truth until a reproducible per-flow verification method is established.

### 3.14 USB-IDS-1

**Observed**
- Three Parquet files were inspected.
- 53 records had negative `Flow IAT Min`; all were TCP.
- Records with protocol value 0 were benign in the inspected data.
- Dtype variation was observed.
- Source documentation describes stratified splits without replacement, but independent cross-split overlap verification was not completed.

**Audit note:** A documented split procedure is not a substitute for an independent overlap check.

## 4. Label and attack-category governance

### 4.1 Evidence-based classification of labels and annotations

This classification distinguishes internal consistency, representation ambiguity, annotation semantics and missing ground truth. **Verified** below means verified by the stated local checks; it does not imply independent confirmation against an authoritative event-level ground-truth source.

| Evidence class | Dataset(s) and finding | Interpretation and handling |
|---|---|---|
| Internally consistent source-label relationships | CIC-2017: paired versions have matching counts across 15 populated labels and zero mismatches across 529,918 paired rows. CIC-2018: 15 original labels and zero blank labels among 16,232,943 populated records. | Strong internal consistency evidence for the inspected files, not proof that every source annotation is externally correct. Preserve exact original labels. |
| Internally consistent category-to-binary mapping | HIKARI2021: inspected `traffic_category` values consistently map to binary `Label`. ACI-IoT: Benign is 0 and the other 11 categories are represented as 1. | Preserve both original category and binary fields. HIKARI's feature-vector conflicts and unresolved release provenance remain separate limitations; ACI-IoT's local mapping is not an external ground-truth validation. |
| Feature-representation ambiguity, not confirmed label corruption | UNSW-NB15 CIC Update 2024: 497 feature groups (8,909 rows) have multiple labels, with no shared cross-label Flow ID found in the full-file check. HIKARI2021: 38,345 feature-vector groups have category and/or binary-label differences. | Identical inspected feature vectors do not establish identical events. Preserve records and source labels; do not automatically relabel, deduplicate or exclude them. |
| Multi-dimensional or multi-label annotation semantics | UWF-ZeekData: ATT&CK tactics may overlap. DAPT2020: `Activity` and `Stage` are separate annotation dimensions. | Do not force exclusive classes or collapse annotation fields without source-defined semantics. Review unusual combinations without assuming they are errors. |
| Source values requiring semantic or encoding review | CIC-2017: U+FFFD in 2,180 MachineLearningCVE WebAttacks labels. CIC-2018: original spelling `Infilteration`. UWF: literal `Duplicate`. DAPT2020: `Normal`/`BENIGN` casing variants and unusual Activity–Stage pairs. | Preserve exact source strings and encoding evidence. Do not silently repair, normalize or assign a new meaning without authoritative documentation. |
| Missing or unverified row-level ground truth | UWF-ZeekDataFall24-2: 72,753-row file has no label columns despite a benign-identifying filename. Stratosphere: per-flow malware labels not established. PDMFC: original raw CSVs absent. USB-IDS-1: cross-split overlap not independently checked. | Do not infer row-level labels from filenames, capture names or assumptions. Keep missing/unverified status explicit until suitable source evidence is obtained. |
| Source-documentation and positional-mapping limitations | LITNET-2020: the original paper documents 85 attributes and the `attack_t` / `attack_a` annotation schema. The inspected attacker-only collection contains 12 headerless CSVs and 5,254,529 records; fields 84 and 85 are consistent with that schema, but their local positional mapping is inferred and upstream release provenance is not independently authenticated. TON_IoT: `label` and `type` are populated and internally consistent across the inspected records, but their complete semantics have not been independently verified against authoritative source documentation. | Preserve original annotations and field positions. Treat LITNET's positional interpretation as paper-schema-aligned derived metadata, not direct header verification. Treat the TON-IoT mapping as an internal consistency finding, not external ground truth. |
| Detection or system telemetry, not confirmed attack ground truth | Splunk BOTSv1: Suricata alerts, FortiGate actions and Windows registry/Sysmon events. | Preserve these as detection or system-event telemetry. An alert, `deny` action or registry operation alone does not prove a successful attack or provide a confirmed per-flow attack label. |
| Scenario-level or operational context | Stratosphere capture/scenario names; firewall and endpoint event context. | Keep contextual metadata separate from row-level labels unless an authoritative mapping links the specific event or flow to the annotation. |

**Overall label finding:** The checks documented here identify ambiguity, missing ground truth, source-text concerns and telemetry/annotation distinctions. They do not establish a confirmed wrong-label event in the reviewed evidence. This is a bounded conclusion for the files and checks described in this report, not a guarantee that every upstream annotation is correct.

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
11. Validate every observed multiclass-category-to-binary-label combination against source documentation and a complete raw-data scan. Preserve both original fields and record exceptions without silently relabeling.

### 4.2 Provisional cross-dataset attack taxonomy

This table is a proposed harmonization layer for later Aegis integration. It does not replace source labels, establish new ground truth, or imply that similarly named categories have identical operational definitions across datasets. Apply a mapping only in a separate derived field and retain the original source annotation.

| Provisional family | Source labels / annotations | Dataset(s) | Mapping status and caveat |
|---|---|---|---|
| Benign / normal | `BENIGN`, `Benign`, `Normal`, `normal`, `Background` where the source's binary/category relationship supports it | CIC-2017, CIC-2018, HIKARI2021, TON_IoT, InSDN, ACI-IoT, DAPT2020, UNSW-NB15 CIC Update 2024 and other explicitly labelled sources | Preserve each source value. `Background` is HIKARI-specific; do not assume it is semantically identical to every other benign class without source confirmation. |
| Denial of service (DoS) | DoS variants, `DoS`, `DoS attacks-Hulk`, `DoS attacks-SlowHTTPTest`, `DoS attacks-GoldenEye`, `DoS attacks-Slowloris`, `DDoS`, `DDOS attack-HOIC`, `DDoS attacks-LOIC-HTTP`, `DDOS attack-LOIC-UDP`, `DNS Flood`, `ICMP Flood`, `SYN Flood`, `Slowloris`, `UDP Flood` | CIC-2017, CIC-2018, ACI-IoT, InSDN, TON_IoT | Broad provisional family. Retain DoS and DDoS as distinct subfamilies and preserve each named attack/activity. The cloud dataset's `Attack-*` activity values are not assigned here to DoS/DDoS without explicit source documentation. |
| Reconnaissance / scanning | `PortScan`, `Probe`, `Probing`, `scanning`, `Reconnaissance`, `OS Scan`, `Ping Sweep`, `Port Scan`, `Vulnerability Scan` | CIC-2017, CIC-2018, HIKARI2021, ACI-IoT, InSDN, TON_IoT, UNSW-NB15 CIC Update 2024 where the source category is explicitly documented | Provisional mapping based on category names and available source descriptions; retain original subtype. |
| UNSW source-specific categories (family mapping unresolved) | `Analysis`, `Backdoor`, `DoS`, `Exploits`, `Fuzzers`, `Generic`, `Shellcode`, `Worms` | UNSW-NB15 CIC Update 2024 | Preserve each documented source category and numeric ID. The inspected README provides names/IDs but no detailed semantic definitions; do not force cross-dataset family mappings without authoritative descriptions. |
| Credential attack / brute force | `FTP-Patator`, `SSH-Patator`, `Web Attack – Brute Force`, `FTP-BruteForce`, `SSH-Bruteforce`, `BFA`, `Bruteforce`, `Bruteforce-XML`, `Dictionary Attack` | CIC-2017, CIC-2018, HIKARI2021, ACI-IoT, InSDN | Preserve network-service and web brute-force labels as distinct source subtypes. Do not assign broad password-related labels to brute force without source documentation. |
| Web application attack | `Web Attack – Sql Injection`, `Web Attack – XSS`, `Brute Force -Web`, `Brute Force -XSS`, `SQL Injection`, `Web-Attack`, `injection`, `xss` | CIC-2017, CIC-2018, InSDN, TON_IoT | Broad family only. Preserve SQL injection, XSS and web brute-force subtypes separately. InSDN `Web-Attack` is broader than a specific exploit subtype. |
| Bot / botnet activity | `Bot`, `BOTNET`, `bot` | CIC-2017, CIC-2018, InSDN | Provisional family. Do not equate a bot label with a confirmed successful compromise or identical botnet behavior across sources. |
| ARP spoofing | `ARP Spoofing` | ACI-IoT | Provisional source-specific family; retain the original label and do not infer a broader attack class without source documentation. |
| Infiltration | `Infiltration`, `Infilteration` | CIC-2017, CIC-2018 | Provisional family. Preserve CIC-2018's original spelling `Infilteration`; do not infer additional compromise stages from the source label. |
| Backdoor-related activity | `backdoor` | TON_IoT | Keep as a source-specific subtype; do not assume equivalence to Infiltration or infer lateral movement. |
| Exploitation / privilege escalation | `U2R` | InSDN | Keep as source-specific pending clarification: the paper uses both `U2R (Exploitation)` and `Exploitation (R2L)` for the 17-record category. Do not map to R2L or a generic exploitation class as a definitive equivalence. |
| Password-related activity | `password` | TON_IoT | Preserve as a broad source category; exact mechanism is not established by the label alone. |
| Attack activity (subtype unresolved) | `Attack-*` | cloud_ddos_2024 | Preserve the activity string and broad attack annotation; do not assign DoS/DDoS subtype without source documentation. |
| Malware / ransomware | `ransomware`, `XMRIGCC CryptoMiner` | TON_IoT, HIKARI2021 | Keep these source-supported subtypes and their row-level evidence. Do not assign Stratosphere flow labels from capture/scenario names. |
| Resource abuse / cryptomining | `XMRIGCC CryptoMiner` | HIKARI2021 | Source-specific category; may be grouped under malware for some analyses, but retain cryptomining as its own subtype. |
| Heartbleed / protocol vulnerability exploitation | `Heartbleed` | CIC-2017 | Retain as its own source category unless a documented target taxonomy explicitly defines a broader mapping. |
| Denial-of-service / suspicious activity not yet classified | `Suspicious` | cloud_ddos_2024 | Do not merge with Attack or Benign. Operational meaning requires additional source evidence. |
| Unknown / ambiguous / unlabelled | blank, missing, `Unknown`, literal `Duplicate`, or other unresolved values | Source-specific; notably UWF-ZeekData and any source with incomplete annotations | These are annotation states, not attack families. Never convert missing or ambiguous values to benign. `Duplicate` must retain its literal source meaning until documented. |
| Multi-label tactics / detection telemetry | ATT&CK tactic annotations, IDS alert signatures, firewall actions, endpoint events | UWF-ZeekData, Splunk BOTSv1 and related telemetry | Not mutually exclusive attack classes or confirmed per-flow ground truth. Preserve each annotation dimension and event type separately. |

**Mappings deliberately not finalized**
- LITNET-2020: the original paper documents 12 attack types and their signatures, but cross-dataset normalized mapping remains provisional. The inspected local collection is attacker-only, its CSVs are headerless, and upstream release provenance is not independently authenticated; preserve the paper-aligned source interpretation without treating positional inference as direct header verification.
- Stratosphere malware: no per-flow family mapping from scenario or capture names without row-level evidence.
- UWF-ZeekData: overlapping ATT&CK tactics must remain multi-label; the `Duplicate` value is not automatically benign, malicious or a duplicate event.
- DAPT2020: keep `Activity` and `Stage` as separate dimensions. Do not collapse unusual pairs into a single attack class.
- Splunk BOTSv1: keep Suricata alerts, FortiGate actions and Windows/Sysmon events as telemetry; do not treat them as confirmed attack labels.
- cloud_ddos_2024: preserve `Suspicious` separately; do not infer its operational class from label/activity pairing alone.
- InSDN: retain `U2R` pending resolution of the paper's U2R/R2L terminology inconsistency.

**Recommended derived fields**
- `source_label`: exact source annotation, unchanged.
- `normalized_family`: provisional family from this table, nullable when unsupported or ambiguous.
- `normalized_subcategory`: source-specific attack subtype, where supported.
- `mapping_status`: `provisional`, `source_documented`, `ambiguous`, `unverified`, or `not_applicable`.
- `mapping_rule_version`: version or identifier for the explicit mapping rule.

A normalized family must never be populated merely because a filename, scenario, alert, firewall action or missing annotation suggests an attack. All mapping rules must be reviewable, reversible and traceable to the source dataset and exact source label.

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
- Although each inventoried dataset group has a source-level section, some questions remain unresolved because the required upstream provenance, original raw files, authoritative row-level ground truth or independent cross-split checks are unavailable. A documented finding or the absence of a confirmed defect must not be interpreted as proof that all source annotations are correct.
- No raw source files were modified as part of this documentation work.

## 8. Safe normalization decisions

The following decisions define what may be normalized in a separately versioned derived dataset. They do not authorize edits to original files. Every transformation must retain source traceability, record its rule and version, and preserve the original value wherever the source permits.

### 8.1 Safe, explicitly scoped transformations

| Data condition | Permitted derived-data treatment | Required safeguard |
|---|---|---|
| Confirmed repeated CSV header records (CIC-2018: 59; cloud_ddos: 2) | Detect and omit those records from the derived data. | Retain source file and physical row reference, and record the exclusion reason. |
| Confirmed completely empty structural records (CIC-2017 TrafficLabelling WebAttacks: 288,602) | Omit from the derived data. | Do not classify them as benign or as traffic with missing labels. |
| Duplicate `Fwd Header Length` columns in inspected CIC-2017 files | Select the intended column explicitly when constructing a derived schema. | Preserve the original file and document the selected source-column position. |
| ACI-IoT timestamp strings in the two observed formats | Parse with explicit format handling in a derived timestamp field. | Retain the original timestamp string and flag parse failures; do not guess formats silently. |
| ACI-IoT adapter's microseconds-to-seconds conversion | Apply the documented `time_scale=1e-6` conversion only to the relevant derived feature fields. | Keep the source value and record the conversion rule and units. |
| ACI-IoT original attack labels | Create separate derived binary, category and family fields using the inspected adapter mapping. | Preserve all 12 original `Label` values; do not replace the source label with the binary value or slug. |
| Headerless files with a supported positional schema (including the inspected DAPT2020 and LITNET-2020 cases) | Apply the documented schema in a derived loader or copy. | Preserve original field order and record that the schema is inferred or externally aligned where applicable. |
| Numeric or categorical representation differences | Apply explicit, reversible type conversion only where the target schema and source semantics are established. | Retain the original representation and record failed or ambiguous conversions. |
| Timestamp ordering for analysis | Create a separately sorted analytical view when required. | Preserve original row order and timestamp values in the source representation. |

### 8.2 Values and annotations that must not be silently normalized

- Do not replace CIC-2017 `Infinity`/`NaN` rates with arbitrary constants. Retain and flag non-finite values; any later model-specific handling must be explicit.
- Do not coerce ToN-IoT `src_bytes=0.0.0.0` to zero. Preserve the original value and flag the 869 observed nonnumeric records.
- Do not silently repair CIC-2017 U+FFFD label strings, correct CIC-2018 `Infilteration` spelling, or change DAPT2020 casing variants. Preserve exact source strings and encoding evidence.
- Do not convert missing, blank, unknown, ambiguous or unverified labels into benign labels.
- Do not automatically relabel or delete UNSW-NB15 or HIKARI2021 records because feature vectors repeat with different labels.
- Do not collapse UWF-ZeekData multi-label tactics or DAPT2020 `Activity` and `Stage` into one exclusive class without source-defined semantics.
- Do not infer labels from filenames, scenario names, alert signatures, firewall actions or system events.
- Do not fill missing timestamps, replace missing numeric values with zero, or convert negative values to positive values without a separately justified and documented rule.
- Do not treat repeated identifiers as proof of duplicate events; retain the source record and identifier context.

### 8.3 Minimum transformation record

For every derived transformation, retain the applicable source dataset, source file, source row or record identifier, original field and value, derived field and value, transformation rule and version, processing status, and related audit issue ID. For exclusions, also retain the explicit reason and excluded-row count. If a source does not provide a record identifier, use a documented source-file and row-position reference rather than inventing an event ID.

**Decision boundary:** A transformation is safe only when its scope and source semantics are supported by the inspected evidence. Where interpretation remains uncertain, preserve the original value and mark the derived value as unresolved or unavailable instead of guessing. This policy does not establish that every dataset has already been normalized or that a complete preparation pipeline has passed verification.

## 9. Records requiring flags

This register consolidates record-level and group-level conditions identified in the dataset-specific inspections. A flag identifies a condition requiring preservation, interpretation or review; it does not automatically mean that a record is corrupt, malicious, incorrectly labelled or unsuitable for every use. Counts refer to the inspected scope documented in the corresponding dataset section.

| Dataset | Flag category | Records or scope requiring a flag | Required handling |
|---|---|---|---|
| CIC-2017 | Numeric | Non-finite `Flow Bytes/s` and `Flow Packets/s` values associated with zero-duration rows. | Preserve original values; flag non-finite rates; do not silently replace them. |
| CIC-2017 | Structure | 288,602 completely empty 85-field records at the end of the TrafficLabelling WebAttacks file. | Mark as structural empty records; exclude only from a documented derived copy. |
| CIC-2017 | Encoding / annotation | 2,180 MachineLearningCVE WebAttacks labels containing U+FFFD. | Preserve exact source strings and encoding evidence; do not guess original bytes. |
| CIC-2017 | Schema | Duplicate `Fwd Header Length` columns at positions 40 and 61 in inspected TrafficLabelling files. | Record the selected source-column position in derived schema metadata. |
| CIC-2018 | Structure | 59 embedded header records across three files. | Flag and exclude only confirmed repeated headers in derived data. |
| CIC-2018 | Schema | `Thuesday-20-02-2018...` file has 84 columns instead of the usual 80. | Apply explicit file-specific schema handling; preserve original layout. |
| CIC-2018 | Timestamp | 14 timestamps corresponding to 1970. | Flag for timestamp review; do not assume valid event time. |
| UNSW-NB15 CIC Update 2024 | Feature ambiguity | 497 repeated feature-vector groups covering 8,909 rows, including 156 groups with Benign/attack combinations. | Flag feature-level ambiguity; do not automatically relabel, deduplicate or exclude. |
| UNSW-NB15 CIC Update 2024 | Metadata | `Data.csv` omits seven flow-identification fields available in the full file. | Record metadata availability and assess leakage/generalization separately. |
| UWF-ZeekData | Annotation | Literal `Duplicate` values with undocumented semantics. | Preserve as an unresolved source annotation. |
| UWF-ZeekData | Missing ground truth | 72,753 rows in a file with no label columns. | Mark row-level label as missing/unavailable; do not infer benign from filename. |
| UWF-ZeekData | Multi-label semantics | Overlapping ATT&CK tactic annotations. | Preserve multiple annotations; do not force exclusive classes. |
| HIKARI2021 | Feature ambiguity | 38,345 feature-vector groups with differing category and/or binary labels. | Flag representation ambiguity; retain records and original labels. |
| HIKARI2021 | Provenance | Local file checksum and size differ from the cited Zenodo v1.3.0 metadata. | Mark exact upstream release unresolved; mismatch alone is not proof of corruption. |
| LITNET-2020 | Schema / provenance | Twelve headerless CSVs with 85 positional fields; fields 84 and 85 are interpreted using the paper schema. | Preserve positions and mark the local mapping as paper-schema-aligned, not header-verified. |
| TON_IoT | Numeric / semantic | 869 nonnumeric `src_bytes` values, all `0.0.0.0`, associated with `src_ip=0` and ICMP normal-labelled records. | Preserve and flag; do not coerce to numeric zero. |
| TON_IoT | Sparse field | `http_trans_depth` has missing/sentinel values in 22,314,692 records. | Record field availability; do not automatically classify as corruption. |
| DAPT2020 | Schema | 4,114 records in a headerless file with 85 positional fields. | Apply inferred schema only in a derived loader or copy; retain the original file. |
| DAPT2020 | Annotation semantics | `Normal`/`BENIGN` casing variants and unusual `Activity`–`Stage` combinations. | Preserve both annotation dimensions and original spelling; flag for semantic review. |
| ACI-IoT 2023 | Numeric | 1,009 missing `Flow Bytes/s` values and 2,839 positive-infinity rate occurrences across two fields. | Preserve and flag missing/non-finite values; handle only through explicit derived rules. |
| ACI-IoT 2023 | Numeric | Four negative IAT field occurrences across three rows. | Preserve original values and flag affected rows for review. |
| ACI-IoT 2023 | Timestamp | Two observed timestamp formats across 1,231,411 records. | Parse explicitly in derived data; retain original strings and flag parse failures. |
| ACI-IoT 2023 | Feature / confounder | Connection Type varies across categories. | Flag for model confounder and shortcut-feature evaluation; do not call it label corruption. |
| cloud_ddos_2024 | Structure | Two repeated header records at physical lines 294,767 and 615,298. | Exclude only confirmed header records in derived data and retain exclusion references. |
| cloud_ddos_2024 | Timestamp | Two records with missing timestamps. | Preserve missingness; do not fabricate event times. |
| cloud_ddos_2024 | Annotation | `Suspicious` is a separate source label/activity pairing. | Preserve as its own annotation state; do not merge into Benign or Attack without evidence. |
| InSDN | Provenance / taxonomy | Published OVS totals differ by 50 records; source paper uses inconsistent terminology for the 17-record `U2R` class. | Preserve raw counts and `U2R`; document the publication discrepancy without silently reinterpreting the label. |
| Splunk BOTSv1 | Label provenance | FortiGate and TCP/IP stream labels are derived from heuristics rather than independently verified per-flow ground truth. | Flag label provenance; retain source action, IP/host evidence and rule version where available. |
| Splunk BOTSv1 | Feature derivation | TCP/IP adapters infer or hard-code packet flags rather than reading explicit packet-flag fields. | Mark derived proxies as inferred; do not represent them as observed packet flags. |
| Splunk BOTSv1 | Sampling / traceability | Protocol streams are capped at 30,000 eligible records per stream in file order. | Record the cap, file order and skipped records; do not describe the sample as random or representative. |
| Splunk BOTSv1 | Annotation | Accepted LDAP, SMB and HTTP records are assigned benign labels without independent per-flow ground truth. | Flag as unsupported benign assignment; do not treat generated labels as verified. |
| Splunk BOTSv1 | JSON | 418 HTTP stream records fail JSON decoding. | Retain separate parse-failure status; diagnostic escaping is not an approved repair. |
| Splunk BOTSv1 | Encoding / payload fidelity | 11,607 valid JSON records contain U+FFFD in `src_content` or `dest_content`. | Flag payload fidelity limitation; do not infer original bytes or treat affected text as lossless packet evidence. |
| Splunk BOTSv1 | Detection annotation | 743 Suricata alerts have blank categories; 29 alerts lack a matching flow ID in the inspected flow records. | Preserve missing category and linkage status; do not infer attack class or discard unmatched alerts. |
| Splunk BOTSv1 | Telemetry identity | 808 fileinfo events share `tx_id=560`; PID-only process correlation has unresolved cases. | Flag unusual transaction and process-identity correlations for review; do not infer corruption or maliciousness from the pattern alone. |
| Splunk BOTSv1 | Journal coverage | WinRegistry/Sysmon journal recovery used heuristic text extraction; canonical ingestion is not demonstrated. | Preserve extraction limitations and telemetry provenance; do not interpret marker counts as deduplicated event totals. |
| Stratosphere malware | Missing values | Connection records have jointly missing duration and byte fields while packet counts remain present. | Preserve nulls; do not replace them with zero. |
| Stratosphere malware | Timestamp / ordering | Connection timestamps are not globally chronological. | Preserve source order and timestamps; sort only a derived analytical view. |
| Stratosphere malware | Ground truth / traceability | Per-flow malware labels are unverified; parser assigns attack labels from capture attribution and filename-derived categories, and drops UID/source-row identity. | Flag label status as unverified; do not use as supervised per-flow ground truth without independent evidence. |
| Stratosphere malware | Sampling | Parser applies file-order row caps to several captures. | Record cap and truncation; do not claim a representative sample. |
| USB-IDS-1 | Numeric | 53 records have negative `Flow IAT Min`; all are TCP. | Preserve values and flag for calculation/unit review; do not take absolute values automatically. |
| USB-IDS-1 | Split integrity | Independent cross-split overlap verification is incomplete. | Keep split-overlap status unverified; do not claim leakage-free separation from the documented procedure alone. |

### 9.1 Flagging and retention rules

1. A flag must identify the source dataset and file, plus the original row number or record identifier wherever available. If neither exists, use a documented file-position reference.
2. Preserve the original value and annotation. Store the flag, derived interpretation and any corrected or normalized value in separate fields.
3. Keep structural, numeric, timestamp, encoding, annotation, provenance, feature-ambiguity and traceability flags distinguishable; one record may have multiple flags.
4. Record the observed count and inspection scope. Do not extrapolate a sample count to an entire dataset.
5. A flag is not an exclusion instruction. Exclusion requires a separate documented decision, explicit reason and reproducible derived-data rule.
6. Missing or ambiguous annotations, heuristic labels and unsupported ground truth must remain distinguishable from confirmed benign and attack labels.
7. Unresolved flags remain open until new source evidence supports a change in interpretation. Do not close a flag merely because a parser successfully reads the record.

**Scope limitation:** This register consolidates findings documented in the inspected local files and code paths. It does not claim that every listed condition has already been represented as a machine-readable flag in a prepared dataset, or that all upstream records have been independently re-audited.

## 10. Anomaly handling and manual review

This procedure governs the review of records flagged under Section 9 and findings listed in `RAW_DATA_ISSUE_REGISTER.md`. It defines a repeatable review process; it does not claim that every flagged record has already undergone individual manual review.

### 10.1 Review intake and scope

1. Link each review to an existing issue ID or create a traceable issue entry.
2. Identify the source dataset, exact file and original row number or record identifier. If neither is available, record a documented file-position reference.
3. State the inspection scope explicitly: full-file scan, selected records, extracted events, sample or other bounded inspection.
4. Classify the anomaly using one or more applicable types: structural, numeric, timestamp, encoding, annotation, provenance, feature ambiguity or traceability.

### 10.2 Evidence assessment

1. Assess status, severity and confidence independently, using the issue-register definitions and recording the rationale for each.
2. Separate directly observed facts from interpretations and hypotheses.
3. Record a root cause only when evidence supports it. Otherwise state that the root cause is unresolved.
4. Consult relevant source documentation, original record context and independent corroborating evidence where available.
5. Do not infer ground truth from filenames, scenario names, heuristic IP rules, firewall actions, alert severity, PID alone, repeated feature vectors, Flow IDs or file order.
6. Do not treat parser success, schema validity or a successful transformation as proof that an annotation or event interpretation is correct.

### 10.3 Review outcomes and handling

A review may conclude that:

- **Confirmed source property:** The value or annotation is present in the source and its meaning is sufficiently supported.
- **Derived-data handling justified:** A documented, reversible transformation is supported by source semantics and preserves the original value.
- **Unresolved or ambiguous:** Available evidence is insufficient; retain the original record and keep the issue open.
- **Derived-data exclusion recommended:** A specific record or structural artifact meets a documented exclusion criterion and its scope and impact are recorded.

A review outcome is not permission to modify original files or silently correct source labels. Any transformation or exclusion applies only to a separately maintained derived dataset, with traceable record references and rationale. An uncertain ground-truth label must not be converted to benign or attack merely to complete a mapping.

Where unresolved evidence could materially affect supervised labels, feature integrity or evaluation validity, identify the affected records or dataset as requiring review before relying on them for the relevant training or evaluation purpose. This does not authorize deletion from the raw source.

### 10.4 Review record and closure

For each completed review, record, where available:

- issue ID, source dataset and file, record ID or row position;
- affected field, original value and any proposed derived value;
- inspection scope, record counts and evidence references;
- status, severity, confidence and separate assessment rationales;
- root-cause conclusion, or an explicit unresolved designation;
- review decision, handling recommendation and follow-up action;
- reviewer and review date, or the applicable review-run and transformation version.

Keep an issue open while material uncertainty remains. Change its status only when new evidence supports the change and the reason is documented. An unusual value, successful parsing, or absence of a parser error is not sufficient grounds for closure.

**Scope limitation:** This section establishes a manual-review procedure. It does not claim that all flagged records have been individually reviewed, that unresolved root causes have been established, or that any raw record has been corrected or excluded.

## 11. Original raw-data preservation policy

This policy applies to all source datasets inspected for the Aegis audit. Original source files are evidence and must remain unchanged. This section defines preservation requirements; it does not claim that every existing source file has already been independently hashed, backed up or write-protected.

### 11.1 Raw-source integrity

1. Treat every original raw file as immutable. Do not edit, overwrite, rename, truncate, re-encode, re-header, re-order or delete source content during audit or preparation.
2. Perform inspection using read-only access wherever practical. Any operation that could modify a source must instead target a separate working copy.
3. Record the original source path, filename, size and cryptographic checksum (preferably SHA-256) when establishing or receiving a preserved source copy.
4. Recalculate and compare checksums after copying, transferring or restoring a source file. A mismatch requires investigation; it does not by itself prove corruption or identify which copy is authoritative.
5. Preserve original archives and their internal directory structure. Extracted inspection copies must remain distinguishable from the original archive.
6. Keep source documentation, release identifiers, download details and provenance evidence alongside the source inventory where available. Mark missing or uncertain provenance explicitly.

### 11.2 Separation of raw and derived data

1. Store original files separately from extracted working copies, intermediate outputs, normalized tables and model-ready datasets.
2. Apply parsing, schema assignment, type conversion, normalization, deduplication, sorting, filtering, relabelling and exclusion only to derived representations.
3. Retain original field names, values, label strings, category dimensions and row order in the raw source. Where a derived loader cannot retain a field, document the loss and preserve its source reference separately where possible.
4. Every derived output must identify its source file(s), transformation code or rule, transformation version and applicable issue or review references.
5. Keep derived corrections and normalized fields separate from original values. Never present a derived interpretation as if it were the source annotation.

### 11.3 Backup, access and change control

1. Maintain at least one independently stored preservation copy where storage and project controls permit. Verify copied content by checksum rather than filename or file size alone.
2. Restrict write access to preserved raw-source locations where practical; do not rely on a read-only file permission as the sole integrity safeguard.
3. Record any authorized movement, replacement or restoration of source material, including its reason, date, source identity and before/after checksums where available.
4. Do not silently replace a local source file with a newly downloaded release. Preserve the prior copy and document provenance and checksum differences before selecting a version for analysis.
5. Keep audit reports, issue registers, derived datasets and transformation code under their own version control; version-control status does not itself prove raw-source integrity.

### 11.4 Preservation verification and limitations

A preservation check should compare recorded file identity, size and checksum against the preserved source copy and document the verification date and result. If no baseline checksum or independent copy exists, report that limitation rather than claiming integrity has been verified. Any suspected source alteration must be investigated against available copies and provenance evidence before the affected source is used for further preparation.

**Scope limitation:** This policy establishes how original data must be protected. It does not certify that all existing files currently have verified checksums, independent backups, restricted write permissions or complete provenance records. No raw-source modification is authorized by this policy.

## 12. Derived-dataset exclusion recommendations

Exclusion is a derived-data preparation decision, not a correction to the original source. Based on the inspected evidence, the following structural records are recommended for omission from a separately versioned derived dataset:

| Source | Confirmed structural records | Derived-data recommendation | Required traceability |
|---|---:|---|---|
| CIC-2017 TrafficLabelling, Thursday-WorkingHours-Morning-WebAttacks | 288,602 completely empty 85-field trailing records | Omit these empty structural records; do not treat them as traffic or assign labels. | Source file, physical row positions, count and exclusion reason. |
| CIC-2018 | 59 confirmed embedded header records across three files | Omit only the confirmed repeated header records, not ordinary data rows. | Source file, physical row positions, count and exclusion reason. |
| cloud_ddos_2024 | 2 confirmed repeated header records | Omit only these confirmed header records. | Source file, physical row positions, count and exclusion reason. |

### 12.1 Preserve and flag; do not automatically exclude

The following conditions do not, by themselves, justify record exclusion:

- repeated feature vectors or conflicting labels in UNSW-NB15 and HIKARI2021;
- missing, blank, unknown, ambiguous or unverified ground-truth labels;
- non-finite values, negative values, unusual numeric representations or missing feature values;
- missing or anomalous timestamps;
- encoding or spelling anomalies in source labels;
- UWF-ZeekData `Duplicate` values or overlapping multi-label tactics;
- DAPT2020 `Activity` and `Stage` combinations;
- records with incomplete provenance or unresolved event identity.

Retain these records in the source and flag them for review. Any later model-specific filtering requires a separate, explicit rationale and impact assessment; it must not silently become a general dataset-cleaning rule.

### 12.2 Exclusion controls

1. Never delete or alter an original raw record as part of an exclusion decision.
2. Apply exclusions only to a separately versioned derived dataset.
3. Record the source dataset, file, physical row or record identifier, exclusion reason, rule version and excluded count.
4. Reconcile input, retained and excluded record counts for each affected file.
5. Keep excluded records and their references recoverable for audit and review.
6. Do not describe a recommendation as an exclusion already applied. Report actual preparation counts only after a reproducible run.

**Scope limitation:** These are evidence-based recommendations, not a claim that any records have already been excluded from Aegis training or evaluation data. The raw source files remain unchanged.
