# USB-IDS-1 Cleaning and Label Validation Report

**Status:** Generated and validated
**Date:** 2026-12-27

## Source files

| Split | Source rows |
|---|---:|
| TRAIN | 3,369,070 |
| VALIDATION | 721,986 |
| TEST | 722,010 |
| **Total** | **4,813,066** |

## Label mapping

- `Benign` -> label `0`, category/family `benign`.
- 16 explicitly approved USB-IDS-1 attack labels -> label `1`.
- Unrecognised labels -> null label/category/family.
- All three source splits contained exactly 17 known labels.
- No unrecognised labels were present in the inspected source splits.

## Verified output

| Check | Result |
|---|---:|
| Output rows | 4,813,066 |
| Benign rows | 304,733 |
| Attack rows | 4,508,333 |
| Null labels | 0 |
| Null attack families | 0 |
| Categories | 17 |
| Downsampling | Disabled |
| Parquet columns | 33 |

Original TRAIN, VALIDATION and TEST split identities are preserved in `source_dataset`.

## Cleaning observations and limitations

- 53 negative `flow_iat_min` values were converted to null.
- No infinities or other negative numeric values were recorded as cleaned.
- Source files do not provide timestamp, source/destination IP or port columns. Corresponding canonical fields are null; values were not fabricated.
- `src_port` and `dst_port` are therefore 100% null.
- Protocol counts: TCP 4,805,145; UDP 3,650; HOPOPT 4,271.

## Output location

`data/preProcessing/outputs/cleaning/corrected_datasets/parquet/usb_ids_1_cleaned.parquet`

The cleaned Parquet remains outside the Git repository because of its size. Its SHA-256 and source-file hashes are recorded in `USB_IDS_1_MANIFEST.json`.

## Validation

The generated Parquet was read back and checked:
- Total rows match all three source split totals.
- Each split's row count matches its source.
- Label counts match the ingestion report.
- No null labels or attack families.
- All 4,813,066 rows have an attack category.

## Explicit attack-label allowlist and technique limitation

The ingestion adapter (`data/preProcessing/adapters/ingest_attack_datasets.py`)
uses the following explicit source-label allowlist for binary attack labeling:

- `Hulk-Evasive`
- `Hulk-NoDefense`
- `Hulk-Reqtimeout`
- `Hulk-Security2`
- `Slowhttptest-Evasive`
- `Slowhttptest-NoDefense`
- `Slowhttptest-Reqtimeout`
- `Slowhttptest-Security2`
- `Slowloris-Evasive`
- `Slowloris-NoDefense`
- `Slowloris-Reqtimeout`
- `Slowloris-Security2`
- `TCPFlood-Evasive`
- `TCPFlood-NoDefense`
- `TCPFlood-Reqtimeout`
- `TCPFlood-Security2`

The source label is retained as a normalized family slug for attack rows;
the category is stored separately with the `usb_ids:` prefix. `Benign`
is mapped to label `0` and category/family `benign`.

**Technique limitation:** `attack_technique` is explicitly initialized to
null by the shared canonical conversion function. No MITRE ATT&CK technique
mapping is implemented for USB-IDS-1 in this ingestion path. These nulls
are therefore documented as unavailable/unmapped technique annotations;
they are not evidence that the attack rows lack attack behavior.

The ingestion test suite passed: `5 passed` for
`data/preProcessing/tests/test_ingest_attack_datasets.py`.
