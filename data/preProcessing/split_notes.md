# Train / Validation / Test Split Notes

Script: `6-split-write.py`. Input: `cleaned.parquet` (25,806,855 rows). Output (not in Git, shared on Drive): `train`, `validation`, `test`, `unseen_test`, `unknown` parquet files.

## Method
- Each source is divided into 40 contiguous blocks in file row order.
- Blocks follow a 70/15/15 pattern (train/validation/test), offset per source using `zlib.crc32` so the split is reproducible.
- 1% of rows at block borders between different splits are dropped (`gap`) to reduce leakage.
- Row order is used, not timestamps: CIC-2018 timestamps use a 12-hour clock (PM appears as AM), some rows have 1970 dates, and UWF-ZeekData22 and UWF-HostData25 have mostly missing or inconsistent timestamps.
- UNSW-NB15 (original) and its CIC re-extraction are both placed in train, to prevent leakage between related captures.
- Unseen test: whole sources held out: CIC-2017 Friday-Morning (Bot), CIC-2017 Friday-Afternoon-DDoS, CIC-2018 Wednesday-28-02 (Infiltration), UWF-ZeekDataSum25-2. Edit `UNSEEN` at the top of the script to change.
- Rows with a missing label (11,847) are written to `unknown.parquet`.

## Results
| Split | Rows | Attack % |
|---|---|---|
| train | 18,843,764 | 11.9% |
| validation | 2,813,686 | 18.0% |
| test | 2,812,713 | 11.6% |
| unseen_test | 1,117,007 | 22.0% |
| unknown | 11,847 | n/a |
| gap (dropped) | 207,838 | n/a |

Total equals the original row count.

## Limitations
- Overall ratio is about 73/11/11, because UNSW (5.5M rows) is entirely in train.
- No validation/test evaluation on UNSW attack types (exploits, fuzzers, generic, etc.).
- Validation attack % (18%) is higher than train and test, so compare recall and F1 rather than precision alone.
- `dos_slowhttptest` and `dos_slowloris` fall mostly in one split.
- Label names are not merged yet (e.g. `dos_hulk` / `dos_attacks_hulk`, `ddos` / `ddos_attack_hoic`).
- Duplicate or overlapping flows across files were not checked.
- Augmentation, scaling and encoding are not applied. They must be fitted on train only.
