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

## Update: label merge and augmentation (scripts 7 and 8)

### Status of earlier planning files
`5-split-planning.py` and `source_split_assignment.csv` / `source_split_assignment_v2.csv` are an earlier source-level plan and are superseded. The actual split is produced by `6-split-write.py` (block-based). Verified on the written files: the four unseen sources appear only in `unseen_test`, and both UNSW sources appear only in `train`.

### Label merge (`7-label-merge.py`)
- Input: `splits/`. Output: `splits_labeled/` (outside Git). `attack_category` is unchanged; a new column `attack_family` is added.
- The mapping is name-based, not fitted on data, so it is identical for every split and causes no leakage.
- `cic:ddos*` -> `ddos`; `cic:dos_*` / `dos_attacks_*` -> `dos`; FTP/SSH patator and bruteforce -> `bruteforce`; web bruteforce, XSS, SQL injection -> `web_attack`; `portscan` and `unsw:reconnaissance` -> `recon`; `heartbleed` and `unsw:exploits` -> `exploit`.
- `mitre:*` (UWF taxonomy) is kept separate as `mitre_<tactic>`; multi-tactic values become `mitre_multi`.
- `label == 0` -> `benign`; missing label -> `unknown`. Unmapped rows: 0.
- Counts per family and split: `reports/split_plan/family_counts.csv`.

### Augmentation (`8-augment-train.py`)
- Applied to `train` only. Validation, test and unseen_test are untouched.
- Class imbalance (benign about 16.6M vs attacks about 2.2M) is not resampled; use class weights.
- Only small attack families are augmented (30 to 4,999 train rows) by interpolating between two real rows of the same family. Target is `min(5000, 20 x original)`.
- Only 22 numeric flow-statistic features are interpolated. IP, port, protocol, timestamp and labels are copied from one parent row, so this is flow-statistics augmentation, not full synthetic flows.
- Families augmented: web_attack, analysis, backdoor, shellcode, worms, mitre_defense_evasion, mitre_multi, mitre_execution, mitre_lateral_movement, mitre_initial_access.
- `mitre_command_and_control` (8 train rows) was skipped as too small.
- Output: `train_synthetic.parquet` (21,933 rows, `is_synthetic = True`), kept separate from `train.parquet`. Before/after counts: `reports/split_plan/augmentation_report.csv`.

### Additional limitations
- `mitre_collection` (118 rows, validation) and `mitre_exfiltration` (20 rows, test) have no train rows, so they cannot be learned and are effectively unseen tactics.
- Heavily multiplied families (`worms`, `mitre_execution`, `mitre_initial_access`, `mitre_lateral_movement`) may overfit. Run one baseline with and without `train_synthetic` and filter on `is_synthetic`.
- Scores on very small families in validation/test are not reliable.
- UNSW families appear in train only.
