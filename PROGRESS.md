# XGBoost unseen-generalization study: progress

Record of the XGBoost unseen-generalization study, including decisions, ablations, and
saved results.

Status: in progress, 2026-11-05. Branch `feature/base-model`. The full legacy R baseline
run stopped on low memory. The user chose external memory (Option A), but it did not run
on this Windows setup with GPU because it requires `cupy`. The agreed fallback was
therefore Option B: half the training rows, full validation. The first attempt,
`baseline_legacy_R_half` (`--stride 2`), is rejected: 11 of 68 source/label/family groups
were entirely missing, and patience 20 stopped an underfit model at round 70. Do not report
its metrics. `baseline_legacy_R_rowstep2` is complete: every 2nd row (`--row-step 2`), all
300 rounds (`--patience 300`), best round on validation (271). The three Step 3 ablations
are complete (2026-11-06). `ablation_no_ports` stopped at round 293 on low memory and
resumed from the round 290 checkpoint, so its `history.jsonl` contains rounds 291-293
twice. All steps are complete, 2026-11-06. The goal was not achieved; results are in
`model/xgb_study/summary.md`. Comparison with the teammate's data is pending. Test and
unseen have already been scored once (`output/final_eval/`), so further tuning needs a new
holdout. The `_smoke` folders in `output/lodo/` are test only. Treat a run as complete only
when `completed.json` has been written.

Update, 2026-11-08: the CIC18 Wed labels were compared with Liu et al.'s corrected labels.
On Wed's exact-match rows, the frozen model reaches P 92.26, R 87.32, FPR 1.26 under Liu's
labels (descriptive, scored once). CIC18 Thu 01-03 has no Wed-style copies. Both are
recorded below. `liu_rescore.py` refuses to run again.

Update, 2026-11-08 (later): CIC18 Thu 01-03 (train, validation, test) was compared with Liu
et al.'s Thursday labels: kappa 0.358, and 60.8% of exact-match attack rows are benign under
Liu's labels. The LOIC HTTP DDoS labels were audited, and three options to raise CIC17 DDoS
recall are written up in `model/xgb_study/summary.md`. None of the options has been run.

## User decisions

- Baseline on legacy features: `model/general/features`, profile `legacy`, seed 42.
- "HIKARI2022 workflow" means only R+A+S.
- CIC2018 Wed label audit approved, without model scores and without label edits.
- XGBoost `device="cuda"`, MLP torch CUDA. If CUDA fails, tell the user; do not fall back
  to CPU.
- When the teammate's data arrives, compare `reliable_log_bytes` against the baseline.
- 2026-11-07: download only the Wed member of Liu et al.'s corrected CSE-CIC-IDS2018 and
  compare labels. Do not commit the corrected CSV.
- 2026-11-08: run the Thu 01-03 twin check, and score the frozen model once on Wed with
  Liu's labels.
- 2026-11-08: check Thu 01-03 labels with Liu's Thursday file, and give three options for
  CIC17 DDoS recall. Do not commit the corrected CSVs.

## Steps

| Step | Status | Note |
| --- | --- | --- |
| Environment | Done | `model/xgb_study/.venv`: Python 3.12, xgboost 3.4.1, torch 2.10.0+cu130 |
| CUDA check | Done | `output/gpu_check.json`: both worked on GPU |
| 1. Baseline reproduce | Done, with differences | `baseline_legacy_R_rowstep2`: half the training rows, legacy features, 300 rounds. `COMPARISON.md` was not found, so this does not compare directly with the brief's numbers |
| 2. CIC2018 Wed label audit | Done | See below |
| 3. Leaky features drop | Validation done | See table below. Feature-set decision in Step 5 |
| 4. R+A+S, class weights | Validation done | See table below. Decision in Step 5 |
| 5. Leave-one-dataset-out | Done | See below. Final: `no_missing`, weight 0.76, colsample 0.5 |
| 6. XGB + autoencoder | Done | OR rule rejected |
| 7. Per-capture comparison | Done | `final_eval.py`, 10 runs |
| summary.md | Done | `model/xgb_study/summary.md` |
| Wed vs Liu et al. | Done | See below. The old audit limit was wrong |
| Wed rescore with Liu labels | Done | `liu_rescore.py`, once. Exact-match rows: P 92.26, R 87.32, FPR 1.26 |
| Thu 01-03 twin check | Done | `thu_twins.py`. No copies or split leakage; labels still look time-window based |
| Thu 01-03 vs Liu et al. | Done | `liu_compare_thu.py`. Kappa 0.358; 60.8% of exact-match attack rows are Liu benign |
| LOIC HTTP DDoS label audit | Done | `ddos_audit.py`. No label conflicts; 49.65% of CIC18 training attack rows have no payload |
| CIC17 DDoS options | Written, not run | Options A-C in `summary.md`. Each needs a new holdout |

## Step 2: CIC2018 Wed label audit

Output: `model/xgb_study/output/label_audit/`. No model score was read and no label was
changed. All of this concerns only this one capture.

Correction, 2026-11-07: this audit's overlap (24.66%) and recall limit (84.07% at 1% FPR)
are wrong. The audit matched exact floats, and twin rows that differ by about 1e-10 were
missed. The correct numbers are under "CIC2018 Wed vs Liu et al." below.
`cic18_wed_summary.json` keeps the old numbers for the record.

- Rows: 606,982 (68,857 attack, 538,125 benign).
- 9,515 exact 65-feature vectors appear under both labels: 24.66% of attack rows and 7.55%
  of benign rows are among them. (See the correction above.)
- Recall upper limit (old): 75.3% at 0% FPR, 84.07% at 1%, and 96.5% at 5%. (See the
  correction above.)
- 85-90% recall at 1% FPR is not possible on this capture with these features and labels.
  This still holds after the correction, and the real limit is far lower.
- All attacks fall in two windows that start and end on exact minutes: 01:42:00-02:39:59
  and 10:50:00-12:04:59. Within the windows, 32.7% of rows are attacks.
- In this file `src_ip` and `dst_ip` are 100% null, so labels could not be checked by host
  here.

## CIC2018 Wed vs Liu et al. (2026-11-07)

Scripts: `model/xgb_study/liu_download.py`, `liu_compare.py`. Output:
`model/xgb_study/output/liu_compare/`. The corrected CSV is outside the repository in
`D:\datasets\liu2022\` (CRC verified; do not commit). No model score was read and no label
was edited. Results and limits are in the "CIC18 Wed Labels" section of
`model/xgb_study/summary.md`.

- The clock was confirmed from the data: our timestamp is 12-hour local time at UTC-4
  (59.9% match; the next best option 32.3%).
- Attack label rule: the second part of the file (after row 377,444) and a time window.
  Every attack row has a benign twin in part A.
- Tier 1 kappa 0.015; -0.29 inside the windows.
- Tiers 2-4 give many chance matches (10-12% at tier 2 even with a wrong clock), so
  conclusions use tier 1 only.
- Remaining: confirm the copies on the raw CSV (the teammate has it).

## Wed rescore with Liu labels (2026-11-08)

Script: `model/xgb_study/liu_rescore.py`. Output: `model/xgb_study/output/liu_rescore/`.
Final model `final_rAS_no_missing_col05`, threshold 1.31368, GPU. `receipt.json` was
written before scores were read. On our labels the run reproduced `final_eval` exactly
(P 10.49, R 8.76, FPR 9.57, AUROC .5029). It refuses to run again. Nothing was tuned or
selected from it.

- Exact-match rows with Liu labels: P 92.26, R 87.32, F1 89.72, FPR 1.26, AUROC .9899.
  The same rows with our labels: P 10.26, R 12.81, FPR 13.99, AUROC .4976.
- 41,214 of the 51,500 false alarms (80.0%) are NMAP in Liu's labels.
- None of the 40 victim-attacker or 12 Dropbox rows was flagged.
- Pooled what-if (other three captures plus Wed's exact-match rows with Liu labels):
  P 97.02, R 76.02, FPR 0.84. This is not an unseen result.

## Thu 01-03 twin check (2026-11-08)

Script: `model/xgb_study/thu_twins.py`. Output: `model/xgb_study/output/thu_twins/`. Reads
train, validation and test labels and features; no model score.

- The file order was rebuilt from the block split in `utils/dataset_pool.py`, and the rebuild
  reproduced every split count. `thu_twins.py` keeps a copy of `K` and `PAT` and fails if
  they stop matching.
- 155 repeated rows in the file. 7 of 92,048 attack rows have a benign twin. Flows shared
  with train: 2 validation rows, 5 test rows.
- Attacks fall in 02:00:00-03:36:59 and 09:57:00-10:54:59, and about 73% of rows inside
  them are attacks. 18.5% of train attack rows share an exact vector with benign rows.
- Compared with Liu's Thursday labels in the next section.

## Thu 01-03 vs Liu et al. (2026-11-08)

Scripts: `model/xgb_study/liu_download.py --member Thursday-01-03-2018.csv`,
`liu_compare_thu.py`. Output: `model/xgb_study/output/liu_compare_thu/`. The corrected CSV
(3.81 GB, CRC `c7b771ed` verified) and its keys parquet are in `D:\datasets\liu2022\`; do
not commit them. The download took 8,483 s at about 1.05 Mbps. No model score was read and
no label was edited.

- Same clock as Wed: 12-hour local time at UTC-4 (64.8% match; next best 32.1%).
- Tier 1 matched 64.3% of our rows; shifting the clock by 1 s to 1 h gives 0.04-0.09%.
- Kappa: train 0.387, validation 0.264, test 0.356 (inside our windows 0.093, -0.229,
  0.111). Liu calls attack 39.9% / 49.2% / 30.5% of our exact-match attack rows, and 6.1% /
  20.4% / 0% of our benign rows.
- Validation: 5,043 of our benign rows inside the windows are NMAP in Liu's labels, 0.20% of
  all validation benign rows. They may use up to a fifth of the 1% FPR budget that set the
  threshold; not checked, since it needs validation scores.
- Liu's 39,847 flagged flows all come from the victim `172.31.69.13`; the attacker is
  `13.58.225.34`, as on Wed. 159 of Liu's 161 victim-attacker flows have no match in our
  rows.

## LOIC HTTP DDoS label audit (2026-11-08)

Script: `model/xgb_study/ddos_audit.py`. Output: `model/xgb_study/output/ddos_audit/`.
Labels and features only. `thu_twins.load_split` now gives null measurements a -1 sentinel
through the missing indicators (CIC17 nulls were mean-imputed); the `thu_twins` outputs
were checked and are unchanged.

- Unseen CIC17 Fri DDoS: 128,027 attack rows, all port 80, all with forward payload.
- CIC18 Tue 20-02 LOIC-HTTP (train 395,270 and validation 176,957 attack rows): 49.65% have
  no forward payload, against 22.5% of benign rows in that capture.
- Neither capture has an attack row that shares a flow or a vector with a benign row.
- Options A (threshold per network), B (clean the LOIC-HTTP training labels) and C (flow
  context features) are in `summary.md`. None has been run, and none was chosen from
  unseen scores.

## Step 3: feature ablation (validation only)

Recipe R, legacy, every 2nd training row, full validation, 300 rounds, threshold at pooled
benign FPR <=1%. Test and unseen were not read.

| Run | Best round | Macro F1 | Macro recall | Pooled R | Pooled FPR | Pooled AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_legacy_R_rowstep2` | 271 | 0.8595 | 0.8448 | 91.34 | 0.92 | 0.9950 |
| `ablation_no_missing` | 300 | 0.8678 | 0.8687 | 93.12 | 0.96 | 0.9957 |
| `ablation_no_ports` | 253 | 0.7417 | 0.6718 | 71.20 | 1.00 | 0.9889 |
| `ablation_no_ports_no_missing` | 289 | 0.7526 | 0.6860 | 74.16 | 0.99 | 0.9901 |

AUROC per dataset (threshold independent):

| Dataset | Baseline | no_missing | no_ports | no_ports_no_missing |
| --- | ---: | ---: | ---: | ---: |
| CIC-IDS2017 | .9993 | .9993 | .9937 | .9944 |
| CSE-CIC-IDS2018 | .9965 | .9968 | .9885 | .9893 |
| DAPT2020 | .9863 | .9908 | .9374 | .9521 |
| HIKARI-2021 | .8940 | .8962 | .9277 | .9299 |
| ToN-IoT | .9951 | .9966 | .9727 | .9747 |
| UWF-Zeek | .9774 | .9776 | .9774 | .9783 |

- Removing missing indicators did not hurt validation and gave a small gain. `no_missing`
  was still rising at round 300, so 300 rounds may be insufficient for it.
- Removing ports caused a large validation loss (macro F1 0.86 to 0.74), but HIKARI-2021
  AUROC improved. This is at a single threshold, and a leaky feature can look beneficial on
  validation, so it says nothing about unseen.
- `protocol_udp` has top gain in every run. In `no_ports` the missing indicators come next,
  meaning removing ports made the model rely on them more.
- `no_missing` does not fully remove the fingerprint: mean-imputed constants remain.

## Step 4: R+A+S (validation only)

`rAS_all`: legacy, `all` features, every 2nd row (17,925,534 rows, 0 of 98 groups
missing), 300 rounds, best round 297, threshold 1.53533, GPU peak 2,303 MiB. Matrix
1,172 s, training 461 s.

Pooled P 99.38, R 92.79, F1 95.97, FPR 0.98, AUROC 0.9956; macro F1 0.8673, macro recall
0.8731 (recipe R baseline: 0.8595, 0.8448).

| Dataset | P | R | F1 | FPR | AUROC | Baseline R FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CIC-IDS2017 | 97.86 | 96.88 | 97.37 | 0.40 | .9993 | 0.25 |
| CSE-CIC-IDS2018 | 96.79 | 94.11 | 95.43 | 0.72 | .9964 | 0.68 |
| DAPT2020 | 87.10 | 91.67 | 89.33 | 4.89 | .9853 | 1.10 |
| HIKARI-2021 | 38.22 | 44.74 | 41.22 | 5.27 | .9006 | 4.59 |
| LITNET-2020 | 100 | 100.00 | 100.00 | n/a | n/a | n/a |
| ToN-IoT | 99.98 | 90.70 | 95.11 | 0.62 | .9961 | 0.74 |
| UWF-Zeek | 84.67 | 93.06 | 88.66 | 2.63 | .9760 | 2.86 |

Macro F1 rose, but DAPT2020 FPR went from 1.10 to 4.89 and HIKARI-2021 remains weak. This
is validation only.

`rAS_no_missing`: 35 features, best round 293, threshold 1.52100, GPU peak 1,685 MiB,
training 238 s. `matrix_seconds` 27,516 includes the PC sleeping, so do not use it for
timing.

Pooled P 99.38, R 92.49, F1 95.81, FPR 0.97, AUROC 0.9956; macro F1 0.8668, macro recall
0.8745.

| Dataset | P | R | F1 | FPR | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIC-IDS2017 | 97.64 | 97.64 | 97.64 | 0.45 | .9992 |
| CSE-CIC-IDS2018 | 96.82 | 92.88 | 94.81 | 0.70 | .9965 |
| DAPT2020 | 84.21 | 93.92 | 88.80 | 6.34 | .9838 |
| HIKARI-2021 | 40.08 | 43.95 | 41.92 | 4.79 | .8964 |
| LITNET-2020 | 100 | 100.00 | 100.00 | n/a | n/a |
| ToN-IoT | 99.98 | 90.43 | 94.96 | 0.59 | .9962 |
| UWF-Zeek | 84.41 | 93.32 | 88.64 | 2.69 | .9822 |

Macro F1: R `no_missing` 0.8678, `rAS_all` 0.8673, `rAS_no_missing` 0.8668. The difference
is so small that there is no clear validation winner; R+A+S has higher DAPT2020 FPR than R.

`scale_pos_weight` (R+A+S, `all`, 300 rounds). After weighting, the benign/attack ratio is
0.76 because LITNET contains only attacks.

| Run | Weight | Best round | Macro F1 | Macro recall | Pooled R | Pooled FPR | AUROC | DAPT FPR | HIKARI F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rAS_all_spw076` | 0.76 | 300 | 0.8687 | 0.8758 | 93.11 | 0.97 | 0.9956 | 5.52 | 41.53 |
| `rAS_all` | 1.0 | 297 | 0.8673 | 0.8731 | 92.79 | 0.98 | 0.9956 | 4.89 | 41.22 |
| `rAS_all_spw150` | 1.5 | 266 | 0.8588 | 0.8605 | 91.64 | 0.96 | 0.9951 | 5.35 | 40.62 |

0.76 is slightly better on validation but was still rising at round 300. One run takes
about 18 min (matrix about 13.5 min, training about 4.5 min).

## Step 5: leave-one-dataset-out

- Train and validation only. Test and unseen were not read.
- Each fold zero-weights one dataset's training rows (including A rows). The script checks
  by label flip that these rows do not affect training.
- Best round and thresholds come from validation on the remaining datasets; the held-out
  dataset's validation is then scored. FPR budgets: 1%, 0.5%, 0.2%, 0.1%.
- Folds: CIC-IDS2017, CSE-CIC-IDS2018, DAPT2020, HIKARI-2021, ToN-IoT, UWF-Zeek.
  LITNET-2020 (attacks only) and UNSW-CIC2024 (no validation rows) are never held out.
  Scapy is in every fold.
- Caveats: the preprocessor and the matrix bin edges have seen the held-out dataset, and
  the round is chosen at 10-round intervals. This is therefore less strict than a true
  unseen capture.
- Row alignment was checked separately: dataset codes matched across all columns on
  17,925,534 rows.

Feature sets, R+A+S, `spw 0.76`, threshold budget 1%, mean of 6 folds
(`output/lodo/summary.csv`, `folds.csv`):

| Features | Mean F1 | Mean R | Mean P | Mean FPR | Max FPR | Mean AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 0.2317 | 19.55 | 52.33 | 9.67 | 39.06 | 0.7339 |
| `no_missing` | 0.2511 | 20.62 | 44.79 | 9.63 | 35.14 | 0.7276 |
| `no_ports` | 0.1777 | 12.82 | 50.28 | 3.59 | 12.33 | 0.7042 |
| `no_ports_no_missing` | 0.1480 | 10.34 | 52.10 | 3.47 | 11.29 | 0.6655 |

Per-fold AUROC:

| Fold | `all` | `no_missing` | `no_ports` | `no_ports_no_missing` |
| --- | ---: | ---: | ---: | ---: |
| CIC-IDS2017 | .9175 | .9166 | .7592 | .7100 |
| CSE-CIC-IDS2018 | .8635 | .8426 | .8119 | .7876 |
| DAPT2020 | .6803 | .6504 | .5983 | .5896 |
| HIKARI-2021 | .5563 | .4857 | .4828 | .3570 |
| ToN-IoT | .7130 | .7387 | .7826 | .7715 |
| UWF-Zeek | .6729 | .7316 | .7904 | .7773 |

- Validation macro F1 was about 0.87, but on a dataset absent from training mean F1 is
  about 0.25 and mean recall about 20%. The real problem is dataset shift.
- The 1% budget does not hold on a new dataset: mean FPR about 10% (`all`, `no_missing`),
  and 35-39% on ToN-IoT. A stricter budget lowers FPR but also recall (at 0.1%, mean R
  2.6-3.3% and FPR 0.8-1.1%).
- Removing ports brought FPR down to about 3.5%, but recall also fell and mean AUROC
  decreased. AUROC rose on ToN-IoT and UWF-Zeek and fell considerably on CIC-IDS2017.
  Removing ports is therefore not universally beneficial.
- There is no clear winner between `all` and `no_missing`. Tuning is on `no_missing`:
  fewer features, less RAM, and a smaller fingerprint.
- Mean F1 is higher for ToN-IoT because its validation is about 97% attacks; look at
  AUROC, recall and FPR rather than F1 alone.
- Hyperparameter tuning (R+A+S, `no_missing`, budget 1%, mean of 6 folds; compared with
  the other settings of `spw076`):

| Config | Mean F1 | Mean R | Mean P | Mean FPR | Max FPR | Mean AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `col05` (colsample 0.5) | 0.2723 | 22.46 | 61.15 | 8.89 | 37.50 | 0.7263 |
| `spw100` (weight 1.0) | 0.2630 | 22.27 | 55.24 | 9.95 | 40.36 | 0.6689 |
| `spw076` (base) | 0.2511 | 20.62 | 44.79 | 9.63 | 35.14 | 0.7276 |
| `mcw1000` | 0.2384 | 18.73 | 52.79 | 9.21 | 36.94 | 0.6911 |
| `lambda20` | 0.2367 | 18.89 | 46.45 | 10.21 | 42.81 | 0.6962 |
| `strong` | 0.1947 | 14.14 | 57.54 | 6.85 | 28.33 | 0.7153 |
| `depth4` | 0.1764 | 12.90 | 54.54 | 5.48 | 19.97 | 0.7124 |
| `depth3` | 0.1472 | 9.34 | 47.47 | 5.93 | 23.75 | 0.7155 |

Regularization did not close the generalization gap: lower depth reduces FPR but also
recall. `col05` is on top, but the margin is small and it was chosen among many settings
on 6 folds, so it is not a definitive winner.

The first `lodo.py` attempt stopped on the RAM guard; after moving dataset names to
`uint8` codes it ran. On `all`, 2.49 GiB RAM remained free after the matrix.

## Step 6: XGB + autoencoder (train and validation only)

`ae_lodo.py`: each fold has its own AE (repo architecture, benign real rows, every 8th
row, 10 epochs, torch CUDA, about 20 s). Base XGB `col05`. Flag if either XGB or AE fires.
The 1% budget is split between both on inner validation.

| XGB share | Mean F1 | Mean R | Mean P | Mean FPR | Max FPR |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100% (XGB only) | 0.2723 | 22.46 | 61.15 | 8.89 | 37.50 |
| 75% | 0.2768 | 37.23 | 35.62 | 26.64 | 100 |
| 50% | 0.2530 | 33.98 | 37.44 | 25.54 | 100 |
| 25% | 0.1989 | 29.74 | 37.31 | 23.66 | 100 |
| 0% (AE only) | 0.1313 | 26.30 | 28.49 | 24.67 | 100 |

AE AUROC: CIC-IDS2017 .7077, CSE-CIC-IDS2018 .6287, DAPT2020 .3555, HIKARI-2021 .8031,
ToN-IoT .6346, UWF-Zeek .6812 (mean .6351; XGB mean .7263).

- Rejected. On HIKARI-2021 the AE flagged every row (FPR 100%). On CIC-IDS2017 recall went
  from 19 to about 40%, but other folds show no gain or a loss.
- This concerns one OR rule. On HIKARI-2021 the AE AUROC is .80, better than XGB's .48, but
  the threshold comes from other datasets.

## Timing pilots (not quality numbers)

Recipe R+A+S, GPU. Output: `output/pilot_stride10.json`, `output/pilot_stride3.json`.

| Slice | Train rows | Matrix build | s/round | GPU peak | RAM peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every 10th row group | 3.66M | 69 s | 0.045 | 551 MiB | 1.10 GiB |
| Every 3rd row group | 12.02M | 254 s | 0.139 | 1,451 MiB | 2.57 GiB |

Full-data estimate (extrapolation): matrix about 14 min, GPU about 4 GB, RAM about 7 GiB,
one run up to about 25 min.

## Saved models and metrics

- `output/runs/smoke_stride50/`: pipeline test only (12 rounds, small slice). Do not report
  its metrics.
- `output/runs/baseline_legacy_R/`: only `run.json`. No model or metrics; it stopped on low
  memory.
- `output/runs/baseline_legacy_R_half/`: rejected. Do not report metrics (see status
  above).
- `output/runs/baseline_legacy_R_rowstep2/`: `best.ubj`, `completed.json`,
  `validation_by_dataset.csv`, `feature_importance.csv`, `training_slice_coverage.csv`.
  Validation pooled (threshold on validation): P 99.40, R 91.34, F1 95.20, FPR 0.92, AUROC
  0.9950. Macro F1 0.8595, HIKARI-2021 weakest (F1 40.96). This is not an estimate of
  unseen. Macro F1 was still rising through round 300.
- One run's actual time: about 17 min (matrix 770 s, 300 rounds 251 s), GPU peak
  2,267 MiB.
- Test and unseen were scored only in `final_eval.py`: 10 frozen runs, once, after
  `selection.json`. Other steps did not read them.
- The brief's baseline numbers (test 99.43/90.04/0.779, unseen 71.39/52.78/5.955) have no
  source files here, so they are unverified. Only the arithmetic matches the split counts.

## Resuming

Run again with the same `--name` and the same settings; `train.py` resumes from `last.ubj`.
The matrix is still rebuilt.

```powershell
& model\xgb_study\.venv\Scripts\python.exe -m model.xgb_study.train --name baseline_legacy_R --recipe R --features all
```

## Cautions

- Rule 1: unseen per-capture numbers already shaped this plan, and the label audit also
  read unseen metadata. The summary must state this. For scores, test and unseen only in
  final eval, once.
- Step 3: IP, TTL and timestamps are not among the 65 predictors. Only ports are removed.
  The 30 missingness indicators get a separate ablation (`no_missing`).
- Step 5: the preprocessor was fitted on all training datasets, so LODO is not fully clean.
  Trees are less affected by scaling, but imputation and clipping may still matter.
- The previous PROTECTA audit found 1,061 exact-identity pairs among train, validation and
  test (`model/runs/`, work from another branch). Report test results with this caveat.
- Do not commit `model/xgb_study/.venv` or `model/.cache/uv-python`. Do not run
  `git add -A`, because data folders are not ignored on this branch.
- The venv uses Python 3.12 because the rejected install command had partly run before
  being rejected; its Python is in `model/.cache/uv-python`.
