# XGBoost Unseen Generalization: Summary

Outcome: the goal was not met. The unseen target was P and R of at least 85-90% with FPR at
or below 1%; the final model achieved P 71.71, R 54.71 and FPR 6.08, only slightly better
than the baseline. The main cause is the CIC18 Wed labels, not the model alone. Scored once
against Liu et al.'s corrected labels on the 59.5% of Wed rows with an exact match, the
same frozen model reaches P 92.26, R 87.32 and FPR 1.26 on Wed (descriptive, not an unseen
result). The remaining gap is CIC17 DDoS recall, the CIC17 bot capture, and the quiet parts
of the infiltration attack.

## Final Model

XGBoost, R+A+S, legacy `no_missing` (35 features), `scale_pos_weight` 0.76,
`colsample_bytree` 0.5, no autoencoder, threshold from validation (pooled benign FPR
<=1%), seed 42, GPU.

## Final Model: Per Split and Capture

| Split / capture | Rows | Attacks | P | R | F1 | FPR | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 6,702,074 | 4,207,183 | 99.39 | 91.46 | 95.26 | 0.95 | .9955 |
| Test | 6,702,720 | 4,028,503 | 99.42 | 91.37 | 95.23 | 0.80 | .9952 |
| Test: CIC-IDS2017 | 355,051 | 53,730 | 97.13 | 96.72 | 96.92 | 0.51 | .9990 |
| Test: CSE-CIC-IDS2018 | 2,236,901 | 242,803 | 96.65 | 94.32 | 95.47 | 0.40 | .9922 |
| Test: DAPT2020 | 12,741 | 3,372 | 98.46 | 85.56 | 91.56 | 0.48 | .9949 |
| Test: HIKARI-2021 | 81,626 | 5,542 | 44.10 | 44.21 | 44.16 | 4.08 | .9328 |
| Test: LITNET-2020 (attacks only) | 773,679 | 773,679 | 100 | 100 | 100 | n/a | n/a |
| Test: ToN-IoT | 3,021,961 | 2,920,612 | 99.98 | 88.82 | 94.07 | 0.51 | .9964 |
| Test: UWF-Zeek | 220,761 | 28,765 | 76.57 | 92.74 | 83.88 | 4.25 | .9785 |
| Unseen | 1,117,007 | 245,430 | 71.71 | 54.71 | 62.07 | 6.08 | .8756 |
| Unseen: UWF Sum25-2 | 93,251 | 46,580 | 99.79 | 99.93 | 99.86 | 0.21 | 1.0000 |
| Unseen: CIC17 Fri DDoS | 225,743 | 128,027 | 99.20 | 63.81 | 77.67 | 0.67 | .9894 |
| Unseen: CIC17 Fri Morning (bot) | 191,031 | 1,966 | 0.14 | 0.05 | 0.07 | 0.39 | .8552 |
| Unseen: CIC18 Wed | 606,982 | 68,857 | 10.49 | 8.76 | 9.55 | 9.57 | .5029 |

## All Runs: Unseen

All thresholds are frozen from validation. P, R, F1 and FPR are pooled unseen; the last
two columns are per-capture recall.

| Run | Recipe, features | P | R | F1 | FPR | AUROC | DDoS R | Wed R |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Final | R+A+S, `no_missing`, 0.76, col 0.5 | 71.71 | 54.71 | 62.07 | 6.08 | .8756 | 63.81 | 8.76 |
| `baseline_legacy_R_rowstep2` | R, `all` | 71.36 | 53.71 | 61.29 | 6.07 | .8724 | 61.65 | 9.20 |
| `ablation_no_missing` | R, `no_missing` | 71.13 | 53.70 | 61.19 | 6.14 | .8682 | 61.77 | 8.91 |
| `ablation_no_ports` | R, `no_ports` | 73.90 | 53.51 | 62.07 | 5.32 | .8450 | 61.80 | 8.18 |
| `ablation_no_ports_no_missing` | R, both removed | 73.81 | 52.64 | 61.45 | 5.26 | .8166 | 60.12 | 8.21 |
| `rAS_all` | R+A+S, `all` | 70.80 | 54.18 | 61.39 | 6.29 | .8741 | 62.41 | 9.46 |
| `rAS_all_spw076` | + weight 0.76 | 71.23 | 54.40 | 61.69 | 6.19 | .8664 | 63.00 | 9.15 |
| `rAS_all_spw150` | + weight 1.5 | 71.27 | 53.45 | 61.09 | 6.07 | .8722 | 61.29 | 8.92 |
| `rAS_no_missing` | R+A+S, `no_missing` | 71.40 | 56.11 | 62.84 | 6.33 | .8792 | 66.26 | 9.19 |
| `mlp_rAS_no_missing` | MLP, R+A+S, `no_missing` | 72.91 | 53.64 | 61.81 | 5.61 | .8445 | 62.96 | 8.66 |

`rAS_no_missing` has the highest unseen F1, but the model was not changed afterward
because selecting it on unseen data would be leakage. Differences between runs are very
small.

The baseline came close to the brief's numbers: unseen 71.36/53.71/6.07 (brief:
71.39/52.78/5.955), test 99.42/90.44/0.79 (brief: 99.43/90.04/0.779). The brief's source
files are not present here, and this run uses legacy features and half the training rows.

## What Worked

- R+A+S and `no_missing`: a small unseen gain (F1 from 61.29 to 62.07; recall +1 point).
  The difference is too small to call a definite improvement.
- Label audit: CIC18 Wed was the source of 97% of unseen false alarms (51,500 of 52,982).
  Excluding that capture gives P 98.86, R 72.63 and FPR 0.44 for the other three; this
  only localizes the problem, it is not the result of removing the capture.
- Leave-one-dataset-out: confirmed that the main weakness is dataset shift. Validation
  macro F1 is about 0.87, while mean F1 on a new dataset is about 0.25.

## What Did Not Work

- Removing ports: FPR fell only from 6.07 to 5.32, AUROC dropped, and test recall fell
  from 90.44 to 69.42.
- Class weights and regularization: no notable difference on unseen or LODO. Lower depth
  reduces both FPR and recall.
- XGB + autoencoder (OR rule): LODO mean FPR rose from 8.89 to 26.64, and the autoencoder
  flagged every row on HIKARI-2021. It was therefore not carried to unseen.
- MLP: not better than XGBoost. Test recall was 78.57 versus 91.37 for the final XGBoost
  (the MLP was trained on every 4th row).

## Per-Capture Issues

- CIC18 Wed: AUROC is about .50 for every model on our labels, and .9899 for the final
  model on Liu's labels. This capture's original labels are not usable for this purpose;
  see "CIC18 Wed Labels" and "Frozen Model on Wed with Liu Labels" below. The 24.66% overlap and 84.07% upper
  bound reported earlier were wrong: the audit matched exact floats, and twin rows that
  differ by about 1e-10 were missed.
- CIC17 bot: only 1 attack detected out of 1,966. AUROC is .8552, so some ranking exists,
  but recall at the frozen threshold is almost zero.
- CIC17 DDoS: AUROC .9894 but recall 63.81. Ranking is good here; the threshold appears
  strict for this capture, but this was not tested.

## CIC18 Wed Labels (Comparison with Liu et al. 2022)

Only labels and flow metadata were read; no model score was read and no label was edited.
The final numbers above are unchanged. Output: `output/liu_compare/`; script:
`liu_compare.py`. The corrected CSV is kept outside the repository.

File structure (all 606,982 rows):

- Rows 0-377,443 (part A) contain no attacks. After row 377,444 (part B, 229,538 rows),
  99.99% of rows repeat a part A flow, in the same order.
- Attack label rule: part B and a time window. Inside it, 68,857 of 68,866 rows are
  attacks; outside it there are none.
- Every attack row has a benign twin (100%): same start second, port, protocol, packets,
  bytes and duration in microseconds. 86.3% of pairs are equal within 1e-7 on the model
  features; the rest differ only in IAT, by milliseconds.
- Our validation report already lists this file at 613,104 rows, so the copies do not
  appear to come from our split or cleaning. The original CSV is not available here, so
  this is not confirmed on the raw file.

Comparison with Liu's labels: Liu's 6,568,726 flows include 49,844 flagged flows (NMAP
49,740, victim-attacker 43, Dropbox 46, Attempted 15). Conclusions use exact matches
(tier 1) only: 59.5% of our rows matched, against 0.04-0.12% when the clock is shifted to
a wrong value.

| Flow in our file | Liu: attack | Liu: benign | Liu attack % |
| --- | ---: | ---: | ---: |
| Has an attack copy | 6,492 | 33,657 | 16.2 |
| Benign only | 39,851 | 147,882 | 21.2 |

Row-level Cohen's kappa is 0.015, and -0.29 inside the windows. Our attack rows are 61%
DNS to the VPC resolver, 16.2% NMAP, 9.8% inbound RDP from the internet and 13% other
traffic. None of them touches the real attacker `13.58.225.34`. Of Liu's 43
victim-attacker flows, 40 are benign-only in our file and 3 were not found.

Corrected upper bound for any model on these Wed labels:

| How twins are counted | Recall @ FPR 1% | Recall @ FPR 5% | FPR to catch every attack |
| --- | ---: | ---: | ---: |
| Same flow = inseparable | 7.81 | 39.08 | 12.80 |
| Vector equal within 1e-7 | 21.51 | 52.77 | 23.39 |
| Old audit (exact float, wrong) | 84.07 | 96.47 | 7.55 |

The pooled unseen target is therefore impossible with these labels: even with the other
three captures perfect, R 85 would need a pooled FPR of at least about 2.6%.

Limits: 40% of rows have no exact partner (attack 41.7%, benign 40.3%), because Liu's
CICFlowMeter builds flows differently. Liu's labels are also IP and time rules, not
perfect ground truth.

## Frozen Model on Wed with Liu Labels (descriptive)

`liu_rescore.py`, output `output/liu_rescore/`. The final model, its threshold (1.31368)
and the match rules were fixed in `receipt.json` before scores were read. The script runs
only once, and it first reproduced the saved final evaluation's Wed numbers exactly on our
labels. Nothing was tuned or selected from it.

| View | Rows | Attacks | P | R | F1 | FPR | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All Wed rows, our labels (= final eval) | 606,982 | 68,857 | 10.49 | 8.76 | 9.55 | 9.57 | .5029 |
| Exact-match rows, our labels | 361,440 | 40,151 | 10.26 | 12.81 | 11.39 | 13.99 | .4976 |
| Exact-match rows, Liu labels | 361,440 | 52,932 | 92.26 | 87.32 | 89.72 | 1.26 | .9899 |
| Exact-match flows (twins merged), Liu labels | 227,882 | 46,343 | 92.39 | 88.90 | 90.61 | 1.87 | .9894 |

- Of the 51,500 false alarms on our labels, 41,214 (80.0%) are attacks in Liu's labels,
  all NMAP. 1,015 more are benign twins of our attack rows, 3,612 are Liu benign, and
  5,659 have no exact match, so they cannot be judged.
- By Liu label, the model flags 88.9% of NMAP rows that we label benign and 77.1% of NMAP
  rows that we label attack. It flags none of the 40 victim-attacker rows and none of the
  12 Dropbox rows, so it detects the portscan but not the quiet infiltration traffic.
- Pooled what-if: the other three unseen captures as scored, plus Wed's exact-match rows
  with Liu labels, give P 97.02, R 76.02, F1 85.24 and FPR 0.84. This is not an unseen
  result: Wed is a matched subset under different labels, and it has been examined
  repeatedly.

## CIC18 Thu 01-03 Check

`thu_twins.py`, output `output/thu_twins/`. Labels and features only; no model score. The
file order was rebuilt from the deterministic block split, and the rebuild reproduced every
split's row count (train 230,064, validation 48,660, test 48,661, gap 3,642).

- No Wed-style copies: 155 repeated rows in the whole file, and 7 of 92,048 attack rows
  have a benign twin. Only 2 validation rows and 5 test rows share a flow with train. Twins
  therefore do not inflate test numbers through this day.
- The labels still look time-window based: attacks fall in 02:00:00-03:36:59 and
  09:57:00-10:54:59, and 73.0% and 72.8% of rows inside those windows are attacks (28.1% of
  the whole file). 18.5% of train attack rows share an exact vector with benign rows
  (validation 5.8%, test 6.0%). Here exact and 1e-7 matching agree, so float noise is not
  hiding twins.
- Not checked against Liu's Thursday labels; that member is 1.04 GiB compressed.

## Caveats When Reading Results

- All XGBoost runs use every second training row, not the full data; RAM was limited.
  Features are legacy, not `reliable_log_bytes`.
- Test and unseen were scored once, after `selection.json`. However, the brief's
  per-capture numbers and the label audit had already shaped the plan, so unseen was not
  completely unseen.
- Unseen has now been used. Further tuning requires a new holdout.
- In LODO, the preprocessor and bin edges saw the held-out dataset. `col05` was chosen
  across 6 folds among several settings, and it also did not prove better than the base in
  the final evaluation.
- A previous audit found 1,061 exact-identity pairs between train, validation and test, so
  test numbers may be slightly optimistic.
- Numbers come from saved outputs: `output/final_eval/results.csv`, `selection.json`,
  `output/lodo/`, `output/lodo_ae/`.

## Next Steps

1. CIC18 Wed labels: treat the original labels as unusable. A future evaluation should use
   Liu's labels or drop the capture, say which, and run on a new holdout.
2. CIC18 Thu 01-03 vs Liu: download that member (1.04 GiB) and compare. This day is in
   training, so its label noise reaches the model.
3. CIC17 DDoS: now the largest recall gap (63.81 at AUROC .9894). Calibrate on a new
   network from a small amount of benign data; this needs a new holdout.
4. Quiet infiltration traffic: none of the 52 matched victim-attacker and Dropbox flows was
   detected.
5. Raw CIC18 Wed CSV: confirm from the teammate's copy that the duplicates are in the
   source.
6. Teammate data: run the same comparison once the `reliable_log_bytes` baseline is
   available.
7. Bot and low-rate attacks: examine these families and features separately in training.
8. Full data run: on a higher-RAM machine, and only if the steps above show a benefit.
