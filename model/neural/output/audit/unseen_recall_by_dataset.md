# Unseen Recall by Dataset — Diagnosis

Diagnosis of per-capture and per-dataset recall on the held-out `unseen_test` partition,
recomputed read-only from saved scores and metadata.

Date: 2026-11-04

Scope: held-out `unseen_test` partition (1,117,007 flows = 245,430 attack + 871,577
benign). No retraining.

Saved score files used:

- `model/neural/output/generalization_combined/selected/unseen_test.npy` (XGBoost,
  selected; threshold 1.546945095062256)
- `model/neural/output/generalization_combined/candidates/mlp/unseen_test.npy` (newer
  log-byte MLP; threshold 0.8777557015419007)
- `model/neural/output/main/raw/unseen_test_scores.npy` (original MLP; threshold
  3.6002852916717534)
- `model/neural/output/generalization_combined/inputs/unseen_test.parquet` (labels,
  `source_dataset`, `attack_category`)

Logistic per-dataset figures are taken from the existing breakdown CSVs (no saved
unseen scores to recompute).

## Headline

The unseen partition is not one generalization test. It is four captures with four
different outcomes:

| Capture | Attack category | Attacks | What happens |
|---|---|---:|---|
| UWF `UWF-ZeekDataSum25-2` | MITRE discovery + reconnaissance | 46,580 | Solved (AUROC ≈ 1.0) |
| CIC2017 Friday afternoon | DDoS | 128,027 | Ranking works; recall limited by the global threshold |
| CIC2017 Friday morning | Bot | 1,966 | Very low prevalence; near-zero recall at the global threshold |
| CIC2018 Wednesday-28 | Infiltration | 68,857 | Evaluated models rank at chance (AUROC ≈ 0.50, AP ≈ prevalence) |

Pooled unseen recall is therefore dominated by the two captures that work (DDoS + UWF =
71.1% of unseen attacks). Pooled recall describes this particular evaluation mixture;
macro-dataset and per-capture recall expose failures that it can hide.

## Dataset-level results

Recall / benign FPR (%). `@thr` uses each model's saved global threshold.

| Model (preprocessing) | CIC-IDS2017 (129,993 atk) | CSE-CIC-IDS2018 (68,857 atk) | UWF-Zeek (46,580 atk) | Pooled | Macro-dataset |
|---|---:|---:|---:|---:|---:|
| XGBoost (log-byte, selected) | 59.22 / 0.38 | 8.72 / 9.43 | 99.97 / 0.18 | 52.78 / 5.96 | 55.97 |
| Newer MLP (log-byte) | 34.56 / 0.30 | 0.007 / 0.010 | 95.51 / 0.024 | 36.43 / 0.105 | 43.36 |
| Original MLP (raw) | 15.47 / 0.097 | 6.57 / 3.98 | 99.68 / 0.221 | 28.95 / 2.50 | 40.57 |
| Logistic, 1% recalibrated | 0.00 / 0.00 | 0.00 / 0.00 | 24.83 / 0.478 | 4.71 / 0.026 | 8.28 |
| Logistic, F1 threshold | 0.00 / 0.004 | 0.0015 / 0.004 | 100.00 / 1.009 | 18.98 / 0.058 | 33.33 |

Ranking quality (AUROC / average precision) on the same partitions:

| Model | CIC-IDS2017 | CSE-CIC-IDS2018 | UWF-Zeek |
|---|---:|---:|---:|
| XGBoost | 0.9855 / 0.9655 | 0.5022 / 0.1127 | 1.0000 / 1.0000 |
| Newer MLP | 0.9531 / 0.9069 | 0.5011 / 0.1156 | 0.9999 / 0.9997 |
| Original MLP | 0.9293 / 0.8235 | 0.5103 / 0.1220 | 0.9992 / 0.9990 |

Attack prevalence in unseen: CIC2017 = 31.19%, CIC2018 = 11.34%, UWF = 49.95%. AP
divided by prevalence (1.0 = no better than random):

| Model | CIC-IDS2017 | CSE-CIC-IDS2018 | UWF-Zeek |
|---|---:|---:|---:|
| XGBoost | 3.10 | 0.99 | 2.00 |
| Newer MLP | 2.91 | 1.02 | 2.00 |
| Original MLP | 2.64 | 1.08 | 2.00 |

CIC2018 is the only partition where AP equals prevalence. These fitted models provide
little discrimination on this capture. This does not prove that all possible flow
features lack signal.

## Capture-level results

| Capture | Attacks | Prev. | XGBoost AUROC/AP | Newer MLP AUROC/AP | Original MLP AUROC/AP |
|---|---:|---:|---:|---:|---:|
| UWF `Sum25-2` | 46,580 | 49.95% | 1.0000 / 1.0000 | 0.9999 / 0.9997 | 0.9992 / 0.9990 |
| CIC2017 Friday DDoS | 128,027 | 56.71% | 0.9841 / 0.9856 | 0.9663 / 0.9711 | 0.9396 / 0.9389 |
| CIC2017 Friday bot | 1,966 | 1.03% | 0.9050 / 0.0674 | 0.5941 / 0.0174 | 0.7483 / 0.0310 |
| CIC2018 Wednesday-28 | 68,857 | 11.34% | 0.5022 / 0.1127 | 0.5011 / 0.1156 | 0.5103 / 0.1220 |

Recall at the saved global threshold vs recall at a per-capture 1% benign-FPR threshold:

| Capture | XGBoost @global / @1% | Newer MLP @global / @1% | Original MLP @global / @1% |
|---|---:|---:|---:|
| UWF | 99.97 / 99.97 | 95.51 / 100.00 | 99.68 / 99.97 |
| CIC2017 DDoS | 60.13 / 65.57 | 35.09 / 61.92 | 15.70 / 17.11 |
| CIC2017 bot | 0.05 / 4.63 | 0.00 / 0.36 | 0.00 / 14.24 |
| CIC2018 Wed-28 | 8.72 / 1.09 | 0.007 / 1.21 | 6.57 / 1.76 |

The thresholds themselves show the transfer problem:

| Capture | XGBoost global / 1% thr | Newer MLP global / 1% thr | Original MLP global / 1% thr |
|---|---:|---:|---:|
| UWF | 1.547 / -1.335 | 0.878 / -4.766 | 3.600 / 0.629 |
| CIC2017 DDoS | 1.547 / 0.766 | 0.878 / -2.207 | 3.600 / -0.793 |
| CIC2017 bot | 1.547 / 0.408 | 0.878 / -1.161 | 3.600 / 1.224 |
| CIC2018 Wed-28 | 1.547 / 3.136 | 0.878 / -2.203 | 3.600 / 7.018 |

A single pooled threshold is simultaneously too low for CIC2018 under XGBoost (9.43%
FPR) and too high for CIC2017 under the newer MLP (0.21% FPR, but only 35% recall).

## False-alarm concentration

| Model | Total unseen FP | CIC2017 | CIC2018 | UWF |
|---|---:|---:|---:|---:|
| XGBoost | 51,906 | 1,094 (2.1%) | 50,730 (97.7%) | 82 (0.2%) |
| Newer MLP | 915 | 852 (93.1%) | 52 (5.7%) | 11 (1.2%) |
| Original MLP | 21,810 | 277 (1.3%) | 21,430 (98.3%) | 103 (0.5%) |

XGBoost's headline 5.96% unseen FPR is almost entirely one capture. The newer MLP's
0.105% FPR is achieved partly by predicting almost everything in CIC2018 as benign.

## Subcategory recall at the saved global threshold

| Attack category | Attacks | XGBoost | Newer MLP | Original MLP |
|---|---:|---:|---:|---:|
| cic:ddos | 128,027 | 60.13% | 35.09% | 15.70% |
| cic:bot | 1,966 | 0.05% | 0.00% | 0.00% |
| cic:infiltration | 68,857 | 8.72% | 0.007% | 6.57% |
| mitre:discovery | 23,720 | 99.94% | 95.20% | 99.39% |
| mitre:reconnaissance | 22,860 | 100.00% | 95.82% | 99.99% |

UWF's near-perfect recall is MITRE discovery/reconnaissance, not a general "unknown
attack" capability.

## Feature-shift check (PSI)

PSI of 15 core numeric features from a 108,000-row training sample (every 10th row
group, first 2,000 rows each) to each unseen capture. Values > 0.25 are notable; > 0.5
are large.

| Feature | UWF | CIC2017 DDoS | CIC2017 bot | CIC2018 Wed-28 |
|---|---:|---:|---:|---:|
| duration | 2.066 | 1.518 | 0.560 | 0.160 |
| fwd_packets | 1.841 | 0.728 | 0.581 | 0.127 |
| bwd_packets | 3.636 | 0.849 | 0.227 | 0.305 |
| fwd_bytes | 1.696 | 1.321 | 0.731 | 0.483 |
| bwd_bytes | 1.490 | 0.594 | 0.591 | 0.217 |
| flow_bytes_per_sec | 1.339 | 0.883 | 0.887 | 0.428 |
| flow_packets_per_sec | 1.739 | 1.732 | 0.839 | 0.239 |
| flow_iat_mean | 5.187 | 1.087 | 1.508 | 1.168 |
| flow_iat_std | 5.177 | 0.562 | 0.957 | 1.037 |
| total_packets | 2.466 | 2.634 | 1.691 | 1.592 |
| total_bytes | 1.684 | 0.984 | 0.840 | 0.223 |
| bytes_per_packet | 1.662 | 0.993 | 0.514 | 0.319 |
| fwd_bwd_packet_ratio | 2.028 | 0.527 | 0.387 | 0.302 |
| packet_len_mean | 5.317 | 2.678 | 1.418 | 1.799 |
| packet_len_std | 5.228 | 2.881 | 1.909 | 1.750 |

These sampled marginal distributions do not explain the contrasting model results by
themselves. They do not rule out joint, conditional, temporal, or other distribution
shifts.

## Cause attribution

### Demonstrated

1. The evaluated models do not separate CIC2018 Wednesday-28 labels. AUROC 0.5022
   (XGBoost), 0.5011 (newer MLP), 0.5103 (original MLP); AP ≈ prevalence
   (AP/prevalence 0.99–1.08). A per-capture 1% threshold yields only 1.1–1.8% recall.
   XGBoost's 8.72% recall is purchased at 9.43% FPR. No threshold or calibration
   change can fix this. This is the dominant unseen failure and 97.7% of XGBoost's
   false alarms.
2. The pooled 1% global threshold transfers badly across captures. The same threshold
   gives CIC2018 9.43% FPR under XGBoost but 0.010% under the newer MLP; CIC2017 DDoS
   0.46% vs 0.21%; UWF 0.18% vs 0.024%. For DDoS, moving to a per-capture 1% threshold
   raises XGBoost recall from 60.13% to 65.57% and newer-MLP recall from 35.09% to
   61.92%. A material part of the CIC2017 gap is operating point, not ranking.
3. CIC2017 bot has poor low-FPR separation, with model-dependent ranking. Prevalence
   affects precision and AP, rather than recall directly at a fixed threshold.
   Prevalence is 1.03% (1,966 attacks / 191,031 flows). XGBoost has real but weak
   ranking (AUROC 0.905, AP 0.067 = 6.55× prevalence); at 1% FPR recall is 4.63%, at
   5% FPR 27.42%. The newer MLP lost bot ranking relative to the original (AUROC 0.594
   vs 0.748); at 1% FPR the original MLP reaches 14.24% vs 0.36% for the newer MLP.
   The global threshold returns ~0 for all models because bot scores sit below it.
4. Pooled recall is composition-driven. DDoS + UWF = 71.1% of unseen attacks; UWF is
   effectively solved. Macro-dataset recall (XGBoost 55.97%, newer MLP 43.36%,
   original MLP 40.57%) complements pooled recall (52.78 / 36.43 / 28.95), and it still
   hides the CIC2018 collapse, so per-capture reporting is required.
5. Log-byte preprocessing is not the CIC2018 lever. It improved CIC2017 DDoS AUROC
   (original 0.9396 → newer MLP 0.9663 → XGBoost 0.9841) and left UWF near-perfect, but
   CIC2018 stayed at chance for every model. Preprocessing and model choice move the
   working captures, not the broken one.

### Hypotheses (not yet demonstrated)

- Label/provenance problem in CIC2018 Wednesday-28. Infiltration labels may be
  inconsistent, duplicated, or defined at a different granularity than flow features.
  Needs a duplicate/conflicting-label audit and attack-subtype breakdown.
- Temporal/session structure. The capture may require session context that single-flow
  features do not carry. The audit already notes session independence is unproven.
- Missing discriminative features. The 65-feature vector may not represent the
  infiltration mechanism (e.g., low-volume lateral movement).
- Training representation. Wednesday-28 may be absent or under-represented in
  training, or present with a different attack definition.
- Training-data artifacts. The 230 ToN rows dominate `flow_bytes_per_sec` variance
  (97.12%); HIKARI label ambiguity is proven but that dataset is not in unseen. These
  can distort training/scaling but do not explain the CIC2018 chance-level ranking by
  themselves.

## Per-dataset verdict

| Capture | Verdict | What to do |
|---|---|---|
| UWF Sum25-2 | Solved; do not use as evidence of broad generalization | Keep as a sanity check only |
| CIC2017 DDoS | Ranking works; recall is threshold-limited plus residual overlap | Report at matched FPR; per-source thresholds for diagnosis only |
| CIC2017 bot | Poor low-FPR separation + uneven ranking; newer MLP regressed vs original | Targeted bot weighting/resampling; matched-FPR evaluation |
| CIC2018 Wed-28 | Genuine signal failure | Label/provenance audit and feature-separability study; report as unresolved model/label generalization failure |

## Recommended next steps (validation-only; unseen used once for reporting)

1. Make macro-dataset and per-capture recall the headline; stop reporting pooled unseen
   recall alone.
2. Persist per-capture AUROC/AP and matched-FPR curves in the evaluation artifacts.
3. Audit CIC2018 Wednesday-28: duplicate flow vectors, conflicting labels, attack
   subtypes, capture boundaries, and label provenance.
4. Test whether any feature separates CIC2018 Wednesday-28 (univariate AUC per
   feature; a capture-only model as an upper-bound diagnostic).
5. For bot, run class/source weighting and evaluate at matched per-capture FPR; compare
   against the original MLP's bot ranking.
6. Do not use dataset/source identity as a model feature or as a deployable threshold.
   Per-source calibration is diagnostic only; deployment must derive its operating
   point from observable inputs.
7. Keep the known HIKARI and ToN caveats attached to any claim about "unknown" attack
   detection.

## Limitations

- AUROC/AP and matched-FPR results were recomputed for XGBoost, newer MLP, and original
  MLP from saved scores. Logistic per-dataset numbers are from existing breakdown CSVs
  only.
- PSI uses a 108k-row training sample, not the full 35.1M rows; treat it as indicative,
  not exact.
- The unseen partition contains only 4 captures from 3 datasets. It is a narrow test of
  generalization.
- No per-source threshold used here is deployable, because source identity would not be
  known at inference.
- This report separates demonstrated causes from hypotheses; the CIC2018
  label/provenance hypothesis is not yet tested.
