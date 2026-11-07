# IDS performance cause audit — 2026-11-01

Read-only audit separating demonstrated causes of missed detections from unproven
hypotheses. Existing source, datasets and trained artifacts were not modified;
training probes used disposable in-memory clones only (64 optimizer updates, no
saved model).

## Scope and confidence

Three independent audits covered feature/data consistency, training, and evaluation.
A fourth integrity probe checked the exported model against saved scores.

No single explanation such as "ToN is too large" is supported. The evidence below
separates demonstrated limitations from unproven causes.

## 1. HIKARI has an identifiability limit in its recorded measurements

Across all 555,278 cleaned HIKARI rows, 34,246 feature-vector groups contain both
labels. These groups contain 34,341 of its 37,696 attack rows (91.10%) and 35,095
benign rows. All 69,436 rows in those groups were compared against their group
representatives: zero unequal 65-feature vectors. This exists before float32
conversion or neural clipping.

A separate raw-record census excluding only row-index columns, UID and annotations
finds the same 34,246 mixed-label groups and the same 34,341 ambiguous attack rows.
Three example pairs were checked exactly across every remaining raw field, including
the discarded payload statistics, IPs and ports. Example: cleaned row 526 is labeled
Bruteforce-XML, while row 311,641 is benign; recorded measurements are identical and
UID differs.

This establishes ambiguity given available measurements, not that either ground-truth
label is necessarily erroneous. The underlying connections may differ in unrecorded
context. Adding UID or row index as a predictor would not be a valid generalization
fix. Adding the already-recorded discarded fields cannot separate the verified pairs
either.

An optimistic fractional-oracle calculation gives a 22.64% attack-recall upper bound
at 1% HIKARI benign FPR on this entire observed pool. This is an empirical full-pool
bound, not a bound computed solely on the current held-out test subset or on future
traffic. It does not explain every missed HIKARI attack.

Evidence: [feature audit](feature_data/REPORT.md),
[vector/counter probes](feature_data/deeper_probe.py),
[raw/canonical alignment](feature_data/hikari_full_raw_clean_alignment.json).

## 2. Extreme source byte counters dominate a shared scaling statistic

The saved standard deviation for flow_bytes_per_sec is approximately 1.9465e12. A
footer-pruned scan read 41 row groups / 2,686,976 rows and identified all 230 training
rows whose standardized value exceeds 100. They account for 97.12% of the feature's
total saved squared deviation across 35,166,326 training rows.

An exact raw ToN Network_dataset_13.csv record has src_pkts=1, src_ip_bytes=60,
src_bytes=2,128,303,571, duration=0.000001. The pipeline propagates the large byte
counter into canonical bytes and an approximately 2.1283e15 bytes/s rate. A benign
Network_dataset_23.csv record has dst_pkts=3, dst_ip_bytes=1002, but
dst_bytes=3,642,510,719. These discrepancies already exist in the source; they are not
introduced by neural-network arithmetic.

The shared scaling deterministically compresses ordinary rates. In DAPT attacks,
1,650 distinct float64 standardized rates become 738 float32 values. This proves
per-feature precision loss, not a measured percentage of classifier recall lost. The
correct meaning/validity policy for source byte counters needs resolution before
treating them as consistent measured traffic volumes. Do not infer that removing the
entire ToN dataset is warranted.

Sources: schema.py ToN mappings; cleaning.py derived rates; pipeline.py streaming
mean/variance; neural inference.py float32 conversion. Evidence:
[raw counter examples](feature_data/extreme_raw_counter_evidence.json),
[training tail census](feature_data/training_rate_tail.json),
[saved moments](feature_data/preprocessor_moments.csv).

## 3. A strict pooled operating point is a demonstrated cause of missed attacks

All thresholds below were chosen on validation data, then applied unchanged to test.
No test labels were used to choose thresholds and no model was refitted.

| Diagnostic operating point | Test recall | Test benign FPR |
| --- | ---: | ---: |
| Current global classifier | 88.55% | 0.842% |
| Global validation-F1 threshold, same model | 99.00% | 3.796% |
| HIKARI, current global threshold | 0.00% | 0.000% |
| HIKARI, its validation 1% threshold | 9.13% | 0.359% |
| HIKARI, its validation-F1 threshold | 35.15% | 4.69% |
| HIKARI, its validation balanced-accuracy threshold | 90.91% | 15.55% |
| DAPT, current global threshold | 23.37% | 0.011% |
| DAPT, its validation 1% threshold | 23.93% | 0.032% |
| DAPT, its validation-F1 threshold | 70.08% | 2.51% |

HIKARI test AUROC is 0.915, but its highest attack logit is 0.922, below the global
threshold of 3.600. Thus zero recall does not mean every HIKARI score is random.
Nevertheless, source calibration at the same 1% validation budget recovers only 9.13%
recall. Threshold changes alone do not meet the original high-recall/low-false-alarm
goal. Source-dependent cutoffs above are diagnostics, not deployable replacements
based on a dataset identifier.

Relaxing the global cutoff also worsens unseen accuracy from 82.44% to 76.18% and
increases unseen FPR from 2.50% to 12.04%. It is not a generalization repair.

Evidence: [evaluation report](evaluation/README.md),
[global operating points](evaluation/validation_only_operating_points.csv),
[focused source operating points](evaluation/focused_validation_only_operating_points.csv).

## 4. The held-out CIC2018 capture has a real ranking failure

Ordinary CIC2018 test AUROC is 0.9848; held-out Wednesday-28-02-2018 AUROC is 0.5103,
approximately chance, with similar attack/benign median logits. Its recall is 6.57% at
3.98% FPR. CIC2018-specific validation 1% calibration still gives only 10.41% recall
at 8.29% FPR on that capture.

This proves the frozen model's score separation fails there; a global cutoff alone does
not explain it. The precise upstream reason for this capture failure was not
established. The audit does not prove that ToN dominance, mislabeled CIC data, missing
features, or a particular architecture caused that failure.

Evidence: [source score separation](evaluation/source_score_separation.csv),
[source diagnostic calibration](evaluation/validation_dataset_1pct_diagnostic.csv).

## 5. The autoencoder stopping tolerance has a demonstrated scale problem

Its last improvement counted as significant was epoch 14, MSE=0.00022536. Best epoch
22 MSE=0.00013324 is 40.88% lower, but the absolute reduction is only 0.00009213,
below configured min_delta=0.0001. Patience therefore expired at epoch 24 despite that
relative improvement. Replaying the observed history with zero minimum delta gives
stale=2 at epoch 24, so it would not have stopped yet.

Best weights were saved correctly. This does not establish that training longer would
improve novelty discrimination. The independent autoencoder does not cause the binary
MLP's recall. Classifier stopping is unaffected by this issue.

Evidence: [training report](training/findings.md),
[training probe](training/probe_training.py).

## 6. Mixture and metric definitions hide important failures

- ToN plus attack-only LITNET supply 91.70% of ordinary test attack rows. Pooled test
  recall is 88.55%, while equal-dataset macro recall is 53.23%.
- HIKARI has 93.21% accuracy with every test flow predicted benign; accuracy alone is
  misleading for this imbalanced source.
- The 0.842% pooled test FPR hides 10.584% ToN and 5.093% UWF FPR.
- 96.50% of autoencoder-flagged ordinary-test attacks are LITNET. It adds 2,818
  missed-attack flags but also 27,776 newly flagged benign rows beyond the MLP.
- Original logistic thresholds maximize validation F1. Under the matched 1%
  validation budget, logistic test recall is 76.81%, versus neural 88.55%. Original
  logistic 92.22% recall at 3.595% FPR is a different operating point.
- Unseen-test covers four held-out source exports from only three datasets. UNSW is
  training-only; the separate domain/family holdout fits were deferred.

These are measured evaluation limitations, not evidence that all collected data should
be discarded or that a zero-day claim has been demonstrated.

## What was ruled out, and what remains unproven

| Check | Result and scope |
| --- | --- |
| Training metadata | All 35,166,326 rows: no invalid binary labels, missing source IDs, or label/family inconsistencies. |
| Evaluation score alignment | All 14,521,801 evaluation rows: no cache label or reconstructed dataset-ID mismatches. Recomputed count metrics match exactly. |
| HIKARI raw-to-clean mapping | All 555,278 rows: checked labels, durations, packet counts and four IAT fields match expected conversions. |
| Wrong export / feature ordering | Best checkpoint hashes match exports. Reload/column-order/metadata-invariance probes pass. |
| Training cap | Every classifier epoch accounts for all 35,166,326 selected rows. |
| Threshold tie bug | Checked tied-score cases respect the 1% budget. |
| Final benign-only updates as cause of swings | Disposable 16-update probes did not reproduce large historical recall swings; hypothesis remains unproven. |
| Gradient explosion from large weights | Not observed in 64 local updates. An exact rare-weight batch showed modest directional change; extreme weights alone do not prove instability. |
| Session/capture leakage | Split rules verified, but independence/leakage was not established by this audit. |

The training sensitivity sample has 23,420 rows across seven datasets and lacks CIC2018
attacks. It cannot rule out broader training-order effects. See the training report for
its complete limitations.

## Evidence-backed next decisions, not promised accuracy fixes

1. Resolve byte-counter validity/semantics and test a new training-only scaling policy
   in an isolated comparison. The numerical problem is measured; the resulting recall
   gain still requires a controlled experiment.
2. Document HIKARI's measurement-label ambiguity and choose an evaluation or
   additional-context policy explicitly. Do not relabel/delete ambiguous rows blindly
   or use UID/row index as predictive features.
3. Keep the requested false-alarm budget explicit. Per-source validation diagnostics
   demonstrate the tradeoff; simply lowering the cutoff fails the unseen false-alarm
   requirement.
4. Use an autoencoder-specific stopping tolerance if that component is extended. Do
   not claim this will fix MLP recall.
5. Treat lower learning rate, different batch mixing, new architectures and more epochs
   as hypotheses requiring controlled validation, not established fixes.

No percentage of classifier recall loss is causally assigned to scaling or training
order by this audit. No original data/model files were changed.
