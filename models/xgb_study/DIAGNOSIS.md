# Unseen-test failure diagnosis

Status: diagnosis only. No labels, splits, models or code were changed.

## Headline

The model is not the core problem; the evaluation data is.

- In-distribution test: P 0.994, R 0.914, F1 0.952, FPR 0.008, AUROC 0.995.
  The split is row-grouped, shares 100% of its source files with training, and
  90.1% of training rows come from sources also in validation, so this is optimistic.
- Unseen (capture-disjoint): P 0.717, R 0.547, F1 0.621, FPR 0.061, AUROC 0.876.
- LODO: validation macro-F1 ~0.87 vs ~0.25 mean F1 on a new dataset -> dataset shift.
- Model modifications barely move unseen metrics: all-run F1 61.1-62.8, recall
  53.5-56.1, FPR 5.3-6.3. FPR is flat, not increasing.

## Cause 1 — CIC-IDS2018 Wednesday: faulty labels in the source dataset

- 606,982 rows: 538,125 benign + 68,857 attacks (all `cic:infiltration`).
- Exact 65-feature vectors under both labels: 9,515 vectors / 57,625 rows;
  16,981 attack rows (24.7%) and 40,644 benign rows (7.6%).
- 6-decimal near-identical twins: 51,110 mixed groups; 59,580 attack rows (86.5%)
  share a benign twin. Most differ only in inter-arrival times.
- `src_ip` and `dst_ip` are 100% null, so labels cannot be checked by host.
- Model on that capture: AUROC 0.503 (chance), R 0.088, P 0.105, F1 0.096.
- This capture produces ~97% of unseen false alarms (51,500 of 52,982).
  Excluding it: P 0.989, R 0.726, FPR 0.004 on the other three captures.
- Local relabel diagnostics: removing exact duplicates leaves AUROC at ~0.49;
  removing near-twins destroys the usable attack set (9,277 rows, oracle recall 0
  at 1% FPR); window-only labelling reaches F1 0.379 but the mechanism is unproven.
- Conclusion: this is label remediation, not cleaning/preprocessing. Cleaning only
  removes exact raw duplicates and cannot resolve distinct records with identical
  features. Adopting external corrected labels (Liu et al.) is the real fix, but
  those numbers are not locally reproduced yet.

## Cause 2 — CIC-IDS2017 Friday: threshold policy, not data

- Labels are consistent.
- Bot flow: 1 of 1,966 detected (AUROC 0.855) -> rare/low-rate failure at the frozen threshold.
- DDoS: recall 0.638 despite AUROC 0.989 -> ranking is fine, pooled threshold is too strict.
- Per-dataset threshold calibration helps CIC17 (F1 0.767 -> 0.796) but leaves
  CIC18 near chance and collapses UWF (0.999 -> 0.867), so calibration alone is not the fix.

## Difficulty

- Diagnosis: easy. Defensible report: ~1-2 days.
- Adopting corrected CIC18 Wednesday labels: medium, ~1-2 weeks (data governance, not ML).
- Per-attack-rate threshold calibration: easy code, moderate validation; limited gain.
- Reliable rare/early-attack detection: research-hard; do not promise it.
- Fresh capture-disjoint holdout: logistically easy, but the clean unseen holdout is already spent.

## Do not claim

- That a specific relabelling mechanism is proven (window labelling is suggestive only).
- That Liu et al. numbers were reproduced locally.
- That the in-distribution test scores demonstrate generalization.
