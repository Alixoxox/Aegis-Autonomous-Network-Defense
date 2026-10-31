# Evidence-based accuracy improvement options

The next recommended fit is the same raw MLP with log-transformed byte features.
No new detector was trained or existing artifact changed during this options review.
No numerical gain is promised for untested preprocessing/model changes.

## Priority order

1. **Log-only preprocessing experiment.** After engineering canonical features,
   apply log1p to nonnegative observed fwd_bytes, bwd_bytes, flow_bytes_per_sec,
   total_bytes, bytes_per_packet and fwd_bwd_byte_ratio. Then fit mean imputation
   and streaming mean/variance on real training rows only. Leave other predictors,
   missing indicators, model, seed, row weights and splits fixed. Fit a new model
   and preprocessor in a fresh directory; old weights cannot consume new scaling.
   This directly addresses the measured rate-variance domination by 230 rows.
   It does not resolve HIKARI's measurement-label ambiguity.

2. **Counter-reliability experiment, separately.** Check sequence-inferred payload
   counters against recorded directional IP-byte totals and packet counts in the
   original ToN CSVs. A declared conservative captured-volume policy can mark
   inconsistent byte measurements missing and invalidate their dependent rates
   and ratios while retaining every row. Verify matching provenance and align
   the rule across all partitions. Do not blindly replace payload bytes with IP
   bytes: these have different definitions, including headers and inference.

3. **One MLP optimization ablation.** With a fixed input/preprocessor contract,
   change only AdamW learning rate from 0.001 to 0.0003 and train from scratch.
   Keep architecture, clipping, seed, weights, row order and stopping fixed.
   The current constant LR is confirmed; improved performance is not.

4. **One boosted-tree comparator.** Try CPU XGBoost histogram training with an
   external-memory iterator, depthwise growth, depth 6, max_bin 128, eta 0.05,
   and a declared ceiling around 300 rounds plus validation early stopping.
   Keep the same predictors and row weights. Pilot actual memory/disk use first:
   external feature caching does not remove resident labels/internal structures.
   Full float32 features alone would require about 9.14 GB in memory.

5. **Autoencoder-specific tolerance.** If novelty training is extended, test
   min_delta=0.000001 or a declared relative MSE tolerance rather than reusing
   the classifier's 0.0001 scale. Measure unknown-attack coverage and benign
   unknown flags; lower MSE alone is not a binary-detector accuracy gain.

If logged moments remain distorted, median/IQR scaling is another declared
training-only comparison. Computing its statistics needs a bounded quantile
method or documented training-only fitting sample, not an in-memory 35M-row fit.
This does not require a cap on classifier training rows.

## Already measured: threshold tradeoff

With unchanged MLP weights, the current operating point gives 92.78% ordinary
test accuracy, 88.55% recall and 0.842% FPR. A validation-F1 cutoff gives 97.88%
accuracy, 99.00% recall and 3.796% FPR. It also reduces unseen accuracy from
82.44% to 76.18% and raises unseen FPR from 2.50% to 12.04%. This is an operating
point option if the objective changes, not an improvement at the original budget.

## Already tested: simple frozen-score fusion

Empirical benign-validation-CDF blends with AE weights 0, .25, .5, .75, 1 produce
validation macro recalls 52.2442%, 40.0370%, 35.7871%, 35.8048%, 24.0723% at the
same 1% pooled benign-FPR budget. Validation chose no AE contribution before
holdout evaluation. This particular fusion should not replace the binary model.
See [full fixed-score experiment](frozen_scores/REPORT.md).

## Comparison rules

Select candidates on validation only using the same 1% benign FPR procedure and
macro dataset recall. Report per-source recall/FPR, pooled metrics and held-out
CIC2018 separately. Keep all original evaluation rows, including ambiguous HIKARI
measurements. Compare only the validation-selected candidate on test/unseen;
repeated selection using those sets would turn them into development data.

Do not claim source-specific diagnostic thresholds are a general live-network
solution. More epochs, bigger networks, batch-order changes and additional
datasets have not been demonstrated to fix the measured failure modes.

## Primary documentation

- [Outliers and scaling](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_all_scaling.html)
- [RobustScaler training statistics](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html)
- [XGBoost external memory](https://xgboost.readthedocs.io/en/stable/tutorials/external_memory.html)
- [Zeek payload versus IP counters](https://docs.zeek.org/en/lts/scripts/base/protocols/conn/main.zeek.html)
