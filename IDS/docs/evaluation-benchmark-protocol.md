# Evaluation and Benchmark Protocol

## Benchmark identity

The current benchmark is `benchmark_v2` for `data/data_repair_v5`. A model result is comparable only within the same benchmark version and content hash.

Any change to split membership, feature schema, preprocessing, threshold policy, guardrail policy, label policy, or dataset policy requires a new benchmark version or a new manifest content hash. The manifest records these decisions and a SHA-256 content hash.

## Split roles and evaluation modes

| Split | Role | Scoring | Evaluation mode |
| --- | --- | --- | --- |
| `train` | fit | No | development |
| `selection` | checkpoint selection | No | development |
| `calibration` | threshold calibration | No | development |
| `test` | final test, single read | Yes | supervised unseen capture |
| `diagnostic` | family-disjoint late-ToN evidence | No | open-set unseen family |
| `external_test` | external author labels | No | external |

`test` is read once per manifest content hash and adapter. The harness writes `test_access.json`; rereading requires an explicit `allow_reread` flag and is only for reporting, never for selection.

`diagnostic` is development-exposed and is mostly late ToN days plus a small CIC17 infiltration component. It is not a fresh broad zero-day holdout.

`external_test` is non-scoring because PDMFC author labels contain a known inversion for attacker IP `192.168.61.51`. The harness also produces a corrected external view for transparency, still without using it for selection.

## Model adapter contract

The harness owns split resolution, preprocessing, checkpoint selection, threshold selection, guardrail application, and metrics. Architectures provide only an adapter:

```python
class ModelAdapter(Protocol):
    name: str
    def metadata(self) -> dict: ...
    def fit(self, train_path, *, seed: int = 42) -> dict: ...
    def score(self, frame) -> numpy.ndarray: ...
    def predict(self, frame) -> pandas.DataFrame: ...
```

`score` must return one finite attack score per row. `predict` is retained for compatibility and must include `attack_score`. Frozen models may implement `fit` as a no-op that raises.

The harness applies the declared decision policy after scoring. Adapters must not apply their own threshold or guardrail when used with the harness.

## Decision policy

The decision policy is part of the manifest and has its own `policy_sha256`:

- Threshold value and policy name.
- Behavioral guardrail configuration.
- Post-processing mode.
- Checkpoint-selection rule: selection split only.
- Calibration rule: calibration split only, frozen before test.
- Provenance notes for development-exposed guardrail cutoffs.

For the current champion the policy is `external_frozen` with threshold `0.3836305588483811` and the frozen behavioral guardrail. The harness applies it centrally so every architecture is compared under the same decision policy.

## Leakage taxonomy

Hard gate: exact full-row overlap across every split pair must be zero. The full-row hash covers all benchmark feature columns plus timestamp. A failed gate blocks release.

Reported risks are not hard gates but must be disclosed:

- Near-duplicate feature-space overlap on the adapter model features.
- Within-split label conflicts: identical feature vectors carrying both labels.
- Source overlap for observation-grouped sources, which are not capture-disjoint.
- Development-exposed captures and test-informed guardrail cutoffs.
- External label inversion.

The capture map records whether each source is capture-file/day grouped, calendar-day grouped, or observation grouped. `source_dataset` is a capture proxy only for file/day sources.

## Operating-point rules

- Threshold selection uses `calibration` only.
- `external_frozen` reuses a previously frozen threshold unchanged.
- `calibration_macro_median_fpr` is the default for new architectures; it computes per-source benign-FPR thresholds and takes the median.
- `calibration_calibrated_fpr` uses pooled benign FPR.
- `calibration_optimal_flow_balanced` maximizes F1 subject to an FPR cap and is calibration-only.
- Test is never used for threshold, checkpoint, early stopping, feature, architecture, or guardrail selection.

## Reporting standard

Every benchmark report includes:

- AUROC, AUPRC, and low-FPR metrics: recall at 0.1/1/5% FPR, FPR at 90/95% recall, and partial AUC at 1% FPR.
- Precision, recall, F1, FPR, and alert rate at the frozen operating point.
- Per-source, per-capture, per-family, and per-category thresholded metrics where metadata exists.
- Macro, median, and worst-group summaries.
- Bootstrap confidence intervals grouped by source or capture.
- `deduped`, `test_train_disjoint`, and dataset composition.
- Explicit notes for diagnostic and external limitations.

Pooled metrics alone are not acceptable when one capture dominates the attack mass. In `benchmark_v2`, CIC17 Friday PortScan plus DDoS is 62.0% of test attacks, so per-source results are mandatory.

## Commands

Run from `IDS/`. These commands describe the historical `benchmark_v2` layout. Choose a fresh output directory for a new comparison and supply the local experiment directory containing the expected split files.

```powershell
python -m models.evaluation.cli build-manifest --experiment-dir data/data_repair_v5 --output reports/benchmark_v2/benchmark_manifest.json --model-contract models/champion/contract.json --threshold-policy external_frozen --benchmark-version benchmark_v2
python -m models.evaluation.cli audit-overlap --experiment-dir data/data_repair_v5 --model-contract models/champion/contract.json --output reports/benchmark_v2/overlap_audit.json
python -m models.evaluation.cli capture-map --experiment-dir data/data_repair_v5 --output reports/benchmark_v2/capture_map.json
python -m models.evaluation.cli evaluate --manifest reports/benchmark_v2/benchmark_manifest.json --adapter champion --output reports/benchmark_v2/champion_evaluation.json --splits test diagnostic external_test --allow-reread
```

## CI gates

- Manifest validation passes, including policy hash and content hash.
- Exact full-row overlap is zero for all split pairs.
- Test is marked `final_test_read_once` and is not a development split.
- Threshold policy is declared, and a frozen threshold is present for `external_frozen`.
- Every split declares a scoring flag and evaluation mode.
- Capture map is present and warns on capture-level source overlap.
- Metrics tests pass for precision, recall, F1, FPR, AUROC, AUPRC, low-FPR metrics, and grouped bootstrap.
