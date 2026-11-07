# Frozen MLP/AE score fusion feasibility

Research score diagnostic only. Existing inference, novelty flags, weights, data and
exported thresholds are unchanged.

The predeclared alpha grid was 0, 0.25, 0.5, 0.75, 1. Both empirical CDFs use benign
validation rows only. Validation selects alpha and threshold at the existing pooled
benign false-positive budget of at most 1%. Dataset IDs are used only to
calculate/report macro recall. Selection was written before test or unseen-test scores
were opened.

| Alpha | Validation macro attack recall | Validation benign FPR |
| --- | ---: | ---: |
| 0 | 52.2442% | 0.9999% |
| 0.25 | 40.0370% | 1.0000% |
| 0.5 | 35.7871% | 1.0000% |
| 0.75 | 35.8048% | 1.0000% |
| 1 | 24.0723% | 1.0000% |

Selected alpha: 0; threshold: `0.99000076556450778`. The raw baseline validation macro
recall is 52.2442%; selected delta is -0.0001 percentage points.

| Split | Score | Accuracy | Attack recall | Benign FPR | Macro dataset recall |
| --- | --- | ---: | ---: | ---: | ---: |
| test | raw_baseline | 92.7830% | 88.5515% | 0.8424% | 53.2291% |
| test | selected_fusion | 92.7830% | 88.5514% | 0.8424% | 53.2291% |
| unseen_test | raw_baseline | 82.4371% | 28.9537% | 2.5024% | 40.5731% |
| unseen_test | selected_fusion | 82.4371% | 28.9537% | 2.5024% | 40.5731% |

No tested positive AE weight improves validation macro recall at the same
false-positive budget. Validation chooses the MLP alone; this grid provides no evidence
to adopt the tested novelty-score fusion.

## Limits

This reuses validation previously used for model checkpoint selection and threshold
calibration, so any candidate gain would be exploratory. It is not an independently
replicated gain or a new generalization claim.

Empirical CDFs are step functions: values above the largest benign validation
observation all become 1, and intervals between observed benign values tie. This can
lose high-tail ordering and means alpha=0 can differ slightly from the raw-logit
baseline. Tail counts are retained in `results.json`. There is no extrapolated tail
model or held-out tuning in this diagnostic.

Novelty flags are not promoted to malicious labels. Any score-fusion result would need
independent validation before changing production decisions.

## Reproduce

From the repository root:

```powershell
& 'C:\Users\Sufyan_Ali\anaconda3\python.exe' 'model/neural/output/audit/improvement_options/frozen_scores/fusion_audit.py'
```
