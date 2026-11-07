# LightGBM base model results

Two LightGBM runs compare a 60-feature baseline with a 28-feature variant on validation,
test, and unseen-test data.

## Base model

| Run | Features | val F1 | test F1 | unseen F1 | unseen AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 60 | 0.991 | 0.993 | 0.628 | 0.861 |
| No ports, no missing indicators | 28 | 0.988 | 0.988 | 0.613 | 0.761 |

Removing ports and missing indicators did not improve unseen_test. The weakness is
cross-dataset distribution shift, not these shortcut features. Unseen recall is weak for
CIC-2018 Infiltration (recall ~10%), CIC-2017 DDoS (~63%), and HIKARI (13-17%).

## Additional experiments

| Run | Features | val F1 | test F1 | unseen F1 | unseen AUC | Note |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| LightGBM (28 features) | 28 | 0.9878 | 0.9876 | 0.6131 | 0.760 | Same sample as below |
| XGBoost | 28 | 0.9878 | 0.9876 | 0.6113 | 0.792 | No gain over LightGBM |
| Random Forest | 28 | 0.9861 | 0.9863 | 0.6152 | 0.837 | No gain; best unseen AUC |
| Per-dataset normalization (LightGBM) | 28 | 0.9265 | 0.9573 | 0.4018 | 0.835 | Rejected |

Model choice makes no real difference: the bottleneck is cross-dataset distribution
shift, not the classifier. Per-dataset z-score normalization was rejected because it
lowered unseen F1 from 0.63 to 0.40, likely because attack-heavy sources (LITNET, ToN)
lose their attack signal when normalized within the source.

## Threshold tuning (validation-chosen)

| Threshold | Source | unseen recall | unseen F1 |
| --- | --- | ---: | ---: |
| 0.45 | best F1 on validation | 0.551 | 0.612 |
| 0.50 | default | 0.551 | 0.613 |
| 0.80 | validation FPR <= 2% | 0.418 | 0.539 |

Threshold tuning does not help on unseen_test: recall stays about 0.55 for any threshold
from 0.05 to 0.65, so unseen attacks receive low scores and are not recovered by lowering
the threshold.
