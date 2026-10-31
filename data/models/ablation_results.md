# LightGBM base model results

| Run | Features | val F1 | test F1 | unseen F1 | unseen AUC |
|---|---|---|---|---|---|
| Baseline | 60 | 0.991 | 0.993 | 0.628 | 0.861 |
| No ports, no missing indicators | 28 | 0.988 | 0.988 | 0.613 | 0.761 |

Removing ports and missing-indicators did not improve unseen_test. The weakness is cross-dataset distribution shift, not these shortcut features.
Weak on unseen: CIC-2018 Infiltration (recall ~10%), CIC-2017 DDoS (~63%), HIKARI (13-17%).

## Additional experiments

| Run | Features | val F1 | test F1 | unseen F1 | unseen AUC | Note |
|---|---|---|---|---|---|---|
| LightGBM (28 features) | 28 | 0.9878 | 0.9876 | 0.6131 | 0.760 | same sample as below |
| XGBoost | 28 | 0.9878 | 0.9876 | 0.6113 | 0.792 | no gain over LightGBM |
| Random Forest | 28 | 0.9861 | 0.9863 | 0.6152 | 0.837 | no gain; best unseen AUC |
| Per-dataset normalization (LightGBM) | 28 | 0.9265 | 0.9573 | 0.4018 | 0.835 | rejected |

Model choice makes no real difference: the bottleneck is cross-dataset distribution shift, not the classifier.
Per-dataset z-score normalization was rejected: it lowered unseen F1 from 0.63 to 0.40, likely because attack-heavy sources (LITNET, ToN) lose their attack signal when normalized within the source.
