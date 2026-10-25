# LightGBM base model results

| Run | Features | val F1 | test F1 | unseen F1 | unseen AUC |
|---|---|---|---|---|---|
| Baseline | 60 | 0.991 | 0.993 | 0.628 | 0.861 |
| No ports, no missing indicators | 28 | 0.988 | 0.988 | 0.613 | 0.761 |

Removing ports and missing-indicators did not improve unseen_test. The weakness is cross-dataset distribution shift, not these shortcut features.
Weak on unseen: CIC-2018 Infiltration (recall ~10%), CIC-2017 DDoS (~63%), HIKARI (13-17%).
