# Neural generalization results

Per-seed generalization diagnostics with XGBoost feature-gain context. Wilson intervals are
descriptive per-flow binomial intervals; correlated flows can make them optimistic. Seeds share
evaluation data and are not pooled. Previously exposed unseen captures are diagnostics. Optional
score diagnostics supply exact source AUROC/AP only within the configured memory guard; one-class
ranking is unavailable.

## Run status

| Item | Value |
| --- | --- |
| Requested experiment | `raw+scapy+aug` |
| Missing seeds | [42, 43, 44] |
| Incomplete seeds | [] |

No completed matching runs were found.

## Across-seed variation

| Protocol | Architecture | Data signature | Split | Group | Value | Seeds | Recall mean [min, max]; SD | FPR mean [min, max]; SD |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: |

## XGBoost feature gain

Training split gain is descriptive; correlated features and source shortcuts require controlled
ablations.

| Group | Total gain | Share |
| --- | ---: | ---: |
| ports | 77784742.0000 | 0.1821 |
| missingness | 62248964.9585 | 0.1457 |
| other | 287207168.3340 | 0.6722 |
