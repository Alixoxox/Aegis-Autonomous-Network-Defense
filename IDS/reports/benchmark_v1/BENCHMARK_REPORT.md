# Aegis Benchmark v1

Frozen benchmark for `data_repair_v5`. The champion artifact was evaluated without retraining.

## Frozen configuration

- Benchmark: `benchmark_v1`
- Experiment: `data/data_repair_v5`
- Adapter: `xgboost_champion`
- Decision mode: frozen adapter alert (threshold plus behavioral guardrail)
- Primary threshold: `0.3836305588483811`
- Test read policy: single read, after threshold and guardrail freeze
- Test rows: 2,858,816
- Test attack mass: 462,765; CIC17 Friday PortScan plus DDoS is 286,957 (62.0%)

## Hard leakage gate

Exact full-row hash coverage: all 66 benchmark feature columns plus timestamp.

| Split pair | Exact overlap |
| --- | ---: |
| train:selection | 0 |
| train:calibration | 0 |
| train:test | 0 |
| train:diagnostic | 0 |
| train:external_test | 0 |
| selection:calibration | 0 |
| selection:test | 0 |
| selection:diagnostic | 0 |
| calibration:test | 0 |
| calibration:diagnostic | 0 |
| test:diagnostic | 0 |
| test:external_test | 0 |

Gate: **pass**. No exact row-identity leakage was found.

Near-duplicate disclosure using the 21 champion features:

- Test rows with a matching 21-feature vector in train: 361,875 (12.66%).
- Unique test vectors matching train: 82,844.
- Largest source: CIC18 Friday-23-02, 325,499 rows.
- Labels agree for 358,128 rows and disagree for 3,747 rows.
- This is feature-space collision, not exact row leakage.

## Champion results

| Split | Rows | Precision | Recall | F1 | FPR | AUROC | AUPRC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test | 2,858,816 | 86.35% | 84.51% | 85.42% | 2.58% | 0.9747 | 0.8547 |
| test deduped | 2,842,100 | 86.80% | 84.50% | 85.64% | 2.50% | 0.9752 | 0.8580 |
| diagnostic | 3,683,624 | 98.21% | 92.55% | 95.29% | 10.79% | 0.9540 | 0.9916 |
| external_test, author labels | 49,515 | 32.74% | 10.00% | 15.32% | 62.28% | 0.1730 | 0.5791 |

The diagnostic is development-exposed and is mostly late ToN days plus 36 CIC17 infiltration attacks. It is not a fresh broad zero-day holdout.

The external PDMFC author labels invert the attacker IP `192.168.61.51`. The documented corrected clean-background result is 97.95% precision, 4.67% FPR, and 0.7005 AUROC. The raw author-label row above must not be used as a model-quality claim.

## Pooled versus per-source result

Pooled test F1 is 85.42%, but macro F1 across sources is 67.10%. The pooled result is dominated by CIC17 PortScan and DDoS.

| Test source | Attacks | Recall | FPR | AUROC |
| --- | ---: | ---: | ---: | ---: |
| CIC17 Friday PortScan | 158,930 | 95.9% | 4.2% | 0.959 |
| CIC17 Friday DDoS | 128,027 | 81.0% | 4.6% | 0.882 |
| UWF Sum25-2 | 46,580 | 37.3% | 7.2% | 0.651 |
| BCCC Cloud DDoS | 34,180 | 97.3% | 15.8% | 0.907 |
| UWF Sum25-1 | 28,994 | 79.1% | 2.4% | 0.884 |
| UNSW-NB15 | 13,675 | 99.8% | 2.1% | 0.989 |
| DAPT pvt Thursday | 2,314 | 26.1% | 1.1% | 0.625 |
| CIC17 Thursday WebAttacks | 2,180 | 14.6% | 2.9% | 0.559 |

## Interpretation

- The 39.2% to 84.5% test-recall jump was a threshold-policy change, not retraining. The stored evaluation used `optimal_flow_balanced` at 1.2306; the champion uses `macro_median_5pct_fpr` at 0.3836 plus the guardrail. AUROC is unchanged.
- The real data repair raised old-model test AUROC from 0.7868 to 0.9828 and PDMFC AUROC from 0.2911 to 0.8968. That gain came from byte-counter-free universal features, true-missingness handling, NZ-ToN filtering, quarantine of mixed-label captures, removal of numeric clipping, and leak-free split construction.
- Exact row leakage is zero, but evaluation optimism remains: 12.66% test near-duplicate feature overlap, test includes formerly unseen captures, diagnostic composition changed, and guardrail cutoffs were informed by earlier test miss autopsies.
- A fresh capture-disjoint holdout is still required before claiming broad zero-day generalization.

## Artifacts

- `reports/benchmark_v1/benchmark_manifest.json`
- `reports/benchmark_v1/overlap_audit.json`
- `reports/benchmark_v1/champion_evaluation.json`
- `docs/evaluation-benchmark-protocol.md`
