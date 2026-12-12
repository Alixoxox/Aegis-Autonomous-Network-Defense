# Aegis Benchmark v2

Frozen benchmark for `data/data_repair_v5`. The champion artifact was evaluated without retraining and without changing any training split or model artifact.

- Benchmark: `benchmark_v2`
- Manifest content hash: `b91b9b9898d3da7818b583dd36f213de541816085fe7ef4de7b853d1caf2901d`
- Decision policy hash: `cc96b747c5522b6e4163331118635e23016825f71cd66e379cad355b54279f3f`
- Adapter: `xgboost_champion`
- Operating policy: `external_frozen`
- Threshold: `0.3836305588483811`
- Guardrail: frozen behavioral guardrail
- Test policy: read once per manifest hash and adapter; `test_access.json` records each read

## Split roles

| Split | Rows | Scoring | Evaluation mode |
| --- | ---: | --- | --- |
| train | 25,738,740 | No | development |
| selection | 3,855,369 | No | development |
| calibration | 2,853,150 | No | development |
| test | 2,858,816 | Yes | supervised unseen capture |
| diagnostic | 3,683,624 | No | open-set unseen family |
| external_test | 49,515 | No | external author labels |

Test attack mass is 462,765. CIC17 Friday PortScan plus DDoS is 286,957, or 62.0% of test attacks.

## Hard leakage gate

Exact full-row hash coverage: all 66 benchmark feature columns plus timestamp. All 15 split pairs have **0** exact overlap.

Gate: **pass**.

Additional v2 audits:

- Source overlap: the 14 sources shared by train and test are observation-grouped sources (HIKARI, UNSW, BCCC, and enterprise feeds). 783,927 test rows come from these shared sources but are observation-disjoint, not capture-disjoint. No capture-level source-overlap warning was raised.
- Capture map: `reports/benchmark_v2/capture_map.json` records 63 sources and their grouping.
- Within-split label conflicts on the exact 66-feature vector:

| Split | Conflicting groups | Rows affected | Attack rows affected | Row rate |
| --- | ---: | ---: | ---: | ---: |
| train | 789 | 38,268 | 6,033 | 0.149% |
| selection | 678 | 2,596 | 1,763 | 0.067% |
| calibration | 661 | 2,424 | 1,687 | 0.085% |
| test | 161 | 15,273 | 218 | 0.534% |
| diagnostic | 82 | 3,055 | 338 | 0.083% |
| external_test | 0 | 0 | 0 | 0% |

Near-duplicate disclosure using the 21 champion features:

- Test rows with a matching 21-feature vector in train: 361,875 (12.66%).
- Unique test vectors matching train: 82,844.
- Largest source: CIC18 Friday-23-02, 325,499 rows.
- Matched test rows are 358,128 benign and 3,747 attack.
- This is feature-space collision at low dimension, not exact row leakage.

## Champion results

| Split | Rows | Precision | Recall | F1 | FPR | AUROC | AUPRC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test | 2,858,816 | 86.35% | 84.51% | 85.42% | 2.58% | 0.9747 | 0.8547 |
| test deduped | 2,842,100 | 86.80% | 84.50% | 85.64% | 2.50% | 0.9752 | 0.8580 |
| test train-disjoint | 2,483,217 | 88.90% | 84.38% | 86.59% | 2.38% | 0.9781 | 0.8852 |
| diagnostic | 3,683,624 | 98.21% | 92.55% | 95.29% | 10.79% | 0.9540 | 0.9916 |
| diagnostic deduped | 3,567,087 | 98.20% | 93.18% | 95.63% | 12.01% | 0.9533 | 0.9921 |
| external, author labels | 49,515 | 32.74% | 10.00% | 15.32% | 62.28% | 0.1730 | 0.5791 |
| external, corrected view | 49,515 | 99.31% | 23.61% | 38.16% | 4.67% | 0.7929 | 0.9821 |

`test train-disjoint` removes 375,599 test rows (13.1%) whose adapter model-feature vector also appears in train, selection, or calibration. It is a cleaner diagnostic view, not a replacement for a fresh holdout.

## Pooled versus per-source result

Pooled test F1 is 85.42%, but macro F1 across test sources is 67.10% and the worst source is CIC18 Friday-23-02 at 4.61% F1. Pooled metrics are dominated by CIC17 PortScan and DDoS.

| Test source | Attacks | Recall | FPR | AUROC | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIC17 Friday PortScan | 158,930 | 95.9% | 4.2% | 0.965 | 96.3% |
| CIC17 Friday DDoS | 128,027 | 81.0% | 4.6% | 0.982 | 87.8% |
| UWF Sum25-2 | 46,580 | 37.3% | 7.2% | 0.420 | 51.6% |
| BCCC Cloud DDoS | 34,180 | 97.3% | 15.8% | 0.983 | 91.3% |
| UWF Sum25-1 | 28,994 | 79.1% | 2.4% | 0.946 | 87.2% |
| Splunk Suricata | 18,665 | 99.7% | 0.0% | — | 99.9% |
| Enterprise malware | 15,164 | 98.9% | 0.0% | — | 99.5% |
| UNSW-NB15 | 13,675 | 99.8% | 2.1% | 0.996 | 72.0% |
| Splunk BOTSv1 | 4,997 | 98.5% | 5.9% | 0.998 | 96.3% |
| Fortinet | 4,554 | 100.0% | 0.1% | 1.000 | 100.0% |
| DAPT pvt Thursday | 2,314 | 26.1% | 1.1% | 0.887 | 41.1% |
| CIC17 Thursday WebAttacks | 2,180 | 14.6% | 2.9% | 0.909 | 8.7% |
| CIC18 Friday-23-02 | 566 | 66.4% | 1.5% | 0.914 | 4.6% |

The diagnostic is development-exposed tiny-family evidence: its worst family is CIC17 afternoon infiltration at 0% F1 (36 attack rows). The 92.55% diagnostic recall is therefore not a broad zero-day claim.

## External labels

PDMFC author labels invert attacker IP `192.168.61.51`: attacker flows are labeled benign and some benign web flows are labeled attack. The raw external row must not be used for model-quality ranking.

The harness corrected view marks that attacker IP as attack. It reaches 99.31% precision and 4.67% FPR, but only 23.61% recall because the author-labelled attack block still contains ambiguous benign web traffic. The older documented 97.95% precision / 4.67% FPR / 0.7005 AUROC result is not reproduced exactly by this corrected view. External data remains non-scoring.

## Interpretation

- The 39.2% to 84.5% test-recall jump was a threshold-policy change plus the behavioral guardrail, not retraining. The stored evaluation used `optimal_flow_balanced` at 1.2306; the champion uses `macro_median_5pct_fpr` at 0.3836. Test AUROC is unchanged at 0.9747.
- The real data repair raised the old-model test AUROC from 0.7868 to 0.9828 and PDMFC from 0.2911 to 0.8968. That gain came from byte-counter-free universal features, true-missingness handling, NZ-ToN filtering, quarantine of mixed-label captures, removal of numeric clipping, and leak-free split construction.
- Exact row leakage is zero. Evaluation optimism remains: 12.66% test near-duplicate feature overlap, within-split label conflicts, observation-grouped rather than capture-grouped sources, formerly unseen captures now in test, and guardrail cutoffs informed by earlier test miss autopsies.
- A fresh capture-disjoint holdout is still required before claiming broad zero-day generalization.

## Artifacts

- `reports/benchmark_v2/benchmark_manifest.json`
- `reports/benchmark_v2/overlap_audit.json`
- `reports/benchmark_v2/capture_map.json`
- `reports/benchmark_v2/champion_evaluation.json`
- `reports/benchmark_v2/test_access.json`
- `docs/evaluation-benchmark-protocol.md`
