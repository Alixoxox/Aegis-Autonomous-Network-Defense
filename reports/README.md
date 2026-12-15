# Aegis Model Statistics Ledger

Complete measured statistics for every Aegis model family on the frozen `data_repair_v5` benchmark. Every number in this file comes from a recorded evaluation artifact; the unverified/legacy claims are listed separately in [Unverified claims](#unverified-claims-do-not-cite) and must not be cited as results.

Corresponding raw artifacts:

- `results/metrics/{xgboost,neural}/**/*.json` and `results/comparison.csv` (local GPU workspace `D:\vscode\Aegis_december\Aegis-Autonomous-Network-Defense`, not tracked in this branch).
- `reports/benchmark_v2/` (champion benchmark, tracked).
- `reports/benchmark_v1/` (previous champion benchmark, tracked).
- Trained bundles: `results/trained_models/**`, frozen package `deliverables/Aegis_Frozen_Models_2026-12-13/`.

---

## 1. Benchmark

### 1.1 Splits

| Split | Rows | Attack rows | Prevalence | Role |
| :--- | ---: | ---: | ---: | :--- |
| train | 25,738,740 | - | - | Development only |
| selection | 3,855,369 | 2,419,544 | 62.76% | Threshold/checkpoint selection |
| calibration | 2,853,150 | 2,395,062 | 83.94% | Secondary operating point |
| test | 2,858,816 | 462,765 | 16.19% | In-distribution test |
| diagnostic | 3,683,624 | 3,185,647 | 86.48% | Unseen-family diagnostic (development-exposed) |
| external_test | 49,515 | 37,228 | 75.19% | PDMFC enterprise, author labels (inverted; non-scoring) |

66 model features: 30 scaled numeric, 30 true-missing indicators, 6 protocol one-hots. Numeric clip `10.0`.

### 1.2 Operating policies

| Family | Primary policy | Threshold source | Secondary policy |
| :--- | :--- | :--- | :--- |
| XGBoost matrix | `optimal_flow_balanced` | Exported champion bundle operating points | `calibrated_1pct_fpr` |
| Neural (AE, residual MLP, transformer) | `selection_global_fpr_1pct` | 99th percentile of benign selection scores (1% selection FPR) | `calibration_f1_max` |
| Champion (benchmark v2) | `external_frozen` `0.38363056` + behavioural guardrail | Frozen contract | - |

Primary columns in the tables below are not directly comparable across families because the thresholds differ. AUROC is threshold-free and is the only column safe to compare row-to-row.

### 1.3 Caveats that apply to every table

- External PDMFC author labels invert attacker IP `192.168.61.51` (attack labelled benign). Raw external F1 is not a quality ranking; the corrected attacker-IP view is reported for the champion.
- Test has been scored repeatedly and is not a fresh holdout. `test_access.json` records 4 reads.
- 12.66% of test rows have a matching 21-feature vector in train (observation-grouped sources, not exact-row leakage). Exact-row overlap is 0.
- The champion guardrail cutoffs were informed by earlier test-miss autopsies, so guardrail-inclusive recall is optimistic.
- Neural runs were budgeted: 2,000,000 rows/epoch for up to 5 epochs, seed 42.

---

## 2. Leaderboard (best variant per family, primary policy)

| Rank | Model | Variant | Test F1 | Test FPR | Test AUROC | Diagnostic F1 | External F1 |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | XGBoost (behavioural 21) | raw+scapy | 57.41% | 0.79% | 0.9740 | 93.01% | 1.25% |
| 2 | Autoencoder (66-feat) | raw+scapy | 38.55% | 2.37% | 0.8481 | 3.39% | 0.02% |
| 3 | Residual MLP (66-feat) | raw | 31.13% | 0.56% | 0.6734 | 56.17% | 0.54% |
| 4 | Transformer (66-feat) | raw+scapy | 20.10% | 0.0005% | 0.7821 | 37.54% | 0.00% |

The neural families are clearly below the tree model on in-distribution F1/AUROC; the autoencoder is the strongest neural model on test F1 but nearly useless as a standalone zero-day detector on the diagnostic split.

---

## 3. XGBoost matrix (behavioural-21 contract)

Primary `optimal_flow_balanced`; secondary `calibrated_1pct_fpr`. These metrics do **not** include the behavioural guardrail.

| Variant | Threshold | Test Precision | Test Recall | Test F1 | Test FPR | Test AUROC | Diagnostic F1 | External F1 | Secondary test F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw+scapy | 1.206652 | 91.11% | 41.91% | 57.41% | 0.79% | 0.9740 | 93.01% | 1.25% | 14.79% |
| raw+scapy+aug | 1.343798 | 90.31% | 40.79% | 56.20% | 0.85% | 0.9744 | 92.37% | 2.10% | 6.07% |
| raw (champion, normalized) | 1.230568 | 90.43% | 39.21% | 54.70% | 0.80% | 0.9747 | 90.78% | 0.56% | 15.88% |
| raw+aug | 1.428896 | 90.36% | 38.49% | 53.99% | 0.79% | 0.9776 | 90.88% | 1.64% | 7.96% |

Selection F1 at the 1% FPR budget: raw+scapy 71.17%, raw+scapy+aug 70.59%, raw 71.16%, raw+aug 70.49%. Selecting rounds and thresholds is source-macro, so pooled selection F1 looks lower than pooled test F1.

The `raw+scapy` variants use the committed 30,768-row Scapy supplement: `data/variants/supplements/scapy_features.parquet` (15,384 benign / 15,384 attack, 66 features) generated from `data/variants/scapy_supplement/synthetic.parquet` (seed 42, manifest and state alongside).

Standalone `raw+scapy` bundle: `models/xgboost_final/bundle/` (`classifier.ubj` = `raw_scapy/best.ubj`, 66-feature contract, booster consumes the 21-feature subset, threshold `1.206652`, guardrail enabled). Evaluated 2026-12-14:

| Split | Precision | Recall | F1 | FPR | AUROC | Enterprise non-attacker FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| test | 89.67% | 83.30% | 86.36% | 1.85% | 0.9740 | - |
| diagnostic | 98.89% | 88.01% | 93.13% | 6.33% | 0.9494 | - |
| external | 70.83% | 50.87% | 59.21% | 63.47% | 0.5168 | 3.23% |

These are guardrail-inclusive and match the hybrid `classifier_only` confusion matrices exactly. Keep the 66-feature contract: scoring the same booster with a 21-feature-only contract drops true-missing indicators and collapses diagnostic F1 to 49.24% (recall 32.92%).

---

## 4. Autoencoder matrix (66-feature universal contract)

Primary `selection_global_fpr_1pct`; secondary `calibration_f1_max` (threshold is far lower and trades massive FPR for recall). `raw+aug` is byte-identical to `raw` because augmentation is attack-only and the AE trains on benign rows only.

| Variant | Threshold | Test Precision | Test Recall | Test F1 | Test FPR | Test AUROC | Diagnostic F1 | External F1 | Secondary test F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw+scapy | 0.049171 | 68.63% | 26.80% | 38.55% | 2.37% | 0.8481 | 3.39% | 0.02% | 41.65% |
| raw | 0.055661 | 68.23% | 23.92% | 35.42% | 2.15% | 0.8484 | 2.45% | 0.01% | 44.14% |
| raw+aug | 0.055661 | 68.23% | 23.92% | 35.42% | 2.15% | 0.8484 | 2.45% | 0.01% | 44.14% |
| raw+scapy+aug | 0.053569 | 71.46% | 22.72% | 34.48% | 1.75% | 0.8659 | 2.28% | 0.02% | 38.27% |

Zero-day diagnostic recall collapses to 1.73% (`raw+scapy`) at a 1% FPR budget; the secondary policy raises diagnostic F1 but pushes test FPR toward 50%. The autoencoder is not a viable standalone zero-day detector on this benchmark. Enterprise non-attacker FPR: 5.51% (`raw+scapy`).

Standalone autoencoder bundle (no classifier, `evaluation_head=novelty`): `models/neural/output/autoencoder_raw_scapy/`. It loads with `classifier=None`, contains `novelty.pt`, the 66-feature contract and preprocessor, and was re-evaluated on 2026-12-14 to exactly the `raw+scapy` row above. Evaluate it with:

```powershell
python models/neural/evaluate.py `
  --detector-dir models/neural/output/autoencoder_raw_scapy --score-head novelty
```

---

## 5. Residual MLP matrix (66-feature universal contract)

Primary `selection_global_fpr_1pct`; secondary `calibration_f1_max`.

| Variant | Threshold | Test Precision | Test Recall | Test F1 | Test FPR | Test AUROC | Diagnostic F1 | External F1 | Secondary test F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | 0.447902 | 86.73% | 18.97% | 31.13% | 0.56% | 0.6734 | 56.17% | 0.54% | 43.78% |
| raw+scapy+aug | 1.679690 | 82.78% | 13.88% | 23.77% | 0.56% | 0.6790 | 36.26% | 0.53% | 42.29% |
| raw+aug | 0.715550 | 83.22% | 13.62% | 23.40% | 0.53% | 0.6836 | 49.57% | 0.53% | 43.57% |
| raw+scapy | 2.727136 | 97.13% | 7.03% | 13.12% | 0.04% | 0.8175 | 78.01% | 0.00% | 56.05% |

`raw+scapy` has the best AUROC and diagnostic F1 in the family but a threshold far above the other variants, so its test recall is tiny. This family is low-recall at the 1% FPR budget and is queued for retraining.

---

## 6. Transformer matrix (66-feature universal contract)

Primary `selection_global_fpr_1pct`; secondary `calibration_f1_max`. The transformer logits are uncalibrated and can be negative, so a negative threshold is valid, not a bug.

| Variant | Threshold | Test Precision | Test Recall | Test F1 | Test FPR | Test AUROC | Diagnostic F1 | External F1 | Secondary test F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw+scapy | 5.543231 | 99.98% | 11.18% | 20.10% | ~0% | 0.7821 | 37.54% | 0.00% | 34.25% |
| raw+scapy+aug | -2.401309 | 78.95% | 11.34% | 19.83% | 0.58% | 0.7775 | 38.00% | 0.00% | 58.26% |
| raw | 4.134083 | 99.98% | 9.73% | 17.73% | ~0% | 0.6278 | 35.00% | 0.00% | 29.50% |
| raw+aug | 5.220891 | 67.46% | 9.35% | 16.43% | 0.87% | 0.6562 | 9.65% | 0.00% | 29.98% |

The transformer is the weakest family on test AUROC except for its `raw+scapy` variant. `raw+scapy+aug` has the best neural secondary-policy F1 (58.26%) but at a test FPR of about 50%. Queued for retraining.

---

## 7. Champion (XGBoost behavioural-21, benchmark v2)

Frozen threshold `0.38363056`, behavioural guardrail enabled. This is the guardrail-inclusive production view; the `optimal_flow_balanced` 57.41% row in [section 3](#3-xgboost-matrix-behavioural-21-contract) is the same model without the guardrail.

| Split | Rows | Precision | Recall | F1 | FPR | AUROC | AUPRC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test | 2,858,816 | 86.35% | 84.51% | 85.42% | 2.58% | 0.9747 | 0.8547 |
| test deduped | 2,842,100 | 86.80% | 84.50% | 85.64% | 2.50% | 0.9752 | 0.8580 |
| test train-disjoint | 2,483,217 | 88.90% | 84.38% | 86.59% | 2.38% | 0.9781 | 0.8852 |
| diagnostic | 3,683,624 | 98.21% | 92.55% | 95.29% | 10.79% | 0.9540 | 0.9916 |
| diagnostic deduped | 3,567,087 | 98.20% | 93.18% | 95.63% | 12.01% | 0.9533 | 0.9921 |
| external, author labels | 49,515 | 32.74% | 10.00% | 15.32% | 62.28% | 0.1730 | 0.5791 |
| external, corrected attacking-IP view | 49,515 | 99.31% | 23.61% | 38.16% | 4.67% | 0.7929 | 0.9821 |

Pooled test F1 hides source weakness: macro F1 across test sources is 67.10% and the worst source, CIC18 Friday-23-02, is 4.61% F1. CIC17 PortScan + DDoS is 62.0% of test attacks.

| Test source | Attacks | Recall | FPR | AUROC | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CIC17 Friday PortScan | 158,930 | 95.9% | 4.2% | 0.965 | 96.3% |
| CIC17 Friday DDoS | 128,027 | 81.0% | 4.6% | 0.982 | 87.8% |
| UWF Sum25-2 | 46,580 | 37.3% | 7.2% | 0.420 | 51.6% |
| BCCC Cloud DDoS | 34,180 | 97.3% | 15.8% | 0.983 | 91.3% |
| UWF Sum25-1 | 28,994 | 79.1% | 2.4% | 0.946 | 87.2% |
| CIC18 Friday-23-02 | 566 | 66.4% | 1.5% | 0.914 | 4.6% |

Benchmark v1/v2 differ in per-source AUROC for an unexplained reason (e.g. CIC17 DDoS 0.882 → 0.982) while pooled AUROC and per-source recall/FPR are unchanged. Treat per-source AUROC with care until that is resolved.

---

## 8. Dual-head hybrid: XGBoost + autoencoder

Measured with `models/hybrid/engine.py` (`load_hybrid_detector` + `predict_hybrid`) over full test, diagnostic and external splits. Bundle geometry: behavioural-21 XGBoost head (threshold `1.206652`) + 66-feature autoencoder head (`raw+scapy`, threshold `0.049171`), guardrail enabled.

**Selected heads.** Both heads are the best variant in their family by primary-policy test F1: XGBoost `raw+scapy` (57.41% pre-guardrail, 93.01% diagnostic) and autoencoder `raw+scapy` (38.55%). The XGBoost alternates trade primary F1 for other axes: `raw+aug` has the highest test AUROC (0.9776) and `raw+scapy+aug` the best external F1 (2.10%), so neither replaces `raw+scapy` on the primary ranking.

**Engine verification (2026-12-14, this branch).** The verified bundle is committed at `models/hybrid/bundle/`. Its artifacts are byte-identical to the trained frozen checkpoints used in the matrix:

| Head | Bundle file | SHA-256 | Identical source |
| :--- | :--- | :--- | :--- |
| XGBoost `raw+scapy` | `classifier.ubj` (4,373,205 B) | `5663d6420a2ff955c3becb86d5f8c36cab8801331b61d2b931bb7c3eb7d89028` | `results/trained_models/xgboost/raw_scapy/best.ubj` |
| Autoencoder `raw+scapy` | `novelty.pt` (45,965 B) | `c170fdf72cd519620708a5f383eae40dca96bdbe1f06bd9bc1cd6e1890f6fd90` | `results/trained_models/neural/autoencoder/raw_scapy/novelty/best.pt` |

Loading the bundle through `load_hybrid_detector` confirms 66 contract features, the 21 tree features as an exact subset of the contract, `threshold=1.206652479171753`, `novelty_threshold=0.04917053878307343`, contract policy `classifier_only`, and the behavioural guardrail enabled. Streaming all 2,858,816 test rows through `predict_hybrid` reproduces the stored metrics exactly: classifier `TP/FP/FN = 385,462 / 44,427 / 77,303`, autoencoder `124,037 / 56,690 / 338,728`, both AUROCs, all four policy F1/FPR values, and all four tier counts. Diagnostic and external rows come from the original full run with the same bundle and engine (`hybrid_metrics.json`); the test split was re-run end-to-end for this verification.

Note: loading `preprocessor.joblib` emits a scikit-learn version warning (pickled with 1.7.2, loaded with 1.10.0). It does not affect these results because the engine scores the contract feature columns directly and never applies the preprocessor.

Policies:

- `classifier_only` — tree margin `>= 1.206652`, plus behavioural guardrail.
- `hybrid_full` — classifier OR autoencoder reconstruction error `>= 0.049171`.
- `hybrid_conservative` — classifier OR (`error >= 0.049171` AND tree margin `>= 0.0`).
- `autoencoder_only` — reconstruction error `>= 0.049171` (identical to section 4 `raw+scapy`).

| Split | Policy | Precision | Recall | F1 | FPR | AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| test | classifier_only | 89.67% | 83.30% | 86.36% | 1.85% | 0.9740 (tree) |
| test | hybrid_full | 80.65% | 89.94% | 85.04% | 4.17% | 0.9740 (tree) |
| test | hybrid_conservative | 89.57% | 83.44% | 86.40% | 1.88% | 0.9740 (tree) |
| test | autoencoder_only | 68.63% | 26.80% | 38.55% | 2.37% | 0.8481 (AE) |
| diagnostic | classifier_only | 98.89% | 88.01% | 93.13% | 6.33% | 0.9494 (tree) |
| diagnostic | hybrid_full | 98.49% | 88.12% | 93.02% | 8.66% | 0.9494 (tree) |
| diagnostic | hybrid_conservative | 98.86% | 88.07% | 93.16% | 6.50% | 0.9494 (tree) |
| diagnostic | autoencoder_only | 79.10% | 1.73% | 3.39% | 2.93% | 0.7046 (AE) |
| external | classifier_only | 70.83% | 50.87% | 59.21% | 63.47% | 0.5168 (tree) |
| external | hybrid_full | 70.51% | 50.88% | 59.11% | 64.47% | 0.5168 (tree) |
| external | autoencoder_only | 2.90% | 0.01% | 0.02% | 1.09% | 0.1216 (AE) |

External rows use inverted author labels. On the corrected non-attacker view, enterprise FPR is 3.23% (`classifier_only`), 8.56% (`hybrid_full`), 3.23% (`hybrid_conservative`) and 5.51% (`autoencoder_only`).

Tier counts:

| Tier | Test | Diagnostic | External |
| :--- | ---: | ---: | ---: |
| `none` | 2,342,721 | 833,265 | 22,652 |
| `known_threat` | 335,368 | 2,780,583 | 26,725 |
| `novel_anomaly` | 86,206 | 15,019 | 126 |
| `critical_hybrid` | 94,521 | 54,757 | 12 |

Reading: `hybrid_full` buys ~6.6 pp test recall for +2.3 pp test FPR and a 1.3 pp F1 loss; `hybrid_conservative` is effectively classifier-only because the guardrail already covers most low-margin TCP traffic. The autoencoder adds zero-day surface area but is not accurate on truly unseen families.

For reference, the deployed champion (threshold `0.3836`) scores 85.42% F1 / 84.51% recall / 2.58% FPR. The hybrid classifier head uses the stronger matrix variant (`raw+scapy`, AUROC 0.9740) at a stricter threshold with the guardrail, so it trades 1.2 pp recall for 0.7 pp FPR and gains 0.9 pp F1; neither is strictly better.

---

## 9. LSTM (branch `ammar`, feature-token BiLSTM)

From `docs/verification_report.md` §13: one run, one seed, threshold `macro_median_5pct_fpr` (`+1.2617`) calibrated on `calibration.parquet`. Not part of the frozen matrix, not re-run here.

| Split | Precision | Recall | F1 | FPR | AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| test | - | 50.33% | 61.68% | 2.48% | 0.9168 |
| diagnostic | - | 88.32% | - | 12.25% | 0.8534 |
| external (author labels) | - | - | - | - | 0.3699 |

The "5% FPR" label is a calibration-split pooled FPR of 19.58%, while test FPR is 2.48%; the calibration and test benign mixes differ strongly. Described as a feature-token BiLSTM, not sequence modelling.

---

## 10. Classical and legacy baselines

No verified evaluation artifact exists for the logistic, LightGBM, random-forest or 35-feature `xgb_study` rows; the project review flagged their published numbers as hard-coded, uncomputed values from other splits. Do not cite them.

| Model | Claimed in old docs | Status |
| :--- | :--- | :--- |
| Logistic regression / SGD | ~42.3% recall, >15% FPR, <30% zero-day, <10% malware | Unverified, not measured on this benchmark |
| 35-feature `xgb_study` | ~79.6% recall, ~3.68% FPR, ~84.1% zero-day, ~11.7% malware | Unverified, not measured on this benchmark |
| Old autoencoder row | ~71.2% recall, ~8.45% FPR, ~68.4% zero-day, ~45.0% malware | Never produced by any run; replaced by section 4 |
| Old MLP snapshot (`output/main/comparison.csv`) | 92.19% validation F1, 93.65% test F1, 42.01% unseen F1 | Never reproduced by the frozen matrix; replaced |

---

## 11. Reproduction

Autoencoder head (defaults to the novelty head for AE bundles):

```powershell
python models/neural/evaluate.py `
  --detector-dir <bundle-with-contract.json-and-novelty.pt> `
  --score-head novelty `
  --test-path data/data_repair_v5/features/test.parquet `
  --diag-path data/data_repair_v5/features/diagnostic.parquet `
  --ext-path  data/data_repair_v5/features/external_test.parquet `
  --can-path  data/data_repair_v5/canonical/external_test.parquet
```

Classifier or hybrid policies use `--score-head classifier` and `--alert-policy {classifier_only,hybrid_conservative,hybrid_full}`. The hybrid engine path used for section 8:

```python
from models.hybrid.engine import load_hybrid_detector, predict_hybrid

det = load_hybrid_detector(bundle)          # classifier.ubj + novelty.pt + contract.json
res = predict_hybrid(det, frame)            # attack_score, novelty_score, is_unknown, alert_level
```

Batch `frame` over parquet row groups for full splits; `predict_hybrid` returns one row per input flow, so metrics accumulate without loading the split into memory.

Model builder: `models/neural/train_gpu.py`. Matrix orchestration (66-feature runs) lives in the untracked `experiments/` harness of the GPU workspace.

---

## 12. Pending

- Retrain and re-evaluate `residual_mlp` and `transformer`; the current budgets (2M rows/epoch, 5 epochs) give 16–31% test F1.
- Decide whether the autoencoder stays a standalone detector, a hybrid-only head, or is dropped from the deployable path.
- Obtain a fresh capture-disjoint holdout before any broad zero-day claim.
- Resolve the benchmark v1/v2 per-source AUROC discrepancy and document the champion 85.42% (guardrail policy) versus 54.70% (`optimal_flow_balanced`) views.
