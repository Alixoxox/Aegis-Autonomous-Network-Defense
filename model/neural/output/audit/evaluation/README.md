# Frozen-score evaluation cause audit

This is retained evidence for the completed raw run, rather than setup or rerun
instructions. Later repository cleanup does not change the scope of the audit
recorded below. Audit files are not covered by the neural main-output ignore
rule; review Git status and select the evidence you intend to share.

Scope: completed raw MLP + benign autoencoder, `model/neural/output/main`.
No retraining, model inference, source/model/data edits, or threshold changes.
All alternative cutoffs below were fitted on **validation only**, then applied
unchanged to saved test and unseen-test scores. Dataset-specific cutoffs are
metadata-dependent diagnostics, not a deployable decision rule.

## Confirmed defects

No evaluation/counting/threshold-selection defect was found in this audit.
The saved global cutoff exactly equals the implemented empirical validation
benign 1% FPR rule: `3.6002852916717534`. Recomputed confusion counts and every
derived count-based metric match all three saved reports exactly.
See `verification.json` and `metadata_alignment_summary.csv`.

Every saved score label and reconstructed first-seen dataset ID was compared
against its actual Parquet metadata row: **14,521,801 evaluation rows**, zero
mismatches. The **35,166,326 training metadata rows** and all evaluation rows
have zero invalid binary labels, missing sources, benign-family/label
inconsistencies, or attack-family values of benign/unknown. This verifies
metadata/cache alignment; it does not rescore all model inputs.

## Observations and controlled diagnostic evidence

1. **The numbers being compared use different objectives.** The selected
   checkpoint's 52.2442% is validation mean dataset attack recall, not accuracy.
   Ordinary test accuracy is 92.7830%, pooled attack recall 88.5515%, and mean
   dataset attack recall 53.2291%. The original raw LR's 93.8888% test accuracy
   uses validation-F1 threshold selection; neural uses a validation 1% pooled
   benign FPR constraint. With the same 1% validation rule, LR test accuracy is
   85.6240%, recall 76.8135%, and FPR 1.1037%, versus neural 92.7830%, 88.5515%,
   and 0.8424%. See the original `main/comparison.csv` and base comparison.

2. **The cutoff suppresses ordinary-test recall.** Keeping exactly the same
   neural weights and choosing a global cutoff by validation F1 gives cutoff
   `-1.5184885263442993`: ordinary test accuracy **97.8826%**, recall **98.9971%**,
   FPR **3.7964%**. The ordinary-test score ranking was already strong (saved
   pooled AUROC 0.992419); it is not an accuracy ceiling of this architecture.
   But unseen accuracy worsens from **82.4371% to 76.1775%**, recall rises only
   28.9537% to 34.3442%, and FPR rises 2.5024% to 12.0425%. Relaxing the cutoff
   is therefore not a generalization fix. See `validation_only_operating_points.csv`.

3. **HIKARI's 0% attack recall is partly a score-offset problem, with real
   overlap at low FPR.** Its ordinary-test AUROC is **0.915054**, AP **0.407802**
   (6.7895% attack prevalence), so its within-source ranking is useful. Every
   HIKARI attack score is below the global cutoff: maximum **0.921708**, cutoff
   **3.600285**. Its nominal accuracy **93.2105%** equals its benign fraction.
   Fitting a HIKARI-only validation benign 1% cutoff (`-0.427211`) yields test
   **9.1303% recall / 0.3588% FPR**. Its validation-F1 cutoff (`-4.407907`)
   yields **35.1498% / 4.6935%**. Its validation balanced-accuracy cutoff
   (`-5.313513`) yields **90.9058% / 15.5499%**. Thus a shared cutoff explains
   the zero, but equal 1% source calibration does not recover most attacks.

4. **DAPT also has useful ranking, but its validation benign tail is costly.**
   Test AUROC **0.911513**, AP **0.874105**; current recall **23.3689%** at
   **0.0107% FPR**. Source-validation 1% cutoff `3.456860` barely improves test
   recall to **23.9324%** (FPR **0.0320%**). Source-validation F1 cutoff
   `-2.448971` instead yields **70.0771% recall / 2.5083% FPR**. These are
   changed operating points, not improved model training.
   See `focused_validation_only_operating_points.csv` for both datasets.

5. **The held-out CSE-CIC-IDS2018 capture has failed score separation.** The
   ordinary test AUROC is **0.984791**, but whole-heldout Wednesday-28-02-2018
   AUROC is **0.510348**, AP **0.122002**, at attack prevalence **11.3442%**.
   Current recall is **6.5716%**, FPR **3.9823%**. Its benign and attack median
   logits are almost identical (-5.2189 and -5.1698). Applying the CSE-only
   validation 1% cutoff (`0.068622`) to this unseen capture still gives only
   **10.4085% recall at 8.2925% FPR**. In contrast, held-out CIC-IDS2017 dataset
   AUROC is 0.929334 (its DDoS source 0.939617), and held-out UWF AUROC is
   0.999234 with 99.6823% recall. Unseen results mix distinct failure modes;
   the CSE capture cannot be explained by the global cutoff alone.
   See `dataset_score_separation.csv` and `source_score_separation.csv`.

6. **The test mixture hides weak datasets.** ToN-IoT plus attack-only LITNET
   provide **3,694,291 / 4,028,503 = 91.7038%** of ordinary-test attacks.
   LITNET has 773,679 attacks and no benign test rows; its 100% recall/accuracy
   cannot establish within-LITNET discrimination or its false-positive rate.
   Ordinary test covers seven dataset groups; UNSW-CIC2024 is training only
   (3,390,752 benign + 89,583 attack rows). Unseen test is exactly four heldout
   exports from only **three groups: CIC-IDS2017, CSE-CIC-IDS2018, UWF-Zeek**.
   It is not a whole-dataset holdout for HIKARI, DAPT, ToN, LITNET, or UNSW.

7. **Pooled 1% FPR is not a per-source guarantee.** Current ordinary-test FPR
   is 0.8424% pooled, but **ToN 10.5842%**, **UWF 5.0933%**, HIKARI 0%, DAPT
   0.0107%. Most benign rows come from CIC datasets. Enforcing source-specific
   validation 1% on ToN raises its cutoff to `6.205399` and drops its test
   recall **91.5475% -> 25.0379%** (test FPR **10.5842% -> 1.6715%**).
   This is an explicit documented pooled-budget design, not a threshold-code
   bug. See `validation_dataset_1pct_diagnostic.csv`.

8. **AE flags mostly duplicate one already detected source.** On ordinary
   test the AE flags 801,776 attacks, of which **773,679 (96.4957%) are LITNET**;
   all LITNET attacks were already MLP-detected. Across all sources, the AE
   adds only **2,818 MLP-missed attack flags** (0.06995 percentage points of
   attack recall) and **27,776 new benign flags**. Combined benign flag rate
   increases from 0.8424% classifier FPR to 1.8810%. HIKARI AE-only flags are
   528 attacks vs 3,237 benign rows. The AE error flag is not ground-truth
   unknown-attack accuracy. `status` keeps classifier attacks ahead of
   suspicious/unknown-only flags. See `novelty_overlap.csv` and dataset table.

## Split limitations: observation versus hypothesis

The active splitter assigns 40 ordered blocks per legacy source, and per
(source, attack_category, label) for the four new datasets. It uses CRC32 source
offsets, a 70/15/15 block pattern, and 1% border gaps; UNSW overrides to train,
and the four selected legacy exports override to unseen_test. Unknown labels
are separated. These rules and current counts are verified in code/outputs.

Stored-row blocks plus gaps do not prove flow/session/capture independence.
DAPT interfaces and ToN numbered exports may share captures or sessions;
HIKARI is one export; LITNET files are attack-only categories. This limits the
interpretation of ordinary test as generalization evidence. This audit did
not establish exact duplicated-session leakage or demonstrate that split
leakage caused the misses. Those remain hypotheses requiring provenance or
session-identity evidence, not confirmed defects.

## Source references

- `model/neural/training.py:62-80`: empirical benign FPR threshold rule.
- `model/neural/training.py:134-147`: macro dataset attack-recall objective.
- `model/neural/training.py:98-131`: score cache labels and first-seen IDs.
- `model/neural/training.py:291-300`: separate AE and combined flag metrics.
- `model/neural/inference.py:80-84`: attack vs suspicious status behavior.
- `model/base/evaluation.py:28-40`: original LR validation F1 threshold rule.
- `model/base/evaluation.py:43-71`: count metrics and AUROC/AP definitions.
- `data/preProcessing/utils/dataset_pool.py:25-33,59-93`: active split rules.
- `data/preProcessing/outputs/general/split_plan/split_plan_summary.txt:2-16`:
  current 50,191,053-row accounting, unknown/gap counts.
- `data/preProcessing/split_notes.md:13-17`: stored order does not prove
  event/session independence.

## Reproduce

From the repository root in PowerShell:

```powershell
& 'C:\Users\Sufyan_Ali\anaconda3\python.exe' 'model/neural/output/audit/evaluation/audit_saved_scores.py'
& 'C:\Users\Sufyan_Ali\anaconda3\python.exe' 'model/neural/output/audit/evaluation/source_operating_points.py'
```

The main audit streams four metadata columns, memory-maps compact saved scores,
and sorts compact score arrays for the ranking/cutoff diagnostics. It writes only to this audit
directory. No selected feature matrices are loaded or model scores regenerated.
