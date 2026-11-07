# Training cause audit

The tested training-instability explanations are not proven. The bounded probe weakens
the specific claim that the final 16 benign-only updates explain the large macro-recall
swings; no gradient explosion was observed in the probed batches.

Scope: existing code/checkpoints were read only. Four disposable epoch-36
classifier+AdamW clones received 16 updates each (64 updates total); no changed model
was saved. This is a local sensitivity experiment, not a new detector fit. The
23,420-row validation diagnostic sample covers 12 selected rowgroups and seven
datasets, has no CIC2018 attack examples, and contains no UNSW validation rows. Its
metrics cannot estimate full-validation or test performance. All comparisons below
reuse that same sample. The saved model is epoch 36; the fixed threshold 3.600285 is
the deployed epoch-26 threshold. Recalibrated sample recall is the more relevant
within-probe comparison.

## Measured findings

- AdamW is constant at lr=0.001; the saved raw checkpoint has step=618,192. No
  scheduler appears in the training loop. This is a configuration fact, not proof
  that the learning rate caused the observed instability.
  `model/neural/training.py:21`, `:186`, `:229`.
- The raw history accounts for all 35,166,326 rows in every one of its 36 epochs;
  completion total=1,265,987,736. The code checks each epoch against expected rows. No
  row cap or premature truncation is implicated. `training.py:238`.
- Training uses weighted BCE averaged over row count, not divided by each minibatch's
  sum of weights. The original real training weights have global mean 1.0. Dataset
  objective mass is proportional to square-root dataset size, split equally across
  present binary classes, then proportional to square-root family size within each
  class. This differs from checkpoint selection by macro dataset attack recall under
  a pooled 1% benign-FPR constraint. This is a design observation, not an
  implementation bug. `data.py:74`, `:88`, `:94`, `:95`; `training.py:224`, `:132`,
  `:249`.
- Row weights span 0.2357285 to 532.7741, a 2260.1 ratio, but the five largest weights
  apply to only 92 rows and 0.090641% of global weighted objective mass. The largest
  single weight is on 11 CIC2017 exploit rows with 0.016665% global mass. Large row
  weights alone do not establish global domination.
- An exact epoch-26 buffer-117/minibatch-21 reconstruction contains two of those
  exploit rows among 2048. At the frozen best checkpoint, with dropout disabled to
  isolate the objective, they contribute 4.781% of loss and have a gradient norm equal
  to 17.53% of the total. Removing them gives gradient cosine 0.98515. Weighted versus
  unweighted full-batch gradient cosine=0.80249; norms are 0.26214 versus 0.08930. The
  weighting materially changes this gradient; it does not explode in this observed
  batch. Gradient decomposition numerical error is 7.45e-9. `training.py:220`, `:224`,
  `:228`.

## Exact tail and local replay evidence

The shuffled rowgroup tasks followed by 262,144-row buffer shuffling reproduce the
final chunk: epochs 1, 2, 3, 5, and 21 end in 32,768 benign-only rows, or 16 updates.
Epoch 26 instead ends in 32,722 attack rows of 32,768 (94.83% weighted attack mass);
epoch 36 ends in 32,466 attacks (71.89% weighted attack mass). `data.py:344`, `:347`,
`:355`, `:380`.

| Epoch-36 clone update arm | Mean logit shift | Sample recalibrated macro recall |
| --- | ---: | ---: |
| No updates | 0 | 0.54427 |
| Epoch-1 benign tail, 16 updates | -0.09273 | 0.54755 |
| Epoch-2 benign tail, 16 updates | -0.23563 | 0.54870 |
| Epoch-3 benign tail, 16 updates | -0.04404 | 0.54556 |
| Mixed epoch-36 buffer prefix, 16 updates | +0.21074 | 0.54533 |

All 64 update gradients had preclip norms below 1, so clipping did not activate. The
experiment proves local score sensitivity to these update inputs. It does not
reconstruct the original pre-tail checkpoints or prove that the historical epoch swings
came from the final tail. The small recall changes fail to reproduce the history's mean
adjacent macro-recall swing of 0.06594, maximum 0.16316.

## Concrete autoencoder stopping-rule effect

The absolute `min_delta=0.0001` means the last significant MSE improvement was at epoch
14 (0.0002253637). Best MSE at epoch 22 was 0.0001332355, 40.8798% lower, but the
absolute difference 0.0000921282 did not reset patience. Training therefore stopped at
epoch 24 with stale=10, even though best weights from epoch 22 were saved. Replaying
the same observed history with min_delta=0 yields stale=2 at epoch 24 and no stopping
trigger yet. No claim is possible about later unseen epochs or whether this would
improve novelty detection. This independently trained autoencoder does not cause the
classifier's attack recall. `training.py:21`, `:245`, `:251`, `:255`, `:265`;
`output/main/novelty/history.csv:15`, `:23`, `:25`.

For the classifier, min_delta=0 and 0.0001 produce the same patience resets and
epoch-36 stop on its observed history. Thus that stopping-rule effect does not explain
classifier selection. Epoch 26's 0.52244234 exceeds epoch 21's 0.52229394 by 0.00014840
and does reset patience.

## Checked and ruled out in this scope

- `raw/best.pt` and final exported `classifier.pt` have identical SHA256 hashes. On 4096
  rows, raw-best versus exported logits differ by exactly 0.0.
- Contract feature names match config; reversing DataFrame column order changes
  exported predictions by 0.0 because inference reorders by saved names.
- Training, evaluation, and inference all apply the same numeric clipping; reapplying
  it is exactly idempotent on the sample.
- The training loop explicitly selects train mode; validation/inference select eval
  mode. Exported classifier and novelty models are in eval mode. LayerNorm has no
  BatchNorm running-statistic pathway here.
- Threshold selection uses the float64 next representable value above the first
  disallowed benign score. Three tied-score edge cases meet FPR<=1%; no selector tie
  bug was found. `training.py:62`, `:77`.

## Reproduce

From the repository root:

```powershell
& 'C:\Users\Sufyan_Ali\anaconda3\python.exe' model/neural/output/audit/training/probe_training.py
```

Machine-readable exact inputs, chunks, sample counts, gradients, and metrics are in
`results.json`. No full retraining, input changes, or original artifact overwrites were
performed.
