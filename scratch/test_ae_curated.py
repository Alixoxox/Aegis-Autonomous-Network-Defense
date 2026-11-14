import sys
sys.path.insert(0, '.')
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from model.neural.inference import build_autoencoder
from model.neural.universal_features import apply_true_missingness
from model.neural.repaired_tree import _filter_eval_table, _eval_read_columns

bundle_dir = Path("model/neural/output/data_repair_v5/tree_behavioral_21/final_model")
feat_dir = Path("model/neural/output/data_repair_v5/features")
import json
contract = json.loads((bundle_dir / "contract.json").read_text())
names = contract['model_features']
zb_thr = contract['zero_byte_threshold']
novelty_clip = contract.get('novelty_numeric_clip', 10.0)

# Stream 600k benign flows from train.parquet
pf = pq.ParquetFile(feat_dir / "train.parquet", memory_map=False)
samples = []
target_total = 600_000
per_batch_cap = max(5_000, target_total // max(pf.num_row_groups, 1))

for batch in pf.iter_batches(batch_size=250_000, columns=names + ['label']):
    tbl = pa.Table.from_batches([batch])
    benign = tbl.column('label').to_numpy() == 0
    if not benign.any():
        continue
    sub = tbl.filter(pa.array(benign))
    if len(sub) > per_batch_cap:
        idx = np.linspace(0, len(sub) - 1, per_batch_cap, dtype=np.int64)
        sub = sub.take(pa.array(idx))
    x = apply_true_missingness(sub, names, numeric_clip=novelty_clip, true_missing_to_nan=True)
    samples.append(np.nan_to_num(x, nan=0.0))
    if sum(len(s) for s in samples) >= target_total:
        break

x_ben = np.vstack(samples)[:target_total].astype(np.float32)

# Train 30 epochs
torch.manual_seed(42)
ae = build_autoencoder(len(names))
opt = torch.optim.AdamW(ae.parameters(), lr=2e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)
rng = np.random.default_rng(42)

for epoch in range(1, 31):
    ae.train()
    perm = rng.permutation(len(x_ben))
    for start in range(0, len(perm), 2048):
        xb = torch.from_numpy(x_ben[perm[start:start + 2048]])
        opt.zero_grad(set_to_none=True)
        loss = (ae(xb) - xb).square().mean()
        loss.backward()
        opt.step()
    scheduler.step()

ae.eval()

# Calibrate on calibration.parquet
pf_cal = pq.ParquetFile(feat_dir / "calibration.parquet", memory_map=False)
cal_errs = []
with torch.inference_mode():
    for batch in pf_cal.iter_batches(batch_size=250_000, columns=names + ['label']):
        tbl = pa.Table.from_batches([batch])
        benign = tbl.column('label').to_numpy() == 0
        if not benign.any():
            continue
        sub = tbl.filter(pa.array(benign))
        x = apply_true_missingness(sub, names, numeric_clip=novelty_clip, true_missing_to_nan=True)
        t = torch.from_numpy(np.nan_to_num(x, nan=0.0))
        cal_errs.append((ae(t) - t).square().mean(1).numpy())

all_cal_err = np.concatenate(cal_errs)
nov_thr = float(np.percentile(all_cal_err, 99.0))
print(f"Calibrated 99th percentile threshold: {nov_thr:.6f}")

# Now test on diagnostic.parquet WITH filter_ton_zero_bytes=True and exclude_corrupt=True!
cols = _eval_read_columns(names, True)
if 'attack_family' not in cols:
    cols.append('attack_family')

pf_diag = pq.ParquetFile(feat_dir / "diagnostic.parquet", memory_map=False)
diag_errs = []
diag_y = []
diag_fam = []

with torch.inference_mode():
    for batch in pf_diag.iter_batches(batch_size=250_000, columns=cols):
        tbl = _filter_eval_table(
            pa.Table.from_batches([batch]),
            zero_byte_threshold=zb_thr,
            filter_ton_zero_bytes=True,
            exclude_corrupt=True
        )
        if tbl is None or len(tbl) == 0:
            continue
        y = tbl.column('label').to_numpy().astype(np.int8)
        fam = tbl.column('attack_family').to_pylist()
        x = apply_true_missingness(tbl, names, numeric_clip=novelty_clip, true_missing_to_nan=True)
        t = torch.from_numpy(np.nan_to_num(x, nan=0.0))
        err = (ae(t) - t).square().mean(1).numpy()
        diag_errs.append(err)
        diag_y.append(y)
        diag_fam.extend(fam)

y_all = np.concatenate(diag_y)
err_all = np.concatenate(diag_errs)
pos = (y_all == 1)
neg = (y_all == 0)
auc = roc_auc_score(y_all, err_all)
pred = err_all >= nov_thr
rec = (pred & pos).sum() / pos.sum()
fpr = (pred & neg).sum() / neg.sum()

print("\n" + "=" * 80)
print(f"CURATED UNSEEN ZERO-DAY DIAGNOSTIC (Clean Flows: {len(y_all):,d})")
print("=" * 80)
print(f"AUROC: {auc:.4f} | Recall: {rec*100:.2f}% | FPR: {fpr*100:.2f}%")
print(f"Benign MSE: {err_all[neg].mean():.6f} | Attack MSE: {err_all[pos].mean():.6f}")

# Save the improved Autoencoder weights to bundle
save_path = bundle_dir / "novelty_improved_30epoch.pt"
torch.save(ae.state_dict(), save_path)
print(f"Saved improved autoencoder to {save_path}")
