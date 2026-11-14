import sys
sys.path.insert(0, '.')
import time
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from model.neural.inference import build_autoencoder, score_values
from model.neural.universal_features import apply_true_missingness

bundle_dir = Path("model/neural/output/data_repair_v5/tree_behavioral_21/final_model")
feat_dir = Path("model/neural/output/data_repair_v5/features")
train_path = feat_dir / "train.parquet"
cal_path = feat_dir / "calibration.parquet"
test_path = feat_dir / "test.parquet"
diag_path = feat_dir / "diagnostic.parquet"

import json
contract = json.loads((bundle_dir / "contract.json").read_text())
names = contract['model_features']
novelty_clip = contract.get('novelty_numeric_clip', 10.0)

print("=" * 95)
print("EXPERIMENT: HIGH-EPOCH RETRAINING OF NOVELTY AUTOENCODER")
print("=" * 95)

# 1. Sample 600,000 benign flows across the entire train.parquet
print("[1/4] Streaming 600,000 diverse benign flows from train.parquet...")
t0 = time.time()
pf = pq.ParquetFile(train_path, memory_map=False)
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
print(f"      Loaded {len(x_ben):,d} benign flows in {time.time() - t0:.2f}s")

# 2. Train Autoencoder with 30 epochs and Cosine Annealing
print("\n[2/4] Training Autoencoder for 30 epochs (AdamW + Cosine Annealing)...")
torch.manual_seed(42)
ae = build_autoencoder(len(names))
opt = torch.optim.AdamW(ae.parameters(), lr=2e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)

batch_size = 2048
rng = np.random.default_rng(42)

for epoch in range(1, 31):
    ae.train()
    perm = rng.permutation(len(x_ben))
    total_loss = 0.0
    steps = 0
    for start in range(0, len(perm), batch_size):
        xb = torch.from_numpy(x_ben[perm[start:start + batch_size]])
        opt.zero_grad(set_to_none=True)
        loss = (ae(xb) - xb).square().mean()
        loss.backward()
        opt.step()
        total_loss += float(loss.item())
        steps += 1
    scheduler.step()
    if epoch % 5 == 0 or epoch == 1:
        print(f"      Epoch {epoch:2d}/30 | Loss (MSE): {total_loss / steps:.6f} | LR: {scheduler.get_last_lr()[0]:.6f}")

ae.eval()

# 3. Calibrate 99th percentile threshold on clean benign calibration flows
print("\n[3/4] Calibrating 99th percentile threshold on calibration.parquet...")
pf_cal = pq.ParquetFile(cal_path, memory_map=False)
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
new_nov_thr = float(np.percentile(all_cal_err, 99.0))
p95 = float(np.percentile(all_cal_err, 95.0))
print(f"      Calibration Benign MSE: Mean={all_cal_err.mean():.6f}, Median={np.median(all_cal_err):.6f}, P95={p95:.6f}, P99 (Threshold)={new_nov_thr:.6f}")

# 4. Benchmark New Autoencoder on Test & Diagnostic splits
print("\n[4/4] Benchmarking New Autoencoder on Test and Diagnostic splits...")

def evaluate_ae(p_path, label_name):
    tbl = pq.read_table(p_path)
    y = tbl.column('label').to_numpy().astype(np.int8)
    x = apply_true_missingness(tbl, names, numeric_clip=novelty_clip, true_missing_to_nan=True)
    t = torch.from_numpy(np.nan_to_num(x, nan=0.0))
    with torch.inference_mode():
        errs = []
        for start in range(0, len(t), 32768):
            chunk = t[start:start + 32768]
            errs.append((ae(chunk) - chunk).square().mean(1).numpy())
    all_err = np.concatenate(errs)
    
    pos = (y == 1)
    neg = (y == 0)
    pred = all_err >= new_nov_thr
    
    tp = int((pred & pos).sum())
    fp = int((pred & neg).sum())
    fn = int((~pred & pos).sum())
    tn = int((~pred & neg).sum())
    
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    auc = roc_auc_score(y, all_err) if (pos.any() and neg.any()) else 0.0
    
    ben_err = all_err[neg].mean()
    atk_err = all_err[pos].mean()
    
    print(f"\n--- Split: {label_name.upper()} ---")
    print(f"  Rows: {len(y):,d} (Atk: {int(pos.sum()):,d}, Ben: {int(neg.sum()):,d})")
    print(f"  Benign Mean MSE: {ben_err:.6f} | Attack Mean MSE: {atk_err:.6f} (Separation: {atk_err/max(ben_err, 1e-6):.2f}x)")
    print(f"  Precision: {prec*100:6.2f}% | Recall: {rec*100:6.2f}% | F1: {f1*100:6.2f}% | FPR: {fpr*100:5.2f}% | AUROC: {auc:.4f}")
    return ae, new_nov_thr

evaluate_ae(test_path, "In-Distribution Test")
evaluate_ae(diag_path, "Unseen Zero-Day Diagnostic")

print("\n" + "=" * 95)

