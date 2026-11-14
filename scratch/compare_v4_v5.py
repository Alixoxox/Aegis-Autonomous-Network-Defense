import sys
sys.path.insert(0, '.')
import json
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
from model.neural.inference import load_detector, score_values
from model.neural.universal_features import apply_true_missingness

v4_det = load_detector("model/neural/output/safe_champion_v4_pre_enterprise/final_model")
v5_det = load_detector("model/neural/output/data_repair_v5/tree_behavioral_21/final_model")

p = "model/neural/output/data_repair_v5/features/test.parquet"
tbl = pq.read_table(p)
src = tbl.column('source_dataset').to_pylist()
y = tbl.column('label').to_numpy()

x_v4 = apply_true_missingness(tbl, v4_det['contract']['model_features'], true_missing_to_nan=True)
s_v4, _ = score_values(x_v4, v4_det['classifier'], v4_det['novelty'], v4_det['contract']['model_features'], allow_nan=True)

x_v5 = apply_true_missingness(tbl, v5_det['contract']['model_features'], true_missing_to_nan=True)
s_v5, _ = score_values(x_v5, v5_det['classifier'], v5_det['novelty'], v5_det['contract']['model_features'], allow_nan=True)

thr_v4 = v4_det['contract']['threshold']
thr_v5 = v5_det['contract']['threshold']

print("=" * 95)
print("HEAD-TO-HEAD COMPARISON: SAFE V4 PRE-ENTERPRISE vs NEW V5 (800 ROUNDS)")
print("=" * 95)
print(f"V4 Threshold: {thr_v4:.4f} | V5 Threshold: {thr_v5:.4f}\n")

# Group by source family
df = pd.DataFrame({'source': src, 'y': y, 's_v4': s_v4, 's_v5': s_v5})
groups = df.groupby('source')

print(f"{'Source Family':<32s} | {'Atk Flows':>10s} | {'V4 Recall':>10s} | {'V5 Recall':>10s} | {'V4 FPR':>8s} | {'V5 FPR':>8s}")
print("-" * 95)

for name, grp in sorted(groups):
    y_g = grp['y'].to_numpy()
    atk_mask = (y_g == 1)
    ben_mask = (y_g == 0)
    n_atk = int(atk_mask.sum())
    n_ben = int(ben_mask.sum())
    
    if n_atk > 0:
        rec_v4 = float((grp.loc[atk_mask, 's_v4'] >= thr_v4).mean() * 100)
        rec_v5 = float((grp.loc[atk_mask, 's_v5'] >= thr_v5).mean() * 100)
        rec_v4_str = f"{rec_v4:9.2f}%"
        rec_v5_str = f"{rec_v5:9.2f}%"
    else:
        rec_v4_str = "       n/a"
        rec_v5_str = "       n/a"
        
    if n_ben > 0:
        fpr_v4 = float((grp.loc[ben_mask, 's_v4'] >= thr_v4).mean() * 100)
        fpr_v5 = float((grp.loc[ben_mask, 's_v5'] >= thr_v5).mean() * 100)
        fpr_v4_str = f"{fpr_v4:7.2f}%"
        fpr_v5_str = f"{fpr_v5:7.2f}%"
    else:
        fpr_v4_str = "    n/a"
        fpr_v5_str = "    n/a"
        
    print(f"{name:<32s} | {n_atk:10,d} | {rec_v4_str} | {rec_v5_str} | {fpr_v4_str} | {fpr_v5_str}")

print("=" * 95)

# Overall test
pos = (y == 1)
neg = (y == 0)
ov_rec_v4 = (s_v4[pos] >= thr_v4).mean() * 100
ov_rec_v5 = (s_v5[pos] >= thr_v5).mean() * 100
ov_fpr_v4 = (s_v4[neg] >= thr_v4).mean() * 100
ov_fpr_v5 = (s_v5[neg] >= thr_v5).mean() * 100

print(f"{'OVERALL TEST':<32s} | {int(pos.sum()):10,d} | {ov_rec_v4:9.2f}% | {ov_rec_v5:9.2f}% | {ov_fpr_v4:7.2f}% | {ov_fpr_v5:7.2f}%")
print("=" * 95)
