import sys
sys.path.insert(0, '.')
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd

from model.neural.inference import load_detector, score_values
from model.neural.universal_features import apply_true_missingness

bundle_dir = Path("model/neural/output/data_repair_v5/tree_behavioral_21/final_model")
det = load_detector(bundle_dir)
names = det['contract']['model_features']

tbl_test = pq.read_table("model/neural/output/data_repair_v5/features/test.parquet")
y_test = tbl_test.column('label').to_numpy().astype(np.int8)
x_test = apply_true_missingness(tbl_test, names, true_missing_to_nan=True)
s_test, _ = score_values(x_test, det['classifier'], det['novelty'], names, allow_nan=True)

tbl_diag = pq.read_table("model/neural/output/data_repair_v5/features/diagnostic.parquet")
y_diag = tbl_diag.column('label').to_numpy().astype(np.int8)
x_diag = apply_true_missingness(tbl_diag, names, true_missing_to_nan=True)
s_diag, _ = score_values(x_diag, det['classifier'], det['novelty'], names, allow_nan=True)

tcp_idx = names.index('protocol__protocol_tcp')
frac_idx = names.index('numeric__fwd_packet_fraction')
dur_idx = names.index('numeric__duration')

is_tcp_t = (x_test[:, tcp_idx] == 1.0)
fwd_frac_t = x_test[:, frac_idx]
dur_t = x_test[:, dur_idx]

is_tcp_d = (x_diag[:, tcp_idx] == 1.0)
fwd_frac_d = x_diag[:, frac_idx]
dur_d = x_diag[:, dur_idx]

pos_t = (y_test == 1)
neg_t = (y_test == 0)
pos_d = (y_diag == 1)
neg_d = (y_diag == 0)

print("=== SWEEPING TIGHTENED FRAC CUTOFF (TEST & DIAGNOSTIC) ===")
print(f"{'Condition':<45s} | {'Test Rec':>9s} | {'Test FPR':>9s} | {'Test Prec':>10s} | {'Diag Rec':>9s} | {'Diag FPR':>9s} | {'Diag Prec':>10s}")
print("-" * 115)

for frac_cut in [-0.50, -0.60, -0.70]:
    for scan_thr in [-1.50, -1.80, -2.00]:
        # Condition: score >= 0.3836 OR (score >= scan_thr & is_tcp & fwd_frac <= frac_cut)
        pred_t = (s_test >= 0.3836) | ((s_test >= scan_thr) & is_tcp_t & (fwd_frac_t <= frac_cut))
        rec_t = (pred_t & pos_t).sum() / pos_t.sum()
        fpr_t = (pred_t & neg_t).sum() / neg_t.sum()
        prec_t = (pred_t & pos_t).sum() / pred_t.sum()

        pred_d = (s_diag >= 0.3836) | ((s_diag >= scan_thr) & is_tcp_d & (fwd_frac_d <= frac_cut))
        rec_d = (pred_d & pos_d).sum() / pos_d.sum()
        fpr_d = (pred_d & neg_d).sum() / neg_d.sum()
        prec_d = (pred_d & pos_d).sum() / pred_d.sum()

        cfg_name = f"scan_thr={scan_thr:.2f}, frac_cut<={frac_cut:.2f}"
        print(f"{cfg_name:<45s} | {rec_t*100:8.2f}% | {fpr_t*100:8.2f}% | {prec_t*100:9.2f}% | {rec_d*100:8.2f}% | {fpr_d*100:8.2f}% | {prec_d*100:9.2f}%")

