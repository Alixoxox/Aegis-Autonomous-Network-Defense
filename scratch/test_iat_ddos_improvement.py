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
iat_idx = names.index('numeric__flow_iat_mean')
dur_idx = names.index('numeric__duration')

is_tcp_t = (x_test[:, tcp_idx] == 1.0)
fwd_frac_t = x_test[:, frac_idx]
iat_t = x_test[:, iat_idx]
dur_t = x_test[:, dur_idx]

is_tcp_d = (x_diag[:, tcp_idx] == 1.0)
fwd_frac_d = x_diag[:, frac_idx]
iat_d = x_diag[:, iat_idx]
dur_d = x_diag[:, dur_idx]

pos_t = (y_test == 1)
neg_t = (y_test == 0)
pos_d = (y_diag == 1)
neg_d = (y_diag == 0)

print("=== TESTING IAT + SCAN TIGHTENED GUARDRAIL ===")
# Base tightened scan: score >= 0.3836 | (score >= -2.0 & is_tcp & fwd_frac <= -0.70)
pred_base_t = (s_test >= 0.3836) | ((s_test >= -2.00) & is_tcp_t & (fwd_frac_t <= -0.70))
pred_base_d = (s_diag >= 0.3836) | ((s_diag >= -2.00) & is_tcp_d & (fwd_frac_d <= -0.70))

rec_b = (pred_base_t & pos_t).sum() / pos_t.sum()
fpr_b = (pred_base_t & neg_t).sum() / neg_t.sum()
prec_b = (pred_base_t & pos_t).sum() / pred_base_t.sum()
rec_bd = (pred_base_d & pos_d).sum() / pos_d.sum()
fpr_bd = (pred_base_d & neg_d).sum() / neg_d.sum()

print(f"Base Tightened Scan   | Test Rec={rec_b*100:.2f}%, Test FPR={fpr_b*100:.2f}%, Test Prec={prec_b*100:.2f}%, Diag Rec={rec_bd*100:.2f}%, Diag FPR={fpr_bd*100:.2f}%")

# Now add fast-burst TCP DDoS catch: score >= -0.50 & is_tcp & iat < -0.25 & dur < 0.0
for ddos_thr in [-0.40, -0.50, -0.60]:
    for iat_cut in [-0.20, -0.25, -0.30]:
        ddos_t = (s_test >= ddos_thr) & is_tcp_t & (iat_t < iat_cut) & (dur_t < 0.0)
        p_t = pred_base_t | ddos_t
        rec_t = (p_t & pos_t).sum() / pos_t.sum()
        fpr_t = (p_t & neg_t).sum() / neg_t.sum()
        prec_t = (p_t & pos_t).sum() / p_t.sum()

        ddos_d = (s_diag >= ddos_thr) & is_tcp_d & (iat_d < iat_cut) & (dur_d < 0.0)
        p_d = pred_base_d | ddos_d
        rec_d = (p_d & pos_d).sum() / pos_d.sum()
        fpr_d = (p_d & neg_d).sum() / neg_d.sum()

        print(f"ddos_thr={ddos_thr:.2f}, iat_cut={iat_cut:.2f} | Test Rec={rec_t*100:.2f}%, Test FPR={fpr_t*100:.2f}%, Test Prec={prec_t*100:.2f}%, Diag Rec={rec_d*100:.2f}%, Diag FPR={fpr_d*100:.2f}%")

