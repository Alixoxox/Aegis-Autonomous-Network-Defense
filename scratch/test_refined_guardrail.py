import sys
sys.path.insert(0, '.')
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np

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
dst_idx = names.index('numeric__dst_port')
dur_idx = names.index('numeric__duration')

is_tcp_t = (x_test[:, tcp_idx] == 1.0)
fwd_frac_t = x_test[:, frac_idx]
dst_port_t = x_test[:, dst_idx]
dur_t = x_test[:, dur_idx]

is_tcp_d = (x_diag[:, tcp_idx] == 1.0)
fwd_frac_d = x_diag[:, frac_idx]
dst_port_d = x_diag[:, dst_idx]
dur_d = x_diag[:, dur_idx]

pos_t = (y_test == 1)
neg_t = (y_test == 0)
pos_d = (y_diag == 1)
neg_d = (y_diag == 0)

print(f"{'Condition':<50s} | {'Test Rec':>9s} | {'Test FPR':>9s} | {'Test Prec':>10s} | {'Test F1':>8s} | {'Diag Rec':>9s} | {'Diag FPR':>9s}")
print("-" * 110)

# 1. Baseline Guardrail: score >= 0.3836 | (score >= -1.50 & is_tcp & fwd_frac < 0.5)
pred_1 = (s_test >= 0.3836) | ((s_test >= -1.50) & is_tcp_t & (fwd_frac_t < 0.5))
rec1 = (pred_1 & pos_t).sum() / pos_t.sum()
fpr1 = (pred_1 & neg_t).sum() / neg_t.sum()
prec1 = (pred_1 & pos_t).sum() / pred_1.sum()
f11 = 2 * prec1 * rec1 / (prec1 + rec1)
pred_1_d = (s_diag >= 0.3836) | ((s_diag >= -1.50) & is_tcp_d & (fwd_frac_d < 0.5))
rec1_d = (pred_1_d & pos_d).sum() / pos_d.sum()
fpr1_d = (pred_1_d & neg_d).sum() / neg_d.sum()
print(f"{'Current Guardrail (-1.50, Frac<0.5)':<50s} | {rec1*100:8.2f}% | {fpr1*100:8.2f}% | {prec1*100:9.2f}% | {f11*100:7.2f}% | {rec1_d*100:8.2f}% | {fpr1_d*100:8.2f}%")

# 2. Add TCP DDoS catch: score >= -1.0 for short duration TCP flows
for ddos_thr in [-0.60, -0.80, -1.00]:
    # DDoS flows in CIC17 have duration ~ small or specific dst_port
    pred_2 = pred_1 | ((s_test >= ddos_thr) & is_tcp_t & (dur_t < 0.0))
    rec2 = (pred_2 & pos_t).sum() / pos_t.sum()
    fpr2 = (pred_2 & neg_t).sum() / neg_t.sum()
    prec2 = (pred_2 & pos_t).sum() / pred_2.sum()
    f12 = 2 * prec2 * rec2 / (prec2 + rec2)

    pred_2_d = pred_1_d | ((s_diag >= ddos_thr) & is_tcp_d & (dur_d < 0.0))
    rec2_d = (pred_2_d & pos_d).sum() / pos_d.sum()
    fpr2_d = (pred_2_d & neg_d).sum() / neg_d.sum()
    print(f"Current + (DDoS: score>={ddos_thr:.2f} & TCP & dur<0.0) | {rec2*100:8.2f}% | {fpr2*100:8.2f}% | {prec2*100:9.2f}% | {f12*100:7.2f}% | {rec2_d*100:8.2f}% | {fpr2_d*100:8.2f}%")

