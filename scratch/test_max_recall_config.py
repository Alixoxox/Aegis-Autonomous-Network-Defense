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
dur_idx = names.index('numeric__duration')
rate_idx = names.index('numeric__flow_packets_per_sec')
bwd_idx = names.index('numeric__bwd_packets')

is_tcp_t = (x_test[:, tcp_idx] == 1.0)
fwd_frac_t = x_test[:, frac_idx]
dur_t = x_test[:, dur_idx]
rate_t = x_test[:, rate_idx]
bwd_t = x_test[:, bwd_idx]

is_tcp_d = (x_diag[:, tcp_idx] == 1.0)
fwd_frac_d = x_diag[:, frac_idx]
dur_d = x_diag[:, dur_idx]
rate_d = x_diag[:, rate_idx]
bwd_d = x_diag[:, bwd_idx]

pos_t = (y_test == 1)
neg_t = (y_test == 0)
pos_d = (y_diag == 1)
neg_d = (y_diag == 0)

print(f"{'Configuration':<52s} | {'Test Rec':>9s} | {'Test FPR':>9s} | {'Test Prec':>10s} | {'Test F1':>8s} | {'Diag Rec':>9s} | {'Diag FPR':>9s} | {'Diag F1':>8s}")
print("-" * 125)

# Current Baseline: -1.50 scan guardrail
base_t = (s_test >= 0.3836) | ((s_test >= -1.50) & is_tcp_t & (fwd_frac_t < 0.5))
base_d = (s_diag >= 0.3836) | ((s_diag >= -1.50) & is_tcp_d & (fwd_frac_d < 0.5))

rec_b = (base_t & pos_t).sum() / pos_t.sum()
fpr_b = (base_t & neg_t).sum() / neg_t.sum()
prec_b = (base_t & pos_t).sum() / base_t.sum()
f1_b = 2 * prec_b * rec_b / (prec_b + rec_b)

rec_bd = (base_d & pos_d).sum() / pos_d.sum()
fpr_bd = (base_d & neg_d).sum() / neg_d.sum()
prec_bd = (base_d & pos_d).sum() / base_d.sum()
f1_bd = 2 * prec_bd * rec_bd / (prec_bd + rec_bd)

print(f"{'Current Baseline (Guardrail v1)':<52s} | {rec_b*100:8.2f}% | {fpr_b*100:8.2f}% | {prec_b*100:9.2f}% | {f1_b*100:7.2f}% | {rec_bd*100:8.2f}% | {fpr_bd*100:8.2f}% | {f1_bd*100:7.2f}%")

# Sweep to max out: Scan threshold deeper (-1.80 to -2.20), plus Flood threshold (-0.60 to -1.00)
for scan_thr in [-1.50, -1.80, -2.00]:
    for flood_thr in [-0.50, -0.60, -0.80]:
        scan_t = (s_test >= scan_thr) & is_tcp_t & (fwd_frac_t < 0.5)
        flood_t = (s_test >= flood_thr) & is_tcp_t & (dur_t < 0.0)
        pred_t = (s_test >= 0.3836) | scan_t | flood_t

        rec_t = (pred_t & pos_t).sum() / pos_t.sum()
        fpr_t = (pred_t & neg_t).sum() / neg_t.sum()
        prec_t = (pred_t & pos_t).sum() / pred_t.sum()
        f1_t = 2 * prec_t * rec_t / (prec_t + rec_t)

        scan_d = (s_diag >= scan_thr) & is_tcp_d & (fwd_frac_d < 0.5)
        flood_d = (s_diag >= flood_thr) & is_tcp_d & (dur_d < 0.0)
        pred_d = (s_diag >= 0.3836) | scan_d | flood_d

        rec_d = (pred_d & pos_d).sum() / pos_d.sum()
        fpr_d = (pred_d & neg_d).sum() / neg_d.sum()
        prec_d = (pred_d & pos_d).sum() / pred_d.sum()
        f1_d = 2 * prec_d * rec_d / (prec_d + rec_d)

        cfg_name = f"Scan={scan_thr:.2f}, Flood={flood_thr:.2f} (dur<0)"
        print(f"{cfg_name:<52s} | {rec_t*100:8.2f}% | {fpr_t*100:8.2f}% | {prec_t*100:9.2f}% | {f1_t*100:7.2f}% | {rec_d*100:8.2f}% | {fpr_d*100:8.2f}% | {f1_d*100:7.2f}%")

