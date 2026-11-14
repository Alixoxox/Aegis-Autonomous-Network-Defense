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

is_tcp_t = (x_test[:, tcp_idx] == 1.0)
fwd_frac_t = x_test[:, frac_idx]
dur_t = x_test[:, dur_idx]
rate_t = x_test[:, rate_idx]

is_tcp_d = (x_diag[:, tcp_idx] == 1.0)
fwd_frac_d = x_diag[:, frac_idx]
dur_d = x_diag[:, dur_idx]
rate_d = x_diag[:, rate_idx]

pos_t = (y_test == 1)
neg_t = (y_test == 0)
pos_d = (y_diag == 1)
neg_d = (y_diag == 0)

print(f"{'Configuration':<45s} | {'Test Rec':>9s} | {'Test FPR':>9s} | {'Test Prec':>10s} | {'Test F1':>8s} | {'Diag Rec':>9s} | {'Diag FPR':>9s} | {'Diag F1':>8s}")
print("-" * 115)

for low_thr in [-1.20, -1.30, -1.40, -1.50, -1.60]:
    for frac_cut in [0.5, 0.8]:
        pred_t = (s_test >= 0.3836) | ((s_test >= low_thr) & is_tcp_t & (fwd_frac_t < frac_cut))
        rec_t = (pred_t & pos_t).sum() / pos_t.sum()
        fpr_t = (pred_t & neg_t).sum() / neg_t.sum()
        prec_t = (pred_t & pos_t).sum() / pred_t.sum()
        f1_t = 2 * prec_t * rec_t / (prec_t + rec_t)

        pred_d = (s_diag >= 0.3836) | ((s_diag >= low_thr) & is_tcp_d & (fwd_frac_d < frac_cut))
        rec_d = (pred_d & pos_d).sum() / pos_d.sum()
        fpr_d = (pred_d & neg_d).sum() / neg_d.sum()
        prec_d = (pred_d & pos_d).sum() / pred_d.sum()
        f1_d = 2 * prec_d * rec_d / (prec_d + rec_d)

        cfg_name = f"Low={low_thr:5.2f}, Frac<{frac_cut:4.1f}"
        print(f"{cfg_name:<45s} | {rec_t*100:8.2f}% | {fpr_t*100:8.2f}% | {prec_t*100:9.2f}% | {f1_t*100:7.2f}% | {rec_d*100:8.2f}% | {fpr_d*100:8.2f}% | {f1_d*100:7.2f}%")

