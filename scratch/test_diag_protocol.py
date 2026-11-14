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

tbl_diag = pq.read_table("model/neural/output/data_repair_v5/features/diagnostic.parquet")
y_diag = tbl_diag.column('label').to_numpy().astype(np.int8)
x_diag = apply_true_missingness(tbl_diag, names, true_missing_to_nan=True)
s_diag, _ = score_values(x_diag, det['classifier'], det['novelty'], names, allow_nan=True)

tcp_idx = names.index('protocol__protocol_tcp')
udp_idx = names.index('protocol__protocol_udp')

is_tcp = (x_diag[:, tcp_idx] == 1.0)
is_udp = (x_diag[:, udp_idx] == 1.0)

pos_d = (y_diag == 1)
neg_d = (y_diag == 0)

print("=== DIAGNOSTIC UNDER PROTOCOL-CONDITIONED THRESHOLDS ===")
print(f"{'Policy':<35s} | {'Diag Rec':>9s} | {'Diag FPR':>9s} | {'Diag Prec':>10s} | {'Diag F1':>8s}")
print("-" * 80)

for tcp_thr, udp_thr in [(-0.30, 0.38), (-0.40, 0.38), (-0.40, 0.50), (-0.50, 0.38), (-0.50, 0.50)]:
    pred = np.zeros(len(s_diag), dtype=bool)
    pred[is_tcp] = (s_diag[is_tcp] >= tcp_thr)
    pred[is_udp] = (s_diag[is_udp] >= udp_thr)
    other = (~is_tcp & ~is_udp)
    pred[other] = (s_diag[other] >= 0.0)

    rec = (pred & pos_d).sum() / pos_d.sum()
    fpr = (pred & neg_d).sum() / neg_d.sum()
    prec = (pred & pos_d).sum() / pred.sum()
    f1 = 2 * prec * rec / (prec + rec)
    print(f"TCP: {tcp_thr:5.2f}, UDP: {udp_thr:5.2f}            | {rec*100:8.2f}% | {fpr*100:8.2f}% | {prec*100:9.2f}% | {f1*100:7.2f}%")

