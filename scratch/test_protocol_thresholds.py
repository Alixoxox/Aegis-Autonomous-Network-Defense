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

tcp_idx = names.index('protocol__protocol_tcp')
udp_idx = names.index('protocol__protocol_udp')

is_tcp = (x_test[:, tcp_idx] == 1.0)
is_udp = (x_test[:, udp_idx] == 1.0)

pos_t = (y_test == 1)
neg_t = (y_test == 0)

print("=== PROTOCOL-CONDITIONED THRESHOLD EVALUATION ===")
print(f"{'Policy':<35s} | {'Test Rec':>9s} | {'Test FPR':>9s} | {'Test Prec':>10s} | {'Test F1':>8s} | {'PortScan Rec':>12s}")
print("-" * 90)

# Baseline: Single Global Threshold +0.3836
pred_base = (s_test >= 0.3836)
rec_b = (pred_base & pos_t).sum() / pos_t.sum()
fpr_b = (pred_base & neg_t).sum() / neg_t.sum()
prec_b = (pred_base & pos_t).sum() / pred_base.sum()
f1_b = 2 * prec_b * rec_b / (prec_b + rec_b)
scan_mask = (tbl_test.column('attack_family').to_pylist() == 'recon')
scan_mask = np.array([f == 'recon' for f in tbl_test.column('attack_family').to_pylist()])
scan_rec_b = (pred_base & scan_mask).sum() / scan_mask.sum()
print(f"{'Single Global Threshold (+0.38)':<35s} | {rec_b*100:8.2f}% | {fpr_b*100:8.2f}% | {prec_b*100:9.2f}% | {f1_b*100:7.2f}% | {scan_rec_b*100:11.2f}%")

# Protocol-conditioned variants
for tcp_thr in [-0.2, -0.3, -0.4, -0.5]:
    for udp_thr in [0.0, 0.3836, 0.5]:
        pred_cond = np.zeros(len(s_test), dtype=bool)
        pred_cond[is_tcp] = (s_test[is_tcp] >= tcp_thr)
        pred_cond[is_udp] = (s_test[is_udp] >= udp_thr)
        # for other protocols (ICMP/missing/etc.), use default
        other = (~is_tcp & ~is_udp)
        pred_cond[other] = (s_test[other] >= 0.0)

        rec = (pred_cond & pos_t).sum() / pos_t.sum()
        fpr = (pred_cond & neg_t).sum() / neg_t.sum()
        prec = (pred_cond & pos_t).sum() / pred_cond.sum()
        f1 = 2 * prec * rec / (prec + rec)
        scan_rec = (pred_cond & scan_mask).sum() / scan_mask.sum()
        print(f"TCP: {tcp_thr:5.2f}, UDP: {udp_thr:5.2f}            | {rec*100:8.2f}% | {fpr*100:8.2f}% | {prec*100:9.2f}% | {f1*100:7.2f}% | {scan_rec*100:11.2f}%")

