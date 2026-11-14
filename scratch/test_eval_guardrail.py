import sys
sys.path.insert(0, '.')
from pathlib import Path
import json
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

def evaluate_guardrail(low_thr, frac_max):
    # Test
    is_tcp_t = (x_test[:, tcp_idx] == 1.0)
    low_frac_t = (x_test[:, frac_idx] < frac_max)
    pred_t = (s_test >= 0.3836) | ((s_test >= low_thr) & is_tcp_t & low_frac_t)
    pos_t = (y_test == 1)
    neg_t = (y_test == 0)
    tp_t = int((pred_t & pos_t).sum())
    fp_t = int((pred_t & neg_t).sum())
    rec_t = tp_t / pos_t.sum()
    fpr_t = fp_t / neg_t.sum()
    prec_t = tp_t / (tp_t + fp_t)
    f1_t = 2 * prec_t * rec_t / (prec_t + rec_t)

    # Diag
    is_tcp_d = (x_diag[:, tcp_idx] == 1.0)
    low_frac_d = (x_diag[:, frac_idx] < frac_max)
    pred_d = (s_diag >= 0.3836) | ((s_diag >= low_thr) & is_tcp_d & low_frac_d)
    pos_d = (y_diag == 1)
    neg_d = (y_diag == 0)
    tp_d = int((pred_d & pos_d).sum())
    fp_d = int((pred_d & neg_d).sum())
    rec_d = tp_d / pos_d.sum()
    fpr_d = fp_d / neg_d.sum()
    prec_d = tp_d / (tp_d + fp_d)
    f1_d = 2 * prec_d * rec_d / (prec_d + rec_d)

    return rec_t, fpr_t, prec_t, f1_t, rec_d, fpr_d, prec_d, f1_d

print("Evaluating low_thr = -1.50, frac_max = 0.50:")
rec_t, fpr_t, prec_t, f1_t, rec_d, fpr_d, prec_d, f1_d = evaluate_guardrail(-1.50, 0.50)
print(f"Test Recall   : {rec_t*100:.2f}%")
print(f"Test FPR      : {fpr_t*100:.2f}%")
print(f"Test Precision: {prec_t*100:.2f}%")
print(f"Test F1       : {f1_t*100:.2f}%")
print(f"Diag Recall   : {rec_d*100:.2f}%")
print(f"Diag FPR      : {fpr_d*100:.2f}%")
print(f"Diag Precision: {prec_d*100:.2f}%")
print(f"Diag F1       : {f1_d*100:.2f}%")

