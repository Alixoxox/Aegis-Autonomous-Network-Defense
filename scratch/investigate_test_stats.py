import sys
sys.path.insert(0, '.')
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

from model.neural.inference import load_detector, score_values
from model.neural.universal_features import apply_true_missingness

bundle_dir = Path("model/neural/output/data_repair_v5/tree_behavioral_21/final_model")
det = load_detector(bundle_dir)
names = det['contract']['model_features']

tbl_test = pq.read_table("model/neural/output/data_repair_v5/features/test.parquet")
y_test = tbl_test.column('label').to_numpy().astype(np.int8)
x_test = apply_true_missingness(tbl_test, names, true_missing_to_nan=True)
s_test, _ = score_values(x_test, det['classifier'], det['novelty'], names, allow_nan=True)

# Also check datasets/sources in test
cols = tbl_test.column_names
source_col = None
for c in ['dataset', 'source', 'provenance__source', 'capture', 'provenance__dataset']:
    if c in cols:
        source_col = c
        break

sources = tbl_test.column(source_col).to_pylist() if source_col else ['unknown'] * len(y_test)

# Check diagnostic as well
tbl_diag = pq.read_table("model/neural/output/data_repair_v5/features/diagnostic.parquet")
y_diag = tbl_diag.column('label').to_numpy().astype(np.int8)
x_diag = apply_true_missingness(tbl_diag, names, true_missing_to_nan=True)
s_diag, _ = score_values(x_diag, det['classifier'], det['novelty'], names, allow_nan=True)

print("=== THRESHOLD SWEEP ACROSS TEST AND DIAGNOSTIC ===")
print(f"{'Threshold':>10s} | {'Test Prec':>10s} | {'Test Rec':>10s} | {'Test F1':>10s} | {'Test FPR':>10s} | {'Diag Prec':>10s} | {'Diag Rec':>10s} | {'Diag F1':>10s} | {'Diag FPR':>10s}")
print("-" * 105)

for t in [-1.5, -1.0, -0.8, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3836, 0.5, 0.8, 1.0, 1.23]:
    p_t = (s_test >= t)
    pos_t = (y_test == 1)
    neg_t = (y_test == 0)
    tp_t = int((p_t & pos_t).sum())
    fp_t = int((p_t & neg_t).sum())
    fn_t = int((~p_t & pos_t).sum())
    tn_t = int((~p_t & neg_t).sum())
    rec_t = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0
    prec_t = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0
    f1_t = 2 * prec_t * rec_t / (prec_t + rec_t) if (prec_t + rec_t) > 0 else 0
    fpr_t = fp_t / (fp_t + tn_t) if (fp_t + tn_t) > 0 else 0

    p_d = (s_diag >= t)
    pos_d = (y_diag == 1)
    neg_d = (y_diag == 0)
    tp_d = int((p_d & pos_d).sum())
    fp_d = int((p_d & neg_d).sum())
    fn_d = int((~p_d & pos_d).sum())
    tn_d = int((~p_d & neg_d).sum())
    rec_d = tp_d / (tp_d + fn_d) if (tp_d + fn_d) > 0 else 0
    prec_d = tp_d / (tp_d + fp_d) if (tp_d + fp_d) > 0 else 0
    f1_d = 2 * prec_d * rec_d / (prec_d + rec_d) if (prec_d + rec_d) > 0 else 0
    fpr_d = fp_d / (fp_d + tn_d) if (fp_d + tn_d) > 0 else 0

    print(f"{t:10.4f} | {prec_t*100:9.2f}% | {rec_t*100:9.2f}% | {f1_t*100:9.2f}% | {fpr_t*100:9.2f}% | {prec_d*100:9.2f}% | {rec_d*100:9.2f}% | {f1_d*100:9.2f}% | {fpr_d*100:9.2f}%")

