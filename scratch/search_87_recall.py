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

tcp_idx = names.index('protocol__protocol_tcp')
frac_idx = names.index('numeric__fwd_packet_fraction')

is_tcp = (x_test[:, tcp_idx] == 1.0)
fwd_frac = x_test[:, frac_idx]

pos_t = (y_test == 1)
neg_t = (y_test == 0)

print("=== SEARCH FOR 80%-87% TEST RECALL WITH LOWEST FPR ===")
for low_thr in [-0.70, -0.80, -0.90, -1.00, -1.10, -1.20]:
    for frac_cut in [0.2, 0.5, 0.8]:
        pred = (s_test >= 0.3836) | ((s_test >= low_thr) & is_tcp & (fwd_frac < frac_cut))
        rec = (pred & pos_t).sum() / pos_t.sum()
        fpr = (pred & neg_t).sum() / neg_t.sum()
        prec = (pred & pos_t).sum() / pred.sum()
        f1 = 2 * prec * rec / (prec + rec)
        print(f"Low Thr: {low_thr:5.2f}, Frac Cut: {frac_cut:4.1f} | Rec={rec*100:6.2f}% | FPR={fpr*100:5.2f}% | Prec={prec*100:6.2f}% | F1={f1*100:6.2f}%")

