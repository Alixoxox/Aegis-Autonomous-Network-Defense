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
frac_idx = names.index('numeric__fwd_packet_fraction')

is_tcp_d = (x_diag[:, tcp_idx] == 1.0)
fwd_frac_d = x_diag[:, frac_idx]

pos_d = (y_diag == 1)
neg_d = (y_diag == 0)

print("=== COMPOUND BEHAVIORAL GUARDRAIL ON UNSEEN DIAGNOSTIC ===")
for low_thr in [-0.30, -0.40, -0.50, -0.60]:
    for frac_cut in [0.0, 0.2, 0.5]:
        pred = (s_diag >= 0.3836) | ((s_diag >= low_thr) & is_tcp_d & (fwd_frac_d < frac_cut))
        rec = (pred & pos_d).sum() / pos_d.sum()
        fpr = (pred & neg_d).sum() / neg_d.sum()
        prec = (pred & pos_d).sum() / pred.sum()
        f1 = 2 * prec * rec / (prec + rec)
        print(f"Low Thr: {low_thr:5.2f}, Frac Cut: {frac_cut:4.1f} | Rec={rec*100:6.2f}% | FPR={fpr*100:5.2f}% | Prec={prec*100:6.2f}% | F1={f1*100:6.2f}%")

