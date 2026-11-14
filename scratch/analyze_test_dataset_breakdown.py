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
frac_idx = names.index('numeric__fwd_packet_fraction')

is_tcp_t = (x_test[:, tcp_idx] == 1.0)
fwd_frac_t = x_test[:, frac_idx]

# Tightened guardrail: scan_thr = -2.00, frac_cut <= -0.70
pred_tight = (s_test >= 0.3836) | ((s_test >= -2.00) & is_tcp_t & (fwd_frac_t <= -0.70))

df_test = pd.DataFrame({
    'label': y_test,
    'pred': pred_tight,
    'source': tbl_test.column('source_dataset').to_pylist(),
    'family': tbl_test.column('attack_family').to_pylist()
})

print("=== TEST PARTITION DATASET-BY-DATASET BREAKDOWN ===")
for src, grp in df_test.groupby('source'):
    n_tot = len(grp)
    n_att = int((grp['label'] == 1).sum())
    n_ben = int((grp['label'] == 0).sum())
    
    r = (grp.loc[grp['label'] == 1, 'pred'].mean()) if n_att > 0 else 0
    fpr = (grp.loc[grp['label'] == 0, 'pred'].mean()) if n_ben > 0 else 0
    
    print(f"Dataset: {src:<35s} | Tot={n_tot:<7d} | Att={n_att:<6d} | Ben={n_ben:<7d} | Recall={r*100:5.1f}% | FPR={fpr*100:5.2f}%")

