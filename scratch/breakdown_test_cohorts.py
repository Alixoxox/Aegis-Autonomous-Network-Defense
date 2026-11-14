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

df = pd.DataFrame({
    'label': y_test,
    'score': s_test,
    'source_dataset': tbl_test.column('source_dataset').to_pylist(),
    'attack_family': tbl_test.column('attack_family').to_pylist()
})

print("\n--- Summary per Source Dataset at thresholds: +0.3836, 0.0000, -0.4000 ---")
for src, grp in df.groupby('source_dataset'):
    n_flows = len(grp)
    n_att = int((grp['label'] == 1).sum())
    n_ben = int((grp['label'] == 0).sum())
    if n_att == 0:
        continue
    att_scores = grp.loc[grp['label'] == 1, 'score']
    ben_scores = grp.loc[grp['label'] == 0, 'score']
    
    r_38 = (att_scores >= 0.3836).mean()
    r_00 = (att_scores >= 0.0000).mean()
    r_neg4 = (att_scores >= -0.4000).mean()
    fpr_38 = (ben_scores >= 0.3836).mean() if n_ben > 0 else 0
    fpr_00 = (ben_scores >= 0.0000).mean() if n_ben > 0 else 0
    fpr_neg4 = (ben_scores >= -0.4000).mean() if n_ben > 0 else 0
    
    print(f"Dataset: {src:<25s} | Tot={n_flows:<7d} | Att={n_att:<6d} | Ben={n_ben:<7d} | Mean Att Score={att_scores.mean():6.2f} | R@+0.38={r_38*100:5.1f}% | R@0.0={r_00*100:5.1f}% | R@-0.4={r_neg4*100:5.1f}% | FPR@-0.4={fpr_neg4*100:4.1f}%")

print("\n--- Summary per Attack Family at thresholds: +0.3836, 0.0000, -0.4000 ---")
for fam, grp in df[df['label'] == 1].groupby('attack_family'):
    n_att = len(grp)
    att_scores = grp['score']
    r_38 = (att_scores >= 0.3836).mean()
    r_00 = (att_scores >= 0.0000).mean()
    r_neg4 = (att_scores >= -0.4000).mean()
    print(f"Family: {fam:<30s} | Att={n_att:<6d} | Mean Score={att_scores.mean():6.2f} | R@+0.38={r_38*100:5.1f}% | R@0.0={r_00*100:5.1f}% | R@-0.4={r_neg4*100:5.1f}%")
