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

tbl_diag = pq.read_table("model/neural/output/data_repair_v5/features/diagnostic.parquet")
y_diag = tbl_diag.column('label').to_numpy().astype(np.int8)
x_diag = apply_true_missingness(tbl_diag, names, true_missing_to_nan=True)
s_diag, _ = score_values(x_diag, det['classifier'], det['novelty'], names, allow_nan=True)

tcp_idx = names.index('protocol__protocol_tcp')
frac_idx = names.index('numeric__fwd_packet_fraction')
dur_idx = names.index('numeric__duration')

is_tcp_d = (x_diag[:, tcp_idx] == 1.0)
fwd_frac_d = x_diag[:, frac_idx]
dur_d = x_diag[:, dur_idx]

# Check datasets present in diagnostic
cols = tbl_diag.column_names
source_col = 'source_dataset' if 'source_dataset' in cols else 'dataset'
fam_col = 'attack_family' if 'attack_family' in cols else 'family'

df_diag = pd.DataFrame({
    'label': y_diag,
    'score': s_diag,
    'source': tbl_diag.column(source_col).to_pylist(),
    'family': tbl_diag.column(fam_col).to_pylist(),
    'is_tcp': is_tcp_d,
    'fwd_frac': fwd_frac_d,
    'duration': dur_d
})

# Let's check predictions under current guardrail v1
df_diag['pred_strict'] = (df_diag['score'] >= 0.3836)
df_diag['pred_guardrail_v1'] = (df_diag['score'] >= 0.3836) | ((df_diag['score'] >= -1.50) & df_diag['is_tcp'] & (df_diag['fwd_frac'] < 0.5))

print("=== DIAGNOSTIC BREAKDOWN BY DATASET (Total Flows, Attacks, Benign, Recall, FPR) ===")
for src, grp in df_diag.groupby('source'):
    n_tot = len(grp)
    n_att = int((grp['label'] == 1).sum())
    n_ben = int((grp['label'] == 0).sum())
    
    # Recall
    r_strict = (grp.loc[grp['label'] == 1, 'pred_strict'].mean()) if n_att > 0 else 0
    r_v1 = (grp.loc[grp['label'] == 1, 'pred_guardrail_v1'].mean()) if n_att > 0 else 0
    
    # FPR
    fpr_strict = (grp.loc[grp['label'] == 0, 'pred_strict'].mean()) if n_ben > 0 else 0
    fpr_v1 = (grp.loc[grp['label'] == 0, 'pred_guardrail_v1'].mean()) if n_ben > 0 else 0
    
    mean_att_s = grp.loc[grp['label'] == 1, 'score'].mean() if n_att > 0 else np.nan
    mean_ben_s = grp.loc[grp['label'] == 0, 'score'].mean() if n_ben > 0 else np.nan
    
    print(f"Dataset: {src:<35s} | Tot={n_tot:<7d} | Att={n_att:<7d} | Ben={n_ben:<7d} | R@Strict={r_strict*100:5.1f}% | R@V1={r_v1*100:5.1f}% | FPR@Strict={fpr_strict*100:5.2f}% | FPR@V1={fpr_v1*100:5.2f}% | MeanBenScore={mean_ben_s:6.2f}")

print("\n=== TOTAL DIAGNOSTIC BENIGN FLOWS AND FP DISTRIBUTION ===")
fp_benign = df_diag[(df_diag['label'] == 0) & df_diag['pred_guardrail_v1']]
print(f"Total Benign in Diag: {(df_diag['label'] == 0).sum()}")
print(f"Total FPs in Diag   : {len(fp_benign)} ({len(fp_benign) / (df_diag['label'] == 0).sum() * 100:.2f}%)")
print("\nWhere do these Diag FPs come from?")
print(fp_benign['source'].value_counts())

