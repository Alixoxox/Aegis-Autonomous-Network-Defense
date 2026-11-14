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

for t_val, t_name in [(0.3836, "Balanced (+0.3836)"), (0.0000, "Neutral (0.0000)"), (-0.3000, "High-Recall (-0.3000)"), (-0.5000, "Aggressive (-0.5000)")]:
    df['pred'] = (df['score'] >= t_val)
    
    # Dataset macro
    ds_recalls = []
    ds_precs = []
    ds_f1s = []
    for src, grp in df.groupby('source_dataset'):
        n_att = (grp['label'] == 1).sum()
        if n_att == 0:
            continue
        tp = ((grp['pred'] == True) & (grp['label'] == 1)).sum()
        fp = ((grp['pred'] == True) & (grp['label'] == 0)).sum()
        fn = ((grp['pred'] == False) & (grp['label'] == 1)).sum()
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        ds_recalls.append(r)
        ds_precs.append(p)
        ds_f1s.append(f1)
        
    # Family macro
    fam_recalls = []
    for fam, grp in df[df['label'] == 1].groupby('attack_family'):
        r = (grp['pred'] == True).mean()
        fam_recalls.append(r)
        
    print(f"--- Operating Point: {t_name} ---")
    print(f"Dataset Macro Recall : {np.mean(ds_recalls)*100:6.2f}%")
    print(f"Dataset Macro F1     : {np.mean(ds_f1s)*100:6.2f}%")
    print(f"Family Macro Recall  : {np.mean(fam_recalls)*100:6.2f}%")
    print(f"Micro (Pooled) Recall: {((df['pred'] == True) & (df['label'] == 1)).sum() / (df['label'] == 1).sum()*100:6.2f}%")
    print(f"Micro (Pooled) Prec  : {((df['pred'] == True) & (df['label'] == 1)).sum() / (df['pred'] == True).sum()*100:6.2f}%")
    print(f"Micro (Pooled) FPR   : {((df['pred'] == True) & (df['label'] == 0)).sum() / (df['label'] == 0).sum()*100:6.2f}%")
    print()

