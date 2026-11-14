import sys
sys.path.insert(0, '.')
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from model.neural.inference import load_detector, score_values
from model.neural.universal_features import apply_true_missingness

bundle_dir = Path("model/neural/output/final_champion_v5_production")
det = load_detector(bundle_dir)
names = det['contract']['model_features']
thr = det['contract']['threshold']
guardrail = det['contract'].get('behavioral_guardrail', {})

tbl_ext = pq.read_table("model/neural/output/data_repair_v5/features/external_test.parquet")
y_ext = tbl_ext.column('label').to_numpy().astype(np.int8)
x_ext = apply_true_missingness(tbl_ext, names, true_missing_to_nan=True)
s_ext, _ = score_values(x_ext, det['classifier'], det['novelty'], names, allow_nan=True)

pos = (y_ext == 1)
neg = (y_ext == 0)

pred = (s_ext >= thr)
if guardrail.get('enabled', False):
    low_thr = float(guardrail.get('low_threshold', -2.0))
    frac_max = float(guardrail.get('fwd_packet_fraction_max', -0.70))
    tcp_idx = names.index(guardrail.get('protocol_feature', 'protocol__protocol_tcp'))
    frac_idx = names.index('numeric__fwd_packet_fraction')
    is_tcp = (x_ext[:, tcp_idx] == 1.0)
    low_frac = (x_ext[:, frac_idx] <= frac_max)
    pred = pred | ((s_ext >= low_thr) & is_tcp & low_frac)

tp = int((pred & pos).sum())
fp = int((pred & neg).sum())
fn = int((~pred & pos).sum())
tn = int((~pred & neg).sum())

rec = tp / (tp + fn) if (tp + fn) > 0 else 0
prec = tp / (tp + fp) if (tp + fp) > 0 else 0
f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
auc = roc_auc_score(y_ext, s_ext) if len(np.unique(y_ext)) > 1 else np.nan

print("=== EXTERNAL TEST EVALUATION ===")
print(f"Total Rows: {len(tbl_ext)}")
print(f"Attacks   : {pos.sum()}")
print(f"Benign    : {neg.sum()}")
print(f"Precision : {prec*100:.2f}%")
print(f"Recall    : {rec*100:.2f}%")
print(f"F1-Score  : {f1*100:.2f}%")
print(f"FPR       : {fpr*100:.2f}%")
print(f"AUROC     : {auc:.4f}")

# Datasets in external_test
source_col = 'source_dataset' if 'source_dataset' in tbl_ext.column_names else 'dataset'
if source_col in tbl_ext.column_names:
    df = pd.DataFrame({
        'label': y_ext,
        'pred': pred,
        'score': s_ext,
        'source': tbl_ext.column(source_col).to_pylist()
    })
    print("\nBreakdown by Dataset in external_test:")
    for src, grp in df.groupby('source'):
        n_tot = len(grp)
        n_att = int((grp['label'] == 1).sum())
        n_ben = int((grp['label'] == 0).sum())
        r = (grp.loc[grp['label'] == 1, 'pred'].mean()) if n_att > 0 else 0
        f = (grp.loc[grp['label'] == 0, 'pred'].mean()) if n_ben > 0 else 0
        print(f"Source: {src:<35s} | Tot={n_tot} | Att={n_att} | Ben={n_ben} | Rec={r*100:.1f}% | FPR={f*100:.2f}%")

