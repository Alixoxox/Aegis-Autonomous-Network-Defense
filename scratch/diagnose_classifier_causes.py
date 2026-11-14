import sys
sys.path.insert(0, '.')
import json
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from model.neural.inference import load_detector, score_values
from model.neural.universal_features import apply_true_missingness

# Load the new 800-round champion model
det = load_detector("model/neural/output/data_repair_v5/tree_behavioral_21/final_model")
names = det['contract']['model_features']
thr_strict = det['contract']['threshold'] # 1.230568
thr_balanced = det['contract']['operating_points']['macro_median_5pct_fpr'] # 0.38363
thr_zero = det['contract']['operating_points']['default_p05'] # 0.0

feat_dir = Path("model/neural/output/data_repair_v5/features")

def audit_split(p_path, split_name):
    print("=" * 115)
    print(f"AUDITING CLASSIFIER STATS & DATASET MAPPING: {split_name.upper()}")
    print("=" * 115)
    tbl = pq.read_table(p_path)
    src = tbl.column('source_dataset').to_pylist()
    y = tbl.column('label').to_numpy().astype(np.int8)
    
    # If attack_family exists, pull it
    fam = tbl.column('attack_family').to_pylist() if 'attack_family' in tbl.column_names else ['unknown'] * len(y)
    
    x = apply_true_missingness(tbl, names, true_missing_to_nan=True)
    scores, _ = score_values(x, det['classifier'], det['novelty'], names, allow_nan=True)
    
    df = pd.DataFrame({'source': src, 'family': fam, 'y': y, 'score': scores})
    
    print(f"{'Dataset Source / Cohort':<35s} | {'Atk Flows':>10s} | {'Ben Flows':>10s} | {'Atk Mean':>8s} | {'Ben Mean':>8s} | {'Rec@1.23':>8s} | {'Rec@0.38':>8s} | {'Rec@0.00':>8s} | {'FPR@1.23':>8s} | {'AUROC':>7s}")
    print("-" * 115)
    
    grouped = df.groupby('source')
    for s_name, grp in sorted(grouped):
        y_g = grp['y'].to_numpy()
        sc_g = grp['score'].to_numpy()
        pos = (y_g == 1)
        neg = (y_g == 0)
        n_pos = int(pos.sum())
        n_neg = int(neg.sum())
        
        atk_mean = f"{sc_g[pos].mean():+7.2f}" if n_pos > 0 else "    n/a"
        ben_mean = f"{sc_g[neg].mean():+7.2f}" if n_neg > 0 else "    n/a"
        
        rec_strict = f"{(sc_g[pos] >= thr_strict).mean()*100:7.1f}%" if n_pos > 0 else "    n/a"
        rec_bal = f"{(sc_g[pos] >= thr_balanced).mean()*100:7.1f}%" if n_pos > 0 else "    n/a"
        rec_zero = f"{(sc_g[pos] >= thr_zero).mean()*100:7.1f}%" if n_pos > 0 else "    n/a"
        
        fpr_strict = f"{(sc_g[neg] >= thr_strict).mean()*100:7.2f}%" if n_neg > 0 else "   n/a"
        
        auc = roc_auc_score(y_g, sc_g) if (n_pos > 0 and n_neg > 0) else None
        auc_str = f"{auc:7.4f}" if auc is not None else "    n/a"
        
        short_name = s_name.replace("GeneratedLabelledFlows\\TrafficLabelling\\", "").replace("dapt2020-main-csv\\csv\\", "").replace("UWF-ZeekData\\", "")
        if len(short_name) > 35:
            short_name = short_name[:15] + "..." + short_name[-17:]
        print(f"{short_name:<35s} | {n_pos:10,d} | {n_neg:10,d} | {atk_mean:>8s} | {ben_mean:>8s} | {rec_strict:>8s} | {rec_bal:>8s} | {rec_zero:>8s} | {fpr_strict:>8s} | {auc_str:>7s}")
    
    print("-" * 115)
    # Overall
    all_pos = (y == 1)
    all_neg = (y == 0)
    all_auc = roc_auc_score(y, scores) if (all_pos.any() and all_neg.any()) else 0.0
    rec_s = (scores[all_pos] >= thr_strict).mean() * 100
    rec_b = (scores[all_pos] >= thr_balanced).mean() * 100
    rec_z = (scores[all_pos] >= thr_zero).mean() * 100
    fpr_s = (scores[all_neg] >= thr_strict).mean() * 100
    print(f"{'OVERALL ' + split_name.upper():<35s} | {int(all_pos.sum()):10,d} | {int(all_neg.sum()):10,d} | {scores[all_pos].mean():+8.2f} | {scores[all_neg].mean():+8.2f} | {rec_s:7.1f}% | {rec_b:7.1f}% | {rec_z:7.1f}% | {fpr_s:7.2f}% | {all_auc:7.4f}")
    print("=" * 115 + "\n")

audit_split(feat_dir / "test.parquet", "Test Split")
audit_split(feat_dir / "diagnostic.parquet", "Unseen Zero-Day Diagnostic Split")

