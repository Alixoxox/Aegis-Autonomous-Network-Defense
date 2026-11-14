import sys
sys.path.insert(0, '.')
import json
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from model.neural.inference import load_detector, score_values
from model.neural.universal_features import apply_true_missingness

bundle_dir = Path("model/neural/output/data_repair_v5/tree_behavioral_21/final_model")
if not bundle_dir.exists():
    bundle_dir = Path("model/neural/output/safe_champion_v4_pre_enterprise/final_model")

print("=" * 105)
print(f"BENCHMARKING NOVELTY AUTOENCODER & HYBRID DETECTION ({bundle_dir.parent.name})")
print("=" * 105)

det = load_detector(bundle_dir)
contract = det['contract']
names = contract['model_features']
thr = contract['threshold']
nov_thr = contract['novelty_threshold']

feat_dir = bundle_dir.parent.parent / "features"

splits = [
    ("test", "test.parquet"),
    ("unseen_test", "diagnostic.parquet"),
    ("external_test", "external_test.parquet")
]

print(f"Classifier Threshold: {thr:.4f} | Novelty MSE Threshold: {nov_thr:.6f}\n")
print(f"{'Split / Detector Mode':<35s} | {'Precision':>10s} | {'Recall':>10s} | {'F1-Score':>10s} | {'FPR':>8s} | {'AUROC':>8s}")
print("-" * 105)

for split_name, split_file in splits:
    p = feat_dir / split_file
    if not p.exists():
        continue
    tbl = pq.read_table(p)
    y = tbl.column("label").to_numpy().astype(np.int8)
    
    # Extract features with true missingness
    x = apply_true_missingness(tbl, names, true_missing_to_nan=True)
    
    # 1. Score with XGBoost and Autoencoder
    scores, errors = score_values(
        x,
        det['classifier'],
        det['novelty'],
        names,
        numeric_clip=contract.get('numeric_clip', 10.0),
        allow_nan=True,
        novelty_numeric_clip=contract.get('novelty_numeric_clip', 10.0)
    )
    
    # Metric helper
    def calc_metrics(pred, continuous_score=None):
        pos = (y == 1)
        neg = (y == 0)
        tp = int((pred & pos).sum())
        fp = int((pred & neg).sum())
        fn = int((~pred & pos).sum())
        tn = int((~pred & neg).sum())
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        auc = roc_auc_score(y, continuous_score) if (continuous_score is not None and pos.any() and neg.any()) else None
        return prec, rec, f1, fpr, auc

    # A. XGBoost Standalone
    pred_xgb = scores >= thr
    p1, r1, f1_1, fpr1, auc1 = calc_metrics(pred_xgb, scores)
    tag1 = f"[{split_name.upper()}] XGBoost Standalone"
    auc1_str = f"{auc1:.4f}" if auc1 is not None else "n/a"
    print(f"{tag1:<35s} | {p1*100:9.2f}% | {r1*100:9.2f}% | {f1_1*100:9.2f}% | {fpr1*100:7.2f}% | {auc1_str:>8s}")
    
    # B. Novelty Autoencoder Standalone (using reconstruction error as anomaly score)
    pred_ae = errors >= nov_thr
    p2, r2, f1_2, fpr2, auc2 = calc_metrics(pred_ae, errors)
    tag2 = f"[{split_name.upper()}] Autoencoder Standalone"
    auc2_str = f"{auc2:.4f}" if auc2 is not None else "n/a"
    print(f"{tag2:<35s} | {p2*100:9.2f}% | {r2*100:9.2f}% | {f1_2*100:9.2f}% | {fpr2*100:7.2f}% | {auc2_str:>8s}")

    # C. Hybrid Conservative: Tree OR (Unknown & Tree >= 0.0)
    pred_hyb_cons = pred_xgb | (pred_ae & (scores >= 0.0))
    p3, r3, f1_3, fpr3, _ = calc_metrics(pred_hyb_cons, None)
    tag3 = f"[{split_name.upper()}] Hybrid Conservative"
    print(f"{tag3:<35s} | {p3*100:9.2f}% | {r3*100:9.2f}% | {f1_3*100:9.2f}% | {fpr3*100:7.2f}% | {'combined':>8s}")

    # D. Hybrid Full: Tree OR Unknown
    pred_hyb_full = pred_xgb | pred_ae
    p4, r4, f1_4, fpr4, _ = calc_metrics(pred_hyb_full, None)
    tag4 = f"[{split_name.upper()}] Hybrid Full (Max Recall)"
    print(f"{tag4:<35s} | {p4*100:9.2f}% | {r4*100:9.2f}% | {f1_4*100:9.2f}% | {fpr4*100:7.2f}% | {'combined':>8s}")
    print("-" * 105)

print("=" * 105)

