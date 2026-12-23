"""Benchmark stress testing for Aegis Production Champion against external out-of-distribution datasets."""

import sys
sys.path.insert(0, '.')
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import roc_auc_score

from aegis_ids_paths import CHAMPION_DIR, DATA_DIR, IDS_ROOT
from models.xgboost_final.inference import load_detector, predict_flows

def evaluate_external_dataset(name: str, parquet_path: Path, detector):
    print("=" * 80)
    print(f"STRESS TESTING EXTERNAL DATASET: {name}")
    print(f"Source Path: {parquet_path}")
    print("=" * 80)
    
    tbl = pq.read_table(parquet_path)
    df = tbl.to_pandas()
    print(f"Total flows loaded: {len(df):,}")
    
    labels = df['label'].to_numpy().astype(np.int8)
    families = df['attack_family'].to_numpy() if 'attack_family' in df.columns else np.array(['unknown'] * len(df))
    
    # Run production inference
    print("Running production inference...")
    res = predict_flows(df, detector)
    
    preds = res['label'].to_numpy().astype(bool)
    scores = res['attack_score'].to_numpy()
    
    pos = (labels == 1)
    neg = (labels == 0)
    
    tp = int((preds & pos).sum())
    fp = int((preds & neg).sum())
    fn = int((~preds & pos).sum())
    tn = int((~preds & neg).sum())
    
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    auc = roc_auc_score(labels, scores) if len(np.unique(labels)) > 1 else np.nan
    
    print("-" * 80)
    print(f"OVERALL RESULTS FOR {name}:")
    print(f"  Attack Flows  : {pos.sum():,}")
    print(f"  Benign Flows  : {neg.sum():,}")
    print(f"  Recall (TPR)  : {rec * 100:.2f}%")
    print(f"  False Alarm   : {fpr * 100:.2f}%")
    print(f"  Precision     : {prec * 100:.2f}%")
    print(f"  F1-Score      : {f1 * 100:.2f}%")
    print(f"  AUROC         : {auc:.4f}")
    print("-" * 80)
    
    # Family breakdown
    print(f"{'Attack Family / Cohort':<28s} | {'Total':>9s} | {'Detected':>9s} | {'Recall':>9s} | {'Avg Score':>9s}")
    print("-" * 80)
    for fam in sorted(np.unique(families)):
        m = (families == fam)
        n_fam = int(m.sum())
        if fam == 'benign':
            fp_fam = int((preds & m).sum())
            fpr_fam = fp_fam / n_fam if n_fam > 0 else 0.0
            print(f"{fam:<28s} | {n_fam:9,d} | {fp_fam:9,d} (FP) | {fpr_fam*100:8.2f}% FPR | {scores[m].mean():9.2f}")
        else:
            tp_fam = int((preds & m).sum())
            rec_fam = tp_fam / n_fam if n_fam > 0 else 0.0
            print(f"{fam:<28s} | {n_fam:9,d} | {tp_fam:9,d} (TP) | {rec_fam*100:8.2f}% | {scores[m].mean():9.2f}")
    print("=" * 80)
    print()
    return {
        'name': name,
        'total': len(df),
        'attacks': int(pos.sum()),
        'benign': int(neg.sum()),
        'recall': rec,
        'fpr': fpr,
        'precision': prec,
        'f1': f1,
        'auroc': auc
    }

def main():
    import argparse
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    load_dotenv(IDS_ROOT / ".env", override=False)
    configured_root = Path(os.environ.get("FYDP_DATA_ROOT") or DATA_DIR).expanduser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=IDS_ROOT / configured_root,
        help="Root containing excluded_academic (default: FYDP_DATA_ROOT or IDS/data)",
    )
    parser.add_argument('--insdn', default=None, help='Direct path to InSDN parquet file')
    parser.add_argument('--usb-ids', default=None, help='Direct path to USB-IDS-1 parquet file')
    args = parser.parse_args()

    det = load_detector(CHAMPION_DIR)
    academic_dir = Path(args.data_root) / "excluded_academic"

    # 1. InSDN Dataset (IEEE 2020 SDN Benchmark)
    insdn_path = Path(args.insdn) if args.insdn else (academic_dir / "insdn.parquet")
    if insdn_path.exists():
        evaluate_external_dataset("InSDN (Software Defined Networking Benchmark)", insdn_path, det)
    else:
        print(f"Skipping InSDN: {insdn_path} not found")

    # 2. USB-IDS-1 Dataset (Application Layer DoS & Slowloris Benchmark)
    usb_path = Path(args.usb_ids) if args.usb_ids else (academic_dir / "usb_ids_1.parquet")
    if usb_path.exists():
        evaluate_external_dataset("USB-IDS-1 (Application Layer DoS / Slowloris Benchmark)", usb_path, det)
    else:
        print(f"Skipping USB-IDS-1: {usb_path} not found")


if __name__ == '__main__':
    main()

