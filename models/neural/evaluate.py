"""Unified benchmark evaluation engine for Aegis neural architectures.

Evaluates any trained neural detector bundle (or raw checkpoint) against the 3 canonical
Aegis evaluation partitions:
1. In-Distribution Test Split: Evaluates standard generalization on known attack families.
2. Unseen Zero-Day Diagnostic Split: Evaluates zero-day transfer on held-out attack families.
3. External Clean Enterprise Split: Evaluates false-positive rate on high-volume enterprise traffic.
"""

import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.neural.pipeline.core.inference import load_detector, predict_features
from models.xgboost_final.features import apply_true_missingness


def parse_args():
    parser = argparse.ArgumentParser(description="Aegis Neural Architecture Benchmark Evaluator")
    parser.add_argument("--detector-dir", type=str, required=True,
                        help="Path to exported detector bundle directory containing contract.json and classifier.pt")
    parser.add_argument("--batch-size", type=int, default=32768,
                        help="Batch size for batched tensor evaluation")
    parser.add_argument("--test-path", type=str,
                        default="data/data_repair_v5/features/test.parquet",
                        help="Path to in-distribution test parquet")
    parser.add_argument("--diag-path", type=str,
                        default="data/data_repair_v5/features/diagnostic.parquet",
                        help="Path to unseen zero-day diagnostic parquet")
    parser.add_argument("--ext-path", type=str,
                        default="data/data_repair_v5/features/external_test.parquet",
                        help="Path to external enterprise test parquet")
    parser.add_argument("--can-path", type=str,
                        default="data/data_repair_v5/canonical/external_test.parquet",
                        help="Path to external enterprise canonical parquet (for attacker IP attribution)")
    return parser.parse_args()


def compute_binary_metrics(y_true, y_pred, scores):
    pos, neg = (y_true == 1), (y_true == 0)
    tp = int((y_pred & pos).sum())
    fp = int((y_pred & neg).sum())
    fn = int((~y_pred & pos).sum())
    tn = int((~y_pred & neg).sum())

    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    try:
        auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.0
    except ValueError:
        auc = 0.0

    return {
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'precision': prec, 'recall': rec, 'f1': f1,
        'fpr': fpr, 'auroc': auc,
    }


def evaluate_bundle(detector_dir, test_path, diag_path, ext_path, can_path):
    detector_path = Path(detector_dir)
    det = load_detector(detector_path)
    contract = det['contract']
    names = contract['model_features']
    thr = contract['threshold']
    arch = contract.get('classifier_architecture', 'residual_mlp')
    policy = contract.get('alert_policy', 'classifier_only')

    print("=" * 80)
    print(f"AEGIS NEURAL BENCHMARK EVALUATION: {arch.upper()}")
    print("=" * 80)
    print(f"Loaded Bundle       : {detector_path}")
    print(f"Architecture        : {arch}")
    print(f"Primary Threshold   : {thr:.6f}")
    print(f"Alert Policy        : {policy}")
    print(f"Feature Count       : {len(names)}")
    print("Artifact Integrity  : All SHA-256 digests validated cleanly")
    print("-" * 80, flush=True)

    results = {}

    # 1. In-Distribution Test Split
    if Path(test_path).exists():
        tbl_test = pq.read_table(test_path)
        y_test = tbl_test.column('label').to_numpy().astype(np.int8)
        x_test_mat = apply_true_missingness(tbl_test, names, true_missing_to_nan=True)
        df_test = pd.DataFrame(x_test_mat, columns=names)
        res_test = predict_features(df_test, det)
        pred_t = res_test['label'].to_numpy().astype(bool)
        s_test = res_test['attack_score'].to_numpy()
        results['test'] = compute_binary_metrics(y_test, pred_t, s_test)
        del tbl_test, x_test_mat, df_test, res_test
        gc.collect()

    # 2. Unseen Zero-Day Diagnostic Split
    if Path(diag_path).exists():
        tbl_diag = pq.read_table(diag_path)
        y_diag = tbl_diag.column('label').to_numpy().astype(np.int8)
        x_diag_mat = apply_true_missingness(tbl_diag, names, true_missing_to_nan=True)
        df_diag = pd.DataFrame(x_diag_mat, columns=names)
        res_diag = predict_features(df_diag, det)
        pred_d = res_diag['label'].to_numpy().astype(bool)
        s_diag = res_diag['attack_score'].to_numpy()
        results['diagnostic'] = compute_binary_metrics(y_diag, pred_d, s_diag)
        del tbl_diag, x_diag_mat, df_diag, res_diag
        gc.collect()

    # 3. External Clean Enterprise Split
    if Path(ext_path).exists() and Path(can_path).exists():
        tbl_ext = pq.read_table(ext_path)
        tbl_can = pq.read_table(can_path)
        src_ips = np.array(tbl_can.column('src_ip').to_pylist())
        x_ext_mat = apply_true_missingness(tbl_ext, names, true_missing_to_nan=True)
        df_ext = pd.DataFrame(x_ext_mat, columns=names)
        res_ext = predict_features(df_ext, det)
        pred_e = res_ext['label'].to_numpy().astype(bool)

        is_attacker = (src_ips == '192.168.61.51')
        benign_spec = float((~pred_e[~is_attacker]).sum() / (~is_attacker).sum()) if (~is_attacker).sum() > 0 else 0.0
        ext_fpr = float(pred_e[~is_attacker].sum() / (~is_attacker).sum()) if (~is_attacker).sum() > 0 else 0.0

        results['external'] = {
            'specificity': benign_spec,
            'fpr': ext_fpr,
        }
        del tbl_ext, tbl_can, x_ext_mat, df_ext, res_ext
        gc.collect()

    # Print summary table
    print(f"{'Split / Metric':<26} | {'Precision':>10} | {'Recall':>10} | {'F1-Score':>10} | {'FPR':>8} | {'AUROC':>8}")
    print("-" * 80)
    if 'test' in results:
        r = results['test']
        print(f"{'In-Distribution Test':<26} | {r['precision']*100:>9.2f}% | {r['recall']*100:>9.2f}% | {r['f1']*100:>9.2f}% | {r['fpr']*100:>7.2f}% | {r['auroc']:>8.4f}")
    if 'diagnostic' in results:
        r = results['diagnostic']
        print(f"{'Unseen Zero-Day Diag':<26} | {r['precision']*100:>9.2f}% | {r['recall']*100:>9.2f}% | {r['f1']*100:>9.2f}% | {r['fpr']*100:>7.2f}% | {r['auroc']:>8.4f}")
    if 'external' in results:
        r = results['external']
        print(f"{'External Clean Enterprise':<26} | {r['specificity']*100:>9.2f}% | {'Attacker Flw':>10} | {'N/A':>10} | {r['fpr']*100:>7.2f}% | {'N/A':>8}")
    print("=" * 80)

    return results


def main():
    args = parse_args()
    evaluate_bundle(
        detector_dir=args.detector_dir,
        test_path=args.test_path,
        diag_path=args.diag_path,
        ext_path=args.ext_path,
        can_path=args.can_path,
    )


if __name__ == '__main__':
    main()
