"""Benchmark evaluation engine for the Aegis Dual-Head Hybrid Architecture.

Evaluates XGBoost + Autoencoder together across canonical partitions:
1. In-Distribution Test Split
2. Unseen Zero-Day Diagnostic Split
3. External Clean Enterprise Split
Outputs both binary intrusion performance metrics and the 4-tier alert engine distribution matrix.
"""

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.hybrid.engine import load_hybrid_detector, predict_hybrid
from models.xgboost_final.features import apply_true_missingness


def parse_args():
    parser = argparse.ArgumentParser(description="Aegis Hybrid Architecture Benchmark Evaluator")
    parser.add_argument(
        "--detector-dir",
        type=str,
        default="data/data_repair_v5/tree_behavioral_21/final_model",
        help="Path to bundle folder containing contract.json, classifier.ubj, and novelty.pt",
    )
    parser.add_argument(
        "--alert-policy",
        type=str,
        default="hybrid_full",
        choices=["classifier_only", "hybrid_full", "hybrid_conservative"],
        help="Operational alert policy (default: hybrid_full)",
    )
    parser.add_argument(
        "--test-path",
        type=str,
        default="data/data_repair_v5/features/test.parquet",
        help="Path to in-distribution test parquet",
    )
    parser.add_argument(
        "--diag-path",
        type=str,
        default="data/data_repair_v5/features/diagnostic.parquet",
        help="Path to unseen zero-day diagnostic parquet",
    )
    parser.add_argument(
        "--ext-path",
        type=str,
        default="data/data_repair_v5/features/external_test.parquet",
        help="Path to external enterprise test parquet",
    )
    parser.add_argument(
        "--can-path",
        type=str,
        default="data/data_repair_v5/canonical/external_test.parquet",
        help="Path to external enterprise canonical parquet",
    )
    return parser.parse_args()


def compute_metrics(y_true, y_pred, scores):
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
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec, "f1": f1,
        "fpr": fpr, "auroc": auc,
    }


def run_evaluation(detector_dir, alert_policy="hybrid_full", test_path=None, diag_path=None, ext_path=None, can_path=None):
    detector = load_hybrid_detector(detector_dir)
    names = detector.feature_names
    has_novelty = detector.novelty is not None

    print("=" * 80)
    print(f"AEGIS HYBRID ARCHITECTURE EVALUATION (Alert Policy: {alert_policy})")
    print("=" * 80)
    print(f"Loaded Bundle       : {detector_dir}")
    print(f"Supervised Head     : XGBoost ({detector.threshold:.6f} log-odds threshold)")
    print(f"Unsupervised Head   : Autoencoder ({'Active' if has_novelty else 'Missing'}, {detector.novelty_threshold:.6f} MSE cutoff)")
    print(f"Operational Policy  : {alert_policy}")
    print(f"Universal Features  : {len(names)} behavioral dimensions")
    print("-" * 80, flush=True)

    results = {}
    tier_counts = {}

    # 1. In-Distribution Test Split
    if test_path and Path(test_path).exists():
        tbl = pq.read_table(test_path)
        y = tbl.column("label").to_numpy().astype(np.int8)
        x_mat = apply_true_missingness(tbl, names, true_missing_to_nan=True)
        df = pd.DataFrame(x_mat, columns=names)
        res = predict_hybrid(detector, df, alert_policy=alert_policy)
        results["test"] = compute_metrics(y, res["alert"].to_numpy(), res["attack_score"].to_numpy())
        tier_counts["test"] = res["alert_level"].value_counts().to_dict()
        del tbl, x_mat, df, res
        gc.collect()

    # 2. Unseen Zero-Day Diagnostic Split
    if diag_path and Path(diag_path).exists():
        tbl = pq.read_table(diag_path)
        y = tbl.column("label").to_numpy().astype(np.int8)
        x_mat = apply_true_missingness(tbl, names, true_missing_to_nan=True)
        df = pd.DataFrame(x_mat, columns=names)
        res = predict_hybrid(detector, df, alert_policy=alert_policy)
        results["diagnostic"] = compute_metrics(y, res["alert"].to_numpy(), res["attack_score"].to_numpy())
        tier_counts["diagnostic"] = res["alert_level"].value_counts().to_dict()
        del tbl, x_mat, df, res
        gc.collect()

    # 3. External Clean Enterprise Split
    if ext_path and can_path and Path(ext_path).exists() and Path(can_path).exists():
        tbl_ext = pq.read_table(ext_path)
        tbl_can = pq.read_table(can_path)
        src_ips = np.array(tbl_can.column("src_ip").to_pylist())
        x_mat = apply_true_missingness(tbl_ext, names, true_missing_to_nan=True)
        df = pd.DataFrame(x_mat, columns=names)
        res = predict_hybrid(detector, df, alert_policy=alert_policy)
        pred = res["alert"].to_numpy()

        is_attacker = (src_ips == "192.168.61.51")
        benign_spec = float((~pred[~is_attacker]).sum() / (~is_attacker).sum()) if (~is_attacker).sum() > 0 else 0.0
        ext_fpr = float(pred[~is_attacker].sum() / (~is_attacker).sum()) if (~is_attacker).sum() > 0 else 0.0
        results["external"] = {"specificity": benign_spec, "fpr": ext_fpr}
        tier_counts["external"] = res["alert_level"].value_counts().to_dict()
        del tbl_ext, tbl_can, x_mat, df, res
        gc.collect()

    # Print summary performance metrics
    print(f"{'Split / Metric':<26} | {'Precision':>10} | {'Recall':>10} | {'F1-Score':>10} | {'FPR':>8} | {'AUROC':>8}")
    print("-" * 80)
    if "test" in results:
        m = results["test"]
        print(f"{'In-Distribution Test':<26} | {m['precision']*100:>9.2f}% | {m['recall']*100:>9.2f}% | {m['f1']*100:>9.2f}% | {m['fpr']*100:>7.2f}% | {m['auROC'] if 'auROC' in m else m['auroc']:>8.4f}")
    if "diagnostic" in results:
        m = results["diagnostic"]
        print(f"{'Unseen Zero-Day Diag':<26} | {m['precision']*100:>9.2f}% | {m['recall']*100:>9.2f}% | {m['f1']*100:>9.2f}% | {m['fpr']*100:>7.2f}% | {m['auROC'] if 'auROC' in m else m['auroc']:>8.4f}")
    if "external" in results:
        m = results["external"]
        print(f"{'External Enterprise':<26} | {'N/A':>10} | {m['specificity']*100:>9.2f}% | {'N/A':>10} | {m['fpr']*100:>7.2f}% | {'N/A':>8}")
    print("=" * 80)

    # Print 4-tier alert distribution matrix
    print("\n" + "=" * 80)
    print("MULTI-TIER ALERT ENGINE DISTRIBUTION MATRIX")
    print("=" * 80)
    print(f"{'Split':<24} | {'critical_hybrid':>16} | {'known_threat':>14} | {'novel_anomaly':>14} | {'none (normal)':>14}")
    print("-" * 80)
    for split_name, counts in tier_counts.items():
        ch = counts.get("critical_hybrid", 0)
        kt = counts.get("known_threat", 0)
        na = counts.get("novel_anomaly", 0)
        nn = counts.get("none", 0)
        label = {"test": "In-Distribution Test", "diagnostic": "Zero-Day Diagnostic", "external": "External Enterprise"}.get(split_name, split_name)
        print(f"{label:<24} | {ch:>16,d} | {kt:>14,d} | {na:>14,d} | {nn:>14,d}")
    print("=" * 80 + "\n")
    return results, tier_counts


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        detector_dir=args.detector_dir,
        alert_policy=args.alert_policy,
        test_path=args.test_path,
        diag_path=args.diag_path,
        ext_path=args.ext_path,
        can_path=args.can_path,
    )
