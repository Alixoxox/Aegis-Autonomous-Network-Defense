import json
from pathlib import Path

eval_path = Path("model/neural/output/data_repair_v5/tree_behavioral_21/evaluation_results.json")
with open(eval_path) as f:
    d = json.load(f)

evals = d.get('evaluations', {})
print("=" * 110)
print("COMPARISON OF ALL OPERATING THRESHOLDS")
print("=" * 110)
print(f"{'Operating Point':<25s} | {'Thr':>6s} | {'Test P':>7s} {'Test R':>7s} {'Test F1':>8s} {'Test FPR':>9s} | {'Unseen R':>9s} {'Unseen FPR':>11s} | {'PDMFC R':>8s}")
print("-" * 110)

for op, splits in evals.items():
    test_ov = splits.get('test', {}).get('overall', {})
    unseen_ov = splits.get('unseen_diagnostic', {}).get('overall', {})
    ext_ov = splits.get('external_test', {}).get('overall', {})
    thr = test_ov.get('threshold', 0)
    tp_p = test_ov.get("precision", 0) * 100
    tp_r = test_ov.get("recall", 0) * 100
    tp_f1 = test_ov.get("f1", 0) * 100
    tp_fpr = test_ov.get("false_positive_rate", 0) * 100
    un_r = unseen_ov.get("recall", 0) * 100
    un_fpr = unseen_ov.get("false_positive_rate", 0) * 100
    pdm_r = ext_ov.get("recall", 0) * 100
    print(f"{op:<25s} | {thr:6.3f} | {tp_p:6.2f}% {tp_r:6.2f}% {tp_f1:7.2f}% {tp_fpr:8.2f}% | {un_r:8.2f}% {un_fpr:10.2f}% | {pdm_r:7.2f}%")
print("=" * 110)

