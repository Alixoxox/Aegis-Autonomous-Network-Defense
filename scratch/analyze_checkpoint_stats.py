import json
from pathlib import Path
import pandas as pd
import numpy as np

eval_path = Path("model/neural/output/data_repair_v5/tree_behavioral_21/evaluation_results.json")

print("=" * 90)
print("DEEP FORENSIC & PERFORMANCE AUDIT: Stage B Behavioral-21 (data_repair_v5)")
print("=" * 90)

if not eval_path.exists():
    print(f"WAITING: {eval_path} has not been generated yet.")
    exit(0)

with open(eval_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# 1. Best Round & Selection Score Trajectory
print(f"\n1. CHECKPOINT SELECTION TRAJECTORY (Best Round Selected: {data.get('best_rounds')})")
print("-" * 90)
history = data.get("selection_history", [])
print(f"{'Round':>7s} | {'Selection Score':>15s} | {'Macro AUROC':>12s} | {'Low-FPR F1':>12s} | {'Bal FPR':>10s}")
print("-" * 65)
for h in history:
    print(f"{h.get('round', 0):>7d} | {h.get('selection_score', 0):>15.4f} | {h.get('macro_family_auc', 0):>12.4f} | {h.get('macro_family_f1_low_fpr', 0):>12.4f} | {h.get('macro_balanced_fpr_low_fpr', 0)*100:>9.2f}%")

# 2. Overall Performance by Evaluation Split
print("\n" + "=" * 90)
print("2. OVERALL BENCHMARK PERFORMANCE (at optimal_flow_balanced)")
print("-" * 90)
summary = data.get("summary_view", {})
print(f"{'Evaluation Split':<20s} | {'Rows':>10s} | {'Precision':>10s} | {'Recall':>10s} | {'F1-Score':>10s} | {'FPR':>8s} | {'AUROC':>8s}")
print("-" * 90)
for k, m in summary.items():
    if not isinstance(m, dict):
        continue
    p = f"{m.get('precision', 0)*100:6.2f}%"
    r = f"{m.get('recall', 0)*100:6.2f}%"
    f1 = f"{m.get('f1', 0)*100:6.2f}%"
    fpr = f"{m.get('false_positive_rate', 0)*100:5.2f}%"
    auc = f"{m.get('auroc'):.4f}" if m.get('auroc') is not None else "n/a"
    print(f"{k:<20s} | {m.get('rows', 0):>10,d} | {p:>10s} | {r:>10s} | {f1:>10s} | {fpr:>8s} | {auc:>8s}")

# 3. Granular Breakdown by Dataset & Attack Family (Test and Unseen Splits)
print("\n" + "=" * 90)
print("3. GRANULAR RECALL & FPR AUDIT (Per-Dataset & Per-Family)")
print("-" * 90)
evals = data.get("evaluations", {}).get("optimal_flow_balanced", {})

low_recall_alerts = []
high_fpr_alerts = []

for split_name in ["test", "unseen_diagnostic", "external_test"]:
    sp_eval = evals.get(split_name, {})
    if not sp_eval:
        continue
    print(f"\n--- Split: {split_name.upper()} ---")
    groups = sp_eval.get("groups", [])
    
    # Filter by family grouping
    fam_groups = [g for g in groups if g.get("grouping") == "family"]
    if fam_groups:
        print(f"  {'Family Name':<35s} | {'Total':>8s} | {'Atk':>8s} | {'Ben':>8s} | {'Recall':>8s} | {'FPR':>7s} | {'AUROC':>7s}")
        print("  " + "-" * 88)
        for g in sorted(fam_groups, key=lambda x: x.get("value", "")):
            val = g.get("value", "")
            tot = g.get("rows", 0)
            atk = g.get("attack_rows", 0)
            ben = g.get("benign_rows", 0)
            rec = f"{g.get('recall', 0)*100:5.1f}%" if atk > 0 else "n/a"
            fpr = f"{g.get('false_positive_rate', 0)*100:4.2f}%" if ben > 0 else "n/a"
            auc = f"{g.get('auroc', 0):.4f}" if g.get('auroc') is not None else "n/a"
            print(f"  {val:<35s} | {tot:>8,d} | {atk:>8,d} | {ben:>8,d} | {rec:>8s} | {fpr:>7s} | {auc:>7s}")
            
            # Check alerts
            if atk > 50 and g.get("recall", 1.0) < 0.70:
                low_recall_alerts.append((split_name, val, g.get("recall", 0), atk))
            if ben > 100 and g.get("false_positive_rate", 0) > 0.03:
                high_fpr_alerts.append((split_name, val, g.get("false_positive_rate", 0), ben))

print("\n" + "=" * 90)
print("4. FORENSIC HEALTH CHECK & DEFECT SCAN")
print("-" * 90)
if low_recall_alerts:
    print(f"WARNING: Found {len(low_recall_alerts)} cohort(s) with Recall < 70%:")
    for sp, fam, r, cnt in low_recall_alerts:
        print(f"  [LOW RECALL] Split '{sp}', Family '{fam}': Recall={r*100:.1f}% ({cnt:,} attack flows)")
else:
    print("PASS: Zero low-recall families detected! All attack cohorts show robust detection.")

if high_fpr_alerts:
    print(f"\nWARNING: Found {len(high_fpr_alerts)} cohort(s) with FPR > 3.0%:")
    for sp, fam, fpr, cnt in high_fpr_alerts:
        print(f"  [HIGH FPR] Split '{sp}', Family '{fam}': FPR={fpr*100:.2f}% ({cnt:,} benign flows)")
else:
    print("PASS: Zero excessive false alarm cohorts! Benign specificity is maintained across all environments.")

# 5. Feature Importances
print("\n" + "=" * 90)
print("5. TOP BEHAVIORAL FEATURE IMPORTANCES (Gain Score)")
print("-" * 90)
gains = data.get("feature_gain_importance", {})
sorted_gains = sorted(gains.items(), key=lambda x: x[1], reverse=True)
for i, (feat, g) in enumerate(sorted_gains[:12]):
    clean_f = feat.replace("numeric__", "").replace("protocol__protocol_", "protocol:")
    print(f"  {i+1:>2d}. {clean_f:<30s}: {g:>10.2f} gain")

print("\n" + "=" * 90)
print("AUDIT COMPLETE")
print("=" * 90)

