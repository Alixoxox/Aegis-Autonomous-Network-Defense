import json
from pathlib import Path

files = [
    'model/neural/output/data_repair_v2/tree_repaired/evaluation_results.json',
    'model/neural/output/data_repair_v3/tree_repaired/evaluation_results.json',
    'model/neural/output/data_repair_v3/tree_behavioral_21/evaluation_results.json',
    'model/neural/output/data_repair_v4/tree_behavioral_21/evaluation_results.json',
    'model/neural/output/data_repair_v5/tree_behavioral_21/evaluation_results.json',
]

print(f"{'Run Directory':<45s} | {'Best Round':>10s} | {'Max Rounds':>10s} | {'Selection Score':>15s}")
print('-' * 90)
for p in files:
    path = Path(p)
    if path.exists():
        d = json.load(open(path))
        best_r = d.get('best_rounds')
        max_r = d.get('max_rounds')
        history = d.get('selection_history', [])
        best_score = max([h.get('selection_score', 0) for h in history]) if history else d.get('selection_score', 0)
        tag = path.parent.parent.name + "/" + path.parent.name
        print(f"{tag:<45s} | {str(best_r):>10s} | {str(max_r):>10s} | {best_score:>15.4f}")

