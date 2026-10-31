"""Focused validation-only HIKARI/DAPT cutoff diagnostics from frozen caches."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_saved_scores import RUN, DEST, THRESHOLD, counts, threshold_at_fpr, best_validation_thresholds

# Dataset IDs reconstructed from the metadata stream (see metadata_alignment.json).
CODES = {'DAPT2020': 3, 'HIKARI-2021': 4}
v = np.load(RUN / 'raw/validation_scores.npy', mmap_mode='r')
t = np.load(RUN / 'raw/test_scores.npy', mmap_mode='r')
rows = []
for dataset, code in CODES.items():
    validation = v[v['dataset'] == code]
    test = t[t['dataset'] == code]
    y, z = validation['label'], validation['score']
    thresholds = {'current_pooled_validation_fpr_1pct': THRESHOLD}
    thresholds.update({f'local_validation_fpr_{b:g}': threshold_at_fpr(y, z, b)
                       for b in [.01, .02, .05, .10, .20, .50]})
    thresholds.update(best_validation_thresholds(y, z))
    for operation, threshold in thresholds.items():
        for split, array in [('validation', validation), ('test', test)]:
            rows.append(dict(dataset=dataset, operation=operation, split=split,
                             threshold=threshold,
                             **counts(array['label'], array['score'], threshold)))
result = pd.DataFrame(rows)
result.to_csv(DEST / 'focused_validation_only_operating_points.csv', index=False)
print(result[result.split == 'test'][['dataset', 'operation', 'threshold', 'recall', 'fpr', 'accuracy', 'f1']].to_string(index=False))
