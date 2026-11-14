import sys
sys.path.insert(0, '.')
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd

from model.neural.inference import load_detector, score_values
from model.neural.universal_features import apply_true_missingness

det = load_detector("model/neural/output/data_repair_v5/tree_behavioral_21/final_model")
names = det['contract']['model_features']
booster = det['classifier']

p = "model/neural/output/data_repair_v5/features/test.parquet"
tbl = pq.read_table(p)
src = np.array(tbl.column('source_dataset').to_pylist())
y = tbl.column('label').to_numpy().astype(np.int8)

x = apply_true_missingness(tbl, names, true_missing_to_nan=True)
scores, _ = score_values(x, booster, det['novelty'], names, allow_nan=True)

targets = [
    ("CIC17-PortScan", [i for i, s in enumerate(src) if "PortScan" in s and y[i] == 1]),
    ("DAPT2020-APT", [i for i, s in enumerate(src) if "dapt2020" in s and y[i] == 1]),
    ("CIC17-WebAttacks", [i for i, s in enumerate(src) if "WebAttacks" in s and y[i] == 1]),
    ("UWF-Sum25-2", [i for i, s in enumerate(src) if "Sum25-2" in s and y[i] == 1]),
    ("Enterprise-Malware", [i for i, s in enumerate(src) if "enterprise_malware" in s and y[i] == 1]),
    ("Benign-Corporate", [i for i, s in enumerate(src) if ("splunk" in s or "wayne" in s) and y[i] == 0])
]

print("=" * 110)
print("FEATURE COMPARISON ACROSS LOW-RECALL COHORTS vs MALWARE vs BENIGN")
print("=" * 110)

summary_rows = []
for name, idx in targets:
    if not idx:
        continue
    sub_x = x[idx]
    sub_scores = scores[idx]
    
    # Key features
    row = {
        'Cohort': name,
        'Count': len(idx),
        'Mean Score': sub_scores.mean(),
        'tcp_pct': (sub_x[:, names.index('protocol__protocol_tcp')] == 1).mean() * 100,
        'rst_pct': (sub_x[:, names.index('numeric__rst_flag')] > 0).mean() * 100,
        'syn_pct': (sub_x[:, names.index('numeric__syn_flag')] > 0).mean() * 100,
        'fwd_pkts': np.nanmedian(sub_x[:, names.index('numeric__fwd_packets')]),
        'bwd_pkts': np.nanmedian(sub_x[:, names.index('numeric__bwd_packets')]),
        'duration': np.nanmedian(sub_x[:, names.index('numeric__duration')]),
        'iat_mean': np.nanmedian(sub_x[:, names.index('numeric__flow_iat_mean')]),
    }
    summary_rows.append(row)

res_df = pd.DataFrame(summary_rows)
print(res_df.to_string(index=False))
print("=" * 110)

