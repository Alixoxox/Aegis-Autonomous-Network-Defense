import sys
sys.path.insert(0, '.')
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd

from model.neural.inference import load_detector, score_values
from model.neural.universal_features import apply_true_missingness

bundle_dir = Path("model/neural/output/data_repair_v5/tree_behavioral_21/final_model")
det = load_detector(bundle_dir)
names = det['contract']['model_features']

tbl_test = pq.read_table("model/neural/output/data_repair_v5/features/test.parquet")
y_test = tbl_test.column('label').to_numpy().astype(np.int8)
x_test = apply_true_missingness(tbl_test, names, true_missing_to_nan=True)
s_test, _ = score_values(x_test, det['classifier'], det['novelty'], names, allow_nan=True)

df_test = pd.DataFrame(x_test, columns=names)
df_test['label'] = y_test
df_test['score'] = s_test
df_test['source'] = tbl_test.column('source_dataset').to_pylist()
df_test['family'] = tbl_test.column('attack_family').to_pylist()

# Analyze where False Positives come from when threshold is lowered
# Let's inspect benign flows that score between -0.80 and +0.38 (the ones that become FPs if threshold is lowered)
borderline_fps = df_test[(df_test['label'] == 0) & (df_test['score'] >= -0.80) & (df_test['score'] < 0.38)]
print(f"Total borderline benign FPs (score between -0.80 and +0.38): {len(borderline_fps)}")
print("\nTop sources of these borderline FPs:")
print(borderline_fps['source'].value_counts().head(10))

print("\n--- Key feature differences between Borderline FPs vs Missed PortScans ---")
missed_scans = df_test[(df_test['family'] == 'recon') & (df_test['score'] < 0.38)]
print(f"Total missed PortScans: {len(missed_scans)}")

compare_cols = ['numeric__src_port', 'numeric__dst_port', 'numeric__duration', 'numeric__fwd_packets', 
                'numeric__bwd_packets', 'numeric__flow_packets_per_sec', 'numeric__fwd_packet_fraction',
                'protocol__protocol_tcp', 'protocol__protocol_udp']

print("\nMean feature values:")
comp_df = pd.DataFrame({
    'Missed PortScans': missed_scans[compare_cols].mean(),
    'Borderline FPs (Benign)': borderline_fps[compare_cols].mean(),
    'All True Negatives (Benign < -0.8)': df_test[(df_test['label'] == 0) & (df_test['score'] < -0.8)][compare_cols].mean()
})
print(comp_df.to_string())

