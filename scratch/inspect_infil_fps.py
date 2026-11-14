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

tbl_diag = pq.read_table("model/neural/output/data_repair_v5/features/diagnostic.parquet")
y_diag = tbl_diag.column('label').to_numpy().astype(np.int8)
x_diag = apply_true_missingness(tbl_diag, names, true_missing_to_nan=True)
s_diag, _ = score_values(x_diag, det['classifier'], det['novelty'], names, allow_nan=True)

df_diag = pd.DataFrame(x_diag, columns=names)
df_diag['label'] = y_diag
df_diag['score'] = s_diag
df_diag['source'] = tbl_diag.column('source_dataset').to_pylist()

infil_fps = df_diag[(df_diag['label'] == 0) & (df_diag['source'].str.contains('Infilteration', case=False, na=False)) & (df_diag['score'] >= -1.50)]
print(f"Total FPs in Thursday-Infiltration: {len(infil_fps)}")
print(infil_fps[['numeric__src_port', 'numeric__dst_port', 'numeric__duration', 'numeric__fwd_packets', 'numeric__bwd_packets', 'numeric__fwd_packet_fraction', 'numeric__syn_flag', 'numeric__ack_flag', 'numeric__rst_flag', 'numeric__fin_flag', 'protocol__protocol_tcp', 'protocol__protocol_udp']].describe())

print("\nBenign Infiltration with score < -1.50 (True Negatives):")
infil_tns = df_diag[(df_diag['label'] == 0) & (df_diag['source'].str.contains('Infilteration', case=False, na=False)) & (df_diag['score'] < -1.50)]
print(infil_tns[['numeric__src_port', 'numeric__dst_port', 'numeric__duration', 'numeric__fwd_packets', 'numeric__bwd_packets', 'numeric__fwd_packet_fraction', 'numeric__syn_flag', 'numeric__ack_flag', 'numeric__rst_flag', 'numeric__fin_flag', 'protocol__protocol_tcp', 'protocol__protocol_udp']].describe())

