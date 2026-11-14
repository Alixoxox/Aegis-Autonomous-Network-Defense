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

df_ddos = pd.DataFrame(x_test, columns=names)
df_ddos['family'] = tbl_test.column('attack_family').to_pylist()
df_ddos['source'] = tbl_test.column('source_dataset').to_pylist()
df_ddos = df_ddos[df_ddos['family'] == 'ddos']

print("DDoS features summary:")
print(df_ddos[['numeric__fwd_packet_fraction', 'numeric__flow_packets_per_sec', 'numeric__duration', 'protocol__protocol_tcp', 'protocol__protocol_udp']].describe())

