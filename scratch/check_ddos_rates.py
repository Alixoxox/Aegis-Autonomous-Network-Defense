import sys
sys.path.insert(0, '.')
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd

from model.neural.universal_features import apply_true_missingness

tbl_test = pq.read_table("model/neural/output/data_repair_v5/features/test.parquet")
names = ['numeric__flow_packets_per_sec', 'numeric__duration', 'numeric__fwd_packets', 'numeric__bwd_packets']
x_test = apply_true_missingness(tbl_test, names, true_missing_to_nan=True)

df_ddos = pd.DataFrame(x_test, columns=names)
df_ddos['family'] = tbl_test.column('attack_family').to_pylist()
print("DDoS flow metrics:")
print(df_ddos[df_ddos['family'] == 'ddos'].describe())

print("\nBenign flow metrics:")
df_benign = pd.DataFrame(x_test, columns=names)
df_benign['label'] = tbl_test.column('label').to_numpy()
print(df_benign[df_benign['label'] == 0].describe())

