import sys
sys.path.insert(0, '.')
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd

from model.neural.universal_features import apply_true_missingness

tbl_test = pq.read_table("model/neural/output/data_repair_v5/features/test.parquet")
names = ['numeric__fwd_packet_fraction']
x_test = apply_true_missingness(tbl_test, names, true_missing_to_nan=True)

df = pd.DataFrame(x_test, columns=names)
df['family'] = tbl_test.column('attack_family').to_pylist()

print("PortScan fwd_packet_fraction values (z-score):")
print(df[df['family'] == 'recon']['numeric__fwd_packet_fraction'].value_counts().head(10))

