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

tcp_idx = names.index('protocol__protocol_tcp')
frac_idx = names.index('numeric__fwd_packet_fraction')

is_tcp_t = (x_test[:, tcp_idx] == 1.0)
fwd_frac_t = x_test[:, frac_idx]

pos_t = (y_test == 1)
pred_t = (s_test >= 0.3836) | ((s_test >= -1.50) & is_tcp_t & (fwd_frac_t < 0.5))

missed_mask = (pos_t & ~pred_t)
print(f"Total missed attack flows at 82.8% recall: {missed_mask.sum()}")

df_missed = pd.DataFrame({
    'dataset': tbl_test.column('source_dataset').to_pylist(),
    'family': tbl_test.column('attack_family').to_pylist(),
    'score': s_test
})[missed_mask]

print("\nBreakdown of remaining missed flows by Dataset:")
print(df_missed['dataset'].value_counts())

print("\nBreakdown of remaining missed flows by Family:")
print(df_missed['family'].value_counts())

print("\nMean scores of top missed families:")
print(df_missed.groupby('family')['score'].agg(['count', 'mean', 'min', 'max']))

