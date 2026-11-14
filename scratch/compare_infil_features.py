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
infil_tns = df_diag[(df_diag['label'] == 0) & (df_diag['source'].str.contains('Infilteration', case=False, na=False)) & (df_diag['score'] < -1.50)]

print("Feature comparison between Thursday Infiltration FPs (score >= -1.5) vs TNs (score < -1.5):")
comp = pd.DataFrame({
    'Infil FPs (score >= -1.5)': infil_fps[names].mean(),
    'Infil TNs (score < -1.5)': infil_tns[names].mean()
})
comp['diff'] = comp['Infil FPs (score >= -1.5)'] - comp['Infil TNs (score < -1.5)']
print(comp.sort_values(by='diff', ascending=False).to_string())

