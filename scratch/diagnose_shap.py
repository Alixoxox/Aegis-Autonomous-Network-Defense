import sys
sys.path.insert(0, '.')
import xgboost as xgb
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
from model.neural.universal_features import apply_true_missingness, UNIVERSAL_BEHAVIORAL_FEATURES

b5 = xgb.Booster()
b5.load_model('model/neural/output/data_repair_v5/tree_behavioral_21/best.ubj')

p5_tbl = pq.read_table('model/neural/output/data_repair_v5/features/external_test.parquet')
feats = list(UNIVERSAL_BEHAVIORAL_FEATURES)
x5 = apply_true_missingness(p5_tbl, feats, true_missing_to_nan=True)
y = p5_tbl.column('label').to_numpy()

d5 = xgb.DMatrix(x5, feature_names=feats, missing=np.nan)
contribs = b5.predict(d5, pred_contribs=True)

df_c = pd.DataFrame(contribs[:, :-1], columns=feats)
bias = contribs[0, -1]
print('Bias (base margin):', bias)

diff = df_c[y==0].mean() - df_c[y==1].mean()
print('\nTop features where Benign gets MORE ATTACK SCORE than Attack in PDMFC (Benign logit - Attack logit):')
for k, v in diff.sort_values(ascending=False).head(10).items():
    print(f"  {k:35s}: {v:+8.4f}")
