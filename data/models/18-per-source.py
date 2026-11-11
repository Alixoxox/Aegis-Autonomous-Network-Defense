import numpy as np, pandas as pd, pyarrow.parquet as pq, lightgbm as lgb
from pathlib import Path
from sklearn.metrics import roc_auc_score

D = Path("/mnt/c/Materials/FYDP - Datasets/v2/features_clean")
m = lgb.Booster(model_file="/mnt/c/Materials/FYDP - Datasets/v2/base_lgbm.txt")
names = pq.ParquetFile(D / "unseen_test.parquet").schema_arrow.names
feats = [c for c in names if c.startswith("numeric__") and "port" not in c]
if m.num_feature() != len(feats):
    raise SystemExit("feature count mismatch")
pf = pq.ParquetFile(D / "unseen_test.parquet"); rows = []
for i in range(pf.num_row_groups):
    t = pf.read_row_group(i, columns=feats + ["label", "source_dataset"]).to_pandas()
    t = t[t["label"].notna()]
    t["p"] = m.predict(t[feats].to_numpy(np.float32))
    rows.append(t[["label", "source_dataset", "p"]])
d = pd.concat(rows); d["src"] = d["source_dataset"].astype(str).str[-45:]
out = []
for s, g in d.groupby("src"):
    y, p = g["label"].to_numpy(), g["p"].to_numpy()
    r = dict(source=s, attacks=int(y.sum()), benign=int((y == 0).sum()))
    r["recall@0.5"] = round(float(((p >= .5) & (y == 1)).sum() / max(1, (y == 1).sum())), 3)
    r["FP@0.5"] = int(((p >= .5) & (y == 0)).sum())
    r["AUC"] = round(float(roc_auc_score(y, p)), 3) if 0 < y.sum() < len(y) else None
    out.append(r)
o = pd.DataFrame(out)
o["FP_share_%"] = (100 * o["FP@0.5"] / max(1, o["FP@0.5"].sum())).round(1)
print(o.to_string(index=False))
