import sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
import lightgbm as lgb, xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score

D = Path("/mnt/c/Materials/FYDP - Datasets/v2/features")
rng = np.random.default_rng(42)
names = pq.ParquetFile(D / "train.parquet").schema_arrow.names
feats = [c for c in names if c.startswith("numeric__") and "port" not in c]
meta = ["label", "source_dataset"]

def keep_frac(s):
    s = s.astype(str).str.lower()
    return s.map(lambda x: 0.08 if "processed_network" in x else 0.10 if "cic-2018" in x
                 else 0.15 if ("attackers_only" in x or "unsw" in x or "usnw" in x) else 0.30).to_numpy()

X, y = [], []
pf = pq.ParquetFile(D / "train.parquet")
for i in range(pf.num_row_groups):
    t = pf.read_row_group(i, columns=feats + meta).to_pandas()
    t = t[t["label"].notna()]
    t = t[rng.random(len(t)) < keep_frac(t["source_dataset"])]
    X.append(t[feats].to_numpy(np.float32)); y.append(t["label"].to_numpy(np.int8))
X, y = np.vstack(X), np.concatenate(y)
print("train sample:", X.shape, "attack %:", round(100 * y.mean(), 1), flush=True)

idx = rng.choice(len(X), 1_000_000, replace=False)
models = {}
models["LightGBM"] = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=63,
    min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
    verbose=-1, num_threads=4), lgb.Dataset(X, label=y), num_boost_round=200)
print("LightGBM done", flush=True)
models["XGBoost"] = xgb.train(dict(objective="binary:logistic", tree_method="hist", max_depth=8,
    eta=0.1, subsample=0.8, colsample_bytree=0.8, nthread=4), xgb.DMatrix(X, label=y), 200)
print("XGBoost done", flush=True)
models["RandomForest"] = RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=50,
    n_jobs=4, random_state=42).fit(X[idx], y[idx])
print("RandomForest done", flush=True)
del X, y

def predict(name, m, X):
    if name == "XGBoost":
        return m.predict(xgb.DMatrix(X))
    if name == "RandomForest":
        return m.predict_proba(X)[:, 1]
    return m.predict(X)

rows = []
for split in ["validation", "test", "unseen_test"]:
    pf = pq.ParquetFile(D / f"{split}.parquet")
    ys, ps = [], {n: [] for n in models}
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=feats + ["label"]).to_pandas()
        t = t[t["label"].notna()]
        Xs = t[feats].to_numpy(np.float32)
        ys.append(t["label"].to_numpy(np.int8))
        for n, m in models.items():
            ps[n].append(predict(n, m, Xs).astype(np.float32))
    yy = np.concatenate(ys)
    for n in models:
        p = np.concatenate(ps[n]); pr = (p >= 0.5).astype(int)
        rows.append(dict(split=split, model=n, F1=round(f1_score(yy, pr), 4),
                         AUC=round(roc_auc_score(yy, p), 4),
                         recall=round(((pr == 1) & (yy == 1)).sum() / (yy == 1).sum(), 4),
                         FPR=round(((pr == 1) & (yy == 0)).sum() / (yy == 0).sum(), 4)))
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
