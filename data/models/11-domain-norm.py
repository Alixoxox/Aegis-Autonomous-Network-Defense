import sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, lightgbm as lgb
from sklearn.metrics import roc_auc_score, f1_score

D = Path("/mnt/c/Materials/FYDP - Datasets/v2/features")
rng = np.random.default_rng(42)
KEEP = {"ToN": 0.08, "CIC2018": 0.10, "LITNET": 0.15, "UNSW": 0.15}
names = pq.ParquetFile(D / "train.parquet").schema_arrow.names
feats = [c for c in names if c.startswith("numeric__") and "port" not in c]
meta = ["label", "source_dataset"]

def key(s):  # har source file apna domain; DAPT/CIC files din ke hisab se
    return s.astype(str)

def load(split, frac=None):
    pf = pq.ParquetFile(D / f"{split}.parquet"); out = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=feats + meta).to_pandas()
        t = t[t["label"].notna()]
        if frac:
            k = t["source_dataset"].astype(str).str.lower().map(
                lambda s: 0.08 if "processed_network" in s else 0.10 if "cic-2018" in s
                else 0.15 if ("attackers_only" in s or "unsw" in s or "usnw" in s) else 0.30).to_numpy()
            t = t[rng.random(len(t)) < k]
        t[feats] = t[feats].astype(np.float32); out.append(t)
    return pd.concat(out, ignore_index=True)

def dnorm(df):
    g = df.groupby(key(df["source_dataset"]))[feats]
    mu, sd = g.transform("mean"), g.transform("std").replace(0, 1).fillna(1)
    return ((df[feats] - mu) / sd).to_numpy(np.float32)

tr = load("train", frac=True)
Xtr, ytr = dnorm(tr), tr["label"].to_numpy(np.int8)
print("train", Xtr.shape, flush=True)
model = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=100,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4),
    lgb.Dataset(Xtr, label=ytr), num_boost_round=200)
del Xtr, ytr, tr

for s in ["unseen_test", "validation", "test"]:
    d = load(s); X = dnorm(d); y = d["label"].to_numpy(np.int8)
    p = model.predict(X); pr = (p >= 0.5).astype(int)
    print(f"{s}: F1={f1_score(y, pr):.4f} AUC={roc_auc_score(y, p):.4f} "
          f"recall={((pr==1)&(y==1)).sum()/max(1,(y==1).sum()):.4f} "
          f"FPR={((pr==1)&(y==0)).sum()/max(1,(y==0).sum()):.4f}", flush=True)
    if s == "unseen_test":
        d["pred"] = pr; d["y"] = y
        print(d[d.y == 1].groupby("source_dataset").pred.mean().round(3).to_string())
    del d, X
