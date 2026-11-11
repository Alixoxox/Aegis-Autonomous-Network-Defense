import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

D = Path("/mnt/c/Materials/FYDP - Datasets/v2/features_clean")
NO_PORTS = "--no-ports" in sys.argv
USE_AUG = "--aug" in sys.argv
NO_MISS = "--no-missing" in sys.argv
rng = np.random.default_rng(42)

KEEP = {"ToN": 0.08, "CIC2018": 0.10, "LITNET": 0.15, "UNSW": 0.15}
DEFAULT_KEEP = 0.30

def grp(s):
    s = s.astype(str).str.lower()
    return pd.Series(np.select(
        [s.str.contains("processed_network"), s.str.contains("cic-2018"), s.str.contains("attackers_only"),
         s.str.contains("unsw|usnw"), s.str.contains("cic-2017"), s.str.contains("uwf"),
         s.str.contains("hikari"), s.str.contains("dapt")],
        ["ToN", "CIC2018", "LITNET", "UNSW", "CIC2017", "UWF", "HIKARI", "DAPT"], "OTHER"), index=s.index)

names = pq.ParquetFile(D / "train.parquet").schema_arrow.names
feats = [c for c in names if c.startswith(("numeric__", "missing__"))]
if NO_PORTS:
    feats = [c for c in feats if "src_port" not in c and "dst_port" not in c]
if NO_MISS:
    feats = [c for c in feats if not c.startswith("missing__")]
print("features:", len(feats), "| no_ports:", NO_PORTS, "| aug:", USE_AUG, flush=True)
meta = ["label", "source_dataset", "attack_family"]

def sample_train():
    X, y = [], []
    pf = pq.ParquetFile(D / "train.parquet")
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=feats + meta).to_pandas()
        t = t[t["label"].notna()]
        g = grp(t["source_dataset"])
        keep = rng.random(len(t)) < g.map(lambda k: KEEP.get(k, DEFAULT_KEEP)).to_numpy()
        t = t[keep]
        X.append(t[feats].to_numpy(dtype=np.float32)); y.append(t["label"].to_numpy(dtype=np.int8))
    if USE_AUG:
        t = pq.read_table(D / "train_augmented.parquet", columns=feats + meta).to_pandas()
        t = t[t["label"].notna()]
        X.append(t[feats].to_numpy(dtype=np.float32)); y.append(t["label"].to_numpy(dtype=np.int8))
    return np.vstack(X), np.concatenate(y)

X, y = sample_train()
print("train sample:", X.shape, "attack %:", round(100 * y.mean(), 1), flush=True)
model = lgb.train(
    dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=100,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4),
    lgb.Dataset(X, label=y), num_boost_round=200)
del X, y

def evaluate(split):
    pf = pq.ParquetFile(D / f"{split}.parquet")
    ys, ps, rows = [], [], []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=feats + meta).to_pandas()
        t = t[t["label"].notna()]
        p = model.predict(t[feats].to_numpy(dtype=np.float32))
        ys.append(t["label"].to_numpy(dtype=np.int8)); ps.append(p.astype(np.float32))
        rows.append(pd.DataFrame({"g": grp(t["source_dataset"]).to_numpy(), "fam": t["attack_family"].astype(str).to_numpy(),
                                  "y": ys[-1], "pred": (p >= 0.5).astype(np.int8)}))
    y, p = np.concatenate(ys), np.concatenate(ps)
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    print(f"\n=== {split}: rows={len(y):,} attack%={100*y.mean():.1f}")
    print(f"precision={prec:.4f} recall={rec:.4f} f1={2*prec*rec/max(1e-9,prec+rec):.4f} "
          f"FPR={fp/max(1,int((y==0).sum())):.4f} AUC={roc_auc_score(y, p):.4f}", flush=True)
    r = pd.concat(rows)
    a = r[r.y == 1].groupby("g").pred.agg(["mean", "size"]).rename(columns={"mean": "attack_recall", "size": "attacks"})
    b = r[r.y == 0].groupby("g").pred.agg(["mean", "size"]).rename(columns={"mean": "benign_FPR", "size": "benign"})
    print(a.join(b, how="outer").round(4).to_string())
    f = r[r.y == 1].groupby("fam").pred.agg(["mean", "size"]).rename(columns={"mean": "recall", "size": "n"})
    print("\nrecall by attack_family (n>=1000):")
    print(f[f.n >= 1000].sort_values("n", ascending=False).round(4).to_string())

for s in ["validation", "test", "unseen_test"]:
    evaluate(s)
imp = pd.Series(model.feature_importance("gain"), index=feats).sort_values(ascending=False)
print("\ntop 10 features (gain):")
print((imp.head(10) / imp.sum()).round(3).to_string())
