import numpy as np, pandas as pd, pyarrow.parquet as pq, lightgbm as lgb
from pathlib import Path
from sklearn.metrics import roc_auc_score

D = Path("/mnt/c/Materials/FYDP - Datasets/v2/features")
M = "/mnt/c/Materials/FYDP - Datasets/v2/base_lgbm.txt"
names = pq.ParquetFile(D / "train.parquet").schema_arrow.names
feats = [c for c in names if c.startswith("numeric__") and "port" not in c]
model = lgb.Booster(model_file=M)
if model.num_feature() != len(feats):
    raise SystemExit(f"Model has {model.num_feature()} features, expected {len(feats)}. Retrain with 28 features.")

def scores(split):
    pf = pq.ParquetFile(D / f"{split}.parquet"); ys, ps = [], []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=feats + ["label"]).to_pandas()
        t = t[t["label"].notna()]
        ys.append(t["label"].to_numpy(np.int8))
        ps.append(model.predict(t[feats].to_numpy(np.float32)).astype(np.float32))
    return np.concatenate(ys), np.concatenate(ps)

def met(y, p, th):
    pr = p >= th
    tp = int((pr & (y == 1)).sum()); fp = int((pr & (y == 0)).sum()); fn = int((~pr & (y == 1)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return dict(th=round(float(th), 2), prec=round(prec, 4), recall=round(rec, 4),
                F1=round(2 * prec * rec / max(1e-9, prec + rec), 4), FPR=round(fp / max(1, int((y == 0).sum())), 4))

ths = np.round(np.arange(0.05, 0.96, 0.05), 2)
yv, pv = scores("validation")
vt = pd.DataFrame([met(yv, pv, t) for t in ths])
print("VALIDATION sweep:"); print(vt.to_string(index=False), flush=True)

t_f1 = float(vt.loc[vt.F1.idxmax(), "th"])
ok = vt[vt.FPR <= 0.02]
t_fpr = float(ok.th.min()) if len(ok) else 0.5
print(f"\nChosen on validation: best-F1 th={t_f1} | lowest th with FPR<=2% th={t_fpr}\n")

for split in ["test", "unseen_test"]:
    y, p = scores(split)
    print(f"=== {split} (AUC={roc_auc_score(y, p):.4f})")
    print(pd.DataFrame([met(y, p, t) for t in sorted({0.5, t_f1, t_fpr})]).to_string(index=False), flush=True)
    if split == "unseen_test":
        print("\nDIAGNOSTIC ONLY (do not choose threshold from this):")
        print(pd.DataFrame([met(y, p, t) for t in ths]).to_string(index=False))
