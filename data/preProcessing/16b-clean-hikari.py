import sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from pathlib import Path

D = Path("/mnt/c/Materials/FYDP - Datasets/v2/features")
OUT = Path("/mnt/c/Materials/FYDP - Datasets/v2/features_clean")
WRITE = "--write" in sys.argv
names = pq.ParquetFile(D / "train.parquet").schema_arrow.names
feats = [c for c in names if c.startswith("numeric__") and "port" not in c]
TARGETS = ("hikari",)
SPLITS = ["train", "validation", "test", "unseen_test"]

def is_target(s):
    s = s.astype(str).str.lower()
    return s.str.contains("|".join(TARGETS)).to_numpy()

# Pass 1: hash + label for target rows only (conflicts across all splits)
H, Y, S = [], [], []
for split in SPLITS:
    pf = pq.ParquetFile(D / f"{split}.parquet")
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=feats + ["label", "source_dataset"]).to_pandas()
        m = is_target(t["source_dataset"]) & t["label"].notna().to_numpy()
        if not m.any():
            continue
        t = t[m]
        src = t["source_dataset"].astype(str).str.lower().str.contains("hikari").map({True: "H", False: "W"})
        h = pd.util.hash_pandas_object(pd.concat([t[feats].round(6), src.rename("s")], axis=1), index=False).to_numpy()
        H.append(h); Y.append(t["label"].to_numpy(np.int8)); S.append(np.full(len(t), split))
    print("pass1", split, flush=True)
H, Y, S = np.concatenate(H), np.concatenate(Y), np.concatenate(S)
df = pd.DataFrame({"h": H, "y": Y, "s": S})
bad = set(df.loc[df.groupby("h").y.transform("nunique") > 1, "h"].unique())
conf = df.h.isin(bad)
print("target rows:", len(df), "| conflicting rows:", int(conf.sum()), "| attack in conflict:", int((conf & (df.y == 1)).sum()))
print(df[conf].groupby(["s", "y"]).size().unstack(fill_value=0).to_string())
badarr = np.array(sorted(bad), dtype=np.uint64)

if WRITE:
    OUT.mkdir(exist_ok=True)
    for split in SPLITS + ["train_augmented"]:
        src_f = D / f"{split}.parquet"
        if not src_f.exists():
            continue
        pf = pq.ParquetFile(src_f); w = None; dropped = 0
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i)
            pdf = t.select(feats + ["label", "source_dataset"]).to_pandas()
            m = is_target(pdf["source_dataset"]) & pdf["label"].notna().to_numpy()
            drop = np.zeros(len(pdf), bool)
            if m.any():
                src = pdf["source_dataset"].astype(str).str.lower().str.contains("hikari").map({True: "H", False: "W"})
                h = pd.util.hash_pandas_object(pd.concat([pdf[feats].round(6), src.rename("s")], axis=1), index=False).to_numpy()
                drop = m & np.isin(h, badarr) & (pdf['label'].to_numpy() == 1)
            dropped += int(drop.sum())
            t = t.filter(pa.array(~drop))
            if w is None:
                w = pq.ParquetWriter(OUT / f"{split}.parquet", t.schema, compression="zstd")
            w.write_table(t)
        w.close(); print(split, "written, dropped", dropped, flush=True)
