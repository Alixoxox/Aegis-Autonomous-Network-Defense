import sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from pathlib import Path

D = Path("/mnt/c/Materials/FYDP - Datasets/v2/features_clean")
WRITE = "--write" in sys.argv
F = D / "unseen_test.parquet"
names = pq.ParquetFile(F).schema_arrow.names
if "timestamp" not in names:
    raise SystemExit("timestamp column nahi mila: " + str(names[-12:]))
feats = [c for c in names if c.startswith("numeric__") and "port" not in c]
COLS = feats + ["label", "source_dataset", "timestamp"]

def target(s):
    return s.astype(str).str.lower().str.contains("wednesday-28-02-2018").to_numpy()

def hashes(t, with_ts=True):
    parts = [t[feats].round(6)]
    if with_ts:
        parts.append(t["timestamp"].astype(str).rename("ts"))
    return pd.util.hash_pandas_object(pd.concat(parts, axis=1), index=False).to_numpy()

pf = pq.ParquetFile(F)
HA, HB, Y = [], [], []
for i in range(pf.num_row_groups):
    t = pf.read_row_group(i, columns=COLS).to_pandas()
    m = target(t["source_dataset"]) & t["label"].notna().to_numpy()
    if m.any():
        t = t[m]
        HA.append(hashes(t, True)); HB.append(hashes(t, False)); Y.append(t["label"].to_numpy(np.int8))
HA, HB, Y = np.concatenate(HA), np.concatenate(HB), np.concatenate(Y)

def count(h):
    df = pd.DataFrame({"h": h, "y": Y})
    conf = df.groupby("h").y.transform("nunique") > 1
    return conf, set(df.loc[conf, "h"].unique())

confA, badA = count(HA)
confB, _ = count(HB)
print("Wed-28 rows:", len(Y), "| attacks:", int(Y.sum()))
print("WITH timestamp   : conflicting rows", int(confA.sum()), "| attack rows", int((confA & (Y == 1)).sum()))
print("WITHOUT timestamp: conflicting rows", int(confB.sum()), "| attack rows", int((confB & (Y == 1)).sum()))
print("RAW reference    : conflicting rows 13204 | attack rows 6602")

if WRITE:
    bad = np.array(sorted(badA), dtype=np.uint64)
    out = D / "unseen_test_new.parquet"; w = None; dropped = 0
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i)
        p = t.select(COLS).to_pandas()
        m = target(p["source_dataset"]) & p["label"].notna().to_numpy()
        drop = np.zeros(len(p), bool)
        if m.any():
            drop = m & np.isin(hashes(p, True), bad)
        dropped += int(drop.sum())
        t = t.filter(pa.array(~drop))
        if w is None:
            w = pq.ParquetWriter(out, t.schema, compression="zstd")
        w.write_table(t)
    w.close()
    F.rename(D / "unseen_test_before_wed28.parquet")
    out.rename(D / "unseen_test.parquet")
    print("written; dropped", dropped, "| old file kept as unseen_test_before_wed28.parquet")
