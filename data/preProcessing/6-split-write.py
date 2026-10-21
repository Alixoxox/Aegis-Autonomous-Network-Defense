import sys
import zlib
from pathlib import Path

if any(arg.split("=", 1)[0] == "--profile" for arg in sys.argv[1:]):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from data.preProcessing.utils.general_pool import main
    main("split")
    raise SystemExit

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SRC = Path("/mnt/c/Materials/FYDP - Datasets/raw/cleaned.parquet")
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
OUT = SRC.parent.parent / ("splits_test" if LIMIT else "splits")
OUT.mkdir(exist_ok=True)

K = 40
PAT = np.array(["train", "train", "validation", "train", "train", "train", "test", "train", "train", "train",
                "validation", "train", "train", "test", "train", "train", "train", "validation", "test", "train"])
UNSEEN = ["Friday-WorkingHours-Morning", "Friday-WorkingHours-Afternoon-DDos",
          "Wednesday-28-02-2018", "UWF-ZeekDataSum25-2"]

pf = pq.ParquetFile(SRC)
schema = pf.schema_arrow
n_rg = pf.num_row_groups

total = {}
for i in range(n_rg):
    s = pf.read_row_group(i, columns=["source_dataset"]).column(0).to_pandas().astype(str)
    for k, v in s.value_counts().items():
        total[k] = total.get(k, 0) + int(v)

offset = {s: zlib.crc32(s.encode()) % 20 for s in total}
is_unseen = {s: any(u in s for u in UNSEEN) for s in total}
is_unsw = {s: ("unsw-nb15" in s.lower() or "usnw-nb15" in s.lower()) for s in total}
seen = {s: 0 for s in total}

writers, counts = {}, {}
last = LIMIT if LIMIT else n_rg

for i in range(last):
    t = pf.read_row_group(i)
    meta = t.select(["source_dataset", "label"]).to_pandas()
    src = meta["source_dataset"].astype(str)
    pos = (src.groupby(src).cumcount() + src.map(seen)).to_numpy()
    for s, n in src.value_counts().items():
        seen[s] += int(n)

    tot = src.map(total).to_numpy()
    off = src.map(offset).to_numpy()
    x = pos * K / tot
    b = np.floor(x).astype(int).clip(0, K - 1)
    frac = x - b
    sp = PAT[(b + off) % 20]
    prev = PAT[(np.clip(b - 1, 0, K - 1) + off) % 20]
    nxt = PAT[(np.clip(b + 1, 0, K - 1) + off) % 20]
    gap = ((frac < 0.01) & (prev != sp) & (b > 0)) | ((frac > 0.99) & (nxt != sp) & (b < K - 1))
    sp = np.where(gap, "gap", sp)
    sp = np.where(src.map(is_unsw).to_numpy(dtype=bool), "train", sp)
    sp = np.where(src.map(is_unseen).to_numpy(dtype=bool), "unseen_test", sp)
    lab = meta["label"].astype("float64").to_numpy()
    sp = np.where(np.isnan(lab), "unknown", sp)

    for name in np.unique(sp):
        m = sp == name
        for lv, c in zip(*np.unique(lab[m], return_counts=True)):
            key = (str(name), "unknown" if np.isnan(lv) else int(lv))
            counts[key] = counts.get(key, 0) + int(c)
        if name == "gap":
            continue
        sub = t.filter(pa.array(m)).cast(schema)
        if name not in writers:
            writers[name] = pq.ParquetWriter(OUT / f"{name}.parquet", schema, compression="zstd")
        writers[name].write_table(sub)
    print(f"row group {i + 1}/{last} done", flush=True)
    del t, meta

for w in writers.values():
    w.close()

rep = pd.Series(counts).unstack(fill_value=0)
rep["total"] = rep.sum(axis=1)
rep.to_csv(OUT / "split_counts.csv")
print()
print(rep.to_string())
print("\nOutput folder:", OUT)
