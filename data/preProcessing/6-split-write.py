import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.preProcessing.utils.dataset_pool import (
    OUTPUT,
    SCHEMA,
    SCHEMA_36,
    batches,
    totals,
    source_totals,
    split_labels,
)

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
OUT = OUTPUT / ("splits_test" if LIMIT else "splits")
OUT.mkdir(parents=True, exist_ok=True)
if any(OUT.glob("*.parquet*")):
    raise ValueError(f"Split output already exists: {OUT}")

schema = SCHEMA
total_rows, n_rg = totals()

total, new_sources = source_totals()
seen = {s: 0 for s in total}

writers, counts = {}, {}
last = LIMIT if LIMIT else n_rg

for i, t in enumerate(batches()):
    if i >= last:
        break
    meta = t.select(["source_dataset", "label", "attack_category"]).to_pandas()
    sp = split_labels(meta, total, seen, new_sources)
    lab = meta["label"].astype("float64").to_numpy()

    for name in np.unique(sp):
        m = sp == name
        for lv, c in zip(*np.unique(lab[m], return_counts=True)):
            key = (str(name), "unknown" if np.isnan(lv) else int(lv))
            counts[key] = counts.get(key, 0) + int(c)
        if name == "gap":
            continue
        target_schema = SCHEMA_36 if ("fwd_ip_bytes" in t.schema.names or "attack_family" in t.schema.names) else schema
        sub = t.filter(pa.array(m))
        if sub.schema != target_schema and set(target_schema.names).issubset(sub.schema.names):
            sub = sub.select(target_schema.names).cast(target_schema)
        if name not in writers:
            writers[name] = pq.ParquetWriter(OUT / f"{name}.parquet.tmp", sub.schema, compression="zstd")
        writers[name].write_table(sub)
    if i % 25 == 0 or i + 1 == last:
        print(f"batch {i + 1}/{last} done", flush=True)
    del t, meta

for w in writers.values():
    w.close()

if not LIMIT and sum(counts.values()) != total_rows:
    raise ValueError("Split counts do not account for every input row")
for name in writers:
    (OUT / f"{name}.parquet.tmp").replace(OUT / f"{name}.parquet")

rep = pd.Series(counts).unstack(fill_value=0)
rep["total"] = rep.sum(axis=1)
rep.to_csv(OUT / "split_counts.csv")
print()
print(rep.to_string())
print("\nOutput folder:", OUT)
