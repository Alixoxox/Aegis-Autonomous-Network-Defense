from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.preProcessing.utils.dataset_pool import OUTPUT, BATCH_SIZE

D = OUTPUT / "splits_labeled"
if (D / "train_augmented.parquet").exists():
    raise ValueError("Augmentation output already exists")
pf = pq.ParquetFile(D / "train.parquet")
MIN_N, CAP, MULT = 30, 5000, 20
rng = np.random.default_rng(42)

counts = {}
for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=["attack_family"], use_threads=False):
    s = batch.column(0).to_pandas().astype(str)
    for k, v in s.value_counts().items():
        counts[k] = counts.get(k, 0) + int(v)

skip = {"benign", "unknown", "unmapped"}
targets = {f: n for f, n in counts.items() if f not in skip and MIN_N <= n < CAP}
print("Augment targets:", targets)
print("Skipped (too few):", {f: n for f, n in counts.items() if f not in skip and n < MIN_N})

parts = []
for batch in pf.iter_batches(batch_size=BATCH_SIZE, use_threads=False):
    t = batch.to_pandas(types_mapper=pd.ArrowDtype)
    t = t[t["attack_family"].astype(str).isin(targets)]
    if len(t):
        parts.append(t)
real = pd.concat(parts, ignore_index=True) if parts else pa.Table.from_batches([], schema=pf.schema_arrow).to_pandas(types_mapper=pd.ArrowDtype)

cols = list(real.columns)
a, b = cols.index("duration"), cols.index("psh_flag")
feat = [c for c in cols[a:b + 1] if pa.types.is_integer(pf.schema_arrow.field(c).type)
        or pa.types.is_floating(pf.schema_arrow.field(c).type)]
print("Interpolated features:", len(feat))

out = []
for fam, n in targets.items():
    sub = real[real["attack_family"].astype(str) == fam].reset_index(drop=True)
    need = min(CAP, MULT * n) - n
    if need <= 0:
        continue
    # Preserve each source's protocol, labels, and measured/missing feature set.
    keys = [sub[c] for c in ("source_dataset", "protocol", "attack_category", "attack_technique")]
    keys.append(sub[feat].isna().apply(tuple, axis=1))
    groups = [np.asarray(indices) for indices in sub.groupby(keys, dropna=False, sort=False).indices.values()
              if len(indices) >= 2]
    eligible = np.concatenate(groups) if groups else np.array([], dtype=int)
    if not len(eligible):
        print(f"{fam}: skipped (no compatible pair of training donors)")
        continue
    ia = rng.choice(eligible, size=need)
    ib = np.empty(need, dtype=int)
    for indices in groups:
        positions = np.flatnonzero(np.isin(ia, indices))
        # A nonzero cyclic offset always chooses a distinct real row.
        starts = np.searchsorted(indices, ia[positions])
        ib[positions] = indices[(starts + rng.integers(1, len(indices), len(positions))) % len(indices)]
    lam = rng.random(need)
    syn = sub.iloc[ia].reset_index(drop=True).copy()
    for c in feat:
        x = sub[c].to_numpy(dtype="float64", na_value=np.nan)
        xa, xb = x[ia], x[ib]
        v = xa + lam * (xb - xa)
        dtype = pf.schema_arrow.field(c).type
        if pa.types.is_integer(dtype):
            v = np.rint(v)
        syn[c] = pd.Series(pa.array(v, type=dtype, from_pandas=True), dtype=pd.ArrowDtype(dtype))
    # Canonical duration is seconds; keep available flow rates consistent with counts.
    for rate, left, right in (("flow_bytes_per_sec", "fwd_bytes", "bwd_bytes"),
                              ("flow_packets_per_sec", "fwd_packets", "bwd_packets")):
        valid = syn[rate].notna() & syn[left].notna() & syn[right].notna() & (syn["duration"] > 0)
        syn.loc[valid, rate] = ((syn.loc[valid, left].astype("float64") + syn.loc[valid, right].astype("float64"))
                                / syn.loc[valid, "duration"].astype("float64"))
    syn["is_synthetic"] = True
    out.append(syn)
    print(f"{fam}: {n} -> {n + need}")

syn = pd.concat(out, ignore_index=True) if out else real.assign(is_synthetic=False).iloc[:0]
schema = pf.schema_arrow.append(pa.field("is_synthetic", pa.bool_()))
pf.close()
pq.write_table(pa.Table.from_pandas(syn, schema=schema, preserve_index=False),
               D / "train_augmented.parquet.tmp", compression="zstd")
(D / "train_augmented.parquet.tmp").replace(D / "train_augmented.parquet")

rep = pd.DataFrame({"before": pd.Series(counts)})
rep["synthetic_added"] = syn["attack_family"].astype(str).value_counts()
rep = rep.fillna(0).astype(int)
rep["after"] = rep["before"] + rep["synthetic_added"]
rep["requested_added"] = pd.Series({f: min(CAP, MULT * n) - n for f, n in targets.items()})
rep["requested_added"] = rep["requested_added"].fillna(0).astype(int)
rep["skipped_added"] = rep["requested_added"] - rep["synthetic_added"]
rep.sort_values("before", ascending=False).to_csv(D / "augmentation_report.csv")
print(rep.sort_values("before", ascending=False).to_string())
print("Synthetic rows:", len(syn))
