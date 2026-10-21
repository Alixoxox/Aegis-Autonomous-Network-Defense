from pathlib import Path
import sys

if any(arg.split("=", 1)[0] == "--profile" for arg in sys.argv[1:]):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from data.preProcessing.utils.general_pool import main
    main("augment")
    raise SystemExit
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

D = Path("/mnt/c/Materials/FYDP - Datasets/splits_labeled")
pf = pq.ParquetFile(D / "train.parquet")
MIN_N, CAP, MULT = 30, 5000, 20
rng = np.random.default_rng(42)

counts = {}
for i in range(pf.num_row_groups):
    s = pf.read_row_group(i, columns=["attack_family"]).column(0).to_pandas().astype(str)
    for k, v in s.value_counts().items():
        counts[k] = counts.get(k, 0) + int(v)

skip = {"benign", "unknown", "unmapped"}
targets = {f: n for f, n in counts.items() if f not in skip and MIN_N <= n < CAP}
print("Augment targets:", targets)
print("Skipped (too few):", {f: n for f, n in counts.items() if f not in skip and n < MIN_N})

parts = []
for i in range(pf.num_row_groups):
    t = pf.read_row_group(i).to_pandas()
    t = t[t["attack_family"].astype(str).isin(targets)]
    if len(t):
        parts.append(t)
real = pd.concat(parts, ignore_index=True)

cols = list(real.columns)
a, b = cols.index("duration"), cols.index("psh_flag")
feat = [c for c in cols[a:b + 1] if pd.api.types.is_numeric_dtype(real[c])]
print("Interpolated features:", len(feat))

out = []
for fam, n in targets.items():
    sub = real[real["attack_family"].astype(str) == fam].reset_index(drop=True)
    need = min(CAP, MULT * n) - n
    if need <= 0:
        continue
    ia = rng.integers(0, n, need)
    ib = rng.integers(0, n, need)
    lam = rng.random(need)
    syn = sub.iloc[ia].reset_index(drop=True).copy()
    for c in feat:
        x = sub[c].to_numpy(dtype="float64")
        xa, xb = x[ia], x[ib]
        v = np.where(np.isnan(xa), xb, np.where(np.isnan(xb), xa, xa + lam * (xb - xa)))
        if sub[c].dtype.kind in "iu":
            v = np.rint(v).astype(sub[c].dtype)
        syn[c] = v
    syn["is_synthetic"] = True
    out.append(syn)
    print(f"{fam}: {n} -> {n + need}")

syn = pd.concat(out, ignore_index=True)
syn.to_parquet(D / "train_synthetic.parquet", compression="zstd", index=False)

rep = pd.DataFrame({"before": pd.Series(counts)})
rep["synthetic_added"] = syn["attack_family"].astype(str).value_counts()
rep = rep.fillna(0).astype(int)
rep["after"] = rep["before"] + rep["synthetic_added"]
rep.sort_values("before", ascending=False).to_csv(D / "augmentation_report.csv")
print(rep.sort_values("before", ascending=False).to_string())
print("Synthetic rows:", len(syn))
