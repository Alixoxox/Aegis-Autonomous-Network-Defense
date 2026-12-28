import argparse
import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path

parser = argparse.ArgumentParser(description="Build a reproducible LODO sample from feature Parquet splits.")
parser.add_argument("--features-dir", type=Path, required=True,
                    help="Directory containing train/validation/test/unseen_test Parquet files.")
parser.add_argument("--output", type=Path, required=True,
                    help="Destination path for the generated NPZ sample.")
args = parser.parse_args()

D = args.features_dir.expanduser().resolve()
OUT = args.output.expanduser().resolve()
if not D.is_dir():
    parser.error(f"Features directory does not exist: {D}")
OUT.parent.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
names = pq.ParquetFile(D / "train.parquet").schema_arrow.names
feats = [c for c in names if c.startswith("numeric__") and "port" not in c]

# (benign keep, attack keep) per dataset
FR = {"ToN": (0.3, 0.03), "CIC2018": (0.05, 0.10), "LITNET": (0.0, 0.10), "UNSW": (0.10, 0.20),
      "CIC2017": (0.20, 0.50), "UWF": (0.20, 0.50), "HIKARI": (0.5, 1.0), "DAPT": (1.0, 1.0)}

def grp(s):
    s = s.astype(str).str.lower()
    return pd.Series(np.select(
        [s.str.contains("processed_network"), s.str.contains("cic-2018"), s.str.contains("attackers_only"),
         s.str.contains("unsw|usnw"), s.str.contains("cic-2017"), s.str.contains("uwf"),
         s.str.contains("hikari"), s.str.contains("dapt")],
        ["ToN", "CIC2018", "LITNET", "UNSW", "CIC2017", "UWF", "HIKARI", "DAPT"], "OTHER"), index=s.index)

X, Y, G, F = [], [], [], []
for split in ["train", "validation", "test", "unseen_test"]:
    pf = pq.ParquetFile(D / f"{split}.parquet")
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=feats + ["label", "source_dataset", "attack_family"]).to_pandas()
        t = t[t["label"].notna()]
        g = grp(t["source_dataset"])
        ben = (t["label"] == 0).to_numpy()
        fb = g.map(lambda k: FR.get(k, (1, 1))[0]).to_numpy()
        fa = g.map(lambda k: FR.get(k, (1, 1))[1]).to_numpy()
        keep = rng.random(len(t)) < np.where(ben, fb, fa)
        t, g = t[keep], g[keep]
        X.append(t[feats].to_numpy(np.float32)); Y.append(t["label"].to_numpy(np.int8))
        G.append(g.to_numpy().astype("U10")); F.append(t["attack_family"].astype(str).to_numpy().astype("U48"))
    print(split, "done", flush=True)

X, Y, G, F = np.vstack(X), np.concatenate(Y), np.concatenate(G), np.concatenate(F)
np.savez_compressed(OUT, X=X, y=Y, g=G, fam=F)
print(X.shape)
print(pd.crosstab(G, Y).to_string())
