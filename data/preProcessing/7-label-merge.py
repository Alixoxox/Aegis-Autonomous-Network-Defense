from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if any(arg.split("=", 1)[0] == "--profile" for arg in sys.argv[1:]):
    from data.preProcessing.utils.general_pool import main
    main("label")
    raise SystemExit

from data.preProcessing.utils.labels import family
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SRC = Path("/mnt/c/Materials/FYDP - Datasets/splits")
OUT = SRC.parent / "splits_labeled"
OUT.mkdir(exist_ok=True)

counts = {}
for split in ["train", "validation", "test", "unseen_test", "unknown"]:
    pf = pq.ParquetFile(SRC / f"{split}.parquet")
    writer = None
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i)
        lab = t.column("label").to_pandas().astype("float64")
        cat = t.column("attack_category").to_pandas().astype(object)
        fam = cat.map(family)
        fam = fam.where(lab != 1, fam)
        fam[lab == 0] = "benign"
        fam[lab.isna()] = "unknown"
        for k, v in fam.value_counts().items():
            counts[(k, split)] = counts.get((k, split), 0) + int(v)
        t = t.append_column("attack_family", pa.array(fam.astype(str).tolist(), type=pa.string()))
        if writer is None:
            writer = pq.ParquetWriter(OUT / f"{split}.parquet", t.schema, compression="zstd")
        writer.write_table(t)
    writer.close()
    print(split, "done", flush=True)

rep = pd.Series(counts).unstack(fill_value=0)
rep["total"] = rep.sum(axis=1)
rep.to_csv(OUT / "family_counts.csv")
print(rep.sort_values("total", ascending=False).to_string())
print("unmapped rows:", int(rep.loc["unmapped"].sum()) if "unmapped" in rep.index else 0)
