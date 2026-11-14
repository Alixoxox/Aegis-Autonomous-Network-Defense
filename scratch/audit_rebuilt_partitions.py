import json
from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

v5_dir = Path("model/neural/output/data_repair_v5")
canon_dir = v5_dir / "canonical"
feat_dir = v5_dir / "features"

print("=" * 80)
print("AUDITING REBUILT PARTITIONS: data_repair_v5")
print("=" * 80)

# 1. Check preparation.json
prep_file = v5_dir / "preparation.json"
if prep_file.exists():
    with open(prep_file) as f:
        prep_data = json.load(f)
    print(f"Policy: {prep_data.get('policy')}")
    print("Extra canonical inputs registered:", len(prep_data.get("extra_canonical", [])))
    for p in prep_data.get("extra_canonical", []):
        print(f"  + {Path(p).name}")
    print("Split counts recorded in preparation.json:")
    for s, c in prep_data.get("split_counts", {}).items():
        print(f"  - {s}: {c:,} rows")
else:
    print("WARNING: preparation.json does not exist yet.")

print("-" * 80)
# 2. Check canonical parquets
splits = ["train", "selection", "calibration", "test", "diagnostic", "external_test", "quarantine"]
total_rows = 0
total_attack = 0

for s in splits:
    p = canon_dir / f"{s}.parquet"
    if not p.exists():
        print(f"[{s:14s}] NOT FOUND")
        continue
    meta = pq.read_metadata(p)
    num_rows = meta.num_rows
    total_rows += num_rows
    
    # Read label distribution
    tbl = pq.read_table(p, columns=["label", "source_dataset", "flow_packets_per_sec"])
    labels = tbl.column("label").to_pandas()
    n_attack = int((labels == 1).sum())
    n_benign = int((labels == 0).sum())
    total_attack += n_attack
    pct_attack = (n_attack / num_rows * 100) if num_rows > 0 else 0
    
    pps = tbl.column("flow_packets_per_sec").to_numpy()
    valid_pps = pps[np.isfinite(pps)]
    max_pps = valid_pps.max() if len(valid_pps) > 0 else 0.0
    
    print(f"[{s:14s}] Rows: {num_rows:>10,d} | Attack: {n_attack:>10,d} ({pct_attack:5.2f}%) | Benign: {n_benign:>10,d} | Max pps={max_pps:.1f}")

print(f"\nTotal Corpus Across All Splits: {total_rows:,} rows (Attack: {total_attack:,}, {total_attack/total_rows*100:.2f}%)")

# 3. Check extra canonical cohort distributions across splits
print("-" * 80)
print("EXTRA CANONICAL DATASETS DISTRIBUTION ACROSS SPLITS:")
for s in ["train", "selection", "calibration", "test"]:
    p = canon_dir / f"{s}.parquet"
    if not p.exists():
        continue
    tbl = pq.read_table(p, columns=["label", "source_dataset"])
    df = tbl.to_pandas()
    df["source_clean"] = df["source_dataset"].astype(str).str.replace("\\", "/").str.split("/").str[-1]
    extra_sources = [
        "cloud_ddos_2024.parquet",
        "enterprise_malware_ransomware.parquet",
        "splunk_botsv1.parquet",
        "splunk_corporate_streams.parquet",
        "splunk_enterprise_ad_firewall.parquet",
    ]
    sub = df[df["source_clean"].isin(extra_sources)]
    if len(sub) > 0:
        print(f"\nSplit '{s}' contains {len(sub):,} flows from Extra Canonical sources:")
        for src, grp in sub.groupby("source_clean"):
            att = int((grp["label"] == 1).sum())
            ben = int((grp["label"] == 0).sum())
            pct = (att / len(grp) * 100) if len(grp) > 0 else 0
            print(f"  * {src:40s}: {len(grp):>8,d} flows ({att:>6,d} atk / {ben:>6,d} ben - {pct:5.1f}% atk)")

# 4. Check feature preprocessor and features parquets
print("-" * 80)
prep_joblib = v5_dir / "preprocessor.joblib"
prep_meta = v5_dir / "preprocessor.json"
if prep_joblib.exists() and prep_meta.exists():
    with open(prep_meta) as f:
        meta = json.load(f)
    print(f"Preprocessor successfully fitted: {len(meta.get('model_features', []))} features, {meta.get('training_rows', 0):,} training rows.")
    print("Features directory Parquets:")
    for fp in feat_dir.glob("*.parquet"):
        meta_fp = pq.read_metadata(fp)
        print(f"  + {fp.name:20s}: {meta_fp.num_rows:>10,d} rows, {meta_fp.num_columns} cols")
else:
    print("Preprocessor not fitted yet.")
print("=" * 80)
