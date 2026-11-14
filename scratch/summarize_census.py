import json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

v5_dir = Path("model/neural/output/data_repair_v5")
canon_dir = v5_dir / "canonical"
feat_dir = v5_dir / "features"

print("=" * 80)
print("FINAL REBUILT CORPUS CENSUS: data_repair_v5 (coverage_v8)")
print("=" * 80)

# 1. Read split_counts.csv
counts_df = pd.read_csv(v5_dir / "split_counts.csv")
print("\n--- 1. PARTITION ROW COUNTS & CLASS BALANCE ---")
split_summary = counts_df.groupby(["split", "label"])["rows"].sum().unstack(fill_value=0)
split_summary.columns = ["Benign (0)", "Attack (1)"]
split_summary["Total Rows"] = split_summary["Benign (0)"] + split_summary["Attack (1)"]
split_summary["Attack %"] = split_summary["Attack (1)"] / split_summary["Total Rows"] * 100

for split_name in ["train", "selection", "calibration", "test", "diagnostic", "external_test", "quarantine"]:
    if split_name in split_summary.index:
        row = split_summary.loc[split_name]
        print(f"[{split_name.upper():14s}] Total: {int(row['Total Rows']):>10,d} | Attack: {int(row['Attack (1)']):>10,d} ({row['Attack %']:5.2f}%) | Benign: {int(row['Benign (0)']):>10,d}")

total_rows = split_summary["Total Rows"].sum()
total_attack = split_summary["Attack (1)"].sum()
total_benign = split_summary["Benign (0)"].sum()
print(f"[{'ALL SPLITS TOTAL':14s}] Total: {int(total_rows):>10,d} | Attack: {int(total_attack):>10,d} ({total_attack/total_rows*100:5.2f}%) | Benign: {int(total_benign):>10,d}")

# 2. Check the 5 Real-World Extra Canonical Cohorts
print("\n--- 2. REAL-WORLD COMMERCIAL & MALWARE TELEMETRY COHORTS ---")
extra_keywords = [
    "cloud_ddos", "bccc-cpacket",
    "enterprise_malware", "splunk", "fortinet"
]
extra_df = counts_df[counts_df["source_dataset"].str.lower().apply(lambda s: any(k in s for k in extra_keywords))]
print(f"Total Extra Canonical Flows in Corpus: {extra_df['rows'].sum():,}")
by_source = extra_df.groupby(["source_dataset", "label"])["rows"].sum().unstack(fill_value=0)
if 1 not in by_source.columns: by_source[1] = 0
if 0 not in by_source.columns: by_source[0] = 0
by_source.columns = ["Benign (0)", "Attack (1)"]
by_source["Total"] = by_source["Benign (0)"] + by_source["Attack (1)"]
by_source["Attack %"] = (by_source["Attack (1)"] / by_source["Total"] * 100).fillna(0)
for src, row in by_source.iterrows():
    print(f"  * {src:45s}: Total={int(row['Total']):>7,d} | Atk={int(row['Attack (1)']):>7,d} ({row['Attack %']:5.1f}%) | Ben={int(row['Benign (0)']):>7,d}")

# 3. Check extra canonical distribution across train / selection / calibration / test
print("\n--- 3. EXTRA COHORT ASSIGNMENT BY SPLIT ---")
split_extra = extra_df.groupby(["split", "label"])["rows"].sum().unstack(fill_value=0)
if 1 not in split_extra.columns: split_extra[1] = 0
if 0 not in split_extra.columns: split_extra[0] = 0
split_extra.columns = ["Benign", "Attack"]
split_extra["Total"] = split_extra["Benign"] + split_extra["Attack"]
split_extra["Attack %"] = split_extra["Attack"] / split_extra["Total"] * 100
for s, row in split_extra.iterrows():
    print(f"  - Split '{s}': {int(row['Total']):>8,d} extra flows ({int(row['Attack']):>7,d} atk / {int(row['Benign']):>7,d} ben - {row['Attack %']:5.1f}% atk)")

# 4. Check feature preprocessor and parquet sizes
print("\n--- 4. FEATURE ENGINEERING CONTRACT & ARTIFACTS ---")
prep_meta = json.load(open(v5_dir / "preprocessor.json"))
print(f"Fitted Features: {len(prep_meta['model_features'])} features (30 numeric, 30 missing indicators, 6 protocols)")
print(f"Missing indicators enabled: {prep_meta['missing_indicators']}")
print(f"Scaling: {prep_meta['scaling']}")
print(f"Training Rows: {prep_meta['training_rows']:,}")

print("\nGenerated Feature Parquets in data_repair_v5/features/:")
for fp in sorted(feat_dir.glob("*.parquet")):
    meta = pq.read_metadata(fp)
    print(f"  + {fp.name:20s}: {meta.num_rows:>10,d} rows | {meta.num_columns} columns | {fp.stat().st_size / 1e6:>7.1f} MB")
print("=" * 80)
