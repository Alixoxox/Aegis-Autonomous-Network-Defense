import sys
sys.path.insert(0, '.')
from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd

tbl_diag = pq.read_table("model/neural/output/data_repair_v5/features/diagnostic.parquet")
source_col = 'source_dataset' if 'source_dataset' in tbl_diag.column_names else 'dataset'
fam_col = 'attack_family' if 'attack_family' in tbl_diag.column_names else 'family'

df = pd.DataFrame({
    'source': tbl_diag.column(source_col).to_pylist(),
    'family': tbl_diag.column(fam_col).to_pylist(),
    'label': tbl_diag.column('label').to_numpy()
})

print("=== EXACT CONTENTS OF THE UNSEEN (DIAGNOSTIC) TEST SPLIT ===")
print(f"Total Rows: {len(df):,}")
print(f"Total Attack Flows: {(df['label'] == 1).sum():,}")
print(f"Total Benign Flows: {(df['label'] == 0).sum():,}")

print("\n--- Datasets in Unseen / Diagnostic ---")
for src, grp in df.groupby('source'):
    n_tot = len(grp)
    n_att = (grp['label'] == 1).sum()
    n_ben = (grp['label'] == 0).sum()
    fams = grp.loc[grp['label'] == 1, 'family'].unique().tolist()
    print(f"Dataset: {src}")
    print(f"  Total: {n_tot:,} | Attacks: {n_att:,} | Benign: {n_ben:,}")
    print(f"  Unseen Attack Families: {fams}")

print("\n--- Attack Families in Unseen / Diagnostic ---")
for fam, grp in df[df['label'] == 1].groupby('family'):
    print(f"Family: {fam:<30s} | Flows: {len(grp):,}")

