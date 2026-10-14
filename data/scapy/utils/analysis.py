"""Inspect labels, types, units, flags, and packet lengths in cleaned flows."""

import sys
from pathlib import Path

import pandas as pd

# Running this file directly puts data/scapy/utils, not the repo root, on sys.path.
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from config import CLEANING_OUTPUT_DIR

parquet_path = CLEANING_OUTPUT_DIR / "cleaned.parquet"
df = pd.read_parquet(parquet_path, dtype_backend="pyarrow")

print(df.head())
def show_info():
    print(f"Loaded {len(df):,} rows and {len(df.columns)} columns from {parquet_path}")

    for column in ("label", "attack_category", "attack_technique", "source_dataset"):
        counts = df[column].value_counts(dropna=False)
        print(f"\n{column}: {len(counts):,} distinct values (including missing)")
        for value, count in counts.items():
            print(f"  {str(value)}: {count:,}")

    print("\nColumn dtypes:")
    for column, dtype in df.dtypes.items():
        print(f"  {column}: {dtype}")

    print("\nDuration and inter-arrival times (cleaned values are in seconds):")
    for column in ("duration", "flow_iat_mean", "flow_iat_std", "flow_iat_max", "flow_iat_min"):
        values = df[column]
        print(f"{column}: min={values.min()}, max={values.max()}, mean={values.mean()}")

    for column in ("syn_flag", "ack_flag", "rst_flag", "fin_flag", "psh_flag"):
        values = df[column]
        counts = values.value_counts(dropna=False)
        print(f"\n{column}: {values.nunique()} numeric values; min={values.min()}, "
              f"max={values.max()}, rows above 1={int(values.gt(1).sum()):,}, "
              f"missing={int(values.isna().sum()):,}")
        print("  Most frequent values:")
        for value, count in counts.head(8).items():
            print(f"    {value}: {count:,}")

    print("\nTimestamp and protocol samples across the dataset:")
    sample_positions = [i * (len(df) - 1) // 11 for i in range(12)]
    print(df.iloc[sample_positions][["source_dataset", "timestamp", "protocol"]].to_string(index=False))

    columns = ["source_dataset", "fwd_packets", "bwd_packets", "fwd_bytes", "packet_len_min"]
    available = df["fwd_bytes"].gt(0) & df["packet_len_min"].notna()
    for forward_limit, backward_limit in ((1, 0), (3, 1), (5, 5)):
        mask = (available & df["fwd_packets"].between(1, forward_limit)
                & df["bwd_packets"].between(0, backward_limit))
        if mask.any():
            break
    small = df.loc[mask, columns].copy()
    print(f"\nSmall flows (1-{forward_limit} forward, 0-{backward_limit} backward packets) "
          f"with packet lengths: {len(small):,}")
    if not small.empty:
        small["min_minus_fwd_bytes"] = small["packet_len_min"] - small["fwd_bytes"]
        small["zero_min"] = small["packet_len_min"].eq(0)
        by_source = small.groupby("source_dataset", observed=True, sort=False)
        summary = by_source.agg(
            flows=("packet_len_min", "size"),
            min_packet_len=("packet_len_min", "min"),
            median_packet_len=("packet_len_min", "median"),
            median_difference=("min_minus_fwd_bytes", "median"),
            zero_min_flows=("zero_min", "sum"),
        )
        summary = summary.loc[summary["flows"].gt(0)]
        summary["zero_min_pct"] = 100 * summary["zero_min_flows"] / summary["flows"]
        print("\nSmall-flow comparison by source (difference = packet_len_min - fwd_bytes):")
        print(summary.to_string())
        print("\nTwo example flows per source:")
        print(by_source.head(2)[columns + ["min_minus_fwd_bytes"]].to_string(index=False))
        print("Packet length minimum may come from either direction when backward packets exist.")


show_info()
