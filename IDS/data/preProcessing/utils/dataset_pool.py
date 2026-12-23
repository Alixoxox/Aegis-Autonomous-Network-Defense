"""The five cleaned inputs, read together in bounded batches."""

import math
import os
import zlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from config import CLEANING_OUTPUT_DIR, REPO_ROOT
from .schema import CANONICAL_COLUMNS, CANONICAL_36_COLUMNS

INPUTS = [CLEANING_OUTPUT_DIR / "cleaned.parquet"] + [
    CLEANING_OUTPUT_DIR.parent / "cleaning-new" / name / f"{name}.parquet"
    for name in ("DAPT2020", "HIKARI-2021", "ToN-IoT", "LITNET-2020")]
OUTPUT = REPO_ROOT / "data/preProcessing/outputs/general"
BATCH_SIZE = 65536
TEXT = {"timestamp", "src_ip", "dst_ip", "protocol", "attack_category", "attack_technique", "source_dataset", "attack_family"}
COUNTS = {"fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes", "syn_flag", "ack_flag", "rst_flag", "fin_flag", "psh_flag"}
SCHEMA = pa.schema([(name, pa.string() if name in TEXT else pa.uint64() if name in COUNTS
                    else pa.uint16() if name in {"src_port", "dst_port"}
                    else pa.uint8() if name == "label" else pa.float64()) for name in CANONICAL_COLUMNS])
SCHEMA_36 = pa.schema([(name, pa.string() if name in TEXT else pa.uint64() if name in COUNTS
                       else pa.uint16() if name in {"src_port", "dst_port"}
                       else pa.uint8() if name == "label"
                       else pa.bool_() if name == "family_benign_reserved"
                       else pa.float64()) for name in CANONICAL_36_COLUMNS])

# Keep the established block pattern, per-source offsets and capture overrides.
K = 40
PAT = np.array(["train", "train", "validation", "train", "train", "train", "test", "train", "train", "train",
                "validation", "train", "train", "test", "train", "train", "train", "validation", "test", "train"])
UNSEEN = ["Friday-WorkingHours-Morning", "Friday-WorkingHours-Afternoon-DDos",
          "Wednesday-28-02-2018", "UWF-ZeekDataSum25-2"]
# Optional exact source_dataset names, separated by semicolons. Select related
# captures together after checking provenance; export files need not be captures.
EXTRA_UNSEEN = [s.strip() for s in os.getenv("FYDP_UNSEEN_SOURCES", "").split(";") if s.strip()]


def source_totals():
    total, new_sources, legacy_sources = {}, set(), set()
    for i, path in enumerate(INPUTS):
        columns = ["source_dataset", "attack_category", "label"] if i else ["source_dataset"]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE, columns=columns, use_threads=False):
            grouped = pa.Table.from_batches([batch]).group_by(columns).aggregate([("source_dataset", "count")])
            for row in grouped.to_pylist():
                source = row["source_dataset"]
                if source is None:
                    raise ValueError("Found rows with missing source_dataset.")
                (new_sources if i else legacy_sources).add(source)
                key = (source, row["attack_category"], row["label"]) if i else source
                total[key] = total.get(key, 0) + int(row["source_dataset_count"])
    if new_sources & legacy_sources:
        raise ValueError("New and legacy inputs must have distinct source_dataset names.")
    missing = set(EXTRA_UNSEEN) - (new_sources | legacy_sources)
    if missing:
        raise ValueError(f"FYDP_UNSEEN_SOURCES did not match input sources: {sorted(missing)}")
    if any("unsw-nb15" in s.lower() or "usnw-nb15" in s.lower() for s in EXTRA_UNSEEN):
        raise ValueError("UNSW-NB15 and its related re-extraction must remain in train.")
    return total, new_sources


def split_labels(meta, total, seen, new_sources):
    """Legacy source blocks; new input blocks ordered within source/category/label."""
    src = meta["source_dataset"]
    if src.isna().any():
        raise ValueError("Found rows with missing source_dataset.")
    src = src.astype(str)
    keys = src.astype(object).copy()
    selected = src.isin(new_sources)
    if selected.any():
        category = meta.loc[selected, "attack_category"].astype(object)
        category = category.where(category.notna(), None)
        label = meta.loc[selected, "label"].astype(object)
        label = label.where(label.notna(), None)
        keys.loc[selected] = list(zip(src[selected], category, label))
    pos = (keys.groupby(keys, sort=False).cumcount() + keys.map(seen)).to_numpy()
    for key, count in keys.value_counts(sort=False).items():
        seen[key] += int(count)
    offset = {s: zlib.crc32(s.encode()) % len(PAT) for s in src.unique()}
    x = pos * K / keys.map(total).to_numpy()
    b = np.floor(x).astype(int).clip(0, K - 1)
    frac = x - b
    off = src.map(offset).to_numpy()
    sp = PAT[(b + off) % len(PAT)]
    prev = PAT[(np.clip(b - 1, 0, K - 1) + off) % len(PAT)]
    nxt = PAT[(np.clip(b + 1, 0, K - 1) + off) % len(PAT)]
    gap = ((frac < 0.01) & (prev != sp) & (b > 0)) | ((frac > 0.99) & (nxt != sp) & (b < K - 1))
    sp = np.where(gap, "gap", sp)
    unsw = {s: "unsw-nb15" in s.lower() or "usnw-nb15" in s.lower() for s in offset}
    unseen = {s: s in EXTRA_UNSEEN or any(u in s for u in UNSEEN) for s in offset}
    sp = np.where(src.map(unsw).to_numpy(dtype=bool), "train", sp)
    sp = np.where(src.map(unseen).to_numpy(dtype=bool), "unseen_test", sp)
    lab = meta["label"].astype("float64").to_numpy()
    if not np.isin(lab[~np.isnan(lab)], [0, 1]).all():
        raise ValueError("Expected binary labels 0/1 or null.")
    return np.where(np.isnan(lab), "unknown", sp)


def batches(columns=None):
    for path in INPUTS:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE, columns=columns, use_threads=False):
            table = pa.Table.from_batches([batch])
            yield table.cast(SCHEMA) if columns is None else table


def totals():
    files = [pq.ParquetFile(path) for path in INPUTS]
    return (sum(file.metadata.num_rows for file in files),
            sum(math.ceil(file.metadata.num_rows / BATCH_SIZE) for file in files))
