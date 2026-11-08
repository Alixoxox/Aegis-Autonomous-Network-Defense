"""Check CIC18 Thursday 01-03 for the Wednesday twin structure, across train, validation and test.

Reads labels and features only: no model score is opened and no label is edited. The file order is
rebuilt from the deterministic block split in data/preProcessing/utils/dataset_pool.py, and the rebuild
is accepted only if it reproduces every split's row count.

Run from the repository root: python -m model.xgb_study.thu_twins
"""
import json
from pathlib import Path
import zlib

import joblib
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from model.xgb_study.audit_unseen_labels import attack_windows
from model.xgb_study.liu_compare import COUNTERS, FEATURES, ceilings, hashed

OUTPUT = Path(__file__).parent / "output/thu_twins"
SOURCE = r"cic-2018\Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv"
SPLITS = {"train": FEATURES / "train.parquet", "validation": FEATURES / "validation.parquet", "test": FEATURES / "test.parquet"}
# Copied from utils/dataset_pool.py; the rebuild below fails loudly if these no longer match.
K = 40
PAT = np.array(["train", "train", "validation", "train", "train", "train", "test", "train", "train", "train",
                "validation", "train", "train", "test", "train", "train", "train", "validation", "test", "train"])
PROTOCOLS = {"protocol__protocol_tcp": 6, "protocol__protocol_udp": 17, "protocol__protocol_icmp": 1,
             "protocol__protocol_hopopt": 0}


def split_sequence(total):
    """The split of every row position of one legacy source, as dataset_pool.split_labels assigns it."""
    position = np.arange(total)
    x = position * K / total
    block = np.floor(x).astype(int).clip(0, K - 1)
    fraction = x - block
    offset = zlib.crc32(SOURCE.encode()) % len(PAT)
    split = PAT[(block + offset) % len(PAT)]
    previous = PAT[(np.clip(block - 1, 0, K - 1) + offset) % len(PAT)]
    following = PAT[(np.clip(block + 1, 0, K - 1) + offset) % len(PAT)]
    gap = ((fraction < 0.01) & (previous != split) & (block > 0)) | ((fraction > 0.99) & (following != split) & (block < K - 1))
    return np.where(gap, "gap", split)


def load_split(name, path, fitted, features, source=SOURCE):
    numeric = [n for n in features if n.startswith("numeric__")]
    position = {n: i for i, n in enumerate(numeric)}
    columns = ["source_dataset", "timestamp", "dst_port", "label", *features]
    parts = []
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=262144, columns=columns, use_threads=False):
            keep = pc.equal(batch.column("source_dataset").cast("string"), source)
            if pc.any(keep).as_py():
                parts.append(batch.filter(keep).to_pandas())
    frame = pd.concat(parts, ignore_index=True)
    rows = pd.DataFrame({"split": name, "label": frame.label.astype(np.uint8).to_numpy()})
    rows["local_s"] = pd.to_datetime(frame.timestamp, format="ISO8601").astype("datetime64[s]").astype("int64").to_numpy()
    rows["dst_port"] = frame.dst_port.astype("float64").fillna(-1).astype("int64").to_numpy()
    rows["protocol"] = -1
    for column, code in PROTOCOLS.items():
        rows.loc[frame[column].to_numpy() > 0, "protocol"] = code
    for short in ["duration", *COUNTERS]:
        index = position[f"numeric__{short}"]
        raw = frame[f"numeric__{short}"].to_numpy(dtype=np.float64) * fitted.scale_[index] + fitted.mean_[index]
        raw = raw * 1e6 if short == "duration" else raw
        # Null measurements were mean-imputed; give them a sentinel that no real flow has.
        raw = np.where(frame[f"missing__missingindicator_{short}"].to_numpy() > 0, -1.0, raw)
        if np.abs(raw - np.rint(raw)).max() > 1e-2:
            raise ValueError(f"{name}: {short} did not invert to whole numbers")
        rows["duration_us" if short == "duration" else short] = np.rint(raw).astype(np.int64)
    return rows, frame[features].reset_index(drop=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((FEATURES / "preprocessor.json").read_text(encoding="utf-8"))
    features = manifest["model_features"]
    fitted = joblib.load(FEATURES / "preprocessor.joblib")
    plan = pd.read_csv(FEATURES.parent / "split_plan/source_split_assignment.csv")
    plan = plan[plan.source_dataset == SOURCE].set_index("split")
    total = int(plan.total_rows.sum())

    loaded = {name: load_split(name, path, fitted, features) for name, path in SPLITS.items()}
    sequence = split_sequence(total)
    for name in [*SPLITS, "gap"]:
        expected = int(plan.loc[name, "total_rows"]) if name in plan.index else 0
        rebuilt = int((sequence == name).sum())
        have = len(loaded[name][0]) if name in loaded else expected
        if not rebuilt == expected == have:
            raise ValueError(f"{name}: rebuilt {rebuilt}, plan {expected}, parquet {have}; file order cannot be rebuilt")
    rows = pd.concat([loaded[name][0] for name in SPLITS], ignore_index=True)
    vectors = pd.concat([loaded[name][1] for name in SPLITS], ignore_index=True)
    rows["position"] = np.concatenate([np.flatnonzero(sequence == name) for name in SPLITS])
    order = np.argsort(rows.position.to_numpy(), kind="stable")
    rows, vectors = rows.iloc[order].reset_index(drop=True), vectors.iloc[order].reset_index(drop=True)
    print(f"Thu rows {len(rows):,} of {total:,} (gap rows are not in any split file)", flush=True)

    rows["key"] = hashed(rows, ["local_s", "dst_port", "protocol", *COUNTERS, "duration_us"])
    repeat = rows.groupby("key").cumcount().to_numpy() >= 1
    per_flow = rows.groupby("key").label.agg(["size", "sum"])
    joined = rows.join(per_flow, on="key")
    attack = rows.label.to_numpy() == 1

    window, share = 1000, None
    running = np.cumsum(np.concatenate([[0], repeat.astype(np.int64)]))
    dense = running[window:] - running[:-window] >= .99 * window
    part_b = int(np.argmax(dense)) if dense.any() else None
    deciles = pd.DataFrame(dict(decile=np.minimum(rows.position.to_numpy() * 10 // total, 9), repeat=repeat, attack=attack,
                                split=rows.split)).groupby("decile").agg(rows=("repeat", "size"), repeats=("repeat", "sum"),
                                                                         attacks=("attack", "sum"))
    deciles.to_csv(OUTPUT / "file_deciles.csv")

    when = pd.to_datetime(rows.local_s, unit="s")
    windows, in_window = attack_windows(when, rows.label.to_numpy())
    rows["in_window"] = in_window
    if part_b is not None:
        rows["part"] = np.where(np.arange(len(rows)) < part_b, "A", "B")
        share = rows.groupby(["part", "in_window"]).label.agg(rows="size", attacks="sum").reset_index()
        share["attack_share"] = share.attacks / share.rows
        share.to_csv(OUTPUT / "file_parts.csv", index=False)

    # Where each attack row's benign twin sits, and how flows repeat across splits.
    benign_first = rows[rows.label == 0].drop_duplicates("key").set_index("key").split
    attack_rows = joined[attack]
    twin_split = attack_rows.key.map(benign_first)
    twins = pd.crosstab(attack_rows.split, twin_split.fillna("none"), dropna=False)
    twins.to_csv(OUTPUT / "attack_twin_splits.csv")
    train_keys = rows[rows.split == "train"].groupby("key").label.agg(["min", "max"])
    cross = []
    for name in ("validation", "test"):
        part = rows[rows.split == name]
        seen = part.key.map(train_keys["min"]).notna()
        same = (part.key.map(train_keys["min"]) == part.label) & (part.key.map(train_keys["max"]) == part.label)
        for value in (0, 1):
            mask = part.label == value
            cross.append(dict(split=name, label=value, rows=int(mask.sum()), flow_also_in_train=int((seen & mask).sum()),
                              same_label_in_train=int((seen & same & mask).sum()),
                              other_label_in_train=int((seen & ~same & mask).sum())))
    cross = pd.DataFrame(cross)
    cross.to_csv(OUTPUT / "flows_shared_with_train.csv", index=False)

    labels = rows.label.to_numpy()
    groupings = dict(exact_vector=pd.util.hash_pandas_object(vectors, index=False).to_numpy(),
                     vector_rounded_1e7=pd.util.hash_pandas_object(vectors.round(7), index=False).to_numpy(),
                     same_flow=rows.key.to_numpy())
    by_split = {name: {g: ceilings(values[rows.split.to_numpy() == name], labels[rows.split.to_numpy() == name])
                       for g, values in groupings.items()} for name in ("train", "validation", "test")}
    report = dict(
        source=SOURCE, rows_in_split_files=len(rows), total_rows=total,
        rows_by_split={n: int((rows.split == n).sum()) for n in SPLITS},
        attacks_by_split={n: int(rows[rows.split == n].label.sum()) for n in SPLITS},
        order_rebuilt_and_checked=True,
        repeat_rows=int(repeat.sum()), part_b_first_row=part_b,
        part_b_first_position=int(rows.position.iloc[part_b]) if part_b is not None else None,
        attack_windows=windows,
        parts=share.to_dict(orient="records") if share is not None else None,
        flow_groups={f"{int(s)} rows, {int(a)} attacks": int(c) for (s, a), c in per_flow.groupby(["size", "sum"]).size().items()},
        attack_rows_with_benign_twin=int((attack_rows["size"] > attack_rows["sum"]).sum()), attack_rows=int(attack.sum()),
        attack_twin_splits=twins.to_dict(), flows_shared_with_train=cross.to_dict(orient="records"),
        ceilings_by_split=by_split, model_scores_read=False, labels_edited=False)
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2, default=int), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(deciles.to_string(), flush=True)
    print(twins.to_string(), flush=True)
    print(cross.to_string(index=False), flush=True)
    print(json.dumps(report, indent=2, default=int), flush=True)


if __name__ == "__main__":
    main()
