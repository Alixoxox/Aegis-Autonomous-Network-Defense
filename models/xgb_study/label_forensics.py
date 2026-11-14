"""Reproducible label forensics for the reserved splits.

The audit is label-only: it never loads a model, never reads a score, and never
edits a label. It reports ambiguity (identical feature vectors carrying both
labels), near-identical structural twins, attack windows, and vector recall
ceilings. External labels (for example Liu et al. for CSE-CIC-IDS2018) can be
overlaid to measure agreement, but are never written back into the split.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import cohen_kappa_score

from models.xgb_study.common import FEATURES

OUTPUT = Path(__file__).parent / "output/label_forensics"
PREFIXES = ("numeric__", "missing__", "protocol__")
META = ["label", "source_dataset", "attack_category", "attack_family", "timestamp", "src_ip", "dst_ip"]
SPLITS = dict(unseen=FEATURES / "unseen_test.parquet", test=FEATURES / "test.parquet",
              validation=FEATURES / "validation.parquet")


def feature_columns(names):
    return [name for name in names if name.startswith(PREFIXES)]


def recall_ceiling(groups, max_fpr):
    """Best recall any function of the exact feature vector could reach.

    Vectors with the fewest benign rows per attack row are flagged first until
    the benign budget is spent. This memorizes the capture, so it is an upper
    bound and not an estimate of a deployable detector.
    """
    attacks = groups["sum"].to_numpy(dtype=np.int64)
    benign = groups["size"].to_numpy(dtype=np.int64) - attacks
    candidates = attacks > 0
    attacks, benign = attacks[candidates], benign[candidates]
    order = np.argsort(benign / attacks, kind="stable")
    budget = int(np.floor(max_fpr * (groups["size"] - groups["sum"]).sum()))
    allowed = np.cumsum(benign[order]) <= budget
    return float(attacks[order][allowed].sum() / attacks.sum())


def attack_windows(when, labels, gap_minutes=10):
    """Contiguous attack periods from the labels; a gap above gap_minutes splits them."""
    times = when[labels == 1].sort_values()
    breaks = times.diff() > pd.Timedelta(minutes=gap_minutes)
    windows, in_window = [], np.zeros(len(when), dtype=bool)
    for _, part in times.groupby(breaks.cumsum()):
        start, end = part.iloc[0], part.iloc[-1]
        inside = ((when >= start) & (when <= end)).to_numpy()
        in_window |= inside
        windows.append(dict(start=str(start), end=str(end), attacks=int(len(part)),
                            benign=int((inside & (labels == 0)).sum())))
    return windows, in_window


def load(path, focus=None, batch_size=65536):
    """Read metadata plus features, optionally keeping only matching sources."""
    file = pq.ParquetFile(path)
    names = file.schema_arrow.names
    features = feature_columns(names)
    meta = [name for name in META if name in names]
    frames, offset = [], 0
    for batch in file.iter_batches(batch_size=batch_size, columns=features + meta):
        frame = batch.to_pandas()
        frame["row_id"] = np.arange(offset, offset + len(frame), dtype=np.int64)
        offset += len(frame)
        if focus:
            keys = frame.source_dataset.astype(str).str.lower().str.replace("\\", "/", regex=False)
            frame = frame[keys.str.contains(focus.lower(), regex=False)]
        if len(frame):
            frames.append(frame)
    if not frames:
        raise SystemExit(f"No rows matched focus {focus!r} in {path}")
    return pd.concat(frames, ignore_index=True), features


def vector_groups(frame, features):
    hashes = pd.util.hash_pandas_object(frame[features], index=False).to_numpy()
    frame = frame.assign(vector=hashes)
    return frame, frame.groupby("vector")["label"].agg(["size", "sum"])


def twin_groups(frame, features, decimals=6):
    """Approximate structural twins by rounding each feature before hashing."""
    rounded = frame[features].round(decimals)
    frame = frame.assign(signature=pd.util.hash_pandas_object(rounded, index=False).to_numpy())
    groups = frame.groupby("signature")["label"].agg(["size", "sum"])
    return frame, groups


def external_agreement(frame, path):
    """Compare split labels with an external label CSV, aligned by row_id or index."""
    external = pd.read_csv(path)
    key = next((c for c in ("row_id", "row", "index") if c in external.columns), None)
    label = next((c for c in ("label_liu", "liu_label", "label_ext", "label") if c in external.columns), None)
    if key is None or label is None:
        raise ValueError(f"{path} needs a row_id/index column and a label column")
    external = external[[key, label]].rename(columns={key: "row_id", label: "external"})
    merged = frame[["row_id", "label", "source_dataset"]].merge(external, on="row_id", how="inner")
    if merged.empty:
        raise ValueError("No rows overlapped on row_id")
    both = merged.dropna(subset=["label", "external"])
    result = dict(rows=int(len(merged)), labelled=int(len(both)),
                  source=str(path), label_column=label)
    if len(both):
        result.update(
            external_attacks=int(both.external.sum()), existing_attacks=int(both.label.sum()),
            agreement=float((both.label == both.external).mean()),
            kappa=float(cohen_kappa_score(both.label, both.external)),
            existing_attack_now_benign=int(((both.label == 1) & (both.external == 0)).sum()),
            existing_benign_now_attack=int(((both.label == 0) & (both.external == 1)).sum()),
        )
    return result, merged


def summarize(frame, features, decimals=6, label_path=None, out=None):
    groups = frame.groupby("vector")["label"].agg(["size", "sum"])
    mixed = groups[(groups["sum"] > 0) & (groups["sum"] < groups["size"])]
    signed, twins = twin_groups(frame, features, decimals=decimals)
    twin_mixed = twins[(twins["sum"] > 0) & (twins["sum"] < twins["size"])]
    report = dict(
        rows=int(len(frame)), attacks=int(frame.label.sum()), benign=int((frame.label == 0).sum()),
        attack_share=float(frame.label.mean()),
        distinct_vectors=int(len(groups)), duplicated_rows=int(len(frame) - len(groups)),
        mixed_label_vectors=int(len(mixed)), mixed_label_rows=int(mixed["size"].sum()),
        mixed_label_attack_rows=int(mixed["sum"].sum()),
        mixed_label_benign_rows=int((mixed["size"] - mixed["sum"]).sum()),
        attack_rows_in_mixed_share=float(mixed["sum"].sum() / max(int(frame.label.sum()), 1)),
        benign_rows_in_mixed_share=float((mixed["size"] - mixed["sum"]).sum() / max(int((frame.label == 0).sum()), 1)),
        twin_decimals=decimals, twin_groups=int(len(twins)),
        twin_mixed_groups=int(len(twin_mixed)), twin_mixed_rows=int(twin_mixed["size"].sum()),
        twin_mixed_attack_rows=int(twin_mixed["sum"].sum()),
        null_share={c: float(frame[c].isna().mean()) for c in META if c in frame},
        vector_recall_ceiling={f"fpr_{budget}": recall_ceiling(groups, budget) for budget in (0., .01, .05)},
    )
    if "timestamp" in frame:
        when = pd.to_datetime(frame.timestamp, errors="coerce")
        report["timestamp_parse_failures"] = int(when.isna().sum())
        report["attack_windows"], in_window = attack_windows(when, frame.label.to_numpy())
        report["benign_rows_inside_attack_windows"] = int(((frame.label == 0).to_numpy() & in_window).sum())
        report["attack_share_inside_windows"] = float(frame.label.to_numpy()[in_window].mean())
        mixed_rows = frame.vector.isin(mixed.index).to_numpy()
        report["mixed_benign_rows_inside_windows"] = int((mixed_rows & (frame.label == 0).to_numpy() & in_window).sum())
        report["mixed_benign_rows_outside_windows"] = int((mixed_rows & (frame.label == 0).to_numpy() & ~in_window).sum())
    out = Path(out) if out else OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    if label_path:
        report["external"], merged = external_agreement(frame, label_path)
        merged.to_csv(out / "external_overlay.csv", index=False)
    else:
        report["external"] = None
        (out / "liu_missing.json").write_text(json.dumps(dict(
            status="missing", reason="No external label CSV was supplied.",
            expected="--labels row_id,label CSV aligned to the stored split order",
            claims_affected=["CIC-IDS2018 Wednesday relabel", "CIC-IDS2018 Thursday relabel",
                             "Liu matched-row precision/recall", "DDoS audit"]), indent=2), encoding="utf-8")
    return report, mixed, twins, signed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=sorted(SPLITS), default="unseen")
    parser.add_argument("--path", type=Path)
    parser.add_argument("--focus", help="case-insensitive source_dataset substring")
    parser.add_argument("--labels", type=Path, help="external label CSV keyed by row_id")
    parser.add_argument("--decimals", type=int, default=6)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.path or SPLITS[args.split]
    frame, features = load(path, focus=args.focus)
    frame, _ = vector_groups(frame, features)
    report, mixed, twins, signed = summarize(frame, features, args.decimals, args.labels, args.out)
    report.update(path=str(path), focus=args.focus, features=len(features))
    (args.out / ("summary.json" if not args.focus else "focus_summary.json")).write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    by_source = (frame.groupby("source_dataset", dropna=False)["label"]
                 .agg(rows="size", attacks="sum").reset_index())
    by_source["benign"] = by_source.rows - by_source.attacks
    by_source.to_csv(args.out / "by_source.csv", index=False)
    mixed.reset_index().sort_values("size", ascending=False).to_csv(args.out / "mixed_vectors.csv", index=False)
    twin_mixed = twins[(twins["sum"] > 0) & (twins["sum"] < twins["size"])]
    twin_mixed.reset_index().sort_values("size", ascending=False).to_csv(args.out / "twin_vectors.csv", index=False)

    if "timestamp" in frame:
        when = pd.to_datetime(frame.timestamp, errors="coerce")
        hourly = (frame.assign(date=when.dt.date, hour=when.dt.hour)
                  .groupby(["date", "hour"], dropna=False)["label"].agg(rows="size", attacks="sum").reset_index())
        hourly["benign"] = hourly.rows - hourly.attacks
        hourly.to_csv(args.out / "hourly.csv", index=False)

    print(json.dumps(report, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
