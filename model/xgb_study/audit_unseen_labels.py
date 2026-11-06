"""Step 2: label-only audit of the reserved unseen captures.

No model is loaded and no score is read, so nothing here can tune a detector.
Findings are descriptive: evaluation labels are never edited by this script.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
UNSEEN = ROOT / "model/general/features/unseen_test.parquet"
OUTPUT = Path(__file__).parent / "output/label_audit"
META = ["label", "source_dataset", "attack_category", "attack_family", "timestamp", "src_ip", "dst_ip"]
FOCUS = "wednesday-28-02"


def recall_ceiling(groups, max_fpr):
    """Best recall any function of the exact 65-value vector could reach on this capture.

    Flags vectors with the fewest benign rows per attack row until the benign budget
    is spent. It memorizes this capture, so it is an upper bound and not an estimate.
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


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    file = pq.ParquetFile(UNSEEN)
    names = file.schema_arrow.names
    features = [n for n in names if n.startswith(("numeric__", "missing__", "protocol__"))]
    meta = [n for n in META if n in names]
    frames = []
    for batch in file.iter_batches(batch_size=65536, columns=features + meta):
        frame = batch.to_pandas()
        # A 64-bit hash of the exact 65-value vector; nothing else is retained.
        hashes = pd.util.hash_pandas_object(frame[features], index=False).to_numpy()
        kept = frame[meta].copy()
        kept["vector"] = hashes
        frames.append(kept)
    data = pd.concat(frames, ignore_index=True)

    by_source = (data.groupby("source_dataset", dropna=False)["label"]
                 .agg(rows="size", attacks="sum").reset_index())
    by_source["benign"] = by_source.rows - by_source.attacks
    by_source.to_csv(OUTPUT / "unseen_by_source.csv", index=False)
    categories = (data.groupby(["source_dataset", "label", "attack_category"], dropna=False)
                  .size().rename("rows").reset_index())
    categories.to_csv(OUTPUT / "unseen_categories.csv", index=False)

    mask = data.source_dataset.astype(str).str.lower().str.contains(FOCUS)
    focus = data.loc[mask].copy()
    if focus.empty:
        raise SystemExit(f"No source matched {FOCUS!r}: {sorted(data.source_dataset.unique())}")

    groups = focus.groupby("vector")["label"].agg(["size", "sum"])
    mixed = groups[(groups["sum"] > 0) & (groups["sum"] < groups["size"])]
    report = dict(
        sources=sorted(focus.source_dataset.astype(str).unique()),
        rows=int(len(focus)), attacks=int(focus.label.sum()), benign=int((focus.label == 0).sum()),
        attack_share=float(focus.label.mean()),
        distinct_vectors=int(len(groups)),
        duplicated_rows=int(len(focus) - len(groups)),
        mixed_label_vectors=int(len(mixed)),
        mixed_label_rows=int(mixed["size"].sum()),
        mixed_label_attack_rows=int(mixed["sum"].sum()),
        mixed_label_benign_rows=int((mixed["size"] - mixed["sum"]).sum()),
        attack_rows_in_mixed_share=float(mixed["sum"].sum() / max(int(focus.label.sum()), 1)),
        benign_rows_in_mixed_share=float((mixed["size"] - mixed["sum"]).sum() / max(int((focus.label == 0).sum()), 1)),
        top_mixed=[dict(rows=int(r["size"]), attacks=int(r["sum"])) for _, r in
                   mixed.sort_values("size", ascending=False).head(10).iterrows()],
        null_share={c: float(focus[c].isna().mean()) for c in meta},
        timestamp_examples=focus.timestamp.astype(str).head(5).tolist() if "timestamp" in focus else [],
    )

    report["vector_recall_ceiling"] = {f"fpr_{budget}": recall_ceiling(groups, budget)
                                       for budget in (0., .01, .05)}

    # Stored order is the only ordering the split notes treat as reliable, and CIC-2018
    # timestamps use a 12-hour clock, so show both views.
    if "timestamp" in focus:
        when = pd.to_datetime(focus.timestamp, errors="coerce")
        report["timestamp_parse_failures"] = int(when.isna().sum())
        report["attack_windows"], in_window = attack_windows(when, focus.label.to_numpy())
        report["benign_rows_inside_attack_windows"] = int(((focus.label == 0).to_numpy() & in_window).sum())
        report["attack_share_inside_windows"] = float(focus.label.to_numpy()[in_window].mean())
        mixed_rows = focus.vector.isin(mixed.index).to_numpy()
        benign_mixed = mixed_rows & (focus.label == 0).to_numpy()
        report["mixed_benign_rows_inside_windows"] = int((benign_mixed & in_window).sum())
        report["mixed_benign_rows_outside_windows"] = int((benign_mixed & ~in_window).sum())
        hourly = (focus.assign(date=when.dt.date, hour=when.dt.hour)
                  .groupby(["date", "hour"], dropna=False)["label"]
                  .agg(rows="size", attacks="sum").reset_index())
        hourly["benign"] = hourly.rows - hourly.attacks
        hourly["attack_share"] = hourly.attacks / hourly.rows
        hourly.to_csv(OUTPUT / "cic18_wed_hourly.csv", index=False)
    blocks = np.array_split(np.arange(len(focus)), 40)
    label_values = focus.label.to_numpy()
    pd.DataFrame([dict(block=i, rows=len(b), attacks=int(label_values[b].sum()),
                       attack_share=float(label_values[b].mean())) for i, b in enumerate(blocks)]
                 ).to_csv(OUTPUT / "cic18_wed_row_order.csv", index=False)

    (OUTPUT / "cic18_wed_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(by_source.to_string(index=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
