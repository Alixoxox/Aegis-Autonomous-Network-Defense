"""Diagnostic relabel policies for a capture whose row labels are suspect.

The policies are label-only: exact-vector agreement, near-identical structural
twins, and attack windows. They never train and never overwrite a split. The
frozen model is scored once, then each policy is reported as a diagnostic label
set, not as ground truth.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models.xgb_study.calibrate import (all_features, feature_names, load_booster,
                                       metrics, score_split)
from models.xgb_study.label_forensics import attack_windows, load, twin_groups, vector_groups
from models.neural.pipeline.core.training import select_threshold

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "models/xgb_study/output/runs/final_rAS_no_missing_col05"
OUTPUT = ROOT / "models/xgb_study/output/relabel"
SPLITS = dict(validation="validation.parquet", test="test.parquet", unseen="unseen_test.parquet")


def majority(values):
    return int(np.mean(values) > 0.5)


def policy_labels(frame, features, decimals=6):
    """Return {policy: (label array, keep mask or None, note)}."""
    frame, vectors = vector_groups(frame, features)
    frame, twins = twin_groups(frame, features, decimals=decimals)
    mixed_exact = vectors[(vectors["sum"] > 0) & (vectors["sum"] < vectors["size"])].index
    mixed_twins = twins[(twins["sum"] > 0) & (twins["sum"] < twins["size"])].index

    exact_majority = frame.groupby("vector")["label"].transform(lambda s: majority(s.to_numpy()))
    twin_majority = frame.groupby("signature")["label"].transform(lambda s: majority(s.to_numpy()))

    when = pd.to_datetime(frame.timestamp, errors="coerce")
    windows, inside = attack_windows(when, frame.label.to_numpy())

    policies = {
        "original": (frame.label.to_numpy(), None, "stored labels"),
        "drop_mixed_exact": (frame.label.to_numpy(), ~frame.vector.isin(mixed_exact).to_numpy(),
                             "drop rows whose exact vector carries both labels"),
        "drop_mixed_twins": (frame.label.to_numpy(), ~frame.signature.isin(mixed_twins).to_numpy(),
                             f"drop rows whose {decimals}-decimal twin group carries both labels"),
        "majority_exact": (exact_majority.to_numpy(), None,
                           "assign each exact vector its majority label"),
        "majority_twins": (twin_majority.to_numpy(), None,
                           "assign each near-identical twin group its majority label"),
        "window_only": (inside.astype(np.uint8), None,
                        "diagnostic: label by attack window membership, ignoring stored labels"),
    }
    clean = (~frame.vector.isin(mixed_exact).to_numpy()) & (~frame.signature.isin(mixed_twins).to_numpy())
    policies["drop_all_ambiguous"] = (frame.label.to_numpy(), clean,
                                      "drop rows in either a mixed exact vector or a mixed twin group")
    return frame, policies, windows


def evaluate(name, labels, keep, scores, threshold, note):
    if keep is not None:
        labels, scores = labels[keep], scores[keep]
    result = dict(policy=name, note=note, **metrics(labels, scores, threshold))
    result["oracle_threshold"] = None
    result["oracle"] = None
    if len(labels) and 0 < labels.sum() < len(labels):
        oracle = select_threshold(scores, labels)
        result["oracle_threshold"] = float(oracle)
        result["oracle"] = metrics(labels, scores, oracle)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--split", choices=sorted(SPLITS), default="unseen")
    parser.add_argument("--path", type=Path)
    parser.add_argument("--focus", default="Wednesday-28-02")
    parser.add_argument("--decimals", type=int, default=6)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    run = args.run
    path = args.path or (ROOT / "data/preProcessing/outputs/general/features" / SPLITS[args.split])
    threshold = args.threshold
    if threshold is None:
        threshold = json.loads((run / "completed.json").read_text(encoding="utf-8"))["threshold"]
    names = feature_names(run)
    booster = load_booster(run)

    scored = score_split(path, names, booster, vectors=all_features(), focus=args.focus)
    frame, features = load(path, focus=args.focus)
    frame = frame.sort_values("row_id").reset_index(drop=True)
    scored_frame = pd.DataFrame({"row_id": scored["row_id"], "score": scored["score"]}).sort_values("row_id")
    scored_frame = scored_frame.reset_index(drop=True)
    if len(frame) != len(scored_frame) or not np.array_equal(frame.row_id.to_numpy(), scored_frame.row_id.to_numpy()):
        raise SystemExit("score rows and metadata rows do not align")
    frame = frame.assign(score=scored_frame.score.to_numpy())

    frame, policies, windows = policy_labels(frame, features, args.decimals)
    rows = [evaluate(name, labels, keep, frame.score.to_numpy(), threshold, note)
            for name, (labels, keep, note) in policies.items()]

    out = args.out / args.focus.replace(" ", "_").replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(run=str(run), split=args.split, focus=args.focus, path=str(path),
                   threshold=threshold, decimals=args.decimals, windows=windows,
                   rows=len(frame), attacks=int(frame.label.sum()),
                   benign=int((frame.label == 0).sum()), policies=rows,
                   caveat="Policies are diagnostics, not ground truth. No label or split was edited.")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "policies.csv", index=False)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
