"""Threshold and ambiguity diagnostics for a frozen XGBoost run.

Scoring is CPU-only and never trains. Per-source thresholds are computed on the
calibration split and transferred to the evaluation split only when that source
is present in calibration. Oracle thresholds use the evaluation capture's own
benign rows and are reported separately because they are not deployable.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from models.neural.pipeline.core.data import source_group
from models.neural.pipeline.core.training import select_threshold
from models.xgb_study.common import FEATURES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "models/xgb_study/output/runs/final_rAS_no_missing_col05"
OUTPUT = ROOT / "models/xgb_study/output/calibration"
SPLITS = dict(validation=FEATURES / "validation.parquet", test=FEATURES / "test.parquet",
              unseen=FEATURES / "unseen_test.parquet")


def feature_names(run_dir):
    return json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["features"]


def all_features():
    return json.loads((FEATURES / "preprocessor.json").read_text(encoding="utf-8"))["model_features"]


def load_booster(run_dir):
    booster = xgb.Booster()
    booster.load_model(str(run_dir / "best.ubj"))
    booster.set_param({"device": "cpu"})
    return booster


def score_split(path, names, booster, vectors=None, focus=None, batch_size=131072):
    labels, groups, scores, hashes, row_ids = [], [], [], [], []
    offset = 0
    with pq.ParquetFile(path) as file:
        columns = names + ["label", "source_dataset"] + ([c for c in (vectors or []) if c not in names])
        for batch in file.iter_batches(batch_size=batch_size, columns=columns):
            frame = batch.to_pandas()
            ids = np.arange(offset, offset + len(frame), dtype=np.int64)
            offset += len(frame)
            if focus:
                keep = frame.source_dataset.astype(str).str.lower().str.replace("\\", "/", regex=False)\
                    .str.contains(focus.lower(), regex=False).to_numpy()
                if not keep.any():
                    continue
                frame, ids = frame.loc[keep].reset_index(drop=True), ids[keep]
            x = frame[names].to_numpy(dtype=np.float32)
            scores.append(booster.predict(xgb.DMatrix(x, feature_names=names), output_margin=True))
            labels.append(frame.label.to_numpy(dtype=np.uint8))
            groups.append(np.array([source_group(s) for s in frame.source_dataset.astype(str)]))
            row_ids.append(ids)
            if vectors:
                hashes.append(pd.util.hash_pandas_object(frame[vectors], index=False).to_numpy())
    data = dict(label=np.concatenate(labels), group=np.concatenate(groups),
                score=np.concatenate(scores).astype(np.float64), row_id=np.concatenate(row_ids))
    if vectors:
        data["vector"] = np.concatenate(hashes)
    return data


def metrics(labels, scores, threshold):
    pred = scores >= threshold
    tp = int((pred & (labels == 1)).sum()); fp = int((pred & (labels == 0)).sum())
    attacks, benign = int((labels == 1).sum()), int((labels == 0).sum())
    return dict(rows=len(labels), attacks=attacks, benign=benign,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / attacks if attacks else None,
                f1=2 * tp / (attacks + tp + fp) if attacks + tp + fp else None,
                fpr=fp / benign if benign else None,
                auroc=float(roc_auc_score(labels, scores)) if attacks and benign else None)


def threshold_at_fpr(labels, scores, max_fpr=0.01):
    return float(select_threshold(scores, labels, max_fpr))


def calibrate(data, max_fpr=0.01):
    result = dict(pooled=threshold_at_fpr(data["label"], data["score"], max_fpr), sources={})
    for group in sorted(set(data["group"].tolist())):
        keep = data["group"] == group
        labels, scores = data["label"][keep], data["score"][keep]
        if (labels == 0).any():
            result["sources"][group] = dict(
                threshold=threshold_at_fpr(labels, scores, max_fpr),
                **metrics(labels, scores, threshold_at_fpr(labels, scores, max_fpr)))
    return result


def ambiguity(data):
    if "vector" not in data:
        return None, None
    frame = pd.DataFrame(dict(vector=data["vector"], label=data["label"]))
    groups = frame.groupby("vector")["label"].agg(["size", "sum"])
    mixed = groups[(groups["sum"] > 0) & (groups["sum"] < groups["size"])]
    ambiguous = np.isin(data["vector"], mixed.index)
    return mixed, ambiguous


def evaluate(data, calibration, frozen, max_fpr=0.01):
    pooled = calibration["pooled"]
    rows = []
    for group in sorted(set(data["group"].tolist())):
        keep = data["group"] == group
        labels, scores = data["label"][keep], data["score"][keep]
        oracle_t = threshold_at_fpr(labels, scores, max_fpr)
        row = dict(group=group, calibration_supported=group in calibration["sources"],
                   frozen=metrics(labels, scores, frozen),
                   pooled_calibration=metrics(labels, scores, pooled),
                   oracle_threshold=oracle_t,
                   oracle_not_deployable=metrics(labels, scores, oracle_t))
        if group in calibration["sources"]:
            row["calibrated_threshold"] = calibration["sources"][group]["threshold"]
            row["calibrated"] = metrics(labels, scores, row["calibrated_threshold"])
        rows.append(row)
    return rows


def external_labels(data, path, frozen, max_fpr=0.01):
    external = pd.read_csv(path)
    key = next((c for c in ("row_id", "row", "index") if c in external.columns), None)
    label = next((c for c in ("label_liu", "liu_label", "label_ext", "label") if c in external.columns), None)
    if key is None or label is None:
        raise ValueError(f"{path} needs a row_id/index column and a label column")
    external = external[[key, label]].rename(columns={key: "row_id", label: "external"})
    frame = pd.DataFrame(dict(row_id=data["row_id"], group=data["group"], score=data["score"]))
    frame = frame.merge(external, on="row_id", how="inner").dropna(subset=["external"])
    frame["external"] = frame.external.astype(np.uint8)
    rows = []
    for group, part in frame.groupby("group"):
        labels, scores = part.external.to_numpy(), part.score.to_numpy()
        oracle_t = threshold_at_fpr(labels, scores, max_fpr)
        rows.append(dict(group=group, rows=int(len(part)), frozen=metrics(labels, scores, frozen),
                         oracle_threshold=oracle_t,
                         oracle_not_deployable=metrics(labels, scores, oracle_t)))
    return dict(source=str(path), rows=int(len(frame)), by_group=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--calibration", choices=sorted(SPLITS), default="validation")
    parser.add_argument("--evaluation", choices=sorted(SPLITS), default="unseen")
    parser.add_argument("--focus", help="case-insensitive source_dataset substring")
    parser.add_argument("--labels", type=Path, help="external labels keyed by row_id")
    parser.add_argument("--threshold", type=float, help="override the frozen threshold")
    parser.add_argument("--max-fpr", type=float, default=0.01)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--reuse", action="store_true", help="reuse cached score parquet files")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    names = feature_names(args.run)
    completed = json.loads((args.run / "completed.json").read_text(encoding="utf-8"))
    frozen = args.threshold if args.threshold is not None else float(completed["threshold"])
    booster = load_booster(args.run)
    vectors = all_features()

    focus_tag = "".join(c if c.isalnum() else "_" for c in (args.focus or "all"))[:40]

    def cached(kind, split):
        path = args.out / f"{kind}_{split}_{focus_tag}_scores.parquet"
        if args.reuse and path.exists():
            frame = pd.read_parquet(path)
            return {c: frame[c].to_numpy() for c in frame.columns}
        data = score_split(SPLITS[split], names, booster, vectors=vectors, focus=args.focus)
        pd.DataFrame(data).to_parquet(path, index=False)
        return data

    calibration_data = cached("calibration", args.calibration)
    evaluation_data = cached("evaluation", args.evaluation)
    calibration = calibrate(calibration_data, args.max_fpr)
    transfer = evaluate(evaluation_data, calibration, frozen, args.max_fpr)
    mixed, ambiguous = ambiguity(evaluation_data)

    report = dict(frozen_threshold=frozen, max_fpr=args.max_fpr,
                  calibration_split=args.calibration, evaluation_split=args.evaluation,
                  focus=args.focus, calibration=calibration, transfer=transfer)
    if mixed is not None:
        decidable = ~ambiguous
        report["ambiguity"] = dict(
            mixed_vectors=int(len(mixed)), mixed_rows=int(mixed["size"].sum()),
            mixed_attack_rows=int(mixed["sum"].sum()),
            mixed_benign_rows=int((mixed["size"] - mixed["sum"]).sum()),
            abstain_rate=float(ambiguous.mean()),
            decidable=metrics(evaluation_data["label"][decidable], evaluation_data["score"][decidable], frozen),
        )
    if args.labels:
        report["external"] = external_labels(evaluation_data, args.labels, frozen, args.max_fpr)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    flat = []
    for row in transfer:
        thresholds = dict(frozen=frozen, pooled_calibration=calibration["pooled"],
                          calibrated=row.get("calibrated_threshold"),
                          oracle_not_deployable=row.get("oracle_threshold"))
        for name, threshold in thresholds.items():
            if name in row:
                flat.append(dict(group=row["group"], policy=name, calibration_supported=row["calibration_supported"],
                                 threshold=threshold, **row[name]))
    pd.DataFrame(flat).to_csv(args.out / "transfer.csv", index=False)
    print(json.dumps(report, indent=2, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
