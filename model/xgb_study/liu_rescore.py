"""Score the frozen final model on CIC18 Wed against Liu et al.'s labels, once and descriptively.

Nothing is tuned or selected from this. The model, threshold and match rules are frozen before scores
are read: the receipt is written first, the run refuses to repeat, and scores on our labels must
reproduce the saved final evaluation exactly before any Liu-labelled number is reported.

Run from the repository root: python -m model.xgb_study.liu_rescore
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb

from model.xgb_study.liu_compare import (COUNTERS, CORRECTED, HOLDOUT, SOURCE, hashed, load_corrected, load_ours, match,
                                         to_utc)
from model.xgb_study.train import source_metrics

STUDY = Path(__file__).parent / "output"
OUTPUT = STUDY / "liu_rescore"
EVAL = STUDY / "final_eval"
COMPARE = STUDY / "liu_compare/summary.json"


def receipt():
    selection = json.loads((EVAL / "selection.json").read_text(encoding="utf-8"))
    primary = selection["primary"]
    entry = selection["runs"][primary]
    model = STUDY / "runs" / primary / "best.ubj"
    if hashlib.sha256(model.read_bytes()).hexdigest() != entry["model_sha256"]:
        raise SystemExit("Final model does not match its selection receipt")
    compare = json.loads(COMPARE.read_text(encoding="utf-8"))
    download = json.loads(CORRECTED.with_name(CORRECTED.name + ".download.json").read_text(encoding="utf-8"))
    value = dict(model=primary, model_sha256=entry["model_sha256"], best_round=entry["best_round"],
                 threshold=entry["threshold"], features=entry["features"], clock=compare["clock"],
                 part_b_first_row=compare["twins"]["part_b_first_row"], corrected_crc32=download["crc32"],
                 liu_binary="Liu attack = any label other than BENIGN or '... - Attempted'; Attempted counts as benign",
                 conclusions_from="tier 1 exact matches only", purpose="descriptive; nothing is selected or tuned from it",
                 written_utc=datetime.now(timezone.utc).isoformat())
    (OUTPUT / "receipt.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
    return value


def scores_for(frozen, ours):
    if not xgb.build_info().get("USE_CUDA"):
        raise SystemExit("XGBoost has no CUDA support here; not falling back to CPU")
    booster = xgb.Booster()
    booster.load_model(STUDY / "runs" / frozen["model"] / "best.ubj")
    booster.set_param({"device": "cuda"})
    if booster.num_boosted_rounds() != frozen["best_round"]:
        raise ValueError("Saved model is not its best round")
    parts = []
    with pq.ParquetFile(HOLDOUT) as file:
        for batch in file.iter_batches(batch_size=131072, columns=["source_dataset", "label", *frozen["features"]], use_threads=False):
            frame = batch.to_pandas()
            frame = frame[frame.source_dataset.astype(str) == SOURCE]
            if len(frame):
                parts.append(frame)
    frame = pd.concat(parts, ignore_index=True)
    if not np.array_equal(frame.label.to_numpy(dtype=np.uint8), ours.label.to_numpy()):
        raise ValueError("Feature rows are not aligned with the matched rows")
    matrix = xgb.DMatrix(frame[frozen["features"]].to_numpy(), feature_names=frozen["features"])
    # Same storage as final_eval.py, so the saved results can be reproduced exactly.
    return np.asarray(booster.predict(matrix, output_margin=True).astype(np.float32), dtype=np.float64)


def metrics(labels, scores, threshold):
    table = source_metrics(np.asarray(labels, dtype=np.uint8), np.asarray(scores), np.zeros(len(labels), dtype=np.int8), threshold)
    return {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else v) for k, v in table.iloc[0].to_dict().items() if k != "group"}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "results.json").exists():
        raise SystemExit("This descriptive scoring already ran; results are frozen")
    frozen = receipt()
    ours = load_ours()
    corrected = load_corrected()
    ours["utc_s"] = to_utc(ours.local_s, frozen["clock"]["twelve_hour"], frozen["clock"]["offset_hours"])
    result = match(ours, corrected)
    result["key"] = hashed(result, ["local_s", "dst_port", "protocol", *COUNTERS, "duration_us"])
    result["has_attack_copy"] = result.groupby("key").label.transform("max").astype(bool)
    result["part"] = np.where(np.arange(len(result)) < frozen["part_b_first_row"], "A", "B")
    result["score"] = scores_for(frozen, ours)
    threshold = frozen["threshold"]
    result["flagged"] = result.score >= threshold

    saved = pd.read_csv(EVAL / "results.csv")
    saved = saved[(saved.run == frozen["model"]) & (saved.split == "unseen") & (saved.group == SOURCE)].iloc[0]
    check = metrics(result.label, result.score, threshold)
    for name in ("rows", "attacks", "precision", "recall", "fpr", "auroc"):
        if not np.isclose(check[name], saved[name], rtol=0, atol=1e-12):
            raise ValueError(f"Our-label {name} {check[name]} does not reproduce final_eval {saved[name]}")

    exact = result[(result.tier == 1) & result.liu_binary.isin(["attack", "benign"])]
    liu = (exact.liu_binary == "attack").astype(np.uint8)
    flows = exact.drop_duplicates("key")
    views = {
        "all_wed_rows_our_labels": check,
        "tier1_rows_our_labels": metrics(exact.label, exact.score, threshold),
        "tier1_rows_liu_labels": metrics(liu, exact.score, threshold),
        "tier1_flows_liu_labels": metrics((flows.liu_binary == "attack").astype(np.uint8), flows.score, threshold),
    }
    pd.DataFrame(views).T.to_csv(OUTPUT / "views.csv")

    false_alarms = result[result.flagged & (result.label == 0)].copy()
    false_alarms["reason"] = np.select(
        [(false_alarms.tier == 1) & (false_alarms.liu_binary == "attack"), false_alarms.has_attack_copy,
         (false_alarms.tier == 1) & (false_alarms.liu_binary == "benign")],
        ["liu attack", "benign twin of our attack row", "liu benign"], "no exact match")
    breakdown = false_alarms.groupby(["reason", "part"]).size().rename("rows").reset_index()
    breakdown.to_csv(OUTPUT / "false_alarm_breakdown.csv", index=False)
    by_liu = (exact.assign(flagged=exact.flagged.astype(int)).groupby(["liu_label", "label"])
              .agg(rows=("flagged", "size"), flagged=("flagged", "sum")).reset_index())
    by_liu["flagged_share"] = by_liu.flagged / by_liu.rows
    by_liu.to_csv(OUTPUT / "flagged_by_liu_label.csv", index=False)

    # Pooled what-if: the other three unseen captures as scored, plus Wed's tier 1 rows with Liu labels.
    others = pd.read_csv(EVAL / "results.csv")
    others = others[(others.run == frozen["model"]) & (others.split == "unseen") & ~others.group.isin(["ALL", SOURCE])]
    tp = float((others.recall * others.attacks).round().sum())
    fp = float((others.fpr * others.benign).round().sum())
    attacks, benign = float(others.attacks.sum()), float(others.benign.sum())
    wed = views["tier1_rows_liu_labels"]
    wed_tp = wed["recall"] * wed["attacks"]
    wed_fp = wed["fpr"] * wed["benign"]
    total_tp, total_fp = tp + wed_tp, fp + wed_fp
    pooled = dict(rows=attacks + benign + wed["rows"], attacks=attacks + wed["attacks"],
                  precision=total_tp / (total_tp + total_fp), recall=total_tp / (attacks + wed["attacks"]),
                  fpr=total_fp / (benign + wed["benign"]),
                  note="Other three captures as scored in final_eval; Wed is its tier 1 subset (59.5% of rows) with Liu labels. Not an unseen result.")
    pooled["f1"] = 2 * pooled["precision"] * pooled["recall"] / (pooled["precision"] + pooled["recall"])

    report = dict(receipt=frozen, reproduced_final_eval=True, views=views,
                  false_alarms=dict(total=int(len(false_alarms)), by_reason={k: int(v) for k, v in false_alarms.reason.value_counts().items()}),
                  pooled_what_if=pooled)
    (OUTPUT / "results.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(pd.DataFrame(views).T.round(4).to_string(), flush=True)
    print(breakdown.to_string(index=False), flush=True)
    print(by_liu.to_string(index=False), flush=True)
    print(json.dumps(report["false_alarms"], indent=2), json.dumps(pooled, indent=2), flush=True)


if __name__ == "__main__":
    main()
