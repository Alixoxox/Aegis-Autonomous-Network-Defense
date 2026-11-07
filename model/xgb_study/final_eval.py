"""Step 7: score frozen runs on test and unseen, once, at their validation thresholds.

The selection receipt is written before either holdout is opened. Nothing here is tuned, and the
script refuses to run again after results exist, so the numbers cannot feed back into selection.
"""
import hashlib
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import xgboost as xgb

from model.neural import data
from model.neural.inference import build_classifier
from model.xgb_study import common
from model.xgb_study.train import source_metrics, write_json

OUTPUT = common.OUTPUT / "final_eval"
PRIMARY = "final_rAS_no_missing_col05"
RUNS = [PRIMARY, "baseline_legacy_R_rowstep2", "ablation_no_missing", "ablation_no_ports", "ablation_no_ports_no_missing",
        "rAS_all", "rAS_all_spw076", "rAS_all_spw150", "rAS_no_missing", "mlp_rAS_no_missing"]
SPLITS = dict(test=common.FEATURES / "test.parquet", unseen=common.FEATURES / "unseen_test.parquet")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(name):
    return common.OUTPUT / "runs" / name / ("best.pt" if name.startswith("mlp_") else "best.ubj")


def freeze():
    entries = {}
    for name in RUNS:
        folder = common.OUTPUT / "runs" / name
        done = json.loads((folder / "completed.json").read_text(encoding="utf-8"))
        features = json.loads((folder / "run.json").read_text(encoding="utf-8"))["features"]
        entries[name] = dict(threshold=done["threshold"], best_round=done["best_round"], features=features,
                             model_sha256=sha256(artifact(name)))
    selection = dict(primary=PRIMARY, profile=common.PROFILE, seed=common.SEED, runs=entries,
                     rule="Primary chosen by leave-one-dataset-out on train and validation; thresholds from validation at pooled benign FPR <= 1%; no autoencoder.",
                     holdouts_read_for_scores_before_this_receipt=False)
    path = OUTPUT / "selection.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != json.loads(json.dumps(selection)):
            raise SystemExit("Frozen selection differs from the saved receipt")
    else:
        write_json(path, selection)
    return entries


def load_models(entries, names, device):
    models = {}
    for name, entry in entries.items():
        index = [names.index(n) for n in entry["features"]]
        if name.startswith("mlp_"):
            model = build_classifier(len(index))
            model.load_state_dict(torch.load(artifact(name), map_location="cpu", weights_only=True))
            models[name] = (model.to(device).eval(), index, entry["features"])
        else:
            booster = xgb.Booster()
            booster.load_model(artifact(name))
            booster.set_param({"device": "cuda"})
            if booster.num_boosted_rounds() != entry["best_round"]:
                raise ValueError(f"{name}: saved model is not its best round")
            models[name] = (booster, index, entry["features"])
    return models


def predict(model, x, features, device):
    if isinstance(model, xgb.Booster):
        return model.predict(xgb.DMatrix(x, feature_names=features), output_margin=True)
    with torch.inference_mode():
        return model(torch.from_numpy(x).to(device)).flatten().cpu().numpy()


def metadata(path):
    labels, sources = [], []
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=data.BATCH_SIZE, columns=["label", "source_dataset"], use_threads=False):
            labels.append(batch.column("label").to_numpy(zero_copy_only=False).astype(np.uint8))
            sources.append(batch.column("source_dataset").to_pandas().astype(str).to_numpy(dtype=object))
    return np.concatenate(labels), np.concatenate(sources)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("torch CUDA is not available; not falling back to CPU")
    device = torch.device("cuda")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "results.csv").exists():
        raise SystemExit("Final evaluation already ran; results are frozen")
    entries = freeze()
    names = common.model_features()
    models = load_models(entries, names, device)
    tables = []
    for split, path in SPLITS.items():
        started = time.perf_counter()
        labels, sources = metadata(path)
        groups = pd.Series(sources).map(data.source_group).to_numpy() if split == "test" else sources
        scores = {name: np.empty(len(labels), dtype=np.float32) for name in models}
        cursor = 0
        for x, y, _ in common.rechunk(common.stream(path, names)):
            if not np.array_equal(y, labels[cursor:cursor + len(y)]):
                raise ValueError(f"{split}: metadata is not aligned with the features")
            for name, (model, index, features) in models.items():
                scores[name][cursor:cursor + len(y)] = predict(model, x[:, index], features, device)
            cursor += len(y)
        if cursor != len(labels):
            raise ValueError(f"{split}: row count changed")
        for name in models:
            table = source_metrics(labels, np.asarray(scores[name], dtype=np.float64), groups, entries[name]["threshold"])
            table.insert(0, "run", name)
            table.insert(1, "split", split)
            tables.append(table)
        print(f"{split}: {len(labels):,} rows, {time.perf_counter() - started:.0f}s", flush=True)
    results = pd.concat(tables, ignore_index=True)
    results.to_csv(OUTPUT / "results.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 400, "display.max_colwidth", 60)
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
