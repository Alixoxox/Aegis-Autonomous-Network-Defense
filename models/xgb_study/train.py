"""Train one XGBoost run on GPU, selecting on validation only.

Test and unseen partitions are never opened here. Selection follows the repo's rule:
validation macro dataset F1 at pooled benign FPR <= 1%. There is no CPU fallback.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import roc_auc_score
import xgboost as xgb

from models.neural.pipeline.core import data
from models.neural.pipeline.core.training import select_threshold, validation_statistics
from models.xgb_study import common

MIN_START_GIB, MIN_RUNNING_GIB = 5., .8
FEATURE_SETS = dict(
    all=lambda name: True,
    no_ports=lambda name: not name.endswith(("src_port", "dst_port")),
    no_missing=lambda name: not name.startswith("missing__"),
    no_ports_no_missing=lambda name: not name.endswith(("src_port", "dst_port")) and not name.startswith("missing__"),
)


def gpu_used_mib():
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(text.strip().splitlines()[0])


def guarded(factory):
    """Stop instead of pushing the machine into exhaustion while matrices are built."""
    def stream():
        for batch in factory():
            if psutil.virtual_memory().available < MIN_RUNNING_GIB * 2**30:
                raise MemoryError(f"Available RAM fell below {MIN_RUNNING_GIB} GiB")
            yield batch
    return stream


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def save_model(booster, path):
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    booster.save_model(temporary)
    temporary.replace(path)


def source_metrics(labels, scores, groups, threshold):
    """Precision, recall, F1, FPR and AUROC overall and per dataset, at a frozen threshold."""
    records = []
    for name, mask in [("ALL", np.ones(len(labels), dtype=bool))] + [(g, groups == g) for g in sorted(set(groups))]:
        y, s = labels[mask], scores[mask]
        predicted = s >= threshold
        tp, fp = int((predicted & (y == 1)).sum()), int((predicted & (y == 0)).sum())
        attacks, benign = int((y == 1).sum()), int((y == 0).sum())
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / attacks if attacks else None
        f1 = 2 * tp / (attacks + tp + fp) if attacks + tp + fp else None
        records.append(dict(group=name, rows=int(len(y)), attacks=attacks, benign=benign, precision=precision,
                            recall=recall, f1=f1, fpr=fp / benign if benign else None,
                            auroc=float(roc_auc_score(y, s)) if attacks and benign else None))
    return pd.DataFrame(records)


class Selection(xgb.callback.TrainingCallback):
    def __init__(self, output, valid, labels, codes, state, args, baseline_gpu):
        self.output, self.valid, self.labels, self.codes = output, valid, labels, codes
        self.state, self.args, self.baseline_gpu = state, args, baseline_gpu

    def after_iteration(self, model, epoch, evals_log):
        started = time.perf_counter()
        scores = np.asarray(model.predict(self.valid, output_margin=True), dtype=np.float64)
        result = validation_statistics(self.labels, scores, self.codes)
        state = self.state
        state["completed_rounds"] = model.num_boosted_rounds()
        if state["gpu_checked"] is False:
            used = gpu_used_mib()
            device = json.loads(model.save_config())["learner"]["generic_param"]["device"]
            if not device.startswith("cuda") or used - self.baseline_gpu < 20:
                raise RuntimeError(f"Training is not on the GPU: device={device}, used={used} MiB")
            state.update(gpu_checked=True, device=device)
        state["gpu_peak_mib"] = max(state["gpu_peak_mib"], gpu_used_mib())
        key = lambda value: (value["macro_f1"], value["macro_recall"], -value["validation_log_loss"])
        if state["best"] is None or key(result) > key(state["best"]):
            state.update(best=result, best_round=state["completed_rounds"])
            save_model(model, self.output / "best.ubj")
        if result["macro_f1"] > state["significant"] + self.args.min_delta:
            state.update(significant=result["macro_f1"], stale=0)
        else:
            state["stale"] += 1
        record = dict(round=state["completed_rounds"], metric_seconds=time.perf_counter() - started,
                      elapsed_seconds=time.perf_counter() - state["started"], **result)
        with (self.output / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        if state["completed_rounds"] % 10 == 0:
            save_model(model, self.output / "last.ubj")
            write_json(self.output / "resume.json", {k: v for k, v in state.items() if k != "started"})
            print(f"round {state['completed_rounds']}/{self.args.max_rounds} macro_f1={result['macro_f1']:.5f} "
                  f"best={state['best_round']} metric={record['metric_seconds']:.1f}s", flush=True)
        if psutil.virtual_memory().available < MIN_RUNNING_GIB * 2**30:
            raise MemoryError(f"Available RAM fell below {MIN_RUNNING_GIB} GiB at round {state['completed_rounds']}")
        return state["stale"] >= self.args.patience


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--recipe", default="R", choices=["R", "R+A", "R+S", "R+A+S"])
    parser.add_argument("--features", default="all", choices=sorted(FEATURE_SETS))
    parser.add_argument("--max-rounds", type=int, default=300)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=.0001)
    parser.add_argument("--scale-pos-weight", type=float, default=1.)
    parser.add_argument("--colsample-bytree", type=float, default=1.)
    parser.add_argument("--row-step", type=int, default=1, help="Train on every Nth row; the full run did not fit in RAM")
    parser.add_argument("--stride", type=int, default=1, help="Skip whole row groups, for smoke tests only: drops families")
    parser.add_argument("--valid-stride", type=int, default=1, help="Keep at 1 for real runs; above 1 is for smoke tests")
    args = parser.parse_args()

    output = common.OUTPUT / "runs" / args.name
    output.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items()}
    names = [n for n in common.model_features() if FEATURE_SETS[args.features](n)]
    params = {**common.PARAMS, "scale_pos_weight": args.scale_pos_weight, "colsample_bytree": args.colsample_bytree}
    inputs = {key: data._fingerprint(path) for key, path in
              {**{k: common.TRAINING_FILES[k] for k in args.recipe.split("+")}, "validation": common.VALIDATION,
               "manifest": common.FEATURES / "preprocessor.json"}.items()}
    manifest = dict(settings=settings, params=params, profile=common.PROFILE, seed=common.SEED, features=names,
                    inputs=inputs, xgboost=xgb.__version__, python=platform.python_version(),
                    git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    test_or_unseen_read=False, full_data=args.stride == 1 and args.row_step == 1)

    manifest_path = output / "run.json"
    if (output / "completed.json").exists():
        raise SystemExit(f"Run {args.name} already completed; choose a new name")
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(saved[k] != json.loads(json.dumps(manifest[k], default=str)) for k in
               ("settings", "params", "features", "inputs", "xgboost")):
            raise SystemExit(f"Run {args.name} has different settings or inputs; choose a new name")
    else:
        write_json(manifest_path, manifest)

    if psutil.virtual_memory().available < MIN_START_GIB * 2**30:
        raise SystemExit(f"Available RAM is below {MIN_START_GIB} GiB; run not started")
    baseline_gpu = gpu_used_mib()
    weights, _ = common.training_weights()
    if args.stride > 1 or args.row_step > 1:
        coverage = common.slice_coverage(args.recipe, args.stride, args.row_step)
        coverage.to_csv(output / "training_slice_coverage.csv", index=False)
        lost = coverage[coverage.kept == 0]
        print(f"Slice keeps {coverage.kept.sum():,}/{coverage.rows.sum():,} rows; "
              f"{len(lost)} of {len(coverage)} groups lost entirely ({lost.rows.sum():,} rows)", flush=True)
    started = time.perf_counter()
    train_iter = common.BatchIterator(
        guarded(lambda: common.training_stream(args.recipe, names, weights, args.stride, args.row_step)), names)
    valid_iter = common.BatchIterator(guarded(lambda: common.stream(common.VALIDATION, names, stride=args.valid_stride)), names)
    dtrain = xgb.QuantileDMatrix(train_iter, max_bin=params["max_bin"])
    dvalid = xgb.QuantileDMatrix(valid_iter, ref=dtrain, max_bin=params["max_bin"])
    matrix_seconds = time.perf_counter() - started
    print(f"Matrices: train {dtrain.num_row():,}, validation {dvalid.num_row():,} ({matrix_seconds:.0f}s)", flush=True)

    labels, groups = common.validation_labels_groups(names, args.valid_stride)
    if not np.array_equal(labels, dvalid.get_label().astype(np.uint8)):
        raise ValueError("Validation metadata is not aligned with the matrix")
    codes = pd.factorize(groups)[0].astype(np.uint16)

    state = dict(completed_rounds=0, best=None, best_round=0, significant=-1., stale=0, gpu_checked=False,
                 gpu_peak_mib=0, device=None)
    resume = output / "resume.json"
    if resume.exists():
        state = json.loads(resume.read_text(encoding="utf-8"))
        state["gpu_checked"] = False
        print(f"Resuming after round {state['completed_rounds']}", flush=True)
    state["started"] = time.perf_counter()
    callback = Selection(output, dvalid, labels, codes, state, args, baseline_gpu)
    remaining = args.max_rounds - state["completed_rounds"]
    if remaining > 0 and state["stale"] < args.patience:
        xgb.train(params, dtrain, num_boost_round=remaining, callbacks=[callback],
                  xgb_model=output / "last.ubj" if state["completed_rounds"] else None)
    if state["best"] is None:
        raise RuntimeError("No validation selection was recorded")
    training_seconds = time.perf_counter() - state["started"]

    best = xgb.Booster()
    best.load_model(output / "best.ubj")
    best.set_param({"device": "cuda"})
    scores = np.asarray(best.predict(dvalid, output_margin=True), dtype=np.float64)
    threshold = select_threshold(scores, labels, .01)
    if threshold != state["best"]["threshold"]:
        raise ValueError("Saved best model does not reproduce its validation threshold")
    table = source_metrics(labels, scores, groups, threshold)
    table.to_csv(output / "validation_by_dataset.csv", index=False)
    gain = pd.Series(best.get_score(importance_type="gain"), name="gain").rename_axis("feature").reset_index()
    gain.sort_values("gain", ascending=False).to_csv(output / "feature_importance.csv", index=False)

    result = dict(name=args.name, recipe=args.recipe, features=args.features, full_data=args.stride == 1 and args.row_step == 1,
                  train_rows=dtrain.num_row(), validation_rows=dvalid.num_row(), best_round=state["best_round"],
                  completed_rounds=state["completed_rounds"], threshold=threshold, best_validation=state["best"],
                  validation_pooled=table.iloc[0].to_dict(), device=state["device"],
                  gpu_peak_mib=state["gpu_peak_mib"], matrix_seconds=matrix_seconds,
                  training_seconds=training_seconds, test_or_unseen_read=False)
    write_json(output / "completed.json", result)
    print(json.dumps(result, indent=2, default=str), flush=True)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
