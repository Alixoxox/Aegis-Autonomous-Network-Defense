"""Leave-one-dataset-out on train and validation only; test and unseen are never opened.

Each fold gives one dataset's training rows zero weight and boosts on the rest. The round and
thresholds come from the other datasets' validation rows; only then is the held-out dataset's
validation partition scored. LITNET-2020 (attacks only) and UNSW-CIC2024 (no validation rows)
stay in training and are never held out. Scapy rows stay in every fold.

One matrix serves all folds. Its histogram bin edges and the preprocessor therefore still saw
the held-out dataset, so this is less strict than a real unseen capture.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb

from model.neural import data
from model.neural.training import select_threshold, validation_statistics
from model.xgb_study import common
from model.xgb_study.train import FEATURE_SETS, MIN_RUNNING_GIB, MIN_START_GIB, gpu_used_mib, guarded, save_model, source_metrics, write_json

FOLDS = ["CIC-IDS2017", "CSE-CIC-IDS2018", "DAPT2020", "HIKARI-2021", "ToN-IoT", "UWF-Zeek"]
CODES = {name: code for code, name in enumerate(FOLDS + ["LITNET-2020", "UNSW-CIC2024", "Scapy"])}
FPR_BUDGETS = [.01, .005, .002, .001]
EVAL_EVERY = 10
TUNABLE = {"scale_pos_weight", "max_depth", "min_child_weight", "reg_lambda", "subsample", "colsample_bytree", "gamma"}


def report_ram(stage):
    print(f"RAM available at {stage}: {psutil.virtual_memory().available / 2**30:.2f} GiB", flush=True)


def training_sources(recipe, row_step):
    """Dataset code per training row, in the exact order common.training_stream yields them."""
    parts, cache = [], {}
    for key in recipe.split("+"):
        with pq.ParquetFile(common.TRAINING_FILES[key]) as file:
            for group in range(file.num_row_groups):
                for batch in file.iter_batches(batch_size=data.BATCH_SIZE, row_groups=[group],
                                               columns=["source_dataset"], use_threads=False):
                    if row_step > 1:
                        batch = batch.take(pa.array(np.arange(0, batch.num_rows, row_step)))
                    if key == "S":
                        parts.append(np.full(batch.num_rows, CODES["Scapy"], dtype=np.uint8))
                        continue
                    sources = batch.column("source_dataset").to_pandas().astype(str)
                    for source in sources.unique():
                        cache.setdefault(source, CODES[data.source_group(source)])
                    parts.append(sources.map(cache).to_numpy(dtype=np.uint8))
    return np.concatenate(parts)


def predictions_of(params, dtrain, dvalid):
    return xgb.train(params, dtrain, num_boost_round=5).predict(dvalid, output_margin=True)


def assert_excluded(params, dtrain, dvalid, weights, held):
    """Flipping a held-out row's label must change nothing if zero weight really removes it."""
    labels = dtrain.get_label()
    fold_weights = weights.copy()
    fold_weights[held] = 0
    dtrain.set_weight(fold_weights)
    before = predictions_of(params, dtrain, dvalid)
    flipped = labels.copy()
    flipped[held] = 1 - flipped[held]
    dtrain.set_label(flipped)
    after = predictions_of(params, dtrain, dvalid)
    dtrain.set_label(labels)
    if not np.array_equal(before, after):
        raise RuntimeError("Zero-weight rows still affected training")


def run_fold(params, rounds, dtrain, dvalid, weights, sources, labels, groups, fold):
    held_train, held_valid = sources == CODES[fold], groups == fold
    if not held_train.any() or not held_valid.any():
        raise ValueError(f"Fold {fold} has no rows to hold out")
    fold_weights = weights.copy()
    fold_weights[held_train] = 0
    dtrain.set_weight(fold_weights)
    inner_labels, inner_codes = labels[~held_valid], pd.factorize(groups[~held_valid])[0].astype(np.uint16)

    started, best, history = time.perf_counter(), None, []

    class Inner(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            nonlocal best
            done = model.num_boosted_rounds()
            if done % EVAL_EVERY == 0:
                scores = np.asarray(model.predict(dvalid, output_margin=True), dtype=np.float64)[~held_valid]
                result = validation_statistics(inner_labels, scores, inner_codes)
                history.append(dict(round=done, **result))
                key = (result["macro_f1"], result["macro_recall"], -result["validation_log_loss"])
                if best is None or key > best[0]:
                    best = (key, done)
            if psutil.virtual_memory().available < MIN_RUNNING_GIB * 2**30:
                raise MemoryError(f"Available RAM fell below {MIN_RUNNING_GIB} GiB at round {done}")
            return False

    booster = xgb.train(params, dtrain, num_boost_round=rounds, callbacks=[Inner()])
    device = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
    if not device.startswith("cuda"):
        raise RuntimeError(f"Training is not on the GPU: device={device}")
    scores = np.asarray(booster.predict(dvalid, output_margin=True, iteration_range=(0, best[1])), dtype=np.float64)

    operating = []
    for budget in FPR_BUDGETS:
        threshold = select_threshold(scores[~held_valid], inner_labels, budget)
        row = source_metrics(labels[held_valid], scores[held_valid], groups[held_valid], threshold).iloc[0].to_dict()
        row.update(budget=budget, threshold=threshold, group=fold)
        operating.append(row)
    return booster, dict(fold=fold, best_round=best[1], held_train_rows=int(held_train.sum()), device=device,
                         train_rows_used=int((fold_weights > 0).sum()), operating=operating, inner_history=history,
                         gpu_used_mib=gpu_used_mib(), seconds=time.perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", default="R+A+S", choices=["R", "R+A", "R+S", "R+A+S"])
    parser.add_argument("--features", default="all", choices=sorted(FEATURE_SETS))
    parser.add_argument("--configs", default='{"spw076":{"scale_pos_weight":0.76}}',
                        help="JSON object: config name to XGBoost parameter overrides")
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--row-step", type=int, default=2)
    parser.add_argument("--valid-stride", type=int, default=1, help="Above 1 is for smoke tests only")
    parser.add_argument("--tag", default="", help="Output folder suffix; use it for smoke tests")
    args = parser.parse_args()

    configs = json.loads(args.configs)
    for overrides in configs.values():
        if set(overrides) - TUNABLE:
            raise ValueError(f"Unsupported parameter: {set(overrides) - TUNABLE}")
    root = common.OUTPUT / "lodo" / f"{args.recipe.replace('+', '')}_{args.features}_step{args.row_step}{args.tag}"
    pending = [(name, fold) for name in configs for fold in FOLDS if not (root / name / f"{fold}.json").exists()]
    if not pending:
        print("All folds are already complete", flush=True)
        return
    if psutil.virtual_memory().available < MIN_START_GIB * 2**30:
        raise SystemExit(f"Available RAM is below {MIN_START_GIB} GiB; run not started")

    names = [n for n in common.model_features() if FEATURE_SETS[args.features](n)]
    weights_map, _ = common.training_weights()
    sources = training_sources(args.recipe, args.row_step)
    print(dict(zip(CODES, np.bincount(sources, minlength=len(CODES)).tolist())), flush=True)
    report_ram("start")
    started = time.perf_counter()
    baseline_gpu = gpu_used_mib()
    train_iter = common.BatchIterator(
        guarded(lambda: common.training_stream(args.recipe, names, weights_map, 1, args.row_step)), names)
    valid_iter = common.BatchIterator(guarded(lambda: common.stream(common.VALIDATION, names, stride=args.valid_stride)), names)
    dtrain = xgb.QuantileDMatrix(train_iter, max_bin=common.PARAMS["max_bin"])
    dvalid = xgb.QuantileDMatrix(valid_iter, ref=dtrain, max_bin=common.PARAMS["max_bin"])
    print(f"Matrices: train {dtrain.num_row():,}, validation {dvalid.num_row():,} ({time.perf_counter() - started:.0f}s)", flush=True)

    labels, groups = common.validation_labels_groups(names, args.valid_stride)
    if not np.array_equal(labels, dvalid.get_label().astype(np.uint8)):
        raise ValueError("Validation metadata is not aligned with the matrix")
    weights = dtrain.get_weight().copy()
    if len(sources) != dtrain.num_row() or len(weights) != dtrain.num_row():
        raise ValueError("Training sources are not aligned with the matrix")
    report_ram("matrices built")

    check = time.perf_counter()
    assert_excluded(common.PARAMS, dtrain, dvalid, weights, sources == CODES[FOLDS[0]])
    report_ram("exclusion check")
    used = gpu_used_mib()
    if used - baseline_gpu < 20:
        raise RuntimeError(f"Training is not on the GPU: used={used} MiB, before={baseline_gpu} MiB")
    print(f"Zero-weight exclusion and GPU verified ({time.perf_counter() - check:.0f}s, {used} MiB)", flush=True)

    for name, fold in pending:
        params = {**common.PARAMS, **configs[name]}
        booster, result = run_fold(params, args.rounds, dtrain, dvalid, weights, sources, labels, groups, fold)
        result.update(config=name, params=params, recipe=args.recipe, features=args.features, feature_names=names,
                      row_step=args.row_step, rounds=args.rounds, profile=common.PROFILE, seed=common.SEED,
                      test_or_unseen_read=False)
        output = root / name
        output.mkdir(parents=True, exist_ok=True)
        save_model(booster, output / f"{fold}.ubj")
        write_json(output / f"{fold}.json", result)
        at_one = result["operating"][0]
        print(f"{name} {fold}: round {result['best_round']} P={at_one['precision']} R={at_one['recall']} "
              f"F1={at_one['f1']} FPR={at_one['fpr']} AUROC={at_one['auroc']} ({result['seconds']:.0f}s)", flush=True)
        del booster
    dtrain.set_weight(weights)


if __name__ == "__main__":
    main()
