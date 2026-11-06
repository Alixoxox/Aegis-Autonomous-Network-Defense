"""Timing and memory pilot on a slice of R+A+S. Metrics are not results.

Reads train and validation only. Stops rather than falling back to CPU.
"""
import argparse
import gc
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
import psutil
import xgboost as xgb

from model.xgb_study import common


def gpu_used_mib():
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(text.strip().splitlines()[0])


class Meter(xgb.callback.TrainingCallback):
    def __init__(self, process, valid):
        self.process, self.valid = process, valid
        self.gpu_peak, self.ram_peak, self.minimum_available, self.round_seconds = 0, 0, 2**63, []
        self.predict_seconds, self.last = [], None

    def sample(self):
        self.gpu_peak = max(self.gpu_peak, gpu_used_mib())
        self.ram_peak = max(self.ram_peak, self.process.memory_info().rss)
        self.minimum_available = min(self.minimum_available, psutil.virtual_memory().available)

    def before_training(self, model):
        self.last = time.perf_counter()
        return model

    def after_iteration(self, model, epoch, evals_log):
        self.round_seconds.append(time.perf_counter() - self.last)
        started = time.perf_counter()
        model.predict(self.valid, output_margin=True)
        self.predict_seconds.append(time.perf_counter() - started)
        self.sample()
        self.last = time.perf_counter()
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=10, help="Use every Nth row group")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--min-available-gib", type=float, default=3.)
    parser.add_argument("--external", action="store_true", help="Use a disk-backed external-memory matrix")
    args = parser.parse_args()

    process = psutil.Process()
    if psutil.virtual_memory().available < args.min_available_gib * 2**30:
        raise SystemExit(f"Available RAM is below {args.min_available_gib} GiB; pilot not started")
    baseline_gpu = gpu_used_mib()
    names = common.model_features()
    weights, census_seconds = common.training_weights()
    print(f"Census ready ({census_seconds:.0f}s)", flush=True)

    train_batches = lambda: common.training_stream("R+A+S", names, weights, args.stride)
    valid_batches = lambda: common.stream(common.VALIDATION, names, stride=args.stride)
    max_bin = common.PARAMS["max_bin"]
    cache = None
    if args.external:
        (common.OUTPUT / "cache").mkdir(parents=True, exist_ok=True)
        cache = Path(tempfile.mkdtemp(prefix="pilot-", dir=common.OUTPUT / "cache"))
        train_iter = common.BatchIterator(lambda: common.rechunk(train_batches()), names, cache / "train")
        valid_iter = common.BatchIterator(lambda: common.rechunk(valid_batches()), names, cache / "valid")
        matrix = xgb.ExtMemQuantileDMatrix
    else:
        train_iter = common.BatchIterator(train_batches, names)
        valid_iter = common.BatchIterator(valid_batches, names)
        matrix = xgb.QuantileDMatrix
    started = time.perf_counter()
    dtrain = matrix(train_iter, max_bin=max_bin)
    train_seconds = time.perf_counter() - started
    started = time.perf_counter()
    dvalid = matrix(valid_iter, ref=dtrain, max_bin=max_bin)
    valid_seconds = time.perf_counter() - started
    print(f"Matrices: train {dtrain.num_row():,} rows {train_seconds:.0f}s, "
          f"validation {dvalid.num_row():,} rows {valid_seconds:.0f}s", flush=True)

    meter = Meter(process, dvalid)
    meter.sample()
    booster = xgb.train(common.PARAMS, dtrain, num_boost_round=args.rounds, callbacks=[meter])
    device = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
    if not device.startswith("cuda") or meter.gpu_peak - baseline_gpu < 20:
        raise RuntimeError(f"Training did not use the GPU: device={device}, peak={meter.gpu_peak}")

    # The first round includes moving the matrix to the GPU, so it is reported separately.
    later_rounds = float(np.median(meter.round_seconds[1:]))
    nodes = booster.trees_to_dataframe().groupby("Tree").size()
    result = dict(
        note="Timing and memory only; rows are a slice, so this says nothing about detection quality.",
        recipe="R+A+S", profile=common.PROFILE, seed=common.SEED, params=common.PARAMS, stride=args.stride,
        device=device, rounds=args.rounds, train_rows=dtrain.num_row(), validation_rows=dvalid.num_row(),
        census_seconds=census_seconds, train_matrix_seconds=train_seconds, validation_matrix_seconds=valid_seconds,
        first_round_seconds=meter.round_seconds[0], median_round_seconds=later_rounds,
        round_seconds=meter.round_seconds, median_nodes_per_tree=float(nodes.median()),
        median_validation_predict_seconds=float(np.median(meter.predict_seconds)),
        gpu_baseline_mib=baseline_gpu, gpu_peak_mib=meter.gpu_peak, ram_peak_gib=meter.ram_peak / 2**30,
        process_peak_gib=getattr(process.memory_info(), "peak_wset", 0) / 2**30,
        minimum_available_ram_gib=meter.minimum_available / 2**30, external_memory=args.external,
        disk_cache_gib=sum(f.stat().st_size for f in cache.iterdir()) / 2**30 if cache else 0)
    mode = "external_" if args.external else ""
    path = common.OUTPUT / f"pilot_{mode}stride{args.stride}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "params"}, indent=2), flush=True)
    if cache:
        # Release mapped pages first: Windows cannot delete files that are still mapped.
        del booster, dtrain, dvalid, meter, train_iter, valid_iter
        gc.collect()
        shutil.rmtree(cache, ignore_errors=True)
        print(f"Cache left on disk: {cache.exists()}", flush=True)


if __name__ == "__main__":
    main()
