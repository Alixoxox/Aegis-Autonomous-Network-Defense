"""Fail loudly unless XGBoost and PyTorch really allocate GPU memory.

Uses synthetic data only. There is deliberately no CPU fallback.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import xgboost as xgb

OUTPUT = Path(__file__).parent / "output/gpu_check.json"
MIN_GPU_MIB = 20


def gpu_used_mib():
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(text.strip().splitlines()[0])


class Peak(xgb.callback.TrainingCallback):
    def __init__(self):
        self.peak = 0

    def after_iteration(self, model, epoch, evals_log):
        self.peak = max(self.peak, gpu_used_mib())
        return False


def check_xgboost(baseline):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500_000, 65)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] * x[:, 2] > 0).astype(np.float32)
    peak = Peak()
    started = time.perf_counter()
    booster = xgb.train(dict(objective="binary:logistic", tree_method="hist", device="cuda", max_depth=6,
                             max_bin=128, eta=.05, seed=42), xgb.DMatrix(x, label=y), num_boost_round=20,
                        callbacks=[peak])
    seconds = time.perf_counter() - started
    device = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
    if not device.startswith("cuda") or peak.peak - baseline < MIN_GPU_MIB:
        raise RuntimeError(f"XGBoost did not use the GPU: device={device}, peak={peak.peak}, baseline={baseline}")
    return dict(device=device, seconds=seconds, gpu_used_peak_mib=peak.peak, gpu_used_baseline_mib=baseline)


def check_torch():
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    torch.manual_seed(42)
    device = torch.device("cuda")
    model = torch.nn.Sequential(torch.nn.Linear(65, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    x = torch.randn(4096, 65, device=device)
    y = (x[:, 0] > 0).float()
    for _ in range(5):
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x).squeeze(1), y)
        loss.backward()
        optimizer.step()
    if next(model.parameters()).device.type != "cuda" or not torch.isfinite(loss):
        raise RuntimeError("Torch step did not finish on CUDA")
    return dict(device=torch.cuda.get_device_name(0), allocated_mib=torch.cuda.memory_allocated() / 2**20,
                final_loss=float(loss))


def main():
    baseline = gpu_used_mib()
    result = dict(xgboost=check_xgboost(baseline), torch=check_torch(), xgboost_version=xgb.__version__,
                  torch_version=torch.__version__, python=sys.version.split()[0])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
