"""MLP comparison on torch CUDA with the repo's classifier; train and validation only.

Same selection rule as XGBoost. It trains on every 4th row because all rows sit in RAM and on the GPU.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from model.neural.inference import build_classifier
from model.neural.training import select_threshold, validation_statistics
from model.xgb_study import common
from model.xgb_study.ae_lodo import validation_rows
from model.xgb_study.train import FEATURE_SETS, source_metrics, write_json

EVAL_BATCH = 262144


def scores_of(model, values, device):
    model.eval()
    scores = np.empty(len(values), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, len(values), EVAL_BATCH):
            x = torch.from_numpy(values[start:start + EVAL_BATCH]).to(device)
            scores[start:start + len(x)] = model(x).flatten().double().cpu().numpy()
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="mlp_rAS_no_missing")
    parser.add_argument("--recipe", default="R+A+S")
    parser.add_argument("--features", default="no_missing", choices=sorted(FEATURE_SETS))
    parser.add_argument("--row-step", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--scale-pos-weight", type=float, default=.76)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("torch CUDA is not available; not falling back to CPU")
    device = torch.device("cuda")
    output = common.OUTPUT / "runs" / args.name
    if (output / "completed.json").exists():
        raise SystemExit(f"Run {args.name} already completed; choose a new name")
    output.mkdir(parents=True, exist_ok=True)

    names = [n for n in common.model_features() if FEATURE_SETS[args.features](n)]
    write_json(output / "run.json", dict(settings=vars(args), features=names, seed=common.SEED, profile=common.PROFILE,
                                         backend="mlp", test_or_unseen_read=False,
                                         full_data=args.row_step == 1))
    started = time.perf_counter()
    weights_map, _ = common.training_weights()
    parts = list(common.training_stream(args.recipe, names, weights_map, 1, args.row_step))
    x_train = torch.from_numpy(np.concatenate([p[0] for p in parts]))
    y_train = torch.from_numpy(np.concatenate([p[1] for p in parts]).astype(np.float32))
    w_train = torch.from_numpy(np.concatenate([p[2] for p in parts]))
    del parts
    x_train, y_train, w_train = x_train.to(device), y_train.to(device), w_train.to(device)
    valid = validation_rows(names)
    labels, groups = common.validation_labels_groups(names)
    codes = pd.factorize(groups)[0].astype(np.uint16)
    print(f"Train {len(y_train):,}, validation {len(valid):,} ({time.perf_counter() - started:.0f}s)", flush=True)

    torch.manual_seed(common.SEED)
    generator = torch.Generator(device=device).manual_seed(common.SEED)
    model = build_classifier(len(names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_of = torch.nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(args.scale_pos_weight, device=device))
    best, history = None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order, total, began = torch.randperm(len(y_train), generator=generator, device=device), 0., time.perf_counter()
        for start in range(0, len(y_train), args.batch):
            index = order[start:start + args.batch]
            loss = (loss_of(model(x_train[index]).flatten(), y_train[index]) * w_train[index]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(index)
        result = validation_statistics(labels, scores_of(model, valid, device), codes)
        record = dict(epoch=epoch, train_loss=total / len(y_train), seconds=time.perf_counter() - began, **result)
        history.append(record)
        print(json.dumps(record), flush=True)
        key = (result["macro_f1"], result["macro_recall"], -result["validation_log_loss"])
        if best is None or key > best[0]:
            best = (key, epoch, result)
            torch.save(model.state_dict(), output / "best.pt")
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)

    model.load_state_dict(torch.load(output / "best.pt", weights_only=True))
    scores = scores_of(model, valid, device)
    threshold = select_threshold(scores, labels, .01)
    if threshold != best[2]["threshold"]:
        raise ValueError("Saved best model does not reproduce its validation threshold")
    table = source_metrics(labels, scores, groups, threshold)
    table.to_csv(output / "validation_by_dataset.csv", index=False)
    done = dict(name=args.name, backend="mlp", recipe=args.recipe, features=args.features, train_rows=int(len(y_train)),
                best_round=best[1], threshold=threshold, best_validation=best[2], validation_pooled=table.iloc[0].to_dict(),
                device=torch.cuda.get_device_name(0), gpu_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                training_seconds=time.perf_counter() - started, full_data=args.row_step == 1, test_or_unseen_read=False)
    write_json(output / "completed.json", done)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
