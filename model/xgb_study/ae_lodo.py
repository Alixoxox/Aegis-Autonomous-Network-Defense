"""Does an autoencoder unknown-flag help XGBoost on a dataset it never saw? Train and validation only.

Each fold trains the repo's autoencoder on benign real rows from the other datasets, on GPU. A row is
flagged when XGBoost or the autoencoder fires. The FPR budget is split between them on the other
datasets' validation rows, and only then is the held-out dataset's validation partition scored.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
import torch
import xgboost as xgb

from model.neural import data
from model.neural.inference import build_autoencoder
from model.neural.training import select_threshold
from model.xgb_study import common
from model.xgb_study.lodo import CODES, FOLDS
from model.xgb_study.train import FEATURE_SETS, source_metrics, write_json

SHARES = [1., .75, .5, .25, 0.]  # Part of the FPR budget given to XGBoost; the rest goes to the autoencoder.
EPOCHS, BATCH, LEARNING_RATE, BENIGN_ROW_STEP = 10, 4096, 1e-3, 8


def benign_rows(names):
    values, codes, cache = [], [], {}
    columns = names + ["label", "source_dataset"]
    with pq.ParquetFile(common.TRAINING_FILES["R"]) as file:
        for group in range(file.num_row_groups):
            for batch in file.iter_batches(batch_size=data.BATCH_SIZE, row_groups=[group], columns=columns, use_threads=False):
                batch = batch.take(pa.array(np.arange(0, batch.num_rows, BENIGN_ROW_STEP)))
                keep = batch.column("label").to_numpy(zero_copy_only=False) == 0
                if not keep.any():
                    continue
                batch = batch.filter(pa.array(keep))
                sources = batch.column("source_dataset").to_pandas().astype(str)
                for source in sources.unique():
                    cache.setdefault(source, CODES[data.source_group(source)])
                values.append(data._values(batch, names))
                codes.append(sources.map(cache).to_numpy(dtype=np.uint8))
    return np.concatenate(values), np.concatenate(codes)


def validation_rows(names):
    with pq.ParquetFile(common.VALIDATION) as file:
        values = np.empty((file.metadata.num_rows, len(names)), dtype=np.float32)
    cursor = 0
    for x, _, _ in common.stream(common.VALIDATION, names):
        values[cursor:cursor + len(x)] = x
        cursor += len(x)
    if cursor != len(values):
        raise ValueError("Validation row count changed")
    return values


def train_autoencoder(values, device):
    torch.manual_seed(common.SEED)
    generator = torch.Generator(device=device).manual_seed(common.SEED)
    model = build_autoencoder(values.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    rows = torch.from_numpy(values).to(device)
    losses = []
    model.train()
    for _ in range(EPOCHS):
        order, total = torch.randperm(len(rows), generator=generator, device=device), 0.
        for start in range(0, len(rows), BATCH):
            x = rows[order[start:start + BATCH]]
            loss = (model(x) - x).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(x)
        losses.append(total / len(rows))
    del rows
    return model.eval(), losses


def reconstruction_errors(model, values, device):
    errors = np.empty(len(values), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, len(values), 262144):
            x = torch.from_numpy(values[start:start + 262144]).to(device)
            errors[start:start + len(x)] = (model(x) - x).square().mean(1).double().cpu().numpy()
    return errors


def xgb_scores(path, names, values, best_round):
    booster = xgb.Booster()
    booster.load_model(path)
    booster.set_param({"device": "cuda"})
    scores = np.empty(len(values), dtype=np.float64)
    for start in range(0, len(values), 1_000_000):
        part = xgb.DMatrix(values[start:start + 1_000_000], feature_names=names)
        scores[start:start + part.num_row()] = booster.predict(part, output_margin=True, iteration_range=(0, best_round))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="RAS_no_missing_step2")
    parser.add_argument("--config", default="col05")
    parser.add_argument("--features", default="no_missing", choices=sorted(FEATURE_SETS))
    parser.add_argument("--budget", type=float, default=.01)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("torch CUDA is not available; not falling back to CPU")
    device = torch.device("cuda")

    names = [n for n in common.model_features() if FEATURE_SETS[args.features](n)]
    source = common.OUTPUT / "lodo" / args.run / args.config
    output = common.OUTPUT / "lodo_ae" / f"{args.run}_{args.config}"
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    train_values, train_codes = benign_rows(names)
    valid_values = validation_rows(names)
    labels, groups = common.validation_labels_groups(names)
    print(f"Benign rows {len(train_values):,}, validation {len(valid_values):,} ({time.perf_counter() - started:.0f}s)", flush=True)

    for fold in FOLDS:
        path = output / f"{fold}.json"
        if path.exists():
            continue
        began = time.perf_counter()
        saved = json.loads((source / f"{fold}.json").read_text(encoding="utf-8"))
        if saved["feature_names"] != names:
            raise ValueError("Saved fold used different features")
        held = groups == fold
        scores = xgb_scores(source / f"{fold}.ubj", names, valid_values, saved["best_round"])
        if select_threshold(scores[~held], labels[~held], .01) != saved["operating"][0]["threshold"]:
            raise ValueError("Saved fold model does not reproduce its threshold")
        kept = train_codes != CODES[fold]
        model, losses = train_autoencoder(train_values[kept], device)
        memory = torch.cuda.max_memory_allocated() / 2**20
        if next(model.parameters()).device.type != "cuda" or memory < 1:
            raise RuntimeError("Autoencoder did not train on the GPU")
        errors = reconstruction_errors(model, valid_values, device)
        torch.save(model.state_dict(), output / f"{fold}.pt")

        rows = []
        for share in SHARES:
            xgb_budget, ae_budget = args.budget * share, args.budget * (1 - share)
            flagged = np.zeros(len(labels), dtype=bool)
            if xgb_budget:
                flagged |= scores >= select_threshold(scores[~held], labels[~held], xgb_budget)
            if ae_budget:
                flagged |= errors >= select_threshold(errors[~held], labels[~held], ae_budget)
            inner_benign = ~held & (labels == 0)
            row = source_metrics(labels[held], flagged[held].astype(np.float64), groups[held], .5).iloc[0].to_dict()
            row.update(xgb_share=share, inner_fpr=float(flagged[inner_benign].mean()), group=fold)
            rows.append({k: v for k, v in row.items() if k != "auroc"})
        result = dict(fold=fold, run=args.run, config=args.config, budget=args.budget, operating=rows,
                      xgb_auroc=float(roc_auc_score(labels[held], scores[held])),
                      ae_auroc=float(roc_auc_score(labels[held], errors[held])),
                      ae_benign_rows=int(kept.sum()), ae_losses=losses, ae_epochs=EPOCHS, ae_batch=BATCH,
                      ae_learning_rate=LEARNING_RATE, ae_row_step=BENIGN_ROW_STEP, device=torch.cuda.get_device_name(0),
                      gpu_peak_allocated_mib=memory, seed=common.SEED, profile=common.PROFILE,
                      test_or_unseen_read=False, seconds=time.perf_counter() - began)
        write_json(path, result)
        print(f"{fold}: XGB AUROC {result['xgb_auroc']:.4f}, AE AUROC {result['ae_auroc']:.4f}, loss {losses[-1]:.4f} "
              f"({result['seconds']:.0f}s, {memory:.0f} MiB)", flush=True)
        del model

    table = []
    for fold in FOLDS:
        saved = json.loads((output / f"{fold}.json").read_text(encoding="utf-8"))
        table += [dict(fold=fold, xgb_auroc=saved["xgb_auroc"], ae_auroc=saved["ae_auroc"], **row) for row in saved["operating"]]
    table = pd.DataFrame(table)
    table.to_csv(output / "folds.csv", index=False)
    summary = table.groupby("xgb_share").agg(mean_f1=("f1", "mean"), mean_recall=("recall", "mean"), mean_precision=("precision", "mean"),
                                             mean_fpr=("fpr", "mean"), max_fpr=("fpr", "max"), mean_inner_fpr=("inner_fpr", "mean"),
                                             mean_xgb_auroc=("xgb_auroc", "mean"), mean_ae_auroc=("ae_auroc", "mean")).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(summary.round(4).to_string(index=False))
    print(table[["fold", "xgb_share", "precision", "recall", "f1", "fpr", "inner_fpr", "xgb_auroc", "ae_auroc"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
