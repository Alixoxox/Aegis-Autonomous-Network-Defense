"""Shared inputs for the XGBoost study: legacy features, seed 42, no CPU fallback.

Only train and validation are readable through this module's training paths;
holdout scoring is a separate, explicit final step.
"""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb

from models.neural.pipeline.core import data

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).parent / "output"
_GENERAL = ROOT / "models/general/features"
FEATURES = _GENERAL if _GENERAL.exists() else ROOT / "data/preProcessing/outputs/general/features"
TRAINING_FILES = dict(R=FEATURES / "train.parquet", A=FEATURES / "train_augmented.parquet",
                      S=ROOT / "models/general_train/features.parquet")
VALIDATION = FEATURES / "validation.parquet"
PROFILE = "legacy"  # Existing 65-feature artifact; ToN counter repair and byte logs are not applied.
SEED = 42
PARAMS = dict(objective="binary:logistic", tree_method="hist", device="cuda", grow_policy="depthwise",
              max_depth=6, max_bin=128, eta=.05, min_child_weight=1, reg_lambda=1., reg_alpha=0., gamma=0.,
              subsample=1., colsample_bytree=1., base_score=.5, seed=SEED)


def model_features():
    return json.loads((FEATURES / "preprocessor.json").read_text(encoding="utf-8"))["model_features"]


def training_weights():
    """Reuse the repo's source/label/family weights; the census is cached after one full scan."""
    path = OUTPUT / "census.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        counts, seconds = {tuple(key): n for key, n in saved["counts"]}, saved["seconds"]
    else:
        started = time.perf_counter()
        counts = data._census(TRAINING_FILES["R"])
        seconds = time.perf_counter() - started
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(seconds=seconds, counts=[[list(k), n] for k, n in counts.items()])),
                        encoding="utf-8")
    weights, _, _ = data.training_weights(counts)
    return {tuple(json.loads(key)): weight for key, weight in weights.items()}, seconds


def stream(path, names, weights=None, unit_weight=False, stride=1, row_step=1):
    """Yield (values, labels, row weights) in stored order.

    stride skips whole row groups, which drops class-sorted families, so it is for smoke
    tests only. row_step keeps every Nth row inside each batch and retains every family.
    """
    groups = {}
    columns = names + ["label", "source_dataset", "attack_family"]
    with pq.ParquetFile(path) as file:
        for group in range(0, file.num_row_groups, stride):
            for batch in file.iter_batches(batch_size=data.BATCH_SIZE, row_groups=[group],
                                           columns=columns, use_threads=False):
                if row_step > 1:
                    batch = batch.take(pa.array(np.arange(0, batch.num_rows, row_step)))
                labels = batch.column("label").to_numpy(zero_copy_only=False).astype(np.uint8)
                if not np.isin(labels, [0, 1]).all():
                    raise ValueError("Unknown binary label")
                row_weights = None
                if unit_weight:
                    row_weights = np.ones(len(labels), dtype=np.float32)
                elif weights is not None:
                    frame = batch.select(["source_dataset", "attack_family"]).to_pandas()
                    sources = frame.source_dataset.astype(str)
                    for source in sources.unique():
                        groups.setdefault(source, data.source_group(source))
                    keys = zip(sources.map(groups), labels.tolist(), frame.attack_family.astype(str))
                    row_weights = np.fromiter((weights[key] for key in keys), dtype=np.float32, count=len(labels))
                yield data._values(batch, names), labels, row_weights


class BatchIterator(xgb.DataIter):
    """Replays the same batches; XGBoost reads them more than once while building its matrix."""

    def __init__(self, factory, names, cache_prefix=None):
        self.factory, self.names, self.stream, self.rows = factory, names, None, 0
        super().__init__(cache_prefix=None if cache_prefix is None else str(cache_prefix), release_data=True)

    def reset(self):
        self.stream, self.rows = iter(self.factory()), 0

    def next(self, input_data):
        try:
            x, y, w = next(self.stream)
        except StopIteration:
            return False
        self.rows += len(y)
        input_data(data=x, label=y, weight=w, feature_names=self.names)
        return True


def rechunk(batches, rows=1_000_000):
    """Merge small batches: each external-memory page is one batch, and tiny pages are costly."""
    parts, buffered = [], 0
    for part in batches:
        parts.append(part)
        buffered += len(part[1])
        if buffered >= rows:
            yield _merge(parts)
            parts, buffered = [], 0
    if parts:
        yield _merge(parts)


def _merge(parts):
    x = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    w = None if parts[0][2] is None else np.concatenate([p[2] for p in parts])
    return x, y, w


def training_stream(recipe, names, weights, stride=1, row_step=1):
    for key in recipe.split("+"):
        yield from stream(TRAINING_FILES[key], names, weights, unit_weight=key == "S", stride=stride, row_step=row_step)


def slice_coverage(recipe, stride=1, row_step=1):
    """Rows per source, label and family kept by a slice, against the whole file."""
    counts = {}
    columns = ["source_dataset", "label", "attack_family"]
    for key in recipe.split("+"):
        with pq.ParquetFile(TRAINING_FILES[key]) as file:
            for group in range(file.num_row_groups):
                for batch in file.iter_batches(batch_size=data.BATCH_SIZE, row_groups=[group],
                                               columns=columns, use_threads=False):
                    frame = batch.to_pandas()
                    kept = frame.iloc[::row_step] if group % stride == 0 else frame.iloc[:0]
                    for index, part in enumerate((frame, kept)):
                        tally = part.value_counts(dropna=False).rename("rows").reset_index()
                        for row in tally.itertuples(index=False):
                            # Scapy sources are synthetic, so they keep their own name, not a real dataset group.
                            source = "Scapy" if key == "S" else data.source_group(row.source_dataset)
                            entry = counts.setdefault((key, source, int(row.label), str(row.attack_family)), [0, 0])
                            entry[index] += int(row.rows)
    table = pd.DataFrame([dict(file=k[0], dataset=k[1], label=k[2], attack_family=k[3], rows=v[0], kept=v[1])
                          for k, v in counts.items()])
    table["kept_share"] = table.kept / table.rows
    return table.sort_values("kept_share")


def validation_labels_groups(names, stride=1):
    labels, sources = [], []
    columns = ["label", "source_dataset"]
    with pq.ParquetFile(VALIDATION) as file:
        for group in range(0, file.num_row_groups, stride):
            table = file.read_row_group(group, columns=columns)
            labels.append(table.column("label").to_numpy().astype(np.uint8))
            sources.append(pd.Series(table.column("source_dataset").to_pylist()).map(data.source_group).to_numpy())
    return np.concatenate(labels), np.concatenate(sources)
