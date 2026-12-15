"""Transform canonical supplement rows into the frozen 66-feature contract.

The existing training pipeline streams feature parquets, not canonical rows.
This module applies the frozen v5 preprocessor once, writes feature parquets
that exactly match the real training schema, and can build concatenated
XGBoost experiment directories without copying unchanged splits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "data_repair_v5"
FEATURES = DATA / "features"
PREPROCESSOR = DATA / "preprocessor.joblib"
PREPROCESSOR_JSON = DATA / "preprocessor.json"
REAL_TRAIN = FEATURES / "train.parquet"
SPLITS = ("selection", "calibration", "test", "diagnostic", "external_test")
BATCH = 262_144


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def real_schema() -> pa.Schema:
    with pq.ParquetFile(REAL_TRAIN) as file:
        return file.schema_arrow


def model_features() -> list[str]:
    return list(json.loads(PREPROCESSOR_JSON.read_text(encoding="utf-8"))["model_features"])


def transform_canonical(input_path: Path, output_path: Path, preprocessor_path: Path = PREPROCESSOR,
                        batch_size: int = BATCH) -> dict:
    """Apply the frozen preprocessor and write a real-schema feature parquet."""
    input_path, output_path = Path(input_path), Path(output_path)
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if output_path.exists():
        raise ValueError(f"Refusing to overwrite {output_path}")
    pipeline = joblib.load(preprocessor_path)
    names = list(pipeline.get_feature_names_out())
    expected = model_features()
    if names != expected:
        raise ValueError("Preprocessor feature order differs from the frozen manifest")
    schema = real_schema()
    if schema.names[:len(names)] != names:
        raise ValueError("Real training schema does not start with the frozen feature order")
    metadata = [name for name in ("label", "source_dataset", "attack_family", "attack_category", "timestamp")
                if name in schema.names]
    if set(metadata) - set(schema.names):
        raise ValueError("Real schema lacks required metadata columns")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    rows = 0
    writer = None
    sources, labels, families = {}, {}, {}
    try:
        with pq.ParquetFile(input_path) as file:
            missing = {"protocol", "label", "source_dataset", "attack_family"} - set(file.schema_arrow.names)
            if missing:
                raise ValueError(f"Canonical supplement lacks columns: {sorted(missing)}")
            for batch in file.iter_batches(batch_size=batch_size):
                frame = batch.to_pandas()
                values = pipeline.transform(frame)
                if values.shape != (len(frame), len(names)):
                    raise ValueError("Preprocessor produced an unexpected shape")
                columns = {name: pa.array(values[:, i], type=pa.float64()) for i, name in enumerate(names)}
                for name in metadata:
                    if name == "label":
                        columns[name] = pa.array(frame["label"].to_numpy(), type=pa.uint8())
                    elif name in frame:
                        columns[name] = pa.array(frame[name].astype("string").fillna(""), type=pa.string())
                    else:
                        columns[name] = pa.array([""] * len(frame), type=pa.string())
                table = pa.Table.from_pydict(columns, schema=schema)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, schema, compression="zstd")
                writer.write_table(table)
                rows += len(frame)
                for key, n in frame["source_dataset"].astype(str).value_counts().items():
                    sources[key] = sources.get(key, 0) + int(n)
                for key, n in frame["label"].astype(int).value_counts().items():
                    labels[str(key)] = labels.get(str(key), 0) + int(n)
                for key, n in frame["attack_family"].astype(str).value_counts().items():
                    families[key] = families.get(key, 0) + int(n)
        if writer is None:
            raise ValueError("Canonical supplement is empty")
        writer.close(); writer = None
        temporary.replace(output_path)
    except BaseException:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
        raise
    report = dict(input=str(input_path.resolve()), output=str(output_path.resolve()), rows=rows,
                  sha256=sha256(output_path), labels=labels, sources=sources, families=families,
                  model_features=len(names), preprocessor_sha256=sha256(preprocessor_path))
    output_path.with_suffix(".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def concat_train(real_train: Path, supplements: list[Path], output_path: Path,
                 batch_size: int = BATCH) -> dict:
    """Write real train followed by supplement rows under the exact real schema."""
    output_path = Path(output_path)
    if output_path.exists():
        raise ValueError(f"Refusing to overwrite {output_path}")
    schema = real_schema()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    rows = 0
    writer = None
    try:
        writer = pq.ParquetWriter(temporary, schema, compression="zstd")
        for path in [Path(real_train), *map(Path, supplements)]:
            with pq.ParquetFile(path) as file:
                if file.schema_arrow.names != schema.names:
                    raise ValueError(f"Schema mismatch in {path}")
                if not file.schema_arrow.equals(schema, check_metadata=False):
                    raise ValueError(f"Type mismatch in {path}")
                for batch in file.iter_batches(batch_size=batch_size):
                    if batch.schema.names != schema.names:
                        batch = pa.RecordBatch.from_arrays(
                            [batch.column(name) for name in schema.names], schema=schema)
                    writer.write_batch(batch)
                    rows += batch.num_rows
        writer.close(); writer = None
        temporary.replace(output_path)
    except BaseException:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
        raise
    return dict(output=str(output_path.resolve()), rows=rows, sha256=sha256(output_path),
                inputs=[str(Path(p).resolve()) for p in [real_train, *supplements]])


def link_splits(destination: Path, source: Path = FEATURES) -> dict:
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    linked = {}
    for split in SPLITS:
        target = destination / f"{split}.parquet"
        origin = Path(source) / f"{split}.parquet"
        if target.exists():
            linked[split] = str(target)
            continue
        try:
            os.link(origin, target)
        except OSError:
            import shutil
            shutil.copy2(origin, target)
        linked[split] = str(target)
    return linked


def build_xgboost_variant(variant: str, supplements: dict[str, Path], output_root: Path = REPO / "data" / "variants") -> dict:
    experiment_dir = Path(output_root) / f"xgboost_{variant}"
    feature_dir = experiment_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    for artifact in ("preprocessor.joblib", "preprocessor.json"):
        target = experiment_dir / artifact
        if not target.exists():
            shutil.copy2(DATA / artifact, target)
    parts = {"raw": [], "raw+aug": ["A"], "raw+scapy": ["S"], "raw+scapy+aug": ["A", "S"]}
    if variant not in parts:
        raise ValueError(f"Unknown variant: {variant}")
    train_path = feature_dir / "train.parquet"
    if not train_path.exists():
        selected = [Path(supplements[key]) for key in parts[variant]]
        concat_train(REAL_TRAIN, selected, train_path)
    link_splits(feature_dir)
    manifest = dict(variant=variant, feature_dir=str(feature_dir.resolve()),
                    train_rows=pq.ParquetFile(train_path).metadata.num_rows,
                    supplements=[str(Path(supplements[key]).resolve()) for key in parts[variant]],
                    splits=link_splits(feature_dir))
    (Path(output_root) / f"xgboost_{variant}" / "variant.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    transform = sub.add_parser("transform")
    transform.add_argument("--input", type=Path, required=True)
    transform.add_argument("--output", type=Path, required=True)
    transform.add_argument("--preprocessor", type=Path, default=PREPROCESSOR)
    build = sub.add_parser("build-xgb")
    build.add_argument("--variant", required=True, choices=("raw", "raw+aug", "raw+scapy", "raw+scapy+aug"))
    build.add_argument("--aug", type=Path, default=REPO / "data" / "variants" / "supplements" / "augmented_features.parquet")
    build.add_argument("--scapy", type=Path, default=REPO / "data" / "variants" / "supplements" / "scapy_features.parquet")
    args = parser.parse_args()
    if args.command == "transform":
        report = transform_canonical(args.input, args.output, args.preprocessor)
        print(json.dumps({k: v for k, v in report.items() if k not in ("sources", "families")}, indent=2))
    else:
        report = build_xgboost_variant(args.variant, {"A": args.aug, "S": args.scapy})
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
