"""Inspect Parquet in batches, fit on training rows, reuse saved transforms."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn

from .pipeline import BASE_NUMERIC, CONTEXT_COLUMNS, NUMERIC, REQUIRED, StreamingPreprocessor, build_pipeline

BATCH_SIZE = 65536
PASSTHROUGH = [
    "timestamp", "src_ip", "src_port", "dst_ip", "dst_port", "label", "attack_category",
    "attack_technique", "source_dataset", "attack_family", "is_synthetic",
    "capture_id", "parent_capture_id", "scenario", "coverage_level", "requires_context",
    "training_eligible", "stage", "reference_dataset", "target_attack_family",
    "fwd_ip_bytes", "bwd_ip_bytes", "family_benign_reserved", *CONTEXT_COLUMNS,
]


def check_file(path, allow_empty=False):
    file = pq.ParquetFile(path)
    missing = set(REQUIRED) - set(file.schema_arrow.names)
    if missing:
        raise ValueError(f"Missing canonical columns: {sorted(missing)}")
    if not allow_empty and not file.metadata.num_rows:
        raise ValueError("Input Parquet is empty")
    return file


def profile(path, output):
    file = check_file(path)
    columns = file.schema_arrow.names
    counts = Counter()
    missing = defaultdict(Counter)
    labels = Counter()
    for index, batch in enumerate(file.iter_batches(batch_size=BATCH_SIZE)):
        df = batch.to_pandas()
        sources = (df["source_dataset"].astype("string").fillna("<unknown>")
                   if "source_dataset" in df else pd.Series("<unknown>", index=df.index))
        for source, group in df.groupby(sources, sort=False):
            counts[source] += len(group)
            missing[source].update(group.isna().sum().to_dict())
            if "label" in group:
                for label, count in group["label"].value_counts(dropna=False).items():
                    text = str(int(label)) if pd.notna(label) and label in (0, 1) else str(label) if pd.notna(label) else "unknown"
                    labels[(source, text)] += int(count)
        if index % 50 == 0:
            print(f"Profiled {sum(counts.values()):,} rows", flush=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for source, rows in counts.items():
        for column in columns:
            count = int(missing[source][column])
            records.append(dict(source_dataset=source, column=column, rows=rows,
                                missing=count, missing_pct=100 * count / rows))
    pd.DataFrame(records).to_csv(output / "missing_by_source.csv", index=False)
    total = sum(counts.values())
    pd.DataFrame([dict(column=column, rows=total,
                       missing=sum(missing[s][column] for s in counts),
                       missing_pct=100 * sum(missing[s][column] for s in counts) / total)
                  for column in columns]).to_csv(output / "missing_overall.csv", index=False)
    pd.DataFrame([dict(source_dataset=source, label=label, rows=count)
                  for (source, label), count in sorted(labels.items())],
                 columns=["source_dataset", "label", "rows"]).to_csv(output / "labels_by_source.csv", index=False)
    (output / "inspection.json").write_text(json.dumps({
        "input": str(Path(path).resolve()), "rows": total,
        "row_groups": file.num_row_groups,
        "schema": {field.name: str(field.type) for field in file.schema_arrow},
        "note": "Descriptive audit only. Make learned feature choices using training data only.",
    }, indent=2), encoding="utf-8")
    print(f"Reports: {output.resolve()}")


def fit(train, artifact, max_fit_rows, streaming=False, include_context=False):
    destination = Path(artifact)
    manifest = destination.with_suffix(".json")
    if destination.resolve() == manifest.resolve():
        raise ValueError("Artifact needs a non-.json extension, such as .joblib")
    if Path(train).resolve() in {destination.resolve(), manifest.resolve()}:
        raise ValueError("Artifact must differ from training input")
    if destination.exists() or destination.with_suffix(".json").exists():
        raise ValueError("Artifact or manifest exists; choose a new artifact path")
    file = check_file(train)
    numeric = NUMERIC + (list(CONTEXT_COLUMNS) if include_context else [])
    if include_context and not set(CONTEXT_COLUMNS).issubset(file.schema_arrow.names):
        raise ValueError("Context fitting requires matching context measurements on real training data")
    if not streaming and file.metadata.num_rows > max_fit_rows:
        raise ValueError(f"Training file has {file.metadata.num_rows:,} rows; memory guard is {max_fit_rows:,}. "
                         "Supply a documented representative training-only sample, or explicitly increase "
                         "--max-fit-rows after checking RAM. No automatic truncation is performed.")
    if "label" not in file.schema_arrow.names:
        raise ValueError("Training partition must include binary labels")
    def training_batches():
        rows = 0
        columns = REQUIRED + ["label"] + (list(CONTEXT_COLUMNS) if include_context else [])
        columns += [name for name in ("is_synthetic", "source_dataset") if name in file.schema_arrow.names]
        for batch in file.iter_batches(batch_size=BATCH_SIZE, columns=columns):
            frame = batch.to_pandas()
            labels = pd.to_numeric(frame["label"], errors="coerce")
            if not labels.isin([0, 1]).all():
                raise ValueError("Training partition contains unknown/invalid labels; Person 2 must retain these separately")
            if "source_dataset" in frame and frame["source_dataset"].astype("string").str.strip().str.lower().str.startswith("scapy/").any():
                raise ValueError("Scapy supplements must be transformed with the real-training artifact, never used to fit it")
            if "is_synthetic" in frame:
                real = frame["is_synthetic"].astype("string").str.strip().str.lower().isin(["false", "0", "0.0"])
                if not real.all():
                    raise ValueError("Fit requires original real training rows; is_synthetic must be false/0 for every row")
            rows += len(frame)
            yield frame
            if rows % (BATCH_SIZE * 50) == 0:
                print(f"Fitted {rows:,} training rows", flush=True)

    if streaming:
        pipeline = StreamingPreprocessor(include_context=include_context).fit_batches(training_batches())
        all_missing = [name for name, count in zip(numeric, pipeline.observed_counts_) if count == 0]
        training_rows = pipeline.training_rows_
    else:
        df = pd.concat(training_batches(), ignore_index=True)
        pipeline = build_pipeline(include_context=include_context).fit(df)
        engineered = pipeline.named_steps["features"].transform(df)
        all_missing = [name for name in numeric if engineered[name].isna().all()]
        training_rows = len(df)
    if include_context and "ctx_recent_connections" in all_missing:
        raise ValueError("Context fitting needs observed real-training context, not all-null placeholder columns")
    names = pipeline.get_feature_names_out().tolist()
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, destination)
    manifest.write_text(json.dumps({
        "training_input": str(Path(train).resolve()), "training_rows": training_rows,
        "imputation": "mean" if streaming else "median",
        "fit_mode": "full-training streaming" if streaming else "in-memory",
        "include_context": include_context,
        "real_rows_checked": "is_synthetic" in file.schema_arrow.names,
        "sklearn_version": sklearn.__version__, "pandas_version": pd.__version__,
        "numpy_version": np.__version__, "model_features": names,
        "all_missing_training_features": all_missing,
        "passthrough_columns": PASSTHROUGH,
        "excluded_from_model": [name for name in PASSTHROUGH if name not in BASE_NUMERIC
                                and name not in (CONTEXT_COLUMNS if include_context else ())],
        "policy": "Fit on original training rows only; transform all other partitions without refitting.",
    }, indent=2), encoding="utf-8")
    print(f"Saved {len(names)} model features to {destination}")


def transform(path, artifact, output):
    file = check_file(path, allow_empty=True)
    destination = Path(output)
    if destination.resolve() in {Path(path).resolve(), Path(artifact).resolve(), Path(artifact).with_suffix(".json").resolve()}:
        raise ValueError("Output must differ from input and artifact")
    if destination.exists():
        raise ValueError("Output exists; choose a new path")
    pipeline = joblib.load(artifact)
    names = pipeline.get_feature_names_out().tolist()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    if temporary.exists():
        raise ValueError(f"Temporary output already exists: {temporary}")
    schema = pa.schema([pa.field(name, pa.float64()) for name in names]
                       + [file.schema_arrow.field(name) for name in PASSTHROUGH if name in file.schema_arrow.names])
    rows = 0
    try:
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            for batch in file.iter_batches(batch_size=BATCH_SIZE):
                df = batch.to_pandas()
                values = pipeline.transform(df)
                if values.shape != (len(df), len(names)) or not np.isfinite(values).all():
                    raise ValueError("Transformation produced invalid feature shape or non-finite values")
                arrays = [pa.array(values[:, i]) for i in range(len(names))]
                arrays.extend(batch.column(name) for name in PASSTHROUGH if name in batch.schema.names)
                writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
                rows += len(df)
                if rows % (BATCH_SIZE * 50) == 0:
                    print(f"Transformed {rows:,} rows", flush=True)
        if rows != file.metadata.num_rows or pq.ParquetFile(temporary).metadata.num_rows != rows:
            raise ValueError("Transformed row count differs from input")
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Transformed {rows:,} rows: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("profile")
    audit.add_argument("--input", required=True)
    audit.add_argument("--output", required=True)
    fitting = sub.add_parser("fit", help="Use only Person 2's original training partition")
    fitting.add_argument("--train", required=True)
    fitting.add_argument("--artifact", required=True)
    fitting.add_argument("--max-fit-rows", type=int, default=500000)
    fitting.add_argument("--streaming", action="store_true", help="Fit means and scaling on all training rows in batches")
    fitting.add_argument("--include-context", action="store_true",
                         help="Include measured context columns; real train/evaluation inputs must supply them")
    applying = sub.add_parser("transform")
    applying.add_argument("--input", required=True)
    applying.add_argument("--artifact", required=True)
    applying.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        if args.command == "profile":
            profile(args.input, args.output)
        elif args.command == "fit":
            fit(args.train, args.artifact, args.max_fit_rows, args.streaming, args.include_context)
        else:
            transform(args.input, args.artifact, args.output)
    except (OSError, ValueError, pa.ArrowException) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
