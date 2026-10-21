"""Uncapped real training pool with fixed capture holdouts and four experiments.

Existing numbered stages dispatch here only when an explicit --profile is supplied.
All large reads are bounded; closed batch directories are restart checkpoints.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from config import CLEANING_OUTPUT_DIR, REPO_ROOT
from .labels import family
from .schema import CANONICAL_COLUMNS

BATCH_SIZE, SEED = 65536, 42
OUTPUT = REPO_ROOT / "data/preProcessing/outputs/general-full"
NEW_INPUTS = ("DAPT2020", "HIKARI-2021", "ToN-IoT", "LITNET-2020")
DATASETS = ("dapt2020", "hikari2021", "ton_iot", "litnet_2020")
COUNTS = {"fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes",
          "syn_flag", "ack_flag", "rst_flag", "fin_flag", "psh_flag"}
TEXT = {"timestamp", "src_ip", "dst_ip", "protocol", "attack_category", "attack_technique", "source_dataset"}
SCHEMA = pa.schema([(name, pa.string() if name in TEXT else pa.uint64() if name in COUNTS
                     else pa.uint16() if name in {"src_port", "dst_port"}
                     else pa.uint8() if name == "label" else pa.float64()) for name in CANONICAL_COLUMNS]
    + [("attack_family", pa.string()), ("dataset_family", pa.string()), ("data_origin", pa.string()),
       ("is_synthetic", pa.bool_()), ("input_row", pa.uint64())])


def inputs():
    return [CLEANING_OUTPUT_DIR / "cleaned.parquet"] + [
        CLEANING_OUTPUT_DIR.parent / "cleaning-new" / name / f"{name}.parquet" for name in NEW_INPUTS]


def initialize(output):
    signature = dict(profile="general-full", seed=SEED, selection="all_real_training_rows", batch_size=BATCH_SIZE,
        inputs=[dict(path=str(path.resolve()), size=path.stat().st_size, mtime=path.stat().st_mtime_ns,
                     rows=pq.ParquetFile(path).metadata.num_rows) for path in inputs()])
    code = [Path(__file__), Path(__file__).with_name("labels.py"),
            REPO_ROOT / "data/scapy/utils/generation.py", REPO_ROOT / "data/scapy/utils/flows.py",
            REPO_ROOT / "data/preProcessing/feature_engineering/cli.py",
            REPO_ROOT / "data/preProcessing/feature_engineering/pipeline.py"]
    signature["code_sha256"] = hashlib.sha256(b"".join(path.read_bytes() for path in code)).hexdigest()
    encoded = json.dumps(signature, sort_keys=True, indent=2) + "\n"
    destination = output / "run.json"
    if destination.exists():
        if destination.read_text(encoding="utf-8") != encoded:
            raise ValueError("Inputs or code changed: choose a fresh --output-dir to preserve previous results")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output directory is not an existing compatible run or an empty directory")
        output.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(destination)


def route(source, input_index):
    if input_index:
        return DATASETS[input_index - 1], "train"
    source = source.replace("\\", "/").casefold()
    if source.startswith("cic-2017/"):
        return "cic2017", "test"
    if source.startswith("cic-2018/"):
        train = "20-02-2018" in source or "01-03-2018" in source
        return "cic2018", "train" if train else "validation"
    if "cic-version-update-2024" in source or "cicflowmeter_out" in source:
        return "unsw_cic2024", "test"
    if source.startswith("uwf-zeekdata/"):
        return "uwf", "test"
    raise ValueError(f"Unexpected source in base master: {source!r}")


def plan(output):
    destination = output / "pool_counts.csv"
    if destination.exists() and (output / "training_counts.csv").exists() and (output / "family_shortages.csv").exists():
        return pd.read_csv(destination, keep_default_na=False)
    counts = Counter()
    for input_index, path in enumerate(inputs()):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE,
                columns=["source_dataset", "label", "attack_category"], use_threads=False):
            table = pa.Table.from_batches([batch])
            table = table.set_column(0, "source_dataset", pc.cast(table["source_dataset"], pa.string()))
            table = table.set_column(2, "attack_category", pc.cast(table["attack_category"], pa.string()))
            for item in table.group_by(table.column_names, use_threads=False).aggregate(
                    [("source_dataset", "count")]).to_pylist():
                source, label = item["source_dataset"], item["label"]
                if source is None or label not in (0, 1, None):
                    raise ValueError("Missing source or invalid binary label")
                dataset, split = route(source, input_index)
                fam = "benign" if label == 0 else "unknown" if label is None else family(item["attack_category"])
                counts[(dataset, source, "unknown" if label is None else split,
                        -1 if label is None else label, fam)] += item["source_dataset_count"]
        print(f"Profiled {path.name}: {pq.ParquetFile(path).metadata.num_rows:,} rows", flush=True)
    frame = pd.DataFrame([dict(dataset_family=d, source_dataset=s, split=sp, label=l, attack_family=f, rows=n)
                          for (d, s, sp, l, f), n in sorted(counts.items())])
    expected = sum(pq.ParquetFile(path).metadata.num_rows for path in inputs())
    if int(frame.rows.sum()) != expected:
        raise ValueError("Profile did not account for all input rows")
    train = frame[frame.split.eq("train")]
    train.groupby(["dataset_family", "label", "attack_family"], as_index=False).rows.sum().to_csv(
        output / "training_counts.csv", index=False)
    shortages = train[train.label.eq(1)].groupby("attack_family", as_index=False).rows.sum()
    shortages = shortages[shortages.rows.lt(5000)].copy()
    shortages["scapy_scenario"] = shortages.attack_family.map({"dapt2020_data_exfiltration": "exfiltration"}).fillna("unsupported")
    shortages.to_csv(output / "family_shortages.csv", index=False)
    frame.groupby(["split", "label"], as_index=False).rows.sum().to_csv(output / "pool_split_counts.csv", index=False)
    # Publish the profile last, after its dependent reports have been closed.
    frame.to_csv(destination, index=False)
    print("Full real pool:\n" + frame.groupby(["split", "label"]).rows.sum().to_string(), flush=True)
    print("Training shortages:\n" + shortages.to_string(index=False), flush=True)
    return frame


def annotate(table, meta, origin="real"):
    table = table.select(CANONICAL_COLUMNS).cast(pa.schema(list(SCHEMA)[:32])).replace_schema_metadata(None)
    for name in SCHEMA.names[32:]:
        values = meta[name] if name in meta else ([origin] * len(table) if name == "data_origin"
            else [origin != "real"] * len(table) if name == "is_synthetic" else [None] * len(table))
        table = table.append_column(name, pa.array(values, type=SCHEMA.field(name).type))
    return table


def write_split_reports(output, frame):
    counts = frame.groupby(["split", "label"], as_index=False).rows.sum()
    counts["split"] = counts["split"].replace({"train": "real_train"})
    counts.to_csv(output / "split_counts.csv", index=False)
    lines = ["# Uncapped real-data split", "", "Every eligible real row is retained. No class quotas or downsampling.",
             "", "| Partition | Rows | Benign | Attack | Unknown |", "| --- | ---: | ---: | ---: | ---: |"]
    for name in ("real_train", "validation", "test", "unknown"):
        by_label = counts[counts.split.eq(name)].set_index("label").rows.to_dict()
        total = sum(by_label.values())
        if pq.ParquetFile(output / f"{name}.parquet").metadata.num_rows != total:
            raise ValueError(f"Published split count differs: {name}")
        lines.append(f"| {name} | {total:,} | {by_label.get(0, 0):,} | {by_label.get(1, 0):,} | {by_label.get(-1, 0):,} |")
    lines += ["", "Original cleaned datasets and original Scapy outputs are unchanged.",
              "Scapy, augmentation, feature fitting/transformation and model training are deferred.",
              "Whole-network test holdouts and CIC2018 capture assignments are unchanged.",
              "Family/source metadata is attached while writing, without fitting any feature transformations.", ""]
    (output / "split_summary.md").write_text("\n".join(lines), encoding="utf-8")


def split(output):
    frame = plan(output)
    targets = dict(real_train=int(frame[frame.split.eq("train")].rows.sum()), **{
        name: int(frame[frame.split.eq(name)].rows.sum()) for name in ("validation", "test", "unknown")})
    if all((output / f"{name}.parquet").exists() and
           pq.ParquetFile(output / f"{name}.parquet").metadata.num_rows == rows for name, rows in targets.items()):
        write_split_reports(output, frame)
        print("Reusing completed real partitions", flush=True)
        return
    written = Counter()
    for input_index, path in enumerate(inputs()):
        row_offset = 0
        for index, batch in enumerate(pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE, use_threads=False)):
            table = pa.Table.from_batches([batch])
            source = table["source_dataset"].to_pandas().astype("string")
            labels = table["label"].to_pandas().astype("Int16").fillna(-1).astype(int)
            categories = table["attack_category"].to_pandas().astype("string")
            routing = {s: route(s, input_index) for s in source.unique()}
            meta = pd.DataFrame(dict(dataset_family=source.map({s: item[0] for s, item in routing.items()}),
                split=source.map({s: item[1] for s, item in routing.items()}), label=labels,
                attack_family=categories.map({c: family(c) for c in categories.dropna().unique()}).fillna("unmapped")))
            meta.loc[labels.eq(0), "attack_family"] = "benign"
            meta.loc[labels.eq(-1), ["attack_family", "split"]] = ["unknown", "unknown"]
            meta["input_row"] = np.arange(row_offset, row_offset + len(meta), dtype=np.uint64)
            masks = dict(real_train=meta.split.eq("train").to_numpy(dtype=bool), **{name: meta.split.eq(name).to_numpy(dtype=bool)
                                                 for name in ("validation", "test", "unknown")})
            part = output / "parts" / f"{input_index:02d}" / f"{index:06d}"
            expected = {name: int(mask.sum()) for name, mask in masks.items() if mask.any()}
            if part.exists():
                actual = {f.stem: pq.ParquetFile(f).metadata.num_rows for f in part.glob("*.parquet")}
                if actual != expected:
                    raise ValueError(f"Checkpoint counts differ: {part}")
            else:
                temporary = part.with_name(part.name + ".tmp")
                temporary.mkdir(parents=True, exist_ok=True)
                annotated = annotate(table, meta)
                for name, mask in masks.items():
                    if name in expected:
                        pq.write_table(annotated.filter(pa.array(mask)), temporary / f"{name}.parquet", compression="zstd")
                temporary.rename(part)
            written.update(expected)
            row_offset += len(meta)
            if index % 25 == 0:
                print(f"{path.name}: {row_offset:,} scanned; {written['real_train']:,} training rows retained", flush=True)
    if any(written[name] != n for name, n in targets.items()):
        raise ValueError(f"Split reconciliation failed: {dict(written)} vs {targets}")
    for name, rows in targets.items():
        destination = output / f"{name}.parquet"
        if destination.exists():
            if pq.ParquetFile(destination).metadata.num_rows != rows:
                raise ValueError(f"Unexpected existing output: {destination}")
            continue
        temporary = destination.with_suffix(".parquet.tmp")
        with pq.ParquetWriter(temporary, SCHEMA, compression="zstd") as writer:
            for part in sorted((output / "parts").glob(f"[0-9][0-9]/[0-9][0-9][0-9][0-9][0-9][0-9]/{name}.parquet")):
                for batch in pq.ParquetFile(part).iter_batches(batch_size=BATCH_SIZE, use_threads=False):
                    writer.write_batch(batch)
        if pq.ParquetFile(temporary).metadata.num_rows != rows:
            raise ValueError(f"Merge count mismatch: {name}")
        temporary.replace(destination)
        print(f"Published {name}: {rows:,} rows", flush=True)
    write_split_reports(output, frame)


def report(output):
    records = []
    for name in ("real_train", "validation", "test", "unknown", "scapy_train", "aug_train"):
        path = output / f"{name}.parquet"
        if not path.exists():
            continue
        counts = Counter()
        for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE,
                columns=["label", "attack_family", "dataset_family", "data_origin", "is_synthetic"], use_threads=False):
            table = pa.Table.from_batches([batch])
            for r in table.group_by(table.column_names, use_threads=False).aggregate([("attack_family", "count")]).to_pylist():
                if name in {"real_train", "validation", "test"} and (r["label"] not in (0, 1) or r["is_synthetic"] or r["data_origin"] != "real"):
                    raise ValueError(f"Invalid labels/provenance in {name}")
                if name == "unknown" and r["label"] is not None:
                    raise ValueError("Quarantine includes a known label")
                key = (r["dataset_family"], -1 if r["label"] is None else r["label"], r["attack_family"], r["data_origin"])
                counts[key] += r["attack_family_count"]
        records.extend(dict(partition=name, dataset_family=d, label=l, attack_family=f, data_origin=o, rows=n)
                       for (d, l, f, o), n in sorted(counts.items()))
    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError("Run the split stage first")
    train = frame[frame.partition.eq("real_train")]
    expected = pd.read_csv(output / "training_counts.csv")
    actual = train.groupby(["dataset_family", "label", "attack_family"]).rows.sum().to_dict()
    required = {(r.dataset_family, r.label, r.attack_family): int(r.rows) for r in expected.itertuples()}
    if actual != required:
        raise ValueError("Real training rows were lost or added relative to the complete eligible pool")
    frame.to_csv(output / "partition_family_counts.csv", index=False)
    frame.groupby(["partition", "label"], as_index=False).rows.sum().to_csv(output / "partition_counts.csv", index=False)
    print(frame.groupby(["partition", "label"]).rows.sum().to_string(), flush=True)


def scapy(output):
    from data.scapy.utils.generation import generate_captures, GenerationConfig
    from data.scapy.utils.flows import extract_dataset

    destination = output / "scapy_train.parquet"
    if destination.exists():
        print("Reusing completed Scapy supplement", flush=True)
        return
    shortages = pd.read_csv(output / "family_shortages.csv")
    print("Full training-pool shortages:\n" + shortages.to_string(index=False), flush=True)
    if "exfiltration" not in set(shortages.scapy_scenario):
        raise ValueError("Exfiltration is not a supported training shortage in this pool")
    raw = output / "scapy" / "exfiltration"
    if not (raw / "synthetic.parquet").exists() or not (raw / "scenario_manifest.json").exists():
        extract_dataset(generate_captures(seed=SEED, captures_per_scenario=100, config=GenerationConfig(),
            scenarios=["exfiltration", "benign_backup"], progress=True), raw, save_pcaps=False)
    table = pq.read_table(raw / "synthetic.parquet")
    meta = dict(attack_family=["benign" if label == 0 else family(cat)
                for label, cat in zip(table["label"].to_pylist(), table["attack_category"].to_pylist())],
                dataset_family=["scapy"] * len(table))
    temporary = destination.with_suffix(".parquet.tmp")
    pq.write_table(annotate(table, meta, "scapy"), temporary, compression="zstd")
    temporary.replace(destination)
    print(f"Published Scapy supplement: {len(table):,} rows", flush=True)


def augment(output):
    destination = output / "aug_train.parquet"
    if destination.exists():
        print("Reusing completed augmentation supplement", flush=True)
        return
    shortages = set(pd.read_csv(output / "family_shortages.csv").attack_family)
    counts = pd.read_csv(output / "partition_family_counts.csv")
    counts = counts[counts.partition.eq("real_train")].groupby("attack_family").rows.sum()
    targets = {f: int(n) for f, n in counts.items() if f in shortages and 30 <= n < 5000}
    print(f"Augmentation targets: {targets}", flush=True)
    parts = []
    for batch in pq.ParquetFile(output / "real_train.parquet").iter_batches(batch_size=BATCH_SIZE, use_threads=False):
        table = pa.Table.from_batches([batch])
        mask = pc.is_in(table["attack_family"], value_set=pa.array(sorted(targets), type=pa.string()))
        if pc.any(mask).as_py():
            parts.append(table.filter(mask).to_pandas(types_mapper=pd.ArrowDtype))
    real = pd.concat(parts, ignore_index=True) if parts else None
    rng, added = np.random.default_rng(SEED), Counter()
    temporary = destination.with_suffix(".parquet.tmp")
    # The original stage's interpolation, now null-safe for Arrow unsigned columns.
    numeric = CANONICAL_COLUMNS[6:28]
    with pq.ParquetWriter(temporary, SCHEMA, compression="zstd") as writer:
        for fam, n in sorted(targets.items()):
            parent = real[real.attack_family.eq(fam)].reset_index(drop=True)
            need = min(5000, 20 * n) - n
            ia, ib = rng.integers(0, n, need), rng.integers(0, n, need)
            weights = rng.random(need)
            syn = parent.iloc[ia].reset_index(drop=True).copy()
            for column in numeric:
                values = parent[column].to_numpy(dtype=float, na_value=np.nan)
                a, b = values[ia], values[ib]
                values = np.where(np.isnan(a), b, np.where(np.isnan(b), a, a + weights * (b - a)))
                if column in COUNTS:
                    values = np.rint(values)
                # Do not convert NaN to an unsigned integer before constructing Arrow nulls.
                syn[column] = pd.Series(pd.array(values, dtype=pd.ArrowDtype(SCHEMA.field(column).type)))
            syn["data_origin"], syn["is_synthetic"] = "augmentation", True
            table = pa.Table.from_pandas(syn, schema=SCHEMA, preserve_index=False).replace_schema_metadata(None)
            writer.write_table(table)
            added[fam] = need
            print(f"{fam}: {n:,} -> {n + need:,}", flush=True)
    temporary.replace(destination)
    pd.DataFrame([dict(attack_family=f, real_rows=int(n), added_rows=added[f], after=int(n) + added[f])
                  for f, n in counts.items()]).to_csv(output / "augmentation_report.csv", index=False)


def features(output):
    from data.preProcessing.feature_engineering.cli import fit, transform

    root = output / "features"
    fitted = root / "fitted"
    if not fitted.exists():
        temporary = root / "fit.tmp"
        temporary.mkdir(parents=True, exist_ok=True)
        # Only these two unpublished artifacts belong to a previously interrupted fit.
        for name in ("preprocessor.joblib", "preprocessor.json"):
            (temporary / name).unlink(missing_ok=True)
        fit(output / "real_train.parquet", temporary / "preprocessor.joblib", 500000, streaming=True)
        temporary.rename(fitted)
    artifact = fitted / "preprocessor.joblib"
    for name in ("real_train", "validation", "test", "scapy_train", "aug_train"):
        path, destination = output / f"{name}.parquet", root / f"{name}.parquet"
        if destination.exists():
            if pq.ParquetFile(destination).metadata.num_rows != pq.ParquetFile(path).metadata.num_rows:
                raise ValueError(f"Feature count mismatch: {name}")
            continue
        transform(path, artifact, destination, resume=True)
    model_features = json.loads(artifact.with_suffix(".json").read_text(encoding="utf-8"))["model_features"]
    training_sets = [("raw", ["real_train"]), ("raw+scapy", ["real_train", "scapy_train"]),
                     ("raw+aug", ["real_train", "aug_train"]),
                     ("raw+scapy+aug", ["real_train", "scapy_train", "aug_train"])]
    records = []
    for experiment, names in training_sets:
        for role, selected in (("train", names), ("validation", ["validation"]), ("test", ["test"])):
            for name in selected:
                path = root / f"{name}.parquet"
                records.append(dict(experiment=experiment, role=role, path=str(path.resolve()),
                                    rows=pq.ParquetFile(path).metadata.num_rows))
    pd.DataFrame(records).to_csv(output / "experiment_inputs.csv", index=False)
    counts = pd.read_csv(output / "partition_counts.csv")
    by_label = {(r.partition, r.label): int(r.rows) for r in counts.itertuples()}
    summaries = []
    for experiment, names in training_sets:
        benign = sum(by_label.get((name, 0), 0) for name in names)
        attacks = sum(by_label.get((name, 1), 0) for name in names)
        summaries.append(dict(experiment=experiment, total_rows=benign + attacks, benign=benign,
                              attack=attacks, attack_pct=100 * attacks / (benign + attacks)))
    pd.DataFrame(summaries).to_csv(output / "experiment_counts.csv", index=False)
    real_rows = pq.ParquetFile(output / "real_train.parquet").metadata.num_rows
    if json.loads(artifact.with_suffix(".json").read_text(encoding="utf-8"))["training_rows"] != real_rows:
        raise ValueError("Preprocessor was not fitted on the complete real training partition")
    (output / "README.md").write_text(
        f"# Full real training pool\n\nReal baseline: all {real_rows:,} eligible real training rows; no sampling or class quotas.\n\n"
        "Use experiment_inputs.csv to load training inputs in batches; do not concatenate entire files in RAM.\n"
        "All four runs share the same real validation/test files and fitted preprocessor.\n"
        "Use only features/fitted/preprocessor.json model_features as predictive inputs; retain other columns as metadata.\n"
        f"Predictive features: {len(model_features)}. Supplements can change the final training label ratio.\n"
        "Synthetic exfiltration is a behavior proxy, not proof of reproducing a real APT.\n"
        "Flow sampling does not construct DRL episodes. Model/environment training is a subsequent stage.\n",
        encoding="utf-8")


def main(default_stage="split"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["general-full", "general-v1"], required=True,
                        help="general-v1 is a compatibility alias; both now retain the full real training pool")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--stage", choices=["plan", "split", "label", "scapy", "augment", "features", "all"], default=default_stage)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if any(output == path.resolve() or output in path.resolve().parents for path in inputs()):
        parser.error("Output directory must be separate from the cleaned inputs")
    try:
        initialize(output)
        stages = ["plan", "split", "label", "scapy", "augment", "label", "features"] if args.stage == "all" else [args.stage]
        for stage in stages:
            print(f"\nGENERAL-FULL: {stage}", flush=True)
            {"plan": plan, "split": split, "label": report, "scapy": scapy, "augment": augment, "features": features}[stage](output)
        print(f"Outputs: {output}", flush=True)
    except (OSError, ValueError, pa.ArrowException) as error:
        parser.exit(2, f"Error: {error}\n")
