"""Bounded flow streams, training-only weights and isolated holdout preparation."""

import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data/preProcessing/outputs/general/features"
BATCH_SIZE, SHUFFLE_ROWS, SEED = 32768, 262144, 42
EXPERIMENTS = {"raw": ["R"], "raw+scapy": ["R", "S"],
              "raw+aug": ["R", "A"], "raw+scapy+aug": ["R", "A", "S"]}
META = ["label", "source_dataset", "attack_family", "attack_category"]


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _fingerprint(path):
    path = Path(path).resolve()
    stat = path.stat()
    result = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if path.suffix == ".parquet":
        file = pq.ParquetFile(path)
        result.update(rows=file.metadata.num_rows, row_groups=file.num_row_groups,
                      schema=str(file.schema_arrow))
        file.close()
        # A footer digest detects metadata changes without hashing multi-GB row data.
        with path.open("rb") as stream:
            stream.seek(-8, 2)
            footer_length = int.from_bytes(stream.read(4), "little")
            stream.seek(-8 - footer_length, 2)
            result["footer_sha256"] = hashlib.sha256(stream.read(footer_length + 8)).hexdigest()
    else:
        result["sha256"] = _hash(path)
    return result


def source_group(source):
    if not isinstance(source, str) or not source:
        raise ValueError("Missing source identifier")
    text = source.replace("\\", "/").lower()
    if text.startswith("cic-2017/"): return "CIC-IDS2017"
    if text.startswith("cic-2018/"): return "CSE-CIC-IDS2018"
    if text.startswith("uwf-zeekdata/"): return "UWF-Zeek"
    if "cic-version-update-2024" in text: return "UNSW-CIC2024"
    if text.startswith("dapt2020"): return "DAPT2020"
    if "hikari2021" in text: return "HIKARI-2021"
    if text.startswith("processed_network_dataset/"): return "ToN-IoT"
    if text.split("/")[0].endswith("_attackers_only"): return "LITNET-2020"
    raise ValueError(f"Unrecognized real source: {source}")


def _key(dataset, label, family):
    return json.dumps([str(dataset), int(label), str(family)], separators=(",", ":"))


def training_weights(counts):
    """counts maps (dataset, binary label, family) to original real-row counts."""
    if not counts or any(n <= 0 for n in counts.values()):
        raise ValueError("Training groups must have positive counts")
    datasets = Counter()
    groups = defaultdict(list)
    for (dataset, label, family), n in counts.items():
        if label not in (0, 1): raise ValueError("Invalid binary training label")
        datasets[dataset] += n
        groups[dataset, label].append((family, n))
    total = sum(datasets.values())
    denominator = sum(np.sqrt(n) for n in datasets.values())
    weights, audit = {}, []
    for dataset, n_dataset in sorted(datasets.items()):
        dataset_mass = np.sqrt(n_dataset) / denominator
        labels = [label for d, label in groups if d == dataset]
        for label in labels:
            entries = groups[dataset, label]
            roots = sum(np.sqrt(n) for _, n in entries)
            for family, n in entries:
                mass = dataset_mass / len(labels) * np.sqrt(n) / roots
                weight = float(total * mass / n)
                weights[_key(dataset, label, family)] = weight
                audit.append(dict(dataset=dataset, label=label, attack_family=family,
                                  rows=n, row_weight=weight, weighted_share=float(mass)))
    benign = {d: sum(n for (g, y, _), n in counts.items() if g == d and y == 0)
              for d in datasets}
    benign = {d: n for d, n in benign.items() if n}
    benign_total = sum(benign.values())
    roots = sum(np.sqrt(n) for n in benign.values())
    benign_weights = {d: float(benign_total / (np.sqrt(n) * roots)) for d, n in benign.items()}
    return weights, benign_weights, audit


def _census(path):
    counts = Counter()
    rows = 0
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=BATCH_SIZE, columns=META[:3]):
            table = pa.Table.from_batches([batch])
            frame = table.group_by(["source_dataset", "label", "attack_family"]).aggregate(
                [("label", "count")]).to_pandas()
            for row in frame.itertuples(index=False):
                if row.label not in (0, 1) or pd.isna(row.attack_family):
                    raise ValueError("Training needs known binary labels and families")
                counts[source_group(row.source_dataset), int(row.label), str(row.attack_family)] += int(row.label_count)
            before, rows = rows, rows + batch.num_rows
            if rows // 1000000 != before // 1000000:
                print(f"Training metadata census: {rows:,}/{file.metadata.num_rows:,}", flush=True)
    return counts


def credentials_mask(frame):
    """Overlapping membership: web brute-force also belongs to credentials."""
    category = frame["attack_category"].astype("string").fillna("").str.lower()
    technique = frame.get("attack_technique", pd.Series("", index=frame.index)).astype("string").fillna("").str.lower()
    family = frame.get("attack_family", pd.Series("", index=frame.index)).astype("string").fillna("").str.lower()
    aliases = {"bruteforce", "hikari2021_bruteforce", "hikari2021_bruteforce_xml", "ton_iot_password"}
    names = category.str.partition(":")[2]
    names_to_hold = {"ftp_bruteforce", "ftp_patator", "ssh_bruteforce", "ssh_patator",
                     "brute_force_web", "web_attack_brute_force", "bruteforce", "bruteforce_xml", "password"}
    terms = r"brute[ _-]?force|ftp_patator|ssh_patator|password|credential"
    return ((family.isin(aliases) | names.isin(names_to_hold)
             | category.str.contains(terms, regex=True) | technique.str.contains(terms, regex=True))
            & frame["label"].eq(1)).to_numpy(dtype=bool)


def _family_mapper():
    # Read only literal annotation tables. Importing the script would run its writers.
    path = ROOT / "data/preProcessing/7-label-merge.py"
    names = {"CIC", "UNSW", "NEW", "MITRE"}
    tables = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                tables[node.targets[0].id] = ast.literal_eval(node.value)
    def family(category):
        if not isinstance(category, str): return "unmapped"
        prefix, _, name = category.partition(":")
        if prefix == "cic": return tables["CIC"].get(name, "unmapped")
        if prefix == "unsw": return tables["UNSW"].get(name, "unmapped")
        if prefix == "mitre":
            tactics = [x.strip().removeprefix("mitre:") for x in name.split(";")]
            if all(x in tables["MITRE"] for x in tactics):
                return "mitre_multi" if len(set(tactics)) > 1 else "mitre_" + tactics[0]
        return prefix + "_" + name if name in tables["NEW"].get(prefix, set()) else "unmapped"
    return family


def _holdout_files(output, protocol):
    from data.preProcessing.utils import dataset_pool as pool
    from data.preProcessing.feature_engineering.pipeline import StreamingPreprocessor
    from data.preProcessing.feature_engineering.cli import PASSTHROUGH
    inputs = list(pool.INPUTS)
    originals = [_fingerprint(p) for p in inputs]
    originals += [_fingerprint(Path(pool.__file__)), _fingerprint(ROOT / "data/preProcessing/7-label-merge.py")]
    source_signature = hashlib.sha256(json.dumps(
        {"protocol": protocol, "inputs": originals, "data_code": _hash(__file__)}, sort_keys=True).encode()).hexdigest()
    stage = output / "canonical"
    stage.mkdir(exist_ok=True)
    stage_manifest = stage / "completed.json"
    partitions = ("train", "validation", "test", "unseen_test")
    if stage_manifest.exists():
        saved = json.loads(stage_manifest.read_text())
        if saved["signature"] != source_signature: raise ValueError("Holdout canonical inputs changed; choose another output")
        parts = {s: [Path(p) for p in saved["parts"][s]] for s in partitions}
        if not all(p.exists() for paths in parts.values() for p in paths):
            raise ValueError("Incomplete holdout canonical cache; use a new output directory")
    else:
        print(f"Preparing {protocol}: reading original source totals", flush=True)
        total, new_sources = pool.source_totals()
        seen = {s: 0 for s in total}
        family = _family_mapper()
        parts = {s: [] for s in partitions}
        try:
            for index, path in enumerate(inputs):
                writers = {}
                temporary = {}
                for batch in pq.ParquetFile(path).iter_batches(batch_size=pool.BATCH_SIZE):
                    frame = batch.to_pandas()
                    assignment = pool.split_labels(frame, total, seen, new_sources)
                    # Split positions advance for ALL rows before any benchmark exclusion.
                    valid = frame.label.isin([0, 1]).to_numpy()
                    frame["attack_family"] = frame.attack_category.map(family)
                    frame.loc[frame.label == 0, "attack_family"] = "benign"
                    if ((frame.attack_family == "unmapped") & valid).any():
                        raise ValueError("Unmapped attack annotation in holdout source")
                    if protocol == "hikari_holdout":
                        held = frame.source_dataset.map(source_group).eq("HIKARI-2021").to_numpy() & valid
                        allowed = valid & ~held
                    else:
                        held = credentials_mask(frame) & valid
                        ambiguous = frame.attack_category.astype("string").fillna("").str.startswith("mitre:").to_numpy() & frame.label.eq(1).to_numpy()
                        held &= ~ambiguous
                        allowed = valid & ~held & ~ambiguous
                    masks = {s: allowed & (assignment == s) for s in ("train", "validation", "test")}
                    masks["unseen_test"] = held
                    if protocol == "credentials_holdout":
                        masks["unseen_test"] |= allowed & frame.label.eq(0).to_numpy() & (assignment == "test")
                    for split, mask in masks.items():
                        if not mask.any(): continue
                        sub = frame.loc[mask].copy()
                        sub["label"] = sub.label.astype("uint8")
                        table = pa.Table.from_pandas(sub, preserve_index=False)
                        if split not in writers:
                            destination = stage / f"{index}-{split}.parquet"
                            temporary[split] = destination.with_suffix(".parquet.tmp")
                            writers[split] = pq.ParquetWriter(temporary[split], table.schema, compression="zstd")
                        writers[split].write_table(table)
                for split, writer in writers.items():
                    writer.close()
                    final = temporary[split].with_suffix("")
                    temporary[split].replace(final)
                    parts[split].append(final)
                print(f"Holdout canonical source {index + 1}/{len(inputs)} complete", flush=True)
        except BaseException:
            for writer in writers.values(): writer.close()
            raise
        if any(not parts[s] for s in partitions): raise ValueError("Holdout has an empty required partition")
        _json(stage_manifest, {"signature": source_signature, "parts": {s: list(map(str, p)) for s, p in parts.items()}})
    artifact = output / "preprocessor.joblib"
    manifest_path = output / "preprocessor.json"
    if not artifact.exists() or not manifest_path.exists():
        def frames():
            for path in parts["train"]:
                for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE):
                    yield batch.to_pandas()
        pipeline = StreamingPreprocessor().fit_batches(frames())
        joblib.dump(pipeline, artifact)
        _json(manifest_path, {"model_features": list(pipeline.get_feature_names_out()),
                              "training_rows": pipeline.training_rows_, "fit_mode": "holdout real-training streaming",
                              "protocol": protocol, "source_signature": source_signature})
    else:
        if json.loads(manifest_path.read_text())["source_signature"] != source_signature:
            raise ValueError("Holdout preprocessor differs from canonical provenance")
        pipeline = joblib.load(artifact)
    names = list(pipeline.get_feature_names_out())
    files = {}
    for split in partitions:
        destination = output / f"{split}.parquet"
        if not destination.exists():
            temporary = destination.with_suffix(".parquet.tmp")
            writer = None
            try:
                for path in parts[split]:
                    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE):
                        frame = batch.to_pandas()
                        values = pipeline.transform(frame)
                        columns = {n: pa.array(values[:, i]) for i, n in enumerate(names)}
                        columns.update({n: batch.column(n) for n in PASSTHROUGH if n in batch.schema.names})
                        table = pa.table(columns)
                        if writer is None: writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                        writer.write_table(table)
                if writer is None: raise ValueError("Empty holdout partition")
                writer.close()
                temporary.replace(destination)
            except BaseException:
                if writer is not None: writer.close()
                raise
        files[split] = str(destination)
    return {"R": files["train"]}, {s: files[s] for s in partitions if s != "train"}, artifact, manifest_path, originals


def prepare(output_dir, protocol="main", feature_profile="legacy"):
    """Prepare/reuse model-local inputs; never modify established preprocessing data."""
    if protocol not in ("main", "hikari_holdout", "credentials_holdout"):
        raise ValueError(f"Unknown protocol: {protocol}")
    if feature_profile not in ("legacy", "log_bytes", "reliable_log_bytes"):
        raise ValueError(f"Unknown feature profile: {feature_profile}")
    if feature_profile != "legacy" and protocol != "main":
        raise ValueError("Logged preprocessing currently supports main raw-only training")
    output = Path(output_dir).resolve()
    # Guard against accidentally writing config/cache into an existing input tree.
    protected = [FEATURES.resolve(), (ROOT / "model/base").resolve(), (ROOT / "model/DRL").resolve(),
                 (ROOT / "data/scapy/output").resolve(), (ROOT / "data/preProcessing").resolve()]
    if any(output == p or p in output.parents or output in p.parents for p in protected):
        raise ValueError("Neural output overlaps a protected input directory")
    output.mkdir(parents=True, exist_ok=True)
    existing_config = output / "config.json"
    if existing_config.exists():
        previous = json.loads(existing_config.read_text())
        if previous["protocol"] != protocol or previous.get("feature_profile", "legacy") != feature_profile:
            raise ValueError("Output already belongs to another protocol or feature profile")
    if feature_profile == "reliable_log_bytes":
        from .repair_inputs import prepare_reliable_logged_inputs
        train, evaluation, artifact, manifest, extras = prepare_reliable_logged_inputs(output)
    elif feature_profile == "log_bytes":
        from .repair_inputs import prepare_logged_inputs
        train, evaluation, artifact, manifest, extras = prepare_logged_inputs(output)
    elif protocol == "main":
        train = {"R": str(FEATURES / "train.parquet"), "A": str(FEATURES / "train_augmented.parquet"),
                 "S": str(ROOT / "data/scapy/output/general_train/features.parquet")}
        evaluation = {s: str(FEATURES / f"{s}.parquet") for s in ("validation", "test", "unseen_test")}
        artifact, manifest = FEATURES / "preprocessor.joblib", FEATURES / "preprocessor.json"
        extras = []
    else:
        train, evaluation, artifact, manifest, extras = _holdout_files(output, protocol)
    features = json.loads(manifest.read_text(encoding="utf-8"))["model_features"]
    if not features or len(features) != len(set(features)) or any(not n.startswith(("numeric__", "missing__", "protocol__")) for n in features):
        raise ValueError("Invalid ordered model feature contract")
    paths = list(train.values()) + list(evaluation.values()) + [artifact, manifest, Path(__file__),
             ROOT / "data/preProcessing/feature_engineering/pipeline.py"]
    fingerprints = [_fingerprint(p) for p in paths] + extras
    signature = hashlib.sha256(json.dumps({"protocol": protocol, "feature_profile": feature_profile,
                                         "inputs": fingerprints}, sort_keys=True).encode()).hexdigest()
    config_path = output / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["signature"] != signature: raise ValueError("Inputs/code changed: use a new output directory")
        return config
    for path in list(train.values()) + list(evaluation.values()):
        with pq.ParquetFile(path) as file:
            required = set(features + META)
            if required - set(file.schema_arrow.names): raise ValueError(f"Missing feature/metadata columns: {path}")
    counts = _census(train["R"])
    weights, benign_weights, audit = training_weights(counts)
    config = dict(protocol=protocol, feature_profile=feature_profile, output_dir=str(output), model_features=features,
                  preprocessor_path=str(Path(artifact).resolve()), preprocessor_manifest_path=str(Path(manifest).resolve()),
                  training_files=train, evaluation_files=evaluation, real_group_weights=weights,
                  benign_source_weights=benign_weights, signature=signature, fingerprints=fingerprints,
                  training_rows={k: pq.ParquetFile(p).metadata.num_rows for k, p in train.items()},
                  evaluation_rows={k: pq.ParquetFile(p).metadata.num_rows for k, p in evaluation.items()},
                  real_benign_rows=sum(n for (d, y, f), n in counts.items() if y == 0),
                  weight_audit=audit, seed=SEED, read_batch_size=BATCH_SIZE, shuffle_rows=SHUFFLE_ROWS)
    if feature_profile == "reliable_log_bytes":
        config["training_settings"] = {"learning_rate": .0003, "novelty_learning_rate": .001,
                                       "selection_metric": "macro_f1"}
    pd.DataFrame(audit).to_csv(output / "training_weights.csv", index=False)
    _json(config_path, config)
    print(f"Prepared {protocol}: {config['training_rows']} training rows", flush=True)
    return config


def _values(batch, names):
    values = np.column_stack([batch.column(n).to_numpy(zero_copy_only=False) for n in names])
    if not np.isfinite(values).all(): raise ValueError("Nonfinite model input")
    numeric = [i for i, n in enumerate(names) if n.startswith("numeric__")]
    values[:, numeric] = np.clip(values[:, numeric], -10, 10)
    return np.asarray(values, dtype=np.float32, order="C")


def iter_buffers(config, experiment, epoch, start_buffer=0, benign_only=False):
    if epoch < 0 or start_buffer < 0: raise ValueError("Negative epoch/cursor")
    if experiment not in EXPERIMENTS: raise ValueError("Unknown experiment")
    keys = ["R"] if benign_only else EXPERIMENTS[experiment]
    if set(keys) - config["training_files"].keys(): raise ValueError("Supplements are not permitted for this protocol")
    rng = np.random.default_rng(int(config.get("seed", SEED)) + int(epoch))
    files = {k: pq.ParquetFile(config["training_files"][k]) for k in keys}
    tasks = [(key, i) for key, file in files.items() for i in range(file.num_row_groups)]
    rng.shuffle(tasks)
    parts, buffered, buffer_index = [], 0, 0
    names = config["model_features"]
    columns = names + ["label", "source_dataset", "attack_family"]
    def flush():
        X = np.concatenate([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
        w = np.concatenate([p[2] for p in parts])
        order = rng.permutation(len(y))
        parts.clear()
        return X[order], y[order], w[order]
    try:
        for key, row_group in tasks:
            for batch in files[key].iter_batches(batch_size=BATCH_SIZE, row_groups=[row_group], columns=columns, use_threads=False):
                labels = batch.column("label").to_numpy(zero_copy_only=False)
                if not np.isin(labels, [0, 1]).all(): raise ValueError("Unknown binary label")
                mask = labels == 0 if benign_only else np.ones(len(labels), dtype=bool)
                if not mask.any(): continue
                frame = batch.select(["source_dataset", "attack_family"]).to_pandas().loc[mask]
                y = labels[mask].astype(np.uint8)
                if key == "S":
                    w = np.ones(len(y), dtype=np.float32)
                else:
                    datasets = frame.source_dataset.map(source_group)
                    if benign_only:
                        w = datasets.map(config["benign_source_weights"]).to_numpy(dtype=np.float32)
                    else:
                        lookup = [_key(d, label, family) for d, label, family in zip(datasets, y, frame.attack_family)]
                        try: w = np.array([config["real_group_weights"][k] for k in lookup], dtype=np.float32)
                        except KeyError as error: raise ValueError(f"Supplement has no real training donor group: {error}") from error
                if not np.isfinite(w).all() or not (w > 0).all(): raise ValueError("Invalid training weight")
                parts.append((_values(batch, names)[mask], y, w))
                buffered += len(y)
                if buffered >= SHUFFLE_ROWS:
                    values = flush()
                    if buffer_index >= start_buffer: yield (buffer_index, *values)
                    buffer_index += 1
                    buffered = 0
        if parts:
            values = flush()
            if buffer_index >= start_buffer: yield (buffer_index, *values)
    finally:
        for file in files.values(): file.close()


def iter_evaluation(config, split):
    with pq.ParquetFile(config["evaluation_files"][split]) as file:
        for batch in file.iter_batches(batch_size=BATCH_SIZE, columns=config["model_features"] + META, use_threads=False):
            metadata = batch.select(META).to_pandas()
            y = metadata.label.to_numpy()
            if not np.isin(y, [0, 1]).all(): raise ValueError("Unknown evaluation label")
            metadata["dataset"] = metadata.source_dataset.map(source_group)
            yield _values(batch, config["model_features"]), y.astype(np.uint8), metadata
