"""Bounded flow streams, training-only weights and isolated holdout preparation."""

import ast
from collections import Counter, defaultdict
import hashlib
from data.preProcessing.utils.hashing import sha256_stream
import json
import numbers
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
FEATURES = ROOT / "data/preProcessing/outputs/general/features"
BATCH_SIZE, SHUFFLE_ROWS, SEED = 32768, 262144, 42
EXPERIMENTS = {"raw": ["R"], "raw+scapy": ["R", "S"],
              "raw+aug": ["R", "A"], "raw+scapy+aug": ["R", "A", "S"],
              "raw+aug+scapy": ["R", "A", "S"]}
META = ["label", "source_dataset", "attack_family", "attack_category"]


def _hash(path):
    with Path(path).open("rb") as stream:
        return sha256_stream(stream)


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
    if text.startswith("aci-iot-2023/"): return "ACI-IoT-2023"
    if text.startswith("bccc-cpacket-cloud-ddos-2024/"): return "BCCC-CloudDDoS-2024"
    if text.startswith("usb-ids-1/"): return "USB-IDS-1"
    if "hikari2021" in text: return "HIKARI-2021"
    if text.startswith("hikari2022/"): return "HIKARI-2022"
    if text.startswith("pdmfc/"): return "PDMFC"
    if text.startswith("insdn/"): return "InSDN"
    if text.startswith("processed_network_dataset/"): return "ToN-IoT"
    if "enterprise_malware" in text: return "Enterprise-Malware"
    if "fortinet" in text: return "Fortinet-FortiGate"
    if "splunk" in text: return "Splunk-Enterprise"
    if "cloud_ddos" in text or "cloud-ddos" in text: return "BCCC-CloudDDoS-2024"
    if text.split("/")[0].endswith("_attackers_only"): return "LITNET-2020"
    raise ValueError(f"Unrecognized real source: {source}")


def _key(dataset, label, family):
    return json.dumps([str(dataset), int(label), str(family)], separators=(",", ":"))


def training_weights(counts, policy="legacy", attack_share=None, family_policy="sqrt", support_floor=100):
    """Allocate loss budgets using real training counts, never synthetic support.

    Attack families use sqrt(n), equal mass, or guarded equal mass with score
    min(1,n/support_floor). Dataset/class budgets and benign weighting are fixed
    independently. The default preserves historical square-root weighting.
    """
    if policy not in ("legacy", "equal_dataset"):
        raise ValueError(f"Unknown weighting policy: {policy}")
    if family_policy not in ('sqrt','equal','guarded_equal'):
        raise ValueError('Unknown family_policy')
    if (isinstance(support_floor,bool) or not isinstance(support_floor,numbers.Real)
            or not np.isfinite(support_floor) or support_floor<=0):
        raise ValueError('support_floor must be finite and positive')
    if attack_share is not None and not 0 < attack_share < 1:
        raise ValueError("attack_share must be strictly between zero and one")
    if not counts or any(isinstance(n,bool) or not isinstance(n,numbers.Real)
                         or not np.isfinite(n) or n <= 0 or int(n)!=n for n in counts.values()):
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
        dataset_mass = 1 / len(datasets) if policy == "equal_dataset" else np.sqrt(n_dataset) / denominator
        labels = [label for d, label in groups if d == dataset]
        for label in labels:
            entries = groups[dataset, label]
            def family_score(n):
                if label==0 or family_policy=='sqrt': return float(np.sqrt(n))
                return 1. if family_policy=='equal' else min(1.,float(n)/support_floor)
            scores={family:family_score(n) for family,n in entries}
            roots = sum(scores.values())
            for family, n in entries:
                class_mass = (attack_share if label else 1 - attack_share) if (
                    attack_share is not None and len(labels) == 2) else 1 / len(labels)
                mass = dataset_mass * class_mass * scores[family] / roots
                weight = float(total * mass / n)
                weights[_key(dataset, label, family)] = weight
                audit.append(dict(dataset=dataset, label=label, attack_family=family,
                                  rows=n, real_family_rows=n, row_weight=weight, weighted_share=float(mass),
                                  family_policy=family_policy if label==1 else 'sqrt',
                                  family_support_floor=float(support_floor),family_support_score=scores[family],
                                  class_weighted_share=float(dataset_mass*class_mass),
                                  family_share_within_class=float(scores[family]/roots)))
    benign = {d: sum(n for (g, y, _), n in counts.items() if g == d and y == 0)
              for d in datasets}
    benign = {d: n for d, n in benign.items() if n}
    benign_total = sum(benign.values())
    roots = sum(np.sqrt(n) for n in benign.values())
    benign_weights = {d: float(benign_total / (len(benign) * n) if policy == "equal_dataset"
                               else benign_total / (np.sqrt(n) * roots)) for d, n in benign.items()}
    return weights, benign_weights, audit


def supplementary_loss_caps(real_family_mass, supplement_family_mass,
                            max_fraction=.1, synthetic_only_fraction=.01):
    """Cap expected supplement loss globally, per source, and per family.

    Inputs are nonnegative *weighted* masses, after the real loss weights have
    been assigned. Family names must describe the intended real target, not the
    synthetic scenario name. A and S share a family's budget, while benign is
    treated as its own family. Returned scalars multiply the existing row loss
    weights; this changes neither the number of rows nor evaluation sets.
    """
    if not 0 < max_fraction < 1 or not 0 < synthetic_only_fraction < 1:
        raise ValueError('Loss fractions must be strictly between zero and one')
    if not real_family_mass or not supplement_family_mass:
        raise ValueError('Real and supplement family masses are required')
    if set(supplement_family_mass) - {'A', 'S'}:
        raise ValueError('Supplement keys must be A or S')
    def validate(values):
        for family, mass in values.items():
            if (not isinstance(family, str) or not family or isinstance(mass, bool)
                    or not isinstance(mass, numbers.Real) or not np.isfinite(mass) or mass < 0):
                raise ValueError('Family masses must be finite and nonnegative')
    validate(real_family_mass)
    for values in supplement_family_mass.values(): validate(values)
    total_real = float(sum(real_family_mass.values()))
    if total_real <= 0:
        raise ValueError('Total real family mass must be positive')
    totals = Counter()
    for values in supplement_family_mass.values(): totals.update(values)
    family_factor = {
        family: min(1., (float(real_family_mass.get(family, 0.))
                         if real_family_mass.get(family, 0.) > 0
                         else synthetic_only_fraction * total_real) / mass) if mass else 1.
        for family, mass in totals.items()
    }
    family_scales = {kind: {family: family_factor[family] for family in values}
                     for kind, values in supplement_family_mass.items()}
    post_family = {kind: sum(float(mass) * family_factor[family]
                             for family, mass in values.items())
                   for kind, values in supplement_family_mass.items()}
    budget = total_real * max_fraction / (1 - max_fraction) / len(supplement_family_mass)
    global_scales = {kind: min(1., budget / mass) if mass else 1.
                     for kind, mass in post_family.items()}
    effective = {kind: {family: float(mass) * family_factor[family] * global_scales[kind]
                        for family, mass in values.items()}
                 for kind, values in supplement_family_mass.items()}
    audit = dict(real_family_mass={k: float(v) for k, v in real_family_mass.items()},
                 original_supplementary_mass={k: dict(v) for k, v in supplement_family_mass.items()},
                 family_scales=family_scales, global_scales=global_scales,
                 effective_supplementary_mass=effective,
                 total_real_mass=total_real,
                 total_effective_supplementary_mass=sum(map(sum, (v.values() for v in effective.values()))))
    return family_scales, global_scales, audit


def capture_factors(counts, policy='equal'):
    """Equal source-capture contribution inside each dataset/class/family group."""
    if policy not in ('none', 'equal'):
        raise ValueError('capture balance must be none or equal')
    if policy == 'none':
        return {_key(source, label, family): 1. for source, label, family in counts}
    totals = Counter()
    captures = Counter()
    for (source, label, family), rows in counts.items():
        group = (source_group(source), label, family)
        totals[group] += rows
        captures[group] += 1
    return {_key(source, label, family): totals[source_group(source), label, family] /
            (captures[source_group(source), label, family] * rows)
            for (source, label, family), rows in counts.items()}


def weight_concentration_audit(capture_counts, group_weights, factors=None):
    """Exact real-training weight concentration from bounded census metadata."""
    entries = []
    for (source, label, family), rows in capture_counts.items():
        weight = float(group_weights[_key(source_group(source), label, family)])
        if factors is not None:
            weight *= float(factors[_key(source, label, family)])
        if rows <= 0 or not np.isfinite(weight) or weight <= 0:
            raise ValueError('Weight audit requires positive counts and finite positive weights')
        entries.append(dict(source=source, label=int(label), family=family, rows=int(rows),
                            row_weight=weight, mass=rows*weight, squared_mass=rows*weight*weight))
    if not entries:
        raise ValueError('Weight audit requires real training rows')
    rows = sum(e['rows'] for e in entries)
    mass = sum(e['mass'] for e in entries)
    squares = sum(e['squared_mass'] for e in entries)
    ordered = sorted(entries, key=lambda e: e['squared_mass'], reverse=True)
    for entry in ordered:
        entry['weighted_share'] = entry['mass']/mass
        entry['squared_weight_share'] = entry['squared_mass']/squares
    return dict(rows=rows, weighted_mass=mass, mean_weight=mass/rows,
                max_weight=max(e['row_weight'] for e in entries),
                effective_sample_size=mass*mass/squares,
                effective_sample_fraction=mass*mass/squares/rows,
                largest_contributions=ordered[:10])


def classifier_weight_normalizer(config, experiment):
    """One frozen scale for the whole objective; never normalize per minibatch."""
    keys = EXPERIMENTS[experiment]
    rows = sum(config['training_rows'][key] for key in keys)
    audit = config.get('supplementary_loss_audit', {})
    mass = float(config['training_rows']['R'])
    effective = audit.get('effective_supplementary_mass', {})
    mass += sum(sum(effective[key].values()) for key in keys if key != 'R')
    if rows <= 0 or not np.isfinite(mass) or mass <= 0:
        raise ValueError('Objective rows and weighted mass must be positive')
    return float(rows / mass)


def _census(path, by_capture=False):
    counts = Counter()
    rows = 0
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=BATCH_SIZE, columns=META[:3]):
            table = pa.Table.from_batches([batch])
            frame = table.group_by(["source_dataset", "label", "attack_family"]).aggregate(
                [("label", "count")]).to_pandas()
            for row in frame.itertuples(index=False):
                if row.label not in (0, 1) or pd.isna(row.attack_family) or str(row.attack_family).strip().lower() in ('', 'unmapped', 'unknown'):
                    raise ValueError("Training needs known binary labels and families")
                source = str(row.source_dataset) if by_capture else source_group(row.source_dataset)
                counts[source, int(row.label), str(row.attack_family)] += int(row.label_count)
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
        {"protocol": protocol, "inputs": originals, "data_code": _hash(__file__),
         "split_policy": {"extra_unseen": sorted(set(pool.EXTRA_UNSEEN)),
                          "unseen": sorted(set(pool.UNSEEN)), "blocks": pool.K,
                          "pattern": pool.PAT.tolist()}}, sort_keys=True).encode()).hexdigest()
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
        from ..data_repair.repair_inputs import prepare_reliable_logged_inputs
        train, evaluation, artifact, manifest, extras = prepare_reliable_logged_inputs(output)
    elif feature_profile == "log_bytes":
        from ..data_repair.repair_inputs import prepare_logged_inputs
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


def _values(batch, names, numeric_clip=10., *, allow_nan=False):
    from .inference import prepare_values
    values = np.column_stack([batch.column(n).to_numpy(zero_copy_only=False) for n in names])
    return prepare_values(values, names, numeric_clip, allow_nan=allow_nan)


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
                    if not benign_only and config.get('real_capture_factors'):
                        capture_keys = [_key(s, label, family) for s, label, family in zip(frame.source_dataset, y, frame.attack_family)]
                        try: w *= np.array([config['real_capture_factors'][k] for k in capture_keys], dtype=np.float32)
                        except KeyError as error: raise ValueError(f'Missing capture weight: {error}') from error
                if key != 'R':
                    family_config = config.get('supplementary_family_weights')
                    if family_config is not None and key not in family_config:
                        raise ValueError(f'Missing supplementary family weight map for {key}')
                    family_weights = family_config[key] if family_config is not None else None
                    if family_weights is not None:
                        try:
                            family_scales = np.array([family_weights[str(f)] for f in frame.attack_family],
                                                     dtype=np.float32)
                        except KeyError as error:
                            raise ValueError(f'Missing supplementary family weight: {error}') from error
                        if not np.isfinite(family_scales).all() or not (family_scales > 0).all():
                            raise ValueError('Invalid supplementary family weight')
                        w *= family_scales
                    scale = float(config.get('supplementary_loss_scales', {}).get(key, 1.))
                    if not np.isfinite(scale) or scale <= 0:
                        raise ValueError('Invalid supplementary loss scale')
                    w *= scale
                normalizer = 1. if benign_only else float(config.get('classifier_weight_normalizer', 1.))
                if not np.isfinite(normalizer) or normalizer <= 0: raise ValueError('Invalid objective normalizer')
                w *= normalizer
                if not np.isfinite(w).all() or not (w > 0).all(): raise ValueError("Invalid training weight")
                allow_nan = bool(config.get('allow_nan', False) or config.get('true_missing_to_nan', False))
                parts.append((_values(batch, names, config.get('numeric_clip', 10.), allow_nan=allow_nan)[mask], y, w))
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
        optional=[name for name in ('hikari_training_known_ambiguous','hikari_partition_ambiguous',
                                    'timestamp','evaluation_capture') if name in file.schema_arrow.names]
        for batch in file.iter_batches(batch_size=BATCH_SIZE, columns=config["model_features"] + META + optional, use_threads=False):
            metadata = batch.select(META+optional).to_pandas()
            y = metadata.label.to_numpy()
            if not np.isin(y, [0, 1]).all(): raise ValueError("Unknown evaluation label")
            metadata["dataset"] = metadata.source_dataset.map(source_group)
            allow_nan = bool(config.get('allow_nan', False) or config.get('true_missing_to_nan', False))
            yield _values(batch, config["model_features"], config.get('numeric_clip', 10.), allow_nan=allow_nan), y.astype(np.uint8), metadata
