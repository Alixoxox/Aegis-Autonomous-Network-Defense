"""Rebuild logged main inputs from cleaned rows without canonical split copies."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data.preProcessing.feature_engineering.pipeline import (
    COUNTER_POLICY, LOG_BYTE_FEATURES, StreamingPreprocessor, counter_reliability_masks,
)

PARTITIONS = ("train", "validation", "test", "unseen_test")
MAX_ROW_GROUP = 65536


def _matched_frames(total, new_sources, selected, legacy, evidence=None, input_batches=None):
    """Yield canonical groups matching legacy order and row-group boundaries."""
    from data.preProcessing.utils import dataset_pool as pool
    from data.preProcessing.feature_engineering.cli import PASSTHROUGH
    from ..core.data import _family_mapper

    references = {split: pq.ParquetFile(legacy[split]) for split in selected}
    seen = {key: 0 for key in total}
    family = _family_mapper()
    parts = {split: [] for split in selected}
    buffered = {split: 0 for split in selected}
    indices = {split: 0 for split in selected}
    try:
        for split, reference in references.items():
            if any(reference.metadata.row_group(i).num_rows > MAX_ROW_GROUP
                   for i in range(reference.num_row_groups)):
                raise ValueError(f"Legacy row groups exceed bounded preparation size: {split}")
        batches = pool.batches() if input_batches is None else input_batches
        if evidence is not None:
            from .counter_evidence import enrich_counter_batches
            batches = enrich_counter_batches(batches, evidence)
        for batch_index, table in enumerate(batches):
            frame = table.select(["label", "source_dataset", "attack_category"]).to_pandas()
            assignment = pool.split_labels(frame, total, seen, new_sources)
            families = frame.attack_category.map(family)
            families.loc[frame.label.eq(0)] = "benign"
            families.loc[frame.label.isna()] = "unknown"
            if ((families == "unmapped") & frame.label.isin([0, 1])).any():
                raise ValueError("Unmapped category in canonical repair inputs")
            table = table.append_column("attack_family", pa.array(families, type=pa.string()))
            for split in selected:
                sub = table.filter(pa.array(assignment == split))
                offset = 0
                reference = references[split]
                while offset < len(sub):
                    index = indices[split]
                    if index >= reference.num_row_groups:
                        raise ValueError(f"Rebuilt partition has extra rows: {split}")
                    target = reference.metadata.row_group(index).num_rows
                    count = min(target - buffered[split], len(sub) - offset)
                    parts[split].append(sub.slice(offset, count))
                    buffered[split] += count
                    offset += count
                    if buffered[split] != target:
                        continue
                    group = pa.concat_tables(parts[split])
                    metadata = [name for name in PASSTHROUGH if name in reference.schema_arrow.names]
                    if set(metadata) - set(group.column_names):
                        raise ValueError(f"Cannot reproduce legacy metadata: {split}")
                    expected = reference.read_row_group(index, columns=metadata, use_threads=False)
                    if not group.select(metadata).cast(expected.schema).equals(expected):
                        raise ValueError(f"Rebuilt metadata/order differs from legacy {split}, group {index}")
                    parts[split] = []
                    buffered[split] = 0
                    indices[split] += 1
                    yield split, group
            if batch_index % 100 == 0:
                print(f"Repair canonical batch {batch_index + 1}", flush=True)
        if seen != total:
            raise ValueError("Canonical repair did not consume every source row")
        for split, reference in references.items():
            if buffered[split] or indices[split] != reference.num_row_groups:
                raise ValueError(f"Rebuilt partition is missing rows: {split}")
    finally:
        for reference in references.values():
            reference.close()


def _publish_partition(split, temporary, destination, legacy, state, state_path):
    from ..core.data import _fingerprint, _json
    with pq.ParquetFile(temporary) as actual, pq.ParquetFile(legacy) as original:
        sizes = lambda file: [file.metadata.row_group(i).num_rows for i in range(file.num_row_groups)]
        if sizes(actual) != sizes(original):
            raise ValueError(f"Repair changed row-group layout: {split}")
    temporary.replace(destination)
    state["partitions"][split] = _fingerprint(destination)
    _json(state_path, state)


def prepare_logged_inputs(output):
    return _prepare_inputs(output)


def prepare_reliable_logged_inputs(output, *, cleaned_path=None, raw_dir=None):
    """Prepare the combined evidence-aware logged profile, preserving raw rows."""
    from .counter_evidence import prepare_counter_evidence
    evidence = prepare_counter_evidence(Path(output) / "counter_evidence", cleaned_path, raw_dir)
    return _prepare_inputs(output, evidence)


def _prepare_inputs(output, counter_evidence=None):
    """Return raw-only inputs, artifact, manifest and provenance fingerprints."""
    from data.preProcessing.utils import dataset_pool as pool
    from data.preProcessing.feature_engineering.cli import PASSTHROUGH
    from ..core import data
    from ..core.data import FEATURES, ROOT, _fingerprint, _hash, _json

    stage = Path(output).resolve() / "inputs"
    reliable = counter_evidence is not None
    profile = "reliable_log_bytes" if reliable else "log_bytes"
    evidence = counter_evidence[0] if reliable else None
    originals = [Path(path).resolve() for path in pool.INPUTS]
    legacy = {split: FEATURES / f"{split}.parquet" for split in PARTITIONS}
    protected = [FEATURES.resolve(), *originals]
    if any(stage == path or path in stage.parents or stage in path.parents for path in protected):
        raise ValueError("Repair inputs overlap established data")
    provenance = [_fingerprint(path) for path in originals + list(legacy.values()) + [
        FEATURES / "preprocessor.json", Path(pool.__file__),
        ROOT / "data/preProcessing/7-label-merge.py", Path(__file__), Path(data.__file__),
        ROOT / "data/preProcessing/feature_engineering/pipeline.py"]]
    if reliable:
        provenance += counter_evidence[2] + [_fingerprint(path) for path in counter_evidence[:2]]
    signature = hashlib.sha256(json.dumps(dict(
        profile=profile, log_features=LOG_BYTE_FEATURES, inputs=provenance,
        extra_unseen=pool.EXTRA_UNSEEN), sort_keys=True).encode()).hexdigest()
    stage.mkdir(parents=True, exist_ok=True)
    state_path = stage / "preparation.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["signature"] != signature:
            raise ValueError("Repair preparation inputs/code changed; use a fresh output directory")
    else:
        if any(stage.iterdir()):
            raise ValueError("Unrecognized repair inputs; use a fresh output directory")
        state = dict(signature=signature, feature_profile=profile, partitions={})
        _json(state_path, state)
    artifact, manifest = stage / "preprocessor.joblib", stage / "preprocessor.json"
    files = {split: stage / f"{split}.parquet" for split in PARTITIONS}
    for split, fingerprint in state["partitions"].items():
        if not files[split].exists() or _fingerprint(files[split]) != fingerprint:
            raise ValueError(f"Published repair input changed: {split}")
    if "preprocessor" in state:
        if not artifact.exists() or not manifest.exists() or (
                _hash(artifact) != state["preprocessor"] or _hash(manifest) != state["manifest"]):
            raise ValueError("Repair preprocessing artifact changed or is incomplete")
        pipeline = joblib.load(artifact)
    else:
        print("Repair: census cleaned source totals", flush=True)
        total, new_sources = pool.source_totals()
        frames = (table.to_pandas() for _, table in _matched_frames(total, new_sources, {"train"}, legacy, evidence))
        pipeline = StreamingPreprocessor(log_byte_features=True, counter_reliability=reliable).fit_batches(frames)
        with pq.ParquetFile(legacy["train"]) as original:
            if pipeline.training_rows_ != original.metadata.num_rows:
                raise ValueError("Repair preprocessing did not fit every original training row")
        names = list(pipeline.get_feature_names_out())
        original_manifest = json.loads((FEATURES / "preprocessor.json").read_text(encoding="utf-8"))
        if names != original_manifest["model_features"]:
            raise ValueError("Repair changed the ordered feature contract")
        temporary_artifact = artifact.with_suffix(".joblib.tmp")
        joblib.dump(pipeline, temporary_artifact)
        temporary_artifact.replace(artifact)
        policy = dict(reliability_policy=COUNTER_POLICY, reliability_policy_version=1,
                      counter_evidence_columns=["fwd_ip_bytes", "bwd_ip_bytes"],
                      missing_counter_evidence="unassessed") if reliable else {}
        _json(manifest, dict(model_features=names, feature_profile=profile,
              log_byte_features=list(LOG_BYTE_FEATURES), training_rows=pipeline.training_rows_,
              imputation="mean", fit_mode="full-training streaming", source_signature=signature,
              source_inputs=provenance, **policy))
        state.update(preprocessor=_hash(artifact), manifest=_hash(manifest))
        _json(state_path, state)
    pending = set(PARTITIONS) - state["partitions"].keys()
    if pending:
        if "total" not in locals():
            total, new_sources = pool.source_totals()
        names = list(pipeline.get_feature_names_out())
        schemas, metadata_columns = {}, {}
        for split in pending:
            with pq.ParquetFile(legacy[split]) as reference:
                meta = [name for name in PASSTHROUGH if name in reference.schema_arrow.names]
                metadata_columns[split] = meta
                schemas[split] = pa.schema([pa.field(name, pa.float64()) for name in names] +
                                           [reference.schema_arrow.field(name) for name in meta])
        masking_stats = {split: dict(rows=0, fwd_masked=0, bwd_masked=0, any_masked=0) for split in pending}
        writers, temporary = {}, {}
        try:
            for split, table in _matched_frames(total, new_sources, pending, legacy, evidence):
                frame = table.to_pandas()
                values = pipeline.transform(frame)
                if values.shape != (len(table), len(names)) or not np.isfinite(values).all():
                    raise ValueError("Repair transform produced invalid features")
                if reliable:
                    masks = counter_reliability_masks(frame)
                    stats = masking_stats[split]
                    stats["rows"] += len(frame)
                    stats["fwd_masked"] += int(masks.fwd.sum())
                    stats["bwd_masked"] += int(masks.bwd.sum())
                    stats["any_masked"] += int(masks.any(axis=1).sum())
                schema, metadata = schemas[split], metadata_columns[split]
                arrays = [pa.array(values[:, i]) for i in range(len(names))]
                arrays += [table.column(name).cast(schema.field(name).type) for name in metadata]
                if split not in writers:
                    temporary[split] = files[split].with_suffix(".parquet.tmp")
                    writers[split] = pq.ParquetWriter(temporary[split], schema, compression="zstd")
                writers[split].write_table(pa.Table.from_arrays(arrays, schema=schema))
            for split in sorted(pending):
                writers.pop(split).close()
                if reliable:
                    state.setdefault("masking_stats", {})[split] = masking_stats[split]
                _publish_partition(split, temporary[split], files[split], legacy[split], state, state_path)
        finally:
            for writer in writers.values():
                writer.close()
            for path in temporary.values():
                path.unlink(missing_ok=True)
    return ({"R": str(files["train"])},
            {split: str(files[split]) for split in PARTITIONS if split != "train"},
            artifact, manifest, provenance + [_fingerprint(state_path)])
