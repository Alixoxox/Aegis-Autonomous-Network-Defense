"""Encode attack family/category labels and expand compound categories in place."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_FEATURES_DIR = REPO_ROOT / "data/data_repair_v5/features"
DEFAULT_VOCAB_PATH = REPO_ROOT / "data/data_repair_v5/attack_label_vocab.json"
DEFAULT_SPLITS = ("train", "test", "calibration", "diagnostic", "selection", "external_test")
LABEL_PREFIX = "label__"
FAMILY_CODE = "label__attack_family_code"
CATEGORY_CODE = "label__attack_category_code"
TOKEN_PREFIX = "label__attack_category__"
RAW_COLUMNS = ("attack_family", "attack_category")


def category_tokens(value: str) -> tuple[str, ...]:
    return tuple(sorted({part.strip() for part in value.split(";") if part.strip()}))


def token_column_names(tokens: list[str]) -> dict[str, str]:
    names: dict[str, str] = {}
    seen: dict[str, str] = {}
    for token in tokens:
        safe = re.sub(r"[^0-9A-Za-z_]", "_", token.replace(":", "__"))
        name = TOKEN_PREFIX + safe
        if name in seen:
            raise ValueError(
                f"Token column name collision: {token!r} and {seen[name]!r} -> {name!r}"
            )
        seen[name] = token
        names[token] = name
    return names


def build_vocab(features_dir: Path, splits: list[str], batch_size: int) -> dict:
    families: set[str] = set()
    categories: set[str] = set()
    for split in splits:
        path = features_dir / f"{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing feature split: {path}")
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=batch_size, columns=list(RAW_COLUMNS)):
            for column_name, target in zip(RAW_COLUMNS, (families, categories)):
                values = pc.unique(batch.column(column_name)).to_pylist()
                target.update(value for value in values if value is not None)
    tokens = sorted({token for value in categories for token in category_tokens(value)})
    return {
        "attack_family": sorted(families),
        "attack_category": sorted(categories),
        "attack_category_tokens": tokens,
        "attack_family_has_compound": any(";" in value for value in families),
    }


def build_token_matrix(vocab: dict, columns: dict[str, str]) -> np.ndarray:
    categories = vocab["attack_category"]
    tokens = vocab["attack_category_tokens"]
    token_index = {token: i for i, token in enumerate(tokens)}
    matrix = np.zeros((len(categories) + 1, len(tokens)), dtype=np.uint8)
    for row, value in enumerate(categories):
        for token in category_tokens(value):
            matrix[row, token_index[token]] = 1
    return matrix


def encode_codes(column: pa.ChunkedArray | pa.Array, vocab: list[str], value_type: pa.DataType) -> pa.Array:
    index = pc.index_in(column, value_set=pa.array(vocab, type=value_type))
    return pc.fill_null(index.cast(pa.int16()), pa.scalar(-1, type=pa.int16()))


def _take_codes(column: pa.ChunkedArray | pa.Array) -> np.ndarray:
    return column.to_numpy(zero_copy_only=False).astype(np.int64)


def _validate_batch(table: pa.Table, vocab: dict, token_columns: list[str], matrix: np.ndarray, value_type: pa.DataType) -> None:
    unknown_row = matrix.shape[0] - 1
    family_array = pa.array(vocab["attack_family"], type=value_type)
    category_array = pa.array(vocab["attack_category"], type=value_type)
    for raw_name, code_name, lookup in (
        ("attack_family", FAMILY_CODE, family_array),
        ("attack_category", CATEGORY_CODE, category_array),
    ):
        raw = table.column(raw_name)
        codes = table.column(code_name)
        code_values = codes.to_numpy(zero_copy_only=False)
        raw_null = raw.is_null().to_numpy(zero_copy_only=False)
        if np.any((~raw_null) & (code_values < 0)):
            raise ValueError(f"Unresolvable code in {code_name}")
        if np.any(raw_null & (code_values >= 0)):
            raise ValueError(f"Null label encoded with a code in {code_name}")
        safe = np.where(code_values >= 0, code_values, 0).astype(np.int32)
        decoded = pc.take(lookup, pa.array(safe))
        equal = pc.or_(pc.is_null(raw), pc.equal(decoded, raw))
        if pc.sum(pc.cast(pc.fill_null(equal, False), pa.int64())).as_py() != len(raw):
            raise ValueError(f"Decode round-trip failed for {code_name}")

    cat_codes = _take_codes(table.column(CATEGORY_CODE))
    lookup = np.where(cat_codes < 0, unknown_row, cat_codes)
    counts = matrix.sum(axis=1).astype(np.uint16)[lookup]
    observed = np.zeros(len(cat_codes), dtype=np.uint16)
    for name in token_columns:
        token_values = table.column(name).to_numpy(zero_copy_only=False)
        if not np.isin(token_values, (0, 1)).all():
            raise ValueError(f"Non-binary indicator values in {name}")
        observed += token_values.astype(np.uint16)
    if not np.array_equal(observed, counts):
        raise ValueError("Multi-label indicator count does not match category tokens")


def validate_file(path: Path, vocab: dict, columns: dict[str, str], matrix: np.ndarray, batch_size: int) -> int:
    value_type = pa.string()
    token_columns = [columns[token] for token in vocab["attack_category_tokens"]]
    parquet = pq.ParquetFile(path)
    required = [*RAW_COLUMNS, FAMILY_CODE, CATEGORY_CODE, *token_columns]
    total = 0
    for batch in parquet.iter_batches(batch_size=batch_size, columns=required):
        _validate_batch(batch, vocab, token_columns, matrix, value_type)
        total += batch.num_rows
    return total


def process_split(
    path: Path,
    output_path: Path,
    vocab: dict,
    columns: dict[str, str],
    matrix: np.ndarray,
    batch_size: int,
) -> int:
    parquet = pq.ParquetFile(path)
    input_names = parquet.schema_arrow.names
    base_names = [name for name in input_names if not name.startswith(LABEL_PREFIX)]
    base_fields = [field for field in parquet.schema_arrow if not field.name.startswith(LABEL_PREFIX)]
    tokens = vocab["attack_category_tokens"]
    token_columns = [columns[token] for token in tokens]
    output_schema = pa.schema(
        base_fields
        + [pa.field(FAMILY_CODE, pa.int16()), pa.field(CATEGORY_CODE, pa.int16())]
        + [pa.field(name, pa.uint8()) for name in token_columns]
    )
    value_type = pa.string()
    unknown_row = matrix.shape[0] - 1
    written = 0
    writer = pq.ParquetWriter(output_path, output_schema, compression="zstd")
    try:
        for batch in parquet.iter_batches(batch_size=batch_size):
            family_column = batch.column(batch.schema.get_field_index("attack_family"))
            category_column = batch.column(batch.schema.get_field_index("attack_category"))
            family_codes = encode_codes(family_column, vocab["attack_family"], value_type)
            category_codes = encode_codes(category_column, vocab["attack_category"], value_type)
            base_indices = [batch.schema.get_field_index(name) for name in base_names]
            arrays = [batch.column(index) for index in base_indices]
            arrays.extend([family_codes, category_codes])
            cat_codes = _take_codes(category_codes)
            lookup = np.where(cat_codes < 0, unknown_row, cat_codes)
            indicators = matrix[lookup]
            for token_index in range(len(token_columns)):
                arrays.append(pa.array(np.ascontiguousarray(indicators[:, token_index])))
            table = pa.Table.from_arrays(arrays, schema=output_schema)
            writer.write_table(table)
            written += batch.num_rows
    except BaseException:
        writer.close()
        output_path.unlink(missing_ok=True)
        raise
    writer.close()
    if written != parquet.metadata.num_rows:
        output_path.unlink(missing_ok=True)
        raise ValueError(f"Row count mismatch while rewriting {path}: {written} != {parquet.metadata.num_rows}")
    return written


def write_vocab(path: Path, vocab: dict, columns: dict[str, str]) -> None:
    payload = {
        "attack_family": vocab["attack_family"],
        "attack_category": vocab["attack_category"],
        "attack_category_tokens": vocab["attack_category_tokens"],
        "attack_category_token_columns": {token: columns[token] for token in vocab["attack_category_tokens"]},
        "attack_family_code_column": FAMILY_CODE,
        "attack_category_code_column": CATEGORY_CODE,
        "attack_family_has_compound": vocab["attack_family_has_compound"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB_PATH)
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for split in args.splits:
        path = args.features_dir / f"{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing feature split: {path}")
    vocab_splits = [
        split
        for split in DEFAULT_SPLITS
        if (args.features_dir / f"{split}.parquet").exists()
    ]
    missing = sorted(set(args.splits).difference(vocab_splits))
    if missing:
        raise FileNotFoundError(f"Missing feature splits: {missing}")
    vocab = build_vocab(args.features_dir, vocab_splits, args.batch_size)
    columns = token_column_names(vocab["attack_category_tokens"])
    matrix = build_token_matrix(vocab, columns)
    print(
        f"families={len(vocab['attack_family'])} categories={len(vocab['attack_category'])} "
        f"tokens={len(vocab['attack_category_tokens'])} "
        f"family_compounds={vocab['attack_family_has_compound']}"
    )
    if not args.apply:
        print("Dry run: no files modified (use --apply to rewrite)")
        return 0
    write_vocab(args.vocab, vocab, columns)
    print(f"Wrote vocab: {args.vocab}")
    for split in args.splits:
        path = args.features_dir / f"{split}.parquet"
        tmp = path.with_suffix(path.suffix + ".tmp")
        rows = process_split(path, tmp, vocab, columns, matrix, args.batch_size)
        validated = validate_file(tmp, vocab, columns, matrix, args.batch_size)
        if validated != rows:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"Validation row count mismatch for {split}: {validated} != {rows}")
        os.replace(tmp, path)
        print(f"Applied {split}: rows={rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
