"""Load complete CSV files into one pandas DataFrame for validation."""

import csv
from pathlib import Path

import pandas as pd
import pyarrow as pa
from pyarrow import csv as arrow_csv

from .schema import ALIASES, CANONICAL_COLUMNS, UNSW_RAW_HEADERS, skip_names, useful_columns


DEFAULT_INPUT = Path(r"C:\Materials\FYDP - Datasets\normalized-wo")
SKIP_NAMES = {name.casefold() for name in skip_names}
UNSW_RAW_NAMES = {f"unsw-nb15_{i}.csv" for i in range(1, 5)}


def column_map(header):
    """Match canonical names and aliases while retaining original CSV names."""
    lookup = {name.strip().lstrip("\ufeff").casefold(): name for name in header}
    mapping = {}
    for canonical in CANONICAL_COLUMNS:
        for name in [canonical, *ALIASES.get(canonical, [])]:
            source = lookup.get(name.strip().casefold())
            if source is not None:
                mapping[canonical] = source
                break
    return mapping


def load_dataframe(path=DEFAULT_INPUT):
    """Read full files once, combine them, and retain file boundaries in attrs."""
    root = Path(path).resolve()
    paths = [root] if root.is_file() else sorted(root.rglob("*.csv"))
    paths = [file for file in paths if file.name.casefold() not in SKIP_NAMES]
    if not paths:
        raise FileNotFoundError(f"No eligible CSV files found in {root}")

    frames, files = [], []
    offset = 0
    for file in paths:
        info = {"file": str(file.relative_to(root)) if root.is_dir() else file.name,
                "start": offset, "stop": offset, "header_ok": False, "error": ""}
        try:
            with file.open("r", encoding="utf-8-sig", newline="") as stream:
                header = next(csv.reader(stream), [])
            info["header_ok"] = header == CANONICAL_COLUMNS
            mapping = column_map(header)
            inject = (file.name.casefold() in UNSW_RAW_NAMES
                      and len(header) == len(UNSW_RAW_HEADERS)
                      and len(useful_columns.intersection(mapping)) < 2)
            if inject:
                header = UNSW_RAW_HEADERS
                mapping = column_map(header)
            if not header or len(set(header)) != len(header):
                raise ValueError("Missing or duplicate CSV column names")
            if len(useful_columns.intersection(mapping)) < 2:
                raise ValueError("Fewer than two recognizable network-flow columns")
            table = arrow_csv.read_csv(
                str(file),
                read_options=arrow_csv.ReadOptions(column_names=header if inject else None),
                convert_options=arrow_csv.ConvertOptions(
                    column_types={column: pa.string() for column in header},
                    strings_can_be_null=False,
                ),
            )
            frame = table.to_pandas(types_mapper=pd.ArrowDtype)
            frame = frame.rename(columns={source: target for target, source in mapping.items()})
            frame = frame.reindex(columns=CANONICAL_COLUMNS, fill_value="")
            frames.append(frame)
            offset += len(frame)
            info["stop"] = offset
        except (OSError, ValueError, UnicodeError, csv.Error) as error:
            info["error"] = str(error)
        files.append(info)

    data = (pd.concat(frames, ignore_index=True, copy=False)
            if frames else pd.DataFrame(columns=CANONICAL_COLUMNS))
    data.attrs["files"] = files
    return data
