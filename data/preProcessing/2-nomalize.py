import csv
import argparse
import re
import sys
from pathlib import Path
from itertools import chain

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import NORMALIZED_DIR, RAW_DIR
from data.preProcessing.utils.schema import (
    CANONICAL_COLUMNS, ALIASES, UNSW_RAW_HEADERS, skip_names, useful_columns,
    NEW_DATASET_ALIASES, BOT_IOT_FEATURE_FILE, LITNET_COLUMN_POSITIONS, new_dataset_type,
)

# CONFIG
ROOT_FOLDER = RAW_DIR
OUTPUT_FOLDER = NORMALIZED_DIR

# NORMALIZE COLUMN NAME
def clean_column_name(name):
    name = name.strip()
    name = name.replace("\ufeff", "")
    return name

# FIND COLUMN - returns original column name from fieldnames
def find_column(fieldnames, aliases):
    # Build lookup: cleaned_lower -> original_fieldname
    header_lookup = {
        clean_column_name(col).lower(): col
        for col in fieldnames
    }
    for alias in aliases:
        alias_clean = clean_column_name(alias).lower()
        if alias_clean in header_lookup:
            return header_lookup[alias_clean]
    return None

# CREATE COLUMN MAP - returns canonical_name -> original_fieldname
def create_column_map(fieldnames, dataset=None):
    column_map = {}
    aliases_by_column = {**ALIASES, **NEW_DATASET_ALIASES.get(dataset, {})}
    for canonical_name, aliases in aliases_by_column.items():
        source_column = find_column(fieldnames, aliases)
        if source_column:
            column_map[canonical_name] = source_column
    return column_map

# DETECT FILE TYPE
def should_skip_file(path):
    name = path.name.lower()
    if name == BOT_IOT_FEATURE_FILE.lower() and "bot-iot" in {part.lower() for part in path.parts[:-1]}:
        return True
    if name in skip_names:
        return True
    return False

# NORMALIZE VALUE
def normalize_value(value):
    if value is None:
        return ""
    value = value.strip()
    if value in {"", "-", "?", "nan", "NaN", "null", "None"}:
        return ""
    return value

# Stream the new downloads without altering the legacy reader below.
def process_new_file(csv_file, writer, dataset):
    print(f"Processing: {csv_file}", flush=True)
    # TON-IoT includes long application metadata fields that are not selected.
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
    with open(csv_file, "r", encoding="utf-8-sig", errors="strict", newline="") as f:
        reader = csv.reader(f, strict=True)
        first_row = next(reader, None)
        if first_row is None:
            raise ValueError("Empty input file")
        if dataset == "bot-iot":
            with (csv_file.parent / BOT_IOT_FEATURE_FILE).open(encoding="utf-8-sig", newline="") as metadata:
                fieldnames = next(csv.reader(metadata), [])
            fieldnames = [clean_column_name(name) for name in fieldnames]
            if len(fieldnames) != 35 or len(set(fieldnames)) != 35:
                raise ValueError("Bot-IoT feature definition must contain 35 unique headers")
            rows = chain((first_row,), reader)
        elif dataset == "litnet-2020":
            fieldnames = [f"column_{i}" for i in range(85)]
            rows = chain((first_row,), reader)
        elif (dataset == "dapt2020"
              and csv_file.name.lower() == "enp0s3-pvt-thursday.pcap_flow.csv"
              and not find_column(first_row, ["Src IP"])):
            # This download alone omits its header; its public-network sibling
            # supplies the same documented 85-column CICFlowMeter layout.
            header_file = csv_file.parent / "enp0s3-public-thursday.pcap_Flow.csv"
            with header_file.open(encoding="utf-8-sig", newline="") as metadata:
                fieldnames = next(csv.reader(metadata), [])
            if len(fieldnames) != 85:
                raise ValueError("DAPT reference header must contain 85 columns")
            rows = chain((first_row,), reader)
        else:
            fieldnames = first_row
            rows = reader

        if dataset == "litnet-2020":
            source_indices = LITNET_COLUMN_POSITIONS
        else:
            column_map = create_column_map(fieldnames, dataset)
            if len(useful_columns.intersection(column_map)) < 2:
                raise ValueError(f"Unrecognized {dataset} header")
            source_indices = {name: fieldnames.index(source) for name, source in column_map.items()}
        mapped_columns = [(CANONICAL_COLUMNS.index(name), index) for name, index in source_indices.items()]
        expected_width = len(fieldnames)
        source_index = CANONICAL_COLUMNS.index("source_dataset")
        timestamp_index = CANONICAL_COLUMNS.index("timestamp")
        # DictWriter's underlying CSV writer accepts an ordered row directly.
        write_row = writer.writer.writerow
        count = 0
        for row in rows:
            if len(row) != expected_width:
                raise ValueError(f"CSV record {count + 1}: expected {expected_width} fields, got {len(row)}")
            output = [""] * len(CANONICAL_COLUMNS)
            for target, source in mapped_columns:
                output[target] = normalize_value(row[source])
            if dataset == "litnet-2020":
                date = [normalize_value(value) for value in row[1:7]]
                if all(date):
                    output[timestamp_index] = f"{date[0]}-{date[1]}-{date[2]} {date[3]}:{date[4]}:{date[5]}"
            output[source_index] = csv_file.name
            write_row(output)
            count += 1
            if count % 1_000_000 == 0:
                print(f"  Rows read/written: {count:,}/{count:,}", flush=True)
        print(f"  Rows read/written: {count:,}/{count:,}", flush=True)
        return count

# PROCESS ONE FILE AT A TIME
def process_file(csv_file, writer):
    dataset = new_dataset_type(csv_file)
    if dataset:
        return process_new_file(csv_file, writer, dataset)
    print(f"Processing: {csv_file}")
    try:
        with open(csv_file, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
            # Inject headers for raw UNSW-NB15 files, otherwise read normally
            if re.match(r"UNSW-NB15_[1-4]\.csv", csv_file.name):
                reader = csv.DictReader(f, fieldnames=UNSW_RAW_HEADERS)
            else:
                reader = csv.DictReader(f)

            if not reader.fieldnames:
                print(f"  SKIPPED - no header")
                return 0

            # Use original fieldnames for column mapping (to match row dict keys)
            fieldnames = [col for col in reader.fieldnames if col]
            column_map = create_column_map(fieldnames)

            # Check if we have enough useful columns matched
            matched = useful_columns.intersection(column_map.keys())
            if len(matched) < 2:
                print(f"  SKIPPED - doesn't look like a network flow dataset")
                return 0

            count = 0
            for row in reader:
                output = {}
                for canonical_name in CANONICAL_COLUMNS:
                    if canonical_name == "source_dataset":
                        output[canonical_name] = csv_file.name
                        continue
                    source_column = column_map.get(canonical_name)
                    if source_column:
                        output[canonical_name] = normalize_value(row.get(source_column, ""))
                    else:
                        output[canonical_name] = ""
                writer.writerow(output)
                count += 1

            print(f"  Rows: {count}")
            return count

    except Exception as e:
        print(f"  ERROR: {e}")
        return 0

# MAIN
def main():
    global ROOT_FOLDER, OUTPUT_FOLDER
    parser = argparse.ArgumentParser(description="Normalize established inputs and explicitly recognized new downloads")
    parser.add_argument("--input-dir", type=Path, default=ROOT_FOLDER)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_FOLDER)
    args = parser.parse_args()
    ROOT_FOLDER, OUTPUT_FOLDER = args.input_dir.resolve(), args.output_dir.resolve()
    if not ROOT_FOLDER.is_dir():
        raise SystemExit(f"Input directory does not exist: {ROOT_FOLDER}")
    if ROOT_FOLDER.resolve() == OUTPUT_FOLDER.resolve():
        raise SystemExit("Input and output directories must differ")
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    csv_files = [path for path in ROOT_FOLDER.rglob("*.csv") if path.is_file()]
    print(f"Found {len(csv_files)} CSV files")
    print(f"Output Directory: {OUTPUT_FOLDER}")
    print()

    total_rows = 0
    processed_files = 0
    skipped_files = 0
    failed_files = 0

    for csv_file in csv_files:
        # Skip files already written to the normalized folder
        if OUTPUT_FOLDER in csv_file.parents:
            continue

        # Skip explicit metadata files
        if should_skip_file(csv_file):
            print(f"Skipping metadata: {csv_file.name}")
            skipped_files += 1
            continue

        # Retain folder structure by getting the relative path
        relative_path = csv_file.relative_to(ROOT_FOLDER)
        out_file = OUTPUT_FOLDER / relative_path

        # Create nested directories if they do not exist
        out_file.parent.mkdir(parents=True, exist_ok=True)

        if new_dataset_type(csv_file):
            temporary = out_file.with_suffix(out_file.suffix + ".tmp")
            created = False
            try:
                if out_file.exists():
                    raise FileExistsError(f"Output already exists: {out_file}")
                with open(temporary, "x", encoding="utf-8", newline="") as out:
                    created = True
                    writer = csv.DictWriter(out, fieldnames=CANONICAL_COLUMNS)
                    writer.writeheader()
                    rows = process_file(csv_file, writer)
                if not rows:
                    raise ValueError("Input has no data records")
                temporary.rename(out_file)
                processed_files += 1
                total_rows += rows
            except (OSError, ValueError, csv.Error, UnicodeError) as error:
                failed_files += 1
                print(f"  FAILED: {csv_file}: {error}", flush=True)
            finally:
                if created and temporary.exists():
                    temporary.unlink()
            continue

        with open(out_file, "w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=CANONICAL_COLUMNS)
            writer.writeheader()
            rows = process_file(csv_file, writer)

        if rows > 0:
            processed_files += 1
            total_rows += rows
        else:
            # Delete empty or skipped files to keep the output folder clean
            if out_file.exists():
                out_file.unlink()

    print()
    print("=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"Files processed : {processed_files}")
    print(f"Files skipped   : {skipped_files}")
    print(f"Files failed    : {failed_files}")
    print(f"Total rows      : {total_rows}")
    if failed_files:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
