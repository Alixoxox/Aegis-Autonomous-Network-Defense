from pathlib import Path
import csv
import re
from utils.schema import CANONICAL_COLUMNS, ALIASES, UNSW_RAW_HEADERS, skip_names, useful_columns

# CONFIG
BASE_DIR = Path(r"C:\Materials\FYDP - Datasets")
ROOT_FOLDER = BASE_DIR / "raw"
OUTPUT_FOLDER = BASE_DIR / "normalized-wo-stuff"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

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
def create_column_map(fieldnames):
    column_map = {}
    for canonical_name, aliases in ALIASES.items():
        source_column = find_column(fieldnames, aliases)
        if source_column:
            column_map[canonical_name] = source_column
    return column_map

# DETECT FILE TYPE
def should_skip_file(path):
    name = path.name.lower()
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

# PROCESS ONE FILE AT A TIME
def process_file(csv_file, writer):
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
    csv_files = list(ROOT_FOLDER.rglob("*.csv"))
    print(f"Found {len(csv_files)} CSV files")
    print(f"Output Directory: {OUTPUT_FOLDER}")
    print()

    total_rows = 0
    processed_files = 0
    skipped_files = 0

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
    print(f"Total rows      : {total_rows}")

if __name__ == "__main__":
    main()