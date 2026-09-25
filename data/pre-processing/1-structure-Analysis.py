from pathlib import Path

# Change this to your main dataset folder
ROOT_FOLDER = Path(r"C:\Materials\FYDP - Datasets")

output_file = ROOT_FOLDER / "csv_formats.txt"

with open(output_file, "w", encoding="utf-8", errors="replace") as out:

    for csv_file in ROOT_FOLDER.rglob("*.csv"):
        out.write("=" * 100 + "\n")
        out.write(f"FILE: {csv_file.name}\n")
        out.write(f"LOCATION: {csv_file}\n")
        out.write("=" * 100 + "\n")

        try:
            with open(csv_file, "r", encoding="utf-8", errors="replace") as f:
                for i in range(3):
                    line = f.readline()
                    if not line:
                        break
                    out.write(line)

        except Exception as e:
            out.write(f"ERROR READING FILE: {e}\n")

        out.write("\n\n")

print(f"Done. Results saved to:\n{output_file}")
