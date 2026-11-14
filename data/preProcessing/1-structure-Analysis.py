import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import NORMALIZED_DIR

ROOT_FOLDER = NORMALIZED_DIR
ROOT_FOLDER.mkdir(parents=True, exist_ok=True)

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
