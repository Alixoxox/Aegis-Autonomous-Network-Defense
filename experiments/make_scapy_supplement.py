import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.scapy.utils.adaptive import prepare_training_supplement

print(prepare_training_supplement(
    "data/data_repair_v5/canonical/train.parquet",
    "data/variants/scapy_supplement",
    seed=42,
    protocol="main",
    max_attack_rows_per_family=5000,
    flows_per_capture=20,
))
