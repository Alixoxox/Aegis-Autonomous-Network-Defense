from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import json
import os
import sys
import traceback
from threading import Lock

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"

sys.path.insert(0, str(ROOT))

from models.hybrid.engine import load_hybrid_detector

BUNDLE = Path(
    os.environ.get(
        "AEGIS_MODEL_BUNDLE",
        ROOT / "data/data_repair_v5/tree_behavioral_21/final_model",
    )
).expanduser()

CANONICAL = Path(
    os.environ.get(
        "AEGIS_CANONICAL_DIR",
        ROOT / "data/data_repair_v5/canonical",
    )
).expanduser()

RAW_COLUMNS = [
    "timestamp", "src_ip", "src_port", "dst_ip", "dst_port",
    "protocol", "duration", "fwd_packets", "bwd_packets",
    "fwd_bytes", "bwd_bytes", "flow_bytes_per_sec",
    "flow_packets_per_sec", "fwd_packet_len_mean",
    "bwd_packet_len_mean", "packet_len_min", "packet_len_max",
    "packet_len_mean", "packet_len_std", "flow_iat_mean",
    "flow_iat_std", "flow_iat_max", "flow_iat_min",
    "syn_flag", "ack_flag", "rst_flag", "fin_flag", "psh_flag",
    "label", "attack_category", "attack_technique",
    "source_dataset", "fwd_ip_bytes", "bwd_ip_bytes",
    "attack_family", "family_benign_reserved",
]

detector = None
original_novelty = None
data_cache = None
inference_lock = Lock()


def get_detector():
    global detector, original_novelty
    if detector is None:
        print("Loading verified hybrid model bundle...")
        detector = load_hybrid_detector(BUNDLE)
        original_novelty = detector.novelty
        if detector.preprocessor is None:
            raise RuntimeError("Bundle preprocessor did not load.")
        if detector.classifier is None:
            raise RuntimeError("XGBoost classifier did not load.")
        print("Model bundle loaded.")
    return detector


def load_replay_pool():
    global data_cache
    if data_cache is not None:
        return data_cache

    test_path = CANONICAL / "test.parquet"
    external_path = CANONICAL / "external_test.parquet"

    if not test_path.is_file() or not external_path.is_file():
        raise FileNotFoundError("Required canonical Parquet files are missing.")

    # Read selected row groups spread across the recorded test dataset.
    parquet = pq.ParquetFile(test_path)
    row_groups = sorted(set(
        round(i * (parquet.metadata.num_row_groups - 1) / 7)
        for i in range(8)
    ))

    test_parts = [
        parquet.read_row_group(i, columns=RAW_COLUMNS).to_pandas()
        for i in row_groups
    ]
    test = pd.concat(test_parts, ignore_index=True)
    test["split"] = "test"

    external = pq.read_table(
        external_path, columns=RAW_COLUMNS
    ).to_pandas()
    external["split"] = "unseen_test"

    data_cache = (test, external)
    print(
        f"Replay pool loaded: {len(test):,} test rows, "
        f"{len(external):,} unseen-test rows."
    )
    return data_cache


def truth_value(value):
    if pd.isna(value):
        return 0
    if isinstance(value, (int, float, np.integer, np.floating)):
        return int(float(value) != 0)

    value = str(value).strip().lower()
    return int(value not in {
        "", "0", "benign", "normal", "0.0", "false"
    })


def safe_value(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def make_response(model_name, policy, limit):
    if model_name not in {"xgboost", "hybrid"}:
        raise ValueError("Unknown model selection.")

    if policy not in {
        "classifier_only", "hybrid_full", "hybrid_conservative"
    }:
        raise ValueError("Unknown alert policy.")

    base = get_detector()

    # Select recorded flows deterministically from both datasets.
    test, external = load_replay_pool()
    external_count = min(int(limit * 0.25), len(external))
    test_count = min(limit - external_count, len(test))

    chosen_test = test.sample(
        n=test_count, random_state=431
    ) if test_count else test.head(0)

    chosen_external = external.sample(
        n=external_count, random_state=432
    ) if external_count else external.head(0)

    raw = pd.concat(
        [chosen_test, chosen_external], ignore_index=True
    ).reset_index(drop=True)

    if raw.empty:
        raise RuntimeError("No recorded flows available for replay.")

    # The XGBoost-only option disables novelty scoring.
    base.novelty = original_novelty if model_name == "hybrid" else None
    active_policy = policy if model_name == "hybrid" else "classifier_only"

    transformed = base.preprocessor.transform(raw)
    feature_names = base.preprocessor.get_feature_names_out()
    processed = pd.DataFrame(
        transformed, columns=feature_names, index=raw.index
    )
    model_frame = processed[base.feature_names]

    predictions = base.predict(
        model_frame,
        raw_context=raw,
        alert_policy=active_policy,
    )

    flows = []
    for i, row in raw.iterrows():
        pred = predictions.iloc[i]
        flows.append({
            "src": safe_value(row.get("src_ip")),
            "dst": safe_value(row.get("dst_ip")),
            "dport": safe_value(row.get("dst_port")),
            "ds": safe_value(row.get("source_dataset")),
            "fam": safe_value(row.get("attack_family")),
            "y": truth_value(row.get("label")),
            "split": safe_value(row.get("split")),
            "attack_score": safe_value(pred.get("attack_score")),
            "novelty_score": safe_value(pred.get("novelty_score")),
            "predicted_label": safe_value(pred.get("label")),
            "is_unknown": bool(pred.get("is_unknown", False)),
            "alert": bool(pred.get("alert", False)),
            "alert_level": safe_value(pred.get("alert_level")),
            "status": safe_value(pred.get("status")),
        })

    return {
        "meta": {
            "model": (
                "Hybrid XGBoost + Autoencoder"
                if model_name == "hybrid"
                else "XGBoost classifier only"
            ),
            "alert_policy": active_policy,
            "score_type": "XGBoost raw margin (log-odds), not probability",
            "threshold": float(base.threshold),
            "novelty_threshold": (
                float(base.novelty_threshold)
                if model_name == "hybrid" and base.novelty is not None
                else None
            ),
            "source": "Recorded canonical test and external_test datasets",
            "live_capture": False,
            "actual_network_blocking": False,
            "flow_count": len(flows),
        },
        "flows": flows,
    }


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DEMO), **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path != "/api/replay":
            return super().do_GET()

        try:
            params = parse_qs(parsed.query)
            model_name = params.get("model", ["xgboost"])[0]
            policy = params.get("policy", ["classifier_only"])[0]
            limit = int(params.get("limit", ["1356"])[0])
            limit = max(1, min(limit, 5000))

            with inference_lock:
                result = make_response(model_name, policy, limit)
            body = json.dumps(result, allow_nan=False).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        except Exception as exc:
            traceback.print_exc()
            body = json.dumps({
                "error": str(exc),
                "live_capture": False,
            }).encode("utf-8")

            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


if __name__ == "__main__":
    print("Aegis model-backed dashboard server")
    print("Dashboard: http://127.0.0.1:8000/dashboard_v2.html")
    print("API:       http://127.0.0.1:8000/api/replay")
    ThreadingHTTPServer(("127.0.0.1", 8000), DashboardHandler).serve_forever()
