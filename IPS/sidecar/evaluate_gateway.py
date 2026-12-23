"""Compare host and gateway policy on saved labeled flows without an enforcer."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from aegis_ids_paths import CHAMPION_DIR
from IPS.contracts.schemas import IDSAlertEvent
from IPS.sidecar.gateway import GatewayConfig, select_gateway_target
from IPS.sidecar.guardrails import HostProtectionDetector
from IPS.sidecar.policy import PolicyConfig, PolicyEngine
from models.xgboost_final.inference import load_detector, predict_flows


def sample_flows(path: Path, per_class: int, seed: int) -> pd.DataFrame:
    parquet = pq.ParquetFile(path)
    rng = np.random.default_rng(seed)
    pools = {0: [], 1: []}
    for index in range(parquet.num_row_groups):
        frame = parquet.read_row_group(index).to_pandas()
        for label, pool in pools.items():
            rows = frame.loc[frame["label"] == label]
            if len(rows):
                pool.append(rows.sample(min(len(rows), per_class), random_state=int(rng.integers(2**31))))
    samples = []
    for pool in pools.values():
        if pool:
            rows = pd.concat(pool, ignore_index=True)
            samples.append(rows.sample(min(len(rows), per_class), random_state=seed))
    if not samples:
        raise ValueError(f"{path} has no binary-labeled flows")
    return pd.concat(samples, ignore_index=True)


def evaluate(path: Path, detector: dict, per_class: int, seed: int) -> dict:
    flows = sample_flows(path, per_class, seed)
    start = time.perf_counter()
    predictions = predict_flows(flows, detector)
    score_ms = (time.perf_counter() - start) * 1000
    # A fixed fixture topology for qualifying evidence. Model features above
    # retain original transport fields. No saved flow is sent to any sidecar.
    config = GatewayConfig(
        ingress="client0", egress="server0", client_network="10.31.0.0/24",
        server_network="10.32.0.0/24", clients={"10.31.0.10"}, servers={"10.32.0.20"},
        service_ports={80, 443, 8080}, protected_networks={"10.31.0.1/32", "10.32.0.1/32"},
        ids_socket=Path.cwd() / "unused.sock",
    )
    protection = HostProtectionDetector(system_detector=lambda: {})
    host = PolicyEngine(PolicyConfig(block_threshold=detector["contract"]["threshold"]))
    counts = {0: Counter(), 1: Counter()}
    now = 1_000.0
    for index, row in flows.iterrows():
        expected = int(row["label"])
        pred = predictions.iloc[index]
        counter = counts[expected]
        counter["flows"] += 1
        event = {
            "origin": "offline_replay", "model": "xgboost", "policy": "classifier_only",
            "src_ip": "10.31.0.10", "dst_ip": "10.32.0.20", "protocol": row["protocol"],
            "src_port": int(row["src_port"]) if pd.notna(row["src_port"]) else None,
            "dst_port": int(row["dst_port"]) if pd.notna(row["dst_port"]) else None,
            "attack_score": float(pred["attack_score"]), "predicted_label": int(pred["label"]),
            "alert": bool(pred["alert"]), "alert_level": str(pred["alert_level"]),
            "status": str(pred["status"]),
        }
        parsed = IDSAlertEvent.from_aegis_record(event)
        counter["classifier_alerts"] += int(parsed.alert)
        decision = host.evaluate(parsed, now=now + 61 * index)
        protected, _ = protection.is_protected(
            event["src_ip"], src_port=event["src_port"], dst_port=event["dst_port"],
        )
        counter["legacy_host_candidates"] += int(decision.action == "TEMP_BLOCK_IP" and not protected)
        target, _ = select_gateway_target(config, protection, parsed, event, trusted=False, now=now)
        counter["replay_gateway_candidates"] += int(target is not None)
        fixture = {
            **event, "origin": "live",
            "capture_evidence": {
                "event_id": uuid.uuid4().hex, "session_id": uuid.uuid4().hex,
                "interface": "client0", "tcp_opener": True, "tcp_handshake": True,
                "capture_complete": True, "stopping": False,
                "first_packet_at": now - 1, "last_packet_at": now - 0.2,
                "completed_at": now - 0.1, "scored_at": now,
            },
        }
        target, _ = select_gateway_target(config, protection, parsed, fixture, trusted=True, now=now)
        counter["counterfactual_gateway_candidates"] += int(target is not None)
    return {"cohort": path.name, "benign": counts[0], "attack": counts[1], "batch_score_ms": round(score_ms, 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", nargs="+", type=Path)
    parser.add_argument("--champion", type=Path, default=CHAMPION_DIR)
    parser.add_argument("--per-class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Write JSON to a new file")
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be positive")
    detector = load_detector(args.champion)
    report = json.dumps([evaluate(path, detector, args.per_class, args.seed) for path in args.parquet], indent=2)
    if args.output is None:
        print(report)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(report + "\n")


if __name__ == "__main__":
    main()
