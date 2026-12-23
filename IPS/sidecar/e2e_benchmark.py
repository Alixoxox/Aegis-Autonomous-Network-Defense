"""Offline IDS-to-IPS benchmark with simulated enforcement.

Validates and times the full path:
    packets -> StatefulFlowAggregator -> Champion ModelEngine -> flow_scored event
    -> IPS Sidecar (PolicyEngine + GuardrailsManager + SimulatedEnforcer + SQLite)
    -> verified block -> manual unblock & TTL auto-expiry restoration.

Each run writes JSON, Markdown and a simulated sidecar SQLite database.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from aegis_ids_paths import CANONICAL_DIR

DEFAULT_CANONICAL_TEST_PARQUET = CANONICAL_DIR / "test.parquet"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "verification"



def _build_packet_probe_flows(agg: Any) -> Tuple[int, List[Dict[str, Any]]]:
    """Feed synthetic benign + attack Scapy packets through StatefulFlowAggregator."""
    from scapy.all import IP, Raw, TCP, UDP

    pkts = []
    # Benign TCP HTTP exchange
    p1 = IP(src="198.51.100.201", dst="10.0.2.15") / TCP(sport=50100, dport=443, flags="S", seq=100)
    p1.time = 1000.00
    p2 = IP(src="10.0.2.15", dst="198.51.100.201") / TCP(sport=443, dport=50100, flags="SA", seq=200, ack=101)
    p2.time = 1000.01
    p3 = IP(src="198.51.100.201", dst="10.0.2.15") / TCP(sport=50100, dport=443, flags="PA", seq=101, ack=201) / Raw(b"GET / HTTP/1.1\r\n\r\n")
    p3.time = 1000.02
    p4 = IP(src="198.51.100.201", dst="10.0.2.15") / TCP(sport=50100, dport=443, flags="FA", seq=119, ack=201)
    p4.time = 1000.05
    # Benign UDP DNS query
    p5 = IP(src="198.51.100.202", dst="10.0.2.15") / UDP(sport=5353, dport=53) / Raw(b"dnsquery")
    p5.time = 1000.10
    pkts.extend([p1, p2, p3, p4, p5])

    # Simulated SYN scan burst from attacker IP
    for i in range(12):
        pkt = IP(src="203.0.113.201", dst="10.0.2.15") / TCP(
            sport=42000 + i, dport=80 + i, flags="S", seq=1000 + i
        )
        pkt.time = 1001.00 + i * 0.002
        pkts.append(pkt)

    finalized: List[Dict[str, Any]] = []
    for pkt in pkts:
        finalized.extend(agg.ingest_packet(pkt))
    finalized.extend(agg.flush_all())
    rows = agg.to_canonical_rows(finalized, source_dataset="e2e_packet_probe")
    return len(pkts), rows


def _sample_canonical_flows(
    parquet_path: Path,
    *,
    n_benign: int = 200,
    n_attack: int = 200,
    seed: int = 42,
) -> Tuple[pd.DataFrame, str]:
    """Deterministically sample stratified benign & attack flows across row groups."""
    if not parquet_path.is_file():
        return pd.DataFrame(), "missing"

    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed)
    pf = pq.ParquetFile(parquet_path)
    num_rgs = pf.num_row_groups
    if num_rgs == 0:
        return pd.DataFrame(), "empty"

    # Sample evenly across row groups to capture diverse datasets/attack families.
    sample_rg_indices = sorted(
        {int(round(i)) for i in np.linspace(0, num_rgs - 1, min(num_rgs, 24))}
    )
    benign_parts: List[pd.DataFrame] = []
    attack_parts: List[pd.DataFrame] = []

    per_rg_benign = max(12, int(np.ceil((n_benign * 2) / len(sample_rg_indices))))
    per_rg_attack = max(12, int(np.ceil((n_attack * 2) / len(sample_rg_indices))))

    for rg_idx in sample_rg_indices:
        df_rg = pf.read_row_group(rg_idx).to_pandas()
        if "label" not in df_rg.columns:
            continue
        b_df = df_rg[df_rg["label"] == 0]
        a_df = df_rg[df_rg["label"] == 1]
        if len(b_df) > 0:
            take_b = min(per_rg_benign, len(b_df))
            benign_parts.append(b_df.sample(n=take_b, random_state=int(rng.integers(0, 1_000_000))))
        if len(a_df) > 0:
            take_a = min(per_rg_attack, len(a_df))
            attack_parts.append(a_df.sample(n=take_a, random_state=int(rng.integers(0, 1_000_000))))

    if not benign_parts or not attack_parts:
        return pd.DataFrame(), "insufficient_classes"

    benign_pool = pd.concat(benign_parts, ignore_index=True)
    attack_pool = pd.concat(attack_parts, ignore_index=True)

    benign_sample = benign_pool.sample(
        n=min(n_benign, len(benign_pool)),
        random_state=seed,
    ).copy()
    attack_sample = attack_pool.sample(
        n=min(n_attack, len(attack_pool)),
        random_state=seed + 1,
    ).copy()

    # Assign disjoint synthetic public client/attacker IPs so allowlists do not hide blocks.
    benign_sample["src_ip"] = [
        f"198.51.100.{(i % 20) + 1}" for i in range(len(benign_sample))
    ]
    benign_sample["dst_ip"] = "10.0.2.15"
    benign_sample["dst_port"] = benign_sample["dst_port"].fillna(443)

    attack_sample["src_ip"] = [
        f"203.0.113.{(i % 20) + 1}" for i in range(len(attack_sample))
    ]
    attack_sample["dst_ip"] = "10.0.2.15"
    attack_sample["dst_port"] = attack_sample["dst_port"].fillna(80)

    combined = pd.concat([benign_sample, attack_sample], ignore_index=True)
    return combined, str(parquet_path)


def _render_markdown(results: Dict[str, Any]) -> str:
    cfg = results["config"]
    pipe = results["pipeline_probe"]
    det = results["detection_and_prevention"]
    lat = results["latency_ms"]
    enf = results["enforcement_and_restoration"]
    db = results["persistence"]

    lines = [
        "# AEGIS Offline IDS-to-IPS Benchmark",
        "",
        "## Configuration",
        f"- **Model / Policy**: `{cfg['active_model']}` / `{cfg['active_policy']}` (threshold `{cfg['threshold']:.6f}`)",
        f"- **Hybrid Novelty Available**: `{cfg['novelty_available']}`",
        f"- **IPS Mode**: `{cfg['ips_mode']}` (default TTL `{cfg['ttl_sec']}s`)",
        f"- **Flow Source**: `{cfg['flow_source']}`",
        f"- **Seed**: `{cfg['seed']}`",
        "",
        "## Packet -> Flow Pipeline Probe (Scapy -> StatefulFlowAggregator)",
        f"- **Packets Ingested**: `{pipe['packets_ingested']}`",
        f"- **Flows Finalized & Scored**: `{pipe['flows_finalized']}`",
        f"- **Decisions Logged**: `{pipe['decisions_logged']}`",
        "",
        "## Detection, Prevention & Legitimate Traffic Impact",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Benign flows evaluated | {det['benign_flows']} ({det['unique_benign_ips']} unique IPs) |",
        f"| Attack flows evaluated | {det['attack_flows']} ({det['unique_attack_ips']} unique IPs) |",
        f"| Attack detection rate (flow alert rate) | {det['attack_detection_rate'] * 100:.2f}% |",
        f"| Attack IP block rate | {det['attack_ip_block_rate'] * 100:.2f}% ({det['blocked_attack_ips']}/{det['unique_attack_ips']} IPs) |",
        f"| Benign false-alert rate | {det['benign_false_alert_rate'] * 100:.2f}% |",
        f"| Benign false-block rate (IPs) | {det['benign_false_block_rate'] * 100:.2f}% ({det['false_blocked_benign_ips']}/{det['unique_benign_ips']} IPs) |",
        f"| Legitimate traffic availability (1 - false-block rate) | {det['legitimate_traffic_availability'] * 100:.2f}% |",
        "",
        "## Measured Latency (ms per flow)",
        "",
        "| Stage | Mean (ms) | p95 (ms) |",
        "|---|---:|---:|",
        f"| IDS detection (`ModelEngine.score_flows`) | {lat['detection_mean_ms']:.4f} | {lat['detection_p95_ms']:.4f} |",
        f"| IPS decision & enforcement (`process_ids_event`) | {lat['ips_response_mean_ms']:.4f} | {lat['ips_response_p95_ms']:.4f} |",
        f"| Combined end-to-end | {lat['end_to_end_mean_ms']:.4f} | {lat['end_to_end_p95_ms']:.4f} |",
        "",
        "## Enforcement & Restoration Proof",
        f"- **Active blocked IPs (enforcer == SQLite)**: `{enf['active_blocks_enforcer']}` == `{enf['active_blocks_db']}` (`in_sync={enf['enforcer_db_in_sync']}`)",
        f"- **Simulated drop check on blocked attacker IP**: `dropped={enf['blocked_attacker_would_drop']}`",
        f"- **Manual unblock verification**: `{enf['manual_unblock_ip']}` -> `success={enf['manual_unblock_success']}`, active count after unblock `{enf['active_after_manual_unblock']}`",
        f"- **TTL auto-expiry restoration**: `{enf['ttl_expired_count']}` expired, active count after TTL expiry `{enf['active_after_ttl_expiry']}`",
        "",
        "## SQLite Persistence Audit",
        f"- **DB Path**: `{db['db_path']}`",
        f"- **Alerts persisted**: `{db['total_alerts']}`",
        f"- **Decisions persisted**: `{db['total_decisions']}`",
        f"- **Decisions by action**: `{json.dumps(db['decisions_by_action'])}`",
        "",
        "## Notes",
        "- Evaluated in `simulated` IPS mode so no host OS Windows Firewall rules were modified.",
        "- Detection latency reflects per-flow Champion XGBoost scoring after flow finalization; live packet capture idle/active timeouts add flow-completion delay in streaming deployments.",
        "",
    ]
    return "\n".join(lines)


def run_live_e2e_benchmark(
    *,
    parquet_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    n_benign: int = 200,
    n_attack: int = 200,
    ttl_sec: int = 60,
    seed: int = 42,
) -> Dict[str, Any]:
    """Score synthetic packet objects and saved flows through a simulated sidecar."""
    from demo.backend.flows.aggregator import StatefulFlowAggregator
    from demo.backend.inference.engine import ModelEngine
    from IPS.sidecar.app import SidecarRuntime
    from IPS.sidecar.guardrails import HostProtectionDetector
    from IPS.sidecar.policy import PolicyConfig

    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_ROOT / f"offline-e2e-{uuid.uuid4().hex}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise FileExistsError(f"Choose a fresh benchmark output directory: {out_dir}")
    db_path = out_dir / "e2e_sidecar.db"

    model_engine = ModelEngine()
    model_engine.ensure_loaded()
    model_status = model_engine.get_status()
    active_model = str(model_status["active_model"])
    active_policy = str(model_status["active_policy"])
    threshold = float(model_status["threshold"])

    policy_cfg = PolicyConfig(
        block_threshold=threshold,
        repeat_alert_count=3,
        repeat_window_sec=60.0,
        default_ttl_sec=int(ttl_sec),
        critical_ttl_sec=int(ttl_sec),
    )
    runtime = SidecarRuntime(
        db_path=db_path,
        enable_ids_subscriber=False,
        outputs_dir=out_dir,
        policy_config=policy_cfg,
        protection_detector=HostProtectionDetector(system_detector=lambda: {}),
    )
    runtime.store.init_db()

    try:
        runtime.set_mode("simulated", now=1000.0)

        # 1. Packet-level probe: Scapy packets -> StatefulFlowAggregator -> ModelEngine -> SidecarRuntime
        agg = StatefulFlowAggregator(idle_timeout=5.0, active_timeout=10.0)
        packets_ingested, probe_rows = _build_packet_probe_flows(agg)
        probe_decisions = 0
        if probe_rows:
            probe_df = pd.DataFrame(probe_rows)
            probe_scored = model_engine.score_flows(probe_df)
            probe_preds = probe_scored["predictions"]
            for idx, row in enumerate(probe_rows):
                pred = probe_preds.iloc[idx]
                payload = {
                    "timestamp": row.get("timestamp"),
                    "src_ip": row.get("src_ip"),
                    "src_port": row.get("src_port"),
                    "dst_ip": row.get("dst_ip"),
                    "dst_port": row.get("dst_port"),
                    "protocol": row.get("protocol"),
                    "attack_score": float(pred["attack_score"]),
                    "novelty_score": (
                        None if pd.isna(pred["novelty_score"]) else float(pred["novelty_score"])
                    ),
                    "predicted_label": int(pred["label"]),
                    "is_unknown": bool(pred["is_unknown"]),
                    "alert": bool(pred["alert"]),
                    "alert_level": str(pred["alert_level"]),
                    "status": str(pred["status"]),
                    "model": probe_scored["model"],
                    "policy": probe_scored["policy"],
                    "origin": "live_packet_probe",
                }
                runtime.process_ids_event(payload, now=1000.0 + idx * 0.01)
                probe_decisions += 1
        # Clear probe blocks before measuring the stratified flow corpus
        runtime.rollback_all_blocks(reason="probe_complete", now=1010.0)

        # 2. Stratified canonical flow replay (real benign + attack flows scored by Champion)
        target_parquet = (
            Path(parquet_path) if parquet_path is not None else DEFAULT_CANONICAL_TEST_PARQUET
        )
        sample_df, flow_source = _sample_canonical_flows(
            target_parquet, n_benign=n_benign, n_attack=n_attack, seed=seed
        )
        if sample_df.empty:
            raise RuntimeError(f"Could not sample canonical flows from {target_parquet} ({flow_source})")

        # Shuffle deterministically to mimic mixed live traffic arrival
        sample_df = sample_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

        detection_latencies: List[float] = []
        ips_latencies: List[float] = []
        e2e_latencies: List[float] = []

        benign_total = 0
        benign_alerts = 0
        attack_total = 0
        attack_alerts = 0

        benign_ips = sorted(set(sample_df.loc[sample_df["label"] == 0, "src_ip"].astype(str)))
        attack_ips = sorted(set(sample_df.loc[sample_df["label"] == 1, "src_ip"].astype(str)))
        blocked_benign_ips: set[str] = set()
        blocked_attack_ips: set[str] = set()

        base_ts = 2000.0
        for idx in range(len(sample_df)):
            row_df = sample_df.iloc[[idx]]
            row = sample_df.iloc[idx]
            gt = int(row["label"])
            src_ip = str(row["src_ip"])

            t_det_start = time.perf_counter()
            scored = model_engine.score_flows(row_df)
            det_ms = (time.perf_counter() - t_det_start) * 1000.0

            pred = scored["predictions"].iloc[0]
            alert_flag = bool(pred["alert"])
            if gt == 0:
                benign_total += 1
                if alert_flag:
                    benign_alerts += 1
            else:
                attack_total += 1
                if alert_flag:
                    attack_alerts += 1

            payload = {
                "timestamp": base_ts + idx * 0.05,
                "src_ip": src_ip,
                "src_port": None if pd.isna(row.get("src_port")) else int(row.get("src_port")),
                "dst_ip": str(row.get("dst_ip") or "10.0.2.15"),
                "dst_port": None if pd.isna(row.get("dst_port")) else int(row.get("dst_port")),
                "protocol": None if pd.isna(row.get("protocol")) else str(row.get("protocol")),
                "attack_score": float(pred["attack_score"]),
                "novelty_score": (
                    None if pd.isna(pred["novelty_score"]) else float(pred["novelty_score"])
                ),
                "predicted_label": int(pred["label"]),
                "is_unknown": bool(pred["is_unknown"]),
                "alert": alert_flag,
                "alert_level": str(pred["alert_level"]),
                "status": str(pred["status"]),
                "model": scored["model"],
                "policy": scored["policy"],
                "latency_ms": round(det_ms, 4),
                "origin": "live_e2e_benchmark",
            }

            t_ips_start = time.perf_counter()
            outcome = runtime.process_ids_event(payload, now=base_ts + idx * 0.05)
            ips_ms = (time.perf_counter() - t_ips_start) * 1000.0

            if outcome["execution_status"] in ("blocked", "refreshed"):
                if gt == 0:
                    blocked_benign_ips.add(src_ip)
                else:
                    blocked_attack_ips.add(src_ip)

            detection_latencies.append(det_ms)
            ips_latencies.append(ips_ms)
            e2e_latencies.append(det_ms + ips_ms)

        # 3. Verify enforcement & restoration
        enforcer_active_ips = set(runtime.guardrails.enforcer.list_active_ips())
        db_active_ips = {b["ip"] for b in runtime.store.list_blocks(active_only=True)}
        enforcer_db_in_sync = enforcer_active_ips == db_active_ips

        sample_blocked_ip = sorted(blocked_attack_ips)[0] if blocked_attack_ips else None
        blocked_attacker_would_drop = (
            sample_blocked_ip in enforcer_active_ips if sample_blocked_ip else False
        )

        manual_unblock_success = False
        active_after_manual_unblock = len(enforcer_active_ips)
        if sample_blocked_ip is not None:
            ub_res = runtime.unblock_ip(
                sample_blocked_ip,
                reason="e2e_restoration_check",
                now=base_ts + 50.0,
            )
            manual_unblock_success = bool(ub_res["success"])
            active_after_manual_unblock = int(ub_res["active_count"])

        # Advance time beyond TTL and confirm automatic expiry restores remaining traffic
        expired_records = runtime.expire_due_blocks(
            now=base_ts + len(sample_df) * 0.05 + ttl_sec + 10.0
        )
        active_after_ttl_expiry = len(runtime.guardrails.enforcer.list_active_ips())

        metrics = runtime.store.get_metrics()
        false_block_rate = len(blocked_benign_ips) / float(max(len(benign_ips), 1))

        results: Dict[str, Any] = {
            "config": {
                "active_model": active_model,
                "active_policy": active_policy,
                "threshold": threshold,
                "novelty_available": bool(model_status["novelty_available"]),
                "ips_mode": runtime.guardrails.mode,
                "ttl_sec": int(ttl_sec),
                "flow_source": flow_source,
                "seed": int(seed),
            },
            "pipeline_probe": {
                "packets_ingested": packets_ingested,
                "flows_finalized": len(probe_rows),
                "decisions_logged": probe_decisions,
            },
            "detection_and_prevention": {
                "benign_flows": benign_total,
                "attack_flows": attack_total,
                "unique_benign_ips": len(benign_ips),
                "unique_attack_ips": len(attack_ips),
                "benign_false_alerts": benign_alerts,
                "attack_detections": attack_alerts,
                "attack_detection_rate": round(attack_alerts / float(max(attack_total, 1)), 4),
                "benign_false_alert_rate": round(benign_alerts / float(max(benign_total, 1)), 4),
                "blocked_attack_ips": len(blocked_attack_ips),
                "attack_ip_block_rate": round(
                    len(blocked_attack_ips) / float(max(len(attack_ips), 1)), 4
                ),
                "false_blocked_benign_ips": len(blocked_benign_ips),
                "benign_false_block_rate": round(false_block_rate, 4),
                "legitimate_traffic_availability": round(1.0 - false_block_rate, 4),
            },
            "latency_ms": {
                "detection_mean_ms": round(float(np.mean(detection_latencies)), 4),
                "detection_p95_ms": round(float(np.percentile(detection_latencies, 95)), 4),
                "ips_response_mean_ms": round(float(np.mean(ips_latencies)), 4),
                "ips_response_p95_ms": round(float(np.percentile(ips_latencies, 95)), 4),
                "end_to_end_mean_ms": round(float(np.mean(e2e_latencies)), 4),
                "end_to_end_p95_ms": round(float(np.percentile(e2e_latencies, 95)), 4),
            },
            "enforcement_and_restoration": {
                "active_blocks_enforcer": len(enforcer_active_ips),
                "active_blocks_db": len(db_active_ips),
                "enforcer_db_in_sync": enforcer_db_in_sync,
                "blocked_attacker_would_drop": blocked_attacker_would_drop,
                "manual_unblock_ip": sample_blocked_ip,
                "manual_unblock_success": manual_unblock_success,
                "active_after_manual_unblock": active_after_manual_unblock,
                "ttl_expired_count": len(expired_records),
                "active_after_ttl_expiry": active_after_ttl_expiry,
            },
            "persistence": {
                "db_path": str(db_path),
                "total_alerts": metrics["total_alerts"],
                "total_decisions": metrics["total_decisions"],
                "decisions_by_action": metrics["decisions_by_action"],
            },
        }

        (out_dir / "e2e_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        (out_dir / "e2e_report.md").write_text(
            _render_markdown(results), encoding="utf-8"
        )
        return results
    finally:
        runtime.rollback_all_blocks(reason="benchmark_cleanup")
        runtime.store.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the offline IDS-to-IPS benchmark with simulated enforcement."
    )
    parser.add_argument("--parquet", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, help="Fresh directory for the simulated benchmark")
    parser.add_argument("--n-benign", type=int, default=200)
    parser.add_argument("--n-attack", type=int, default=200)
    parser.add_argument("--ttl-sec", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    results = run_live_e2e_benchmark(
        parquet_path=args.parquet,
        output_dir=args.output_dir,
        n_benign=args.n_benign,
        n_attack=args.n_attack,
        ttl_sec=args.ttl_sec,
        seed=args.seed,
    )
    print(f"Offline benchmark written to {Path(results['persistence']['db_path']).parent}")
    print(json.dumps(results["detection_and_prevention"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
