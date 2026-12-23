"""Continuous live packet capture manager with bounded queues and worker threads."""

from __future__ import annotations

import queue
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
from scapy.all import AsyncSniffer, TCP

from demo.backend.capture.interfaces import resolve_interface
from demo.backend.flows.aggregator import StatefulFlowAggregator
from demo.backend.inference.engine import ModelEngine
from demo.backend.state import EventBroadcaster, StateStore


def _observed_tcp_handshake(packets: list) -> bool:
    first = packets[0][0][TCP]
    next_client_seq = (int(first.seq) + 1) % (2**32)
    next_server_seq = None
    for packet, forward, _, flags in packets[1:]:
        tcp = packet[TCP]
        if not forward and flags & 0x17 == 0x12 and int(tcp.ack) == next_client_seq:
            next_server_seq = (int(tcp.seq) + 1) % (2**32)
        elif forward and flags & 0x17 == 0x10 and next_server_seq is not None:
            if int(tcp.seq) == next_client_seq and int(tcp.ack) == next_server_seq:
                return True
    return False


class CaptureManager:
    """Manages Scapy AsyncSniffer, stateful flow extraction, and async model inference."""

    def __init__(
        self,
        model_engine: ModelEngine,
        state_store: StateStore,
        broadcaster: EventBroadcaster,
        *,
        packet_queue_size: int = 10_000,
        flow_queue_size: int = 2_000,
        idle_timeout: float = 15.0,
        active_timeout: float = 60.0,
        gateway_interface: Optional[str] = None,
    ) -> None:
        self.model_engine = model_engine
        self.state_store = state_store
        self.broadcaster = broadcaster
        self.packet_queue_size = packet_queue_size
        self.flow_queue_size = flow_queue_size
        self.idle_timeout = idle_timeout
        self.active_timeout = active_timeout
        self.gateway_interface = gateway_interface
        self._capture_session = ""
        self._gateway_capture_since = 0.0
        self._last_packet_drop_at = 0.0

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._paused = False
        self._status = "stopped"  # stopped | running | paused | error
        self._last_error: Optional[str] = None
        self._selected_interface: Optional[Dict[str, Any]] = None
        self._started_at: Optional[float] = None

        self._sniffer: Optional[AsyncSniffer] = None
        self._pkt_queue: queue.Queue = queue.Queue(maxsize=packet_queue_size)
        self._flow_queue: queue.Queue = queue.Queue(maxsize=flow_queue_size)
        self._aggregator = StatefulFlowAggregator(
            idle_timeout=idle_timeout,
            active_timeout=active_timeout,
        )
        self._flow_thread: Optional[threading.Thread] = None
        self._infer_thread: Optional[threading.Thread] = None
        self._origin_resolver: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None

        # Capture counters
        self.packets_captured = 0
        self.packets_dropped = 0
        self.capture_errors = 0
        self.last_heartbeat = 0.0

    def set_origin_resolver(self, resolver: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]]) -> None:
        self._origin_resolver = resolver

    def start(self, interface_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if self._status in {"running", "paused"}:
                if interface_id and self._selected_interface and interface_id != self._selected_interface["id"]:
                    raise RuntimeError("Stop current monitoring session before switching network interface.")
                if self._status == "paused":
                    self._gateway_capture_since = time.time()
                    self._paused = False
                    self._status = "running"
                return self.get_status()

            iface = resolve_interface(self.gateway_interface or interface_id)
            if self.gateway_interface and (
                iface["id"] != self.gateway_interface
                or iface["is_loopback"]
                or (interface_id is not None and interface_id != self.gateway_interface)
            ):
                raise ValueError("Gateway capture requires its configured non-loopback interface.")
            self.model_engine.ensure_loaded()

            self._selected_interface = iface
            self._last_error = None
            self._paused = False
            self._stop_event.clear()
            self._pkt_queue = queue.Queue(maxsize=self.packet_queue_size)
            self._flow_queue = queue.Queue(maxsize=self.flow_queue_size)
            self._aggregator = StatefulFlowAggregator(
                idle_timeout=self.idle_timeout,
                active_timeout=self.active_timeout,
            )
            self.packets_captured = 0
            self.packets_dropped = 0
            self._last_packet_drop_at = 0.0
            self.capture_errors = 0
            self._started_at = time.time()
            self._gateway_capture_since = self._started_at
            self._capture_session = uuid.uuid4().hex
            self.last_heartbeat = time.time()

            try:
                self._sniffer = AsyncSniffer(
                    iface=iface["id"],
                    store=False,
                    prn=self._on_packet,
                )
                self._sniffer.start()
            except Exception as exc:
                self._status = "error"
                self._last_error = f"Failed to start packet capture on {iface['name']}: {exc}"
                self.capture_errors += 1
                raise RuntimeError(self._last_error) from exc

            self._flow_thread = threading.Thread(target=self._flow_worker, name="aegis-flow-worker", daemon=True)
            self._infer_thread = threading.Thread(target=self._inference_worker, name="aegis-infer-worker", daemon=True)
            self._flow_thread.start()
            self._infer_thread.start()
            self._status = "running"

        self.broadcaster.emit_sync("monitoring_status", self.get_status())
        return self.get_status()

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            if self._status == "running":
                self._paused = True
                self._status = "paused"
        self.broadcaster.emit_sync("monitoring_status", self.get_status())
        return self.get_status()

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            if self._status == "paused":
                self._gateway_capture_since = time.time()
                self._paused = False
                self._status = "running"
        self.broadcaster.emit_sync("monitoring_status", self.get_status())
        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            if self._status == "stopped":
                return self.get_status()
            self._stop_event.set()
            sniffer = self._sniffer
            self._sniffer = None
            if sniffer is not None:
                try:
                    sniffer.stop()
                except Exception:
                    pass
            flow_t = self._flow_thread
            infer_t = self._infer_thread
            self._flow_thread = None
            self._infer_thread = None

        if flow_t is not None and flow_t.is_alive():
            flow_t.join(timeout=3.0)
        if infer_t is not None and infer_t.is_alive():
            infer_t.join(timeout=3.0)

        with self._lock:
            self._paused = False
            self._status = "stopped"

        self.broadcaster.emit_sync("monitoring_status", self.get_status())
        return self.get_status()

    def _on_packet(self, pkt: Any) -> None:
        if self._paused or self._stop_event.is_set():
            return
        self.packets_captured += 1
        try:
            self._pkt_queue.put_nowait(pkt)
        except queue.Full:
            self.packets_dropped += 1
            self._last_packet_drop_at = time.time()

    def _enqueue_flows(self, flows: List[Dict[str, Any]], *, stopping: bool = False) -> None:
        if not flows:
            return
        rows = self._aggregator.to_canonical_rows(flows, source_dataset="live_capture")
        for row, flow in zip(rows, (flow for flow in flows if not flow.get("event_only"))):
            if self.gateway_interface:
                first, forward, _, flags = flow["packets"][0]
                last = flow["packets"][-1][0]
                opener = bool(flow["protocol"] == "tcp" and forward and flags & 0x17 == 0x02)
                row["capture_evidence"] = {
                    "event_id": uuid.uuid4().hex,
                    "session_id": self._capture_session,
                    "interface": self.gateway_interface,
                    "first_packet_at": float(first.time),
                    "last_packet_at": float(last.time),
                    "completed_at": time.time(),
                    "tcp_opener": opener,
                    "tcp_handshake": opener and _observed_tcp_handshake(flow["packets"]),
                    "capture_complete": not flow.get("capacity_evicted", False),
                    "stopping": stopping or self._paused or self._stop_event.is_set()
                    or float(first.time) < self._gateway_capture_since,
                }
            try:
                self._flow_queue.put_nowait(row)
            except queue.Full:
                self.packets_dropped += 1

    def _flow_worker(self) -> None:
        last_flush = time.time()
        last_tick = time.time()
        try:
            while not self._stop_event.is_set():
                self.last_heartbeat = time.time()
                try:
                    pkt = self._pkt_queue.get(timeout=0.3)
                    finalized = self._aggregator.ingest_packet(pkt)
                    self._enqueue_flows(finalized)
                except queue.Empty:
                    pass

                now = time.time()
                if now - last_flush >= 1.0:
                    expired = self._aggregator.flush_expired(now)
                    self._enqueue_flows(expired)
                    last_flush = now

                if now - last_tick >= 1.5:
                    self.broadcaster.emit_sync("stats_tick", self.get_status())
                    last_tick = now
        except Exception as exc:
            self.capture_errors += 1
            self._last_error = f"Flow worker error: {exc}"
        finally:
            remaining = self._aggregator.flush_all()
            self._enqueue_flows(remaining, stopping=True)

    def _inference_worker(self) -> None:
        while not self._stop_event.is_set() or not self._flow_queue.empty():
            batch: List[Dict[str, Any]] = []
            try:
                first = self._flow_queue.get(timeout=0.3)
                batch.append(first)
                while len(batch) < 64:
                    batch.append(self._flow_queue.get_nowait())
            except queue.Empty:
                pass

            if not batch:
                continue

            try:
                df = pd.DataFrame(batch)
                res = self.model_engine.score_flows(df)
                scored_at = time.time()
                preds = res["predictions"]
                latency_per_flow = res["per_flow_latency_ms"]

                records: List[Dict[str, Any]] = []
                for idx, row in enumerate(batch):
                    pred = preds.iloc[idx]
                    origin_info = (
                        self._origin_resolver(row)
                        if self._origin_resolver is not None
                        else {"origin": "live"}
                    )
                    record = {
                        "timestamp": row.get("timestamp"),
                        "src_ip": row.get("src_ip"),
                        "src_port": row.get("src_port"),
                        "dst_ip": row.get("dst_ip"),
                        "dst_port": row.get("dst_port"),
                        "protocol": row.get("protocol"),
                        "duration": row.get("duration"),
                        "fwd_packets": row.get("fwd_packets"),
                        "bwd_packets": row.get("bwd_packets"),
                        "fwd_bytes": row.get("fwd_bytes"),
                        "bwd_bytes": row.get("bwd_bytes"),
                        "flow_packets_per_sec": row.get("flow_packets_per_sec"),
                        "flow_bytes_per_sec": row.get("flow_bytes_per_sec"),
                        "syn_flag": row.get("syn_flag"),
                        "ack_flag": row.get("ack_flag"),
                        "rst_flag": row.get("rst_flag"),
                        "fin_flag": row.get("fin_flag"),
                        "attack_score": float(pred["attack_score"]),
                        "novelty_score": (
                            None if pd.isna(pred["novelty_score"]) else float(pred["novelty_score"])
                        ),
                        "predicted_label": int(pred["label"]),
                        "is_unknown": bool(pred["is_unknown"]),
                        "alert": bool(pred["alert"]),
                        "alert_level": str(pred["alert_level"]),
                        "status": str(pred["status"]),
                        "model": res["model"],
                        "policy": res["policy"],
                        "latency_ms": latency_per_flow,
                        **origin_info,
                    }
                    if "capture_evidence" in row:
                        evidence = row["capture_evidence"]
                        record["capture_evidence"] = {
                            **evidence,
                            "scored_at": scored_at,
                            "capture_complete": evidence["capture_complete"]
                            and evidence["first_packet_at"] > self._last_packet_drop_at,
                            "stopping": evidence["stopping"] or self._paused
                            or self._stop_event.is_set()
                            or evidence["first_packet_at"] < self._gateway_capture_since,
                        }
                    records.append(record)

                enriched = self.state_store.record_flows(records, res["total_latency_ms"])
                for item in enriched:
                    self.broadcaster.emit_sync("flow_scored", item)
            except Exception as exc:
                self.capture_errors += 1
                self._last_error = f"Inference worker error: {exc}"

    def get_status(self) -> Dict[str, Any]:
        diag = self._aggregator.diagnostics
        kpis = self.state_store.get_kpis()
        return {
            "status": self._status,
            "interface": self._selected_interface,
            "started_at": self._started_at,
            "uptime_seconds": round(time.time() - self._started_at, 1) if self._started_at and self._status != "stopped" else 0.0,
            "last_error": self._last_error,
            "last_heartbeat": self.last_heartbeat,
            "workers_alive": {
                "sniffer": bool(self._sniffer is not None and getattr(self._sniffer, "running", False)),
                "flow_worker": bool(self._flow_thread is not None and self._flow_thread.is_alive()),
                "inference_worker": bool(self._infer_thread is not None and self._infer_thread.is_alive()),
            },
            "stats": {
                "packets_captured": self.packets_captured,
                "tcp_packets": diag["tcp_packets"],
                "udp_packets": diag["udp_packets"],
                "icmp_packets": diag["icmp_packets"],
                "active_flows": self._aggregator.active_count,
                "completed_flows": diag["completed_flows"],
                "flows_processed": kpis["total_flows_processed"],
                "packets_dropped": self.packets_dropped,
                "capture_errors": self.capture_errors,
                "packet_queue_depth": self._pkt_queue.qsize(),
                "flow_queue_depth": self._flow_queue.qsize(),
                "avg_inference_latency_ms": kpis["avg_inference_latency_ms"],
            },
            "kpis": kpis,
        }
