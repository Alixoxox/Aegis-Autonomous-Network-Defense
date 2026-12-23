"""Bounded state store and WebSocket event broadcaster for AEGIS."""

from __future__ import annotations

import asyncio
import uuid
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Deque, Dict, List, Optional, Set

from fastapi import WebSocket


def _safe_json(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if isinstance(value, Mapping):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    if hasattr(value, "item"):
        return _safe_json(value.item())
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


class EventBroadcaster:
    """Thread-safe bridge between background worker threads and WebSocket clients."""

    def __init__(self) -> None:
        self._clients: Set[WebSocket] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = Lock()

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        with self._lock:
            self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, event_type: str, payload: Dict[str, Any]) -> None:
        message = {"type": event_type, "data": payload}
        with self._lock:
            clients = list(self._clients)
        if not clients:
            return
        stale: List[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        if stale:
            with self._lock:
                for ws in stale:
                    self._clients.discard(ws)

    def emit_sync(self, event_type: str, payload: Dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast(event_type, payload), loop)
        except RuntimeError:
            pass


class StateStore:
    """Bounded in-memory retention of scored flows, detections, and aggregate KPIs."""

    def __init__(self, max_flows: int = 2000, max_detections: int = 1000) -> None:
        self._lock = Lock()
        self.max_flows = max_flows
        self.max_detections = max_detections
        self.flows: Deque[Dict[str, Any]] = deque(maxlen=max_flows)
        self.detections: Deque[Dict[str, Any]] = deque(maxlen=max_detections)
        self._flow_seq = 0
        self.total_flows_processed = 0
        self.benign_count = 0
        self.known_threat_count = 0
        self.novel_anomaly_count = 0
        self.critical_hybrid_count = 0
        self._latency_sum_ms = 0.0
        self._latency_count = 0
        self.protocol_counts: Dict[str, int] = {}

    def set_retention(self, max_flows: int, max_detections: int) -> None:
        max_flows = max(100, min(int(max_flows), 10000))
        max_detections = max(50, min(int(max_detections), 5000))
        with self._lock:
            self.max_flows = max_flows
            self.max_detections = max_detections
            self.flows = deque(list(self.flows)[-max_flows:], maxlen=max_flows)
            self.detections = deque(list(self.detections)[-max_detections:], maxlen=max_detections)

    def clear_history(self) -> None:
        with self._lock:
            self.flows.clear()
            self.detections.clear()
            self.total_flows_processed = 0
            self.benign_count = 0
            self.known_threat_count = 0
            self.novel_anomaly_count = 0
            self.critical_hybrid_count = 0
            self._latency_sum_ms = 0.0
            self._latency_count = 0
            self.protocol_counts.clear()

    def record_flows(self, records: List[Dict[str, Any]], latency_ms: float) -> List[Dict[str, Any]]:
        if not records:
            return []
        enriched: List[Dict[str, Any]] = []
        with self._lock:
            for raw in records:
                self._flow_seq += 1
                item = {k: _safe_json(v) for k, v in raw.items()}
                item["id"] = self._flow_seq
                item["event_id"] = uuid.uuid4().hex
                self.flows.append(item)
                self.total_flows_processed += 1

                level = item.get("alert_level") or "none"
                if level == "critical_hybrid":
                    self.critical_hybrid_count += 1
                    self.known_threat_count += 1
                elif level == "known_threat":
                    self.known_threat_count += 1
                elif level == "novel_anomaly":
                    self.novel_anomaly_count += 1
                else:
                    self.benign_count += 1

                proto = str(item.get("protocol") or "unknown").lower()
                self.protocol_counts[proto] = self.protocol_counts.get(proto, 0) + 1

                if item.get("alert") or level != "none":
                    self.detections.append(item)

                enriched.append(item)

            self._latency_sum_ms += float(latency_ms)
            self._latency_count += len(records)
        return enriched

    def get_flows(self, *, origin: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self.flows)
        if origin:
            items = [f for f in items if f.get("origin") == origin]
        return list(reversed(items[-limit:]))

    def get_detections(self, *, origin: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self.detections)
        if origin:
            items = [d for d in items if d.get("origin") == origin]
        return list(reversed(items[-limit:]))

    def get_kpis(self) -> Dict[str, Any]:
        with self._lock:
            avg_latency = (
                round(self._latency_sum_ms / self._latency_count, 3)
                if self._latency_count > 0
                else 0.0
            )
            return {
                "total_flows_processed": self.total_flows_processed,
                "benign_predictions": self.benign_count,
                "known_threats": self.known_threat_count,
                "novel_anomalies": self.novel_anomaly_count,
                "critical_hybrid": self.critical_hybrid_count,
                "avg_inference_latency_ms": avg_latency,
                "retained_flows": len(self.flows),
                "retained_detections": len(self.detections),
                "protocol_distribution": dict(self.protocol_counts),
            }
