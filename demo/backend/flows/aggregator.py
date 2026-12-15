"""Incremental bidirectional flow extractor delegating to canonical ``flows.py``."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from data.scapy.utils.flows import IncrementalFlowTracker, flow_row


class StatefulFlowAggregator:
    """Live incremental bidirectional flow extractor wrapping ``IncrementalFlowTracker``."""

    def __init__(
        self,
        *,
        idle_timeout: float = 30.0,
        active_timeout: float = 120.0,
        max_active_flows: int = 10_000,
        measurement_profile: str = "payload",
    ) -> None:
        self._tracker = IncrementalFlowTracker(
            idle_timeout=idle_timeout,
            active_timeout=active_timeout,
            max_active_flows=max(100, int(max_active_flows)),
            measurement_profile=measurement_profile,
        )

    @property
    def diagnostics(self) -> Dict[str, Any]:
        return self._tracker.diagnostics

    @property
    def active_count(self) -> int:
        return len(self._tracker.active)

    def ingest_packet(self, original: Any) -> List[Dict[str, Any]]:
        return self._tracker.ingest_packet(original, strict=False)

    def flush_expired(self, now: float) -> List[Dict[str, Any]]:
        return self._tracker.flush_expired(now)

    def flush_all(self) -> List[Dict[str, Any]]:
        return self._tracker.flush_all()

    def to_canonical_rows(
        self,
        flows: List[Dict[str, Any]],
        *,
        source_dataset: str = "live_capture",
        label: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Convert finalized flow dicts to canonical feature rows via ``flow_row``."""
        metadata = {
            "source_dataset": source_dataset,
            "label": label,
            "measurement_profile": self._tracker.measurement_profile,
        }
        return [flow_row(flow, metadata) for flow in flows if not flow.get("event_only")]
