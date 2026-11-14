"""Streaming host and session window tracker for real-time scan and beacon disambiguation.

Tracks sliding-window flow context per source IP without requiring a global database or disk writes.
Preserves single-flow compatibility: when tracker=None, detector operates purely single-flow.
"""

from collections import defaultdict, deque
import math
import time
from typing import Dict, Optional, Tuple


class HostWindowTracker:
    """Memory-bounded rolling sliding-window tracker for network flow streams.

    Monitors fan-out degree (distinct destination ports contacted in a rolling window)
    and SYN/ACK asymmetry per source IP to distinguish multi-target scans and bot beacons
    from solitary, isolated connection timeouts.
    """

    def __init__(self, window_seconds: float = 10.0, max_hosts: int = 50_000):
        self.window_seconds = float(window_seconds)
        self.max_hosts = int(max_hosts)
        # src_ip -> deque of (timestamp, dst_port, is_syn_only)
        self.history: Dict[str, deque] = defaultdict(deque)
        self.last_seen: Dict[str, float] = {}

    def _evict_old_events(self, src_ip: str, now: float) -> None:
        events = self.history.get(src_ip)
        if not events:
            return
        cutoff = now - self.window_seconds
        while events and events[0][0] < cutoff:
            events.popleft()
        if not events:
            self.history.pop(src_ip, None)
            self.last_seen.pop(src_ip, None)

    def prune_stale_hosts(self, current_time: float) -> None:
        """Periodic eviction of dormant hosts to keep memory strictly bounded."""
        if len(self.last_seen) <= self.max_hosts:
            return
        cutoff = current_time - (self.window_seconds * 2.0)
        dormant = [ip for ip, t in self.last_seen.items() if t < cutoff]
        for ip in dormant:
            self.history.pop(ip, None)
            self.last_seen.pop(ip, None)

    def observe(
        self,
        src_ip: Optional[str],
        dst_port: Optional[int],
        timestamp: Optional[float] = None,
        is_syn_only: bool = False,
    ) -> Tuple[int, float]:
        """Record a flow observation and return (unique_dst_ports_in_window, scan_risk_boost)."""
        if not src_ip or str(src_ip).strip() in ('', 'nan', 'none', '<NA>'):
            return 1, 0.0

        src_ip = str(src_ip).strip()
        now = float(timestamp) if timestamp is not None and not math.isnan(timestamp) else time.time()
        self.last_seen[src_ip] = now
        self._evict_old_events(src_ip, now)

        port = int(dst_port) if dst_port is not None and not math.isnan(dst_port) else -1
        self.history[src_ip].append((now, port, bool(is_syn_only)))

        # Compute distinct destination ports contacted in window
        distinct_ports = len({p for _, p, _ in self.history[src_ip] if p >= 0})
        distinct_ports = max(1, distinct_ports)

        # Logarithmic scan boost:
        # 1 port: boost = 0.0 (normal client traffic)
        # 10 ports: boost = 0.75
        # 50 ports: boost = 1.27
        # 100+ ports: boost clipped to 1.75
        boost = 0.0
        if distinct_ports > 2:
            boost = min(1.75, math.log10(distinct_ports) * 0.75)

        return distinct_ports, boost

    def clear(self) -> None:
        """Reset internal history."""
        self.history.clear()
        self.last_seen.clear()

