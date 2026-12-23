"""Risk-tiered live host IPS mitigation policy consuming IDSAlertEvent telemetry."""

from __future__ import annotations

import ipaddress
import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Deque, Dict, Literal, Optional

from pydantic import BaseModel, Field

from IPS.contracts.schemas import AEGIS_DEFAULT_THRESHOLD, IDSAlertEvent

HostIPSAction = Literal["ALLOW", "ALERT_ONLY", "TEMP_BLOCK_IP"]


def _normalize_target_ip(raw_ip: Optional[str]) -> Optional[str]:
    if not raw_ip or not isinstance(raw_ip, str):
        return None
    text = raw_ip.strip()
    if not text:
        return None
    if "%" in text or "/" in text or any(ch.isspace() for ch in text):
        return None
    try:
        return str(ipaddress.ip_address(text))
    except ValueError:
        return None


class PolicyConfig(BaseModel):
    """Configurable thresholds and rolling escalation settings for PolicyEngine."""

    block_threshold: float = Field(default=AEGIS_DEFAULT_THRESHOLD)
    repeat_alert_count: int = Field(default=3, ge=1)
    repeat_window_sec: float = Field(default=60.0, gt=0.0)
    default_ttl_sec: int = Field(default=300, ge=1)
    critical_ttl_sec: Optional[int] = Field(default=None, ge=1)


class PolicyDecision(BaseModel):
    """Structured mitigation decision emitted by PolicyEngine."""

    decision_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float
    action: HostIPSAction
    tier: str
    target_ip: Optional[str] = None
    src_port: Optional[int] = None
    dst_ip: Optional[str] = None
    dst_port: Optional[int] = None
    protocol: Optional[str] = None
    attack_score: float
    novelty_score: Optional[float] = None
    ttl_sec: int = Field(default=0, ge=0)
    rolling_alert_count: int = Field(default=0, ge=0)
    reason: str
    origin: Optional[str] = None


class PolicyEngine:
    """Evaluates 4-tier hybrid IDS events into live host IPS mitigation decisions."""

    def __init__(self, config: Optional[PolicyConfig] = None) -> None:
        self.config = config or PolicyConfig()
        self._lock = threading.RLock()
        self._threat_timestamps: Dict[str, Deque[float]] = defaultdict(deque)

    def _prune_ip_locked(self, ip: str, now: float) -> Deque[float]:
        cutoff = now - self.config.repeat_window_sec
        dq = self._threat_timestamps[ip]
        while dq and dq[0] < cutoff:
            dq.popleft()
        return dq

    def get_rolling_alert_count(self, ip: str, *, now: Optional[float] = None) -> int:
        norm_ip = _normalize_target_ip(ip)
        if norm_ip is None:
            return 0
        ts = float(now if now is not None else time.time())
        with self._lock:
            dq = self._prune_ip_locked(norm_ip, ts)
            return len(dq)

    def reset(self) -> None:
        with self._lock:
            self._threat_timestamps.clear()

    def evaluate(
        self,
        event: IDSAlertEvent,
        *,
        now: Optional[float] = None,
        origin: Optional[str] = None,
    ) -> PolicyDecision:
        ts = float(now if now is not None else time.time())
        tier = str(event.tier or event.alert_level or "none").strip()
        target_ip = _normalize_target_ip(event.src_ip)
        resolved_origin = origin if origin is not None else getattr(event, "origin", None)

        action: HostIPSAction = "ALERT_ONLY"
        ttl_sec = 0
        rolling_count = 0
        reason = "unknown_tier"

        if tier == "none":
            action = "ALLOW"
            ttl_sec = 0
            reason = "benign_flow"
        elif tier == "novel_anomaly":
            # Invariant: unsupervised novelty alone NEVER triggers automated IP blocking.
            action = "ALERT_ONLY"
            ttl_sec = 0
            reason = "novel_anomaly_alert_only"
        elif tier == "known_threat":
            if target_ip is None:
                action = "ALERT_ONLY"
                ttl_sec = 0
                reason = "invalid_or_missing_src_ip"
            else:
                with self._lock:
                    dq = self._prune_ip_locked(target_ip, ts)
                    dq.append(ts)
                    rolling_count = len(dq)

                if float(event.attack_score) >= float(self.config.block_threshold):
                    action = "TEMP_BLOCK_IP"
                    ttl_sec = int(self.config.default_ttl_sec)
                    reason = "known_threat_score_above_threshold"
                elif rolling_count >= int(self.config.repeat_alert_count):
                    action = "TEMP_BLOCK_IP"
                    ttl_sec = int(self.config.default_ttl_sec)
                    reason = "known_threat_repeat_escalation"
                else:
                    action = "ALERT_ONLY"
                    ttl_sec = 0
                    reason = "known_threat_below_threshold"
        elif tier == "critical_hybrid":
            if target_ip is None:
                action = "ALERT_ONLY"
                ttl_sec = 0
                reason = "invalid_or_missing_src_ip"
            else:
                with self._lock:
                    dq = self._prune_ip_locked(target_ip, ts)
                    dq.append(ts)
                    rolling_count = len(dq)
                action = "TEMP_BLOCK_IP"
                ttl_sec = int(self.config.critical_ttl_sec or self.config.default_ttl_sec)
                reason = "critical_hybrid_block"
        else:
            action = "ALERT_ONLY"
            ttl_sec = 0
            reason = "unknown_tier"

        return PolicyDecision(
            timestamp=ts,
            action=action,
            tier=tier,
            target_ip=target_ip,
            src_port=event.src_port,
            dst_ip=event.dst_ip,
            dst_port=event.dst_port,
            protocol=event.protocol,
            attack_score=float(event.attack_score),
            novelty_score=event.novelty_score,
            ttl_sec=ttl_sec,
            rolling_alert_count=rolling_count,
            reason=reason,
            origin=resolved_origin,
        )
