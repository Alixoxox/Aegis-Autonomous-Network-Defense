"""Risk-tiered live host IPS mitigation policy consuming IDSAlertEvent telemetry."""

from __future__ import annotations

import ipaddress
import threading
import time
import uuid
from collections import OrderedDict
from typing import Hashable, Literal, Optional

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

    block_threshold: float = Field(default=AEGIS_DEFAULT_THRESHOLD, allow_inf_nan=False)
    repeat_alert_count: int = Field(default=3, ge=2, le=16)
    repeat_window_sec: float = Field(default=60.0, gt=0.0, allow_inf_nan=False)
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


class FlowConfirmation:
    """Bound pending evidence and count each observed flow once per window."""

    def __init__(self, required: int, window: float) -> None:
        self.required = required
        self.window = window
        # Each value is the observation time, event ID, and whether it was used.
        self._scopes: OrderedDict[
            tuple[Hashable, ...], dict[Hashable, tuple[float, str | None, bool]]
        ] = OrderedDict()

    def reset(self) -> None:
        self._scopes.clear()

    def discard_source(self, source: Hashable) -> None:
        for scope in list(self._scopes):
            if scope[0] == source:
                del self._scopes[scope]

    def observe(
        self, scope: tuple[Hashable, ...], flow: Hashable, event_id: str | None, now: float,
    ) -> tuple[str, int, tuple[str, ...]]:
        observations = self._scopes.setdefault(scope, {})
        self._scopes.move_to_end(scope)
        if len(self._scopes) > 4096:
            self._scopes.popitem(last=False)
        for key, (observed, _, _) in list(observations.items()):
            if observed < now - self.window:
                del observations[key]

        pending = [key for key, (observed, _, used) in observations.items() if not used and observed <= now]
        if flow in observations or (
            event_id is not None and any(row[1] == event_id for row in observations.values())
        ):
            return "duplicate_confirmation_flow", len(pending), ()
        if len(observations) >= 64:
            return "confirmation_capacity_reached", len(pending), ()

        observations[flow] = (now, event_id, False)
        pending.append(flow)
        if len(pending) < self.required:
            return "awaiting_distinct_flows", len(pending), ()

        evidence = []
        for key in pending:
            observed, identity, _ = observations[key]
            observations[key] = (observed, identity, True)
            if identity:
                evidence.append(identity)
        return "distinct_flows_confirmed", len(pending), tuple(evidence)

    def pending_count(self, source: str, now: float) -> int:
        return max((
            sum(not used and now - self.window <= observed <= now
                for observed, _, used in flows.values())
            for scope, flows in self._scopes.items() if scope[0] == source
        ), default=0)


class PolicyEngine:
    """Evaluate IDS events with confirmation scoped to one destination service."""

    def __init__(self, config: Optional[PolicyConfig] = None) -> None:
        self.config = config or PolicyConfig()
        self._lock = threading.RLock()
        self._confirmation = FlowConfirmation(
            self.config.repeat_alert_count, self.config.repeat_window_sec,
        )

    def get_rolling_alert_count(self, ip: str, *, now: Optional[float] = None) -> int:
        norm_ip = _normalize_target_ip(ip)
        if norm_ip is None:
            return 0
        ts = float(now if now is not None else time.time())
        with self._lock:
            return self._confirmation.pending_count(norm_ip, ts)

    def reset(self) -> None:
        with self._lock:
            self._confirmation.reset()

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
        elif tier in ("known_threat", "critical_hybrid"):
            destination = _normalize_target_ip(event.dst_ip)
            protocol = (event.protocol or "").strip().lower()
            if target_ip is None:
                reason = "invalid_or_missing_src_ip"
            elif not event.alert or event.status != "attack":
                reason = "no_confirmed_classifier_alert"
            elif event.attack_score < self.config.block_threshold:
                reason = "known_threat_below_threshold"
            elif not (destination and event.src_port and event.dst_port and protocol in ("tcp", "udp")):
                reason = "missing_flow_identity"
            else:
                scope = (target_ip, destination, event.dst_port, protocol)
                with self._lock:
                    reason, rolling_count, _ = self._confirmation.observe(
                        scope, event.src_port, event.event_id, ts,
                    )
                if reason == "distinct_flows_confirmed":
                    action = "TEMP_BLOCK_IP"
                    ttl_sec = (
                        self.config.critical_ttl_sec if tier == "critical_hybrid" else None
                    ) or self.config.default_ttl_sec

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
