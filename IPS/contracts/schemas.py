"""Pydantic v2 contracts aligned with AEGIS 4-tier hybrid IDS telemetry and CAGE 2 IPS logs."""

from __future__ import annotations

import math
import re
from typing import Any, List, Literal, Mapping, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

AEGIS_ALERT_TIERS = ("none", "known_threat", "novel_anomaly", "critical_hybrid")
AEGIS_STATUS_CATEGORIES = ("benign", "attack", "suspicious")
AEGIS_DEFAULT_THRESHOLD = 0.3836305588483811
AEGIS_DEFAULT_NOVELTY_THRESHOLD = 0.10803255438804626
AEGIS_DEFAULT_POLICY = "hybrid_conservative"

AlertTierLiteral = Literal["none", "known_threat", "novel_anomaly", "critical_hybrid"]
StatusLiteral = Literal["benign", "attack", "suspicious"]
ActionStatusLiteral = Literal["executed", "skipped", "noop", "blocked_by_guard", "failed"]
RedAgentLiteral = Literal["b_line", "meander", "sleep"]
EnvBackendLiteral = Literal["mock", "cyborg"]
RewardModeLiteral = Literal["standard", "disruption_aware"]

_ACTION_NAME_RE = re.compile(r"^(Sleep|Monitor|Analyse|Remove|Restore|Decoy.*)$")


def _validate_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite float, not bool")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite float, got {value!r}") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite (not NaN/Inf), got {value!r}")
    return numeric


def _coerce_optional_finite_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _coerce_optional_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return int(numeric)


def _coerce_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    return text


class IDSAlertEvent(BaseModel):
    """Canonical AEGIS 4-tier hybrid IDS alert event consumed by the IPS bridge."""

    tier: AlertTierLiteral = "none"
    alert_level: Optional[AlertTierLiteral] = None
    status: StatusLiteral = "benign"
    attack_score: float = 0.0
    novelty_score: Optional[float] = Field(default=None, ge=0.0)
    alert: bool = False
    event_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    src_ip: Optional[str] = None
    dst_ip: Optional[str] = None
    src_port: Optional[int] = Field(default=None, ge=0, le=65535)
    dst_port: Optional[int] = Field(default=None, ge=0, le=65535)
    protocol: Optional[str] = None
    timestamp: Optional[float] = None
    target_host: Optional[str] = None
    step: Optional[int] = Field(default=None, ge=0)
    is_unknown: bool = False
    predicted_label: int = Field(default=0, ge=0, le=1)
    policy: str = AEGIS_DEFAULT_POLICY
    latency_ms: Optional[float] = Field(default=None, ge=0.0)

    @field_validator("attack_score", mode="before")
    @classmethod
    def _check_attack_score(cls, v: Any) -> float:
        return _validate_finite_float(v, "attack_score")

    @field_validator("novelty_score", mode="before")
    @classmethod
    def _check_novelty_score(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        return _validate_finite_float(v, "novelty_score")

    @field_validator("timestamp", mode="before")
    @classmethod
    def _check_timestamp(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        return _validate_finite_float(v, "timestamp")

    @field_validator("latency_ms", mode="before")
    @classmethod
    def _check_latency_ms(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        return _validate_finite_float(v, "latency_ms")

    @field_validator("protocol", mode="before")
    @classmethod
    def _normalize_protocol(cls, v: Any) -> Optional[str]:
        text = _coerce_optional_str(v)
        return text.lower() if text is not None else None

    @model_validator(mode="after")
    def _sync_tier_and_alert_level(self) -> "IDSAlertEvent":
        tier_explicit = "tier" in self.model_fields_set
        level_explicit = "alert_level" in self.model_fields_set and self.alert_level is not None

        if tier_explicit and level_explicit and self.tier != self.alert_level:
            raise ValueError(
                f"Conflicting tier={self.tier!r} and alert_level={self.alert_level!r}"
            )
        if level_explicit and not tier_explicit:
            self.tier = self.alert_level  # type: ignore[assignment]
        else:
            self.alert_level = self.tier
        return self

    @classmethod
    def from_aegis_record(
        cls,
        record: Mapping[str, Any],
        *,
        target_host: Optional[str] = None,
        step: Optional[int] = None,
    ) -> "IDSAlertEvent":
        """Convert a CaptureManager / HybridDetector flow record into an IDSAlertEvent."""
        payload: dict[str, Any] = {}

        if "tier" in record and record["tier"] is not None:
            payload["tier"] = str(record["tier"]).strip()
        if "alert_level" in record and record["alert_level"] is not None:
            payload["alert_level"] = str(record["alert_level"]).strip()

        if "status" in record and record["status"] is not None:
            payload["status"] = str(record["status"]).strip()

        if "attack_score" in record and record["attack_score"] is not None:
            payload["attack_score"] = record["attack_score"]

        # XGBoost-only or pandas records may store NaN for novelty_score; coerce to None.
        if "novelty_score" in record:
            payload["novelty_score"] = _coerce_optional_finite_float(record["novelty_score"])

        if "alert" in record and record["alert"] is not None:
            payload["alert"] = record["alert"]

        if record.get("event_id") is not None:
            payload["event_id"] = record["event_id"]

        payload["src_ip"] = _coerce_optional_str(record.get("src_ip"))
        payload["dst_ip"] = _coerce_optional_str(record.get("dst_ip"))
        payload["src_port"] = _coerce_optional_int(record.get("src_port"))
        payload["dst_port"] = _coerce_optional_int(record.get("dst_port"))
        payload["protocol"] = _coerce_optional_str(record.get("protocol"))
        payload["timestamp"] = _coerce_optional_finite_float(record.get("timestamp"))
        payload["latency_ms"] = _coerce_optional_finite_float(record.get("latency_ms"))

        resolved_host = target_host if target_host is not None else _coerce_optional_str(record.get("target_host"))
        payload["target_host"] = resolved_host

        resolved_step = step if step is not None else _coerce_optional_int(record.get("step"))
        payload["step"] = resolved_step

        if "is_unknown" in record and record["is_unknown"] is not None:
            payload["is_unknown"] = record["is_unknown"]

        raw_label = record.get("predicted_label", record.get("label", 0))
        if raw_label is not None:
            coerced_label = _coerce_optional_int(raw_label)
            payload["predicted_label"] = coerced_label if coerced_label is not None else 0

        if "policy" in record and record["policy"] is not None:
            payload["policy"] = str(record["policy"])

        return cls(**payload)


class IPSActionDecision(BaseModel):
    """Structured defensive action decision emitted by an IPS policy or baseline agent."""

    mode: str = Field(min_length=1)
    action: str = Field(min_length=1)
    target: Optional[str] = None
    reason: str = ""
    ttl_sec: int = Field(default=0, ge=0)
    status: ActionStatusLiteral = "executed"
    latency_ms: float = Field(default=0.0, ge=0.0)
    action_id: Optional[int] = Field(default=None, ge=0, le=53)
    step: Optional[int] = Field(default=None, ge=0)

    @field_validator("mode", mode="before")
    @classmethod
    def _check_mode(cls, v: Any) -> str:
        text = str(v).strip()
        if not text:
            raise ValueError("mode must be non-empty")
        return text

    @field_validator("action", mode="before")
    @classmethod
    def _check_action(cls, v: Any) -> str:
        text = str(v).strip()
        if not _ACTION_NAME_RE.match(text):
            raise ValueError(
                f"action must match Sleep|Monitor|Analyse|Remove|Restore|Decoy*, got {text!r}"
            )
        return text

    @field_validator("latency_ms", mode="before")
    @classmethod
    def _check_latency(cls, v: Any) -> float:
        return _validate_finite_float(v, "latency_ms")


class EpisodeStepLog(BaseModel):
    """Per-step JSONL telemetry record emitted during an IPS evaluation episode."""

    episode_id: str = Field(min_length=1)
    step: int = Field(ge=0)
    red_agent: RedAgentLiteral
    env_backend: EnvBackendLiteral
    reward: float
    standard_reward: float
    cumulative_reward: float
    cumulative_standard_reward: float
    compromise_count: int = Field(ge=0)
    privileged_compromise_count: int = Field(ge=0)
    step_unnecessary_restore: bool = False
    unnecessary_restores: int = Field(ge=0)
    restores_count: int = Field(ge=0)
    service_availability: float = Field(ge=0.0, le=1.0)
    response_latency_ms: float = Field(ge=0.0)
    decision: IPSActionDecision
    ids_alerts: List[IDSAlertEvent] = Field(default_factory=list)
    ids_alert_count: int = Field(default=0, ge=0)

    @field_validator(
        "reward",
        "standard_reward",
        "cumulative_reward",
        "cumulative_standard_reward",
        "service_availability",
        "response_latency_ms",
        mode="before",
    )
    @classmethod
    def _check_finite_floats(cls, v: Any, info: Any) -> float:
        return _validate_finite_float(v, info.field_name)


class EpisodeSummary(BaseModel):
    """Episode-level aggregated metrics matching CSV and comparative benchmark reports."""

    episode_id: str = Field(min_length=1)
    agent_name: str = Field(min_length=1)
    env_backend: EnvBackendLiteral
    red_agent: RedAgentLiteral
    reward_mode: RewardModeLiteral
    use_ids_bridge: bool
    seed: int
    steps: int = Field(ge=1)
    total_reward: float
    total_standard_reward: float
    mean_compromise_count: float = Field(ge=0.0)
    max_compromise_count: int = Field(ge=0)
    final_compromise_count: int = Field(ge=0)
    compromise_rate: float = Field(ge=0.0, le=1.0)
    total_restores: int = Field(ge=0)
    unnecessary_restores: int = Field(ge=0)
    restoration_disruption_rate: float = Field(ge=0.0, le=1.0)
    mean_service_availability: float = Field(ge=0.0, le=1.0)
    mean_response_latency_ms: float = Field(ge=0.0)
    p95_response_latency_ms: float = Field(ge=0.0)
    total_ids_alerts: int = Field(ge=0)

    @field_validator(
        "total_reward",
        "total_standard_reward",
        "mean_compromise_count",
        "compromise_rate",
        "restoration_disruption_rate",
        "mean_service_availability",
        "mean_response_latency_ms",
        "p95_response_latency_ms",
        mode="before",
    )
    @classmethod
    def _check_finite_floats(cls, v: Any, info: Any) -> float:
        return _validate_finite_float(v, info.field_name)
