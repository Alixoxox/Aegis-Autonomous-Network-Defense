"""Scoped IPv4/TCP prevention for a dedicated routed Linux gateway."""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import os
import re
import stat
import subprocess
import sys
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, Mapping, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from IPS.contracts.schemas import IDSAlertEvent
from IPS.sidecar.guardrails import DEFAULT_PROTECTED_PORTS, HostProtectionDetector
from IPS.sidecar.policy import FlowConfirmation
from IPS.sidecar.store import IPSStore

GATEWAY_MODE = "active_nftables_gateway"
TABLE = "aegis_ips"
SET = "blocked_tcp"
CHAIN = "forward_guard"
NFT = "/usr/sbin/nft"
OWNER_ID = re.compile(r"[0-9a-f]{32}")
MAX_TTL_SEC = 300
ESSENTIAL_PORTS = DEFAULT_PROTECTED_PORTS | {53, 67, 68, 123, 161, 162, 179, 389, 636}
InterfaceName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]{1,15}$")]
Port = Annotated[int, Field(strict=True, ge=1, le=65535)]
logger = logging.getLogger(__name__)


class GatewayConfig(BaseModel):
    """Operator-approved direct-address paths and exclusively assigned endpoints."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ingress: InterfaceName
    egress: InterfaceName
    client_network: ipaddress.IPv4Network
    server_network: ipaddress.IPv4Network
    clients: frozenset[ipaddress.IPv4Address] = Field(min_length=1)
    servers: frozenset[ipaddress.IPv4Address] = Field(min_length=1)
    service_ports: frozenset[Port] = Field(min_length=1)
    protected_networks: frozenset[ipaddress.IPv4Network] = Field(min_length=1)
    ids_socket: Path
    # This is a cutoff on sigmoid(margin), not a calibrated probability.
    min_attack_score: float = Field(default=0.95, ge=0.5, lt=1.0, allow_inf_nan=False)
    ttl_sec: int = Field(default=60, ge=5, le=MAX_TTL_SEC)

    confirmation_flows: int = Field(default=2, ge=2, le=16)
    confirmation_window_sec: int = Field(default=15, ge=1, le=60)
    max_active_per_client: int = Field(default=1, ge=1, le=16)
    max_active_leases: int = Field(default=16, ge=1, le=256)
    max_attempts_per_client_per_minute: int = Field(default=2, ge=1, le=16)
    max_attempts_per_minute: int = Field(default=16, ge=1, le=256)
    cooldown_sec: int = Field(default=30, ge=1, le=300)

    @model_validator(mode="after")
    def check_topology(self) -> GatewayConfig:
        if self.ingress == self.egress or "lo" in (self.ingress, self.egress):
            raise ValueError("Gateway scope requires two distinct routed interfaces.")
        if self.client_network.overlaps(self.server_network):
            raise ValueError("Gateway segment networks must be disjoint.")
        if not self.ids_socket.is_absolute():
            raise ValueError("ids_socket must be an absolute private Unix socket path.")
        if self.service_ports & ESSENTIAL_PORTS:
            raise ValueError("Essential service ports cannot be enrolled for enforcement.")
        for addresses, network in (
            (self.clients, self.client_network), (self.servers, self.server_network),
        ):
            for address in addresses:
                if (
                    address not in network
                    or address in (network.network_address, network.broadcast_address)
                    or address.is_loopback or address.is_multicast or address.is_link_local
                    or address.is_unspecified or address.is_reserved
                    or any(address in protected for protected in self.protected_networks)
                ):
                    raise ValueError(f"Unsafe or protected enrolled address: {address}.")
        return self

    def private_sensor_socket(self) -> str:
        directory = self.ids_socket.parent
        parent = directory.stat()
        socket = self.ids_socket.lstat()
        if (
            directory.resolve() != directory or parent.st_uid != os.geteuid()
            or parent.st_mode & 0o077 or not stat.S_ISSOCK(socket.st_mode)
            or socket.st_uid != os.geteuid()
        ):
            raise ValueError("Sensor socket must be owned by the service user in a private directory.")
        return str(self.ids_socket)

    @property
    def chain_tag(self) -> str:
        return f"aegis:{self.ingress}:{self.egress}"

    def ruleset(self) -> str:
        """Render the dedicated table for installation by the gateway administrator."""
        essential_ports = ", ".join(map(str, sorted(ESSENTIAL_PORTS)))
        return (
            f"create table ip {TABLE}\n"
            f"add set ip {TABLE} {SET} {{ type ipv4_addr . ipv4_addr . inet_service; "
            "flags timeout; timeout 60s; size 4096; }\n"
            f"add chain ip {TABLE} {CHAIN} {{ type filter hook forward priority -10; policy accept; }}\n"
            f"add rule ip {TABLE} {CHAIN} ct status dnat return\n"
            f"add rule ip {TABLE} {CHAIN} ct status snat return\n"
            f"add rule ip {TABLE} {CHAIN} tcp sport {{ {essential_ports} }} return\n"
            f'add rule ip {TABLE} {CHAIN} iifname "{self.ingress}" oifname "{self.egress}" '
            "ct direction original "
            f'ip saddr . ip daddr . tcp dport @{SET} counter drop comment "{self.chain_tag}"\n'
        )


@dataclass(frozen=True)
class GatewayTarget:
    source: ipaddress.IPv4Address
    destination: ipaddress.IPv4Address
    port: int

    def __post_init__(self) -> None:
        if not isinstance(self.source, ipaddress.IPv4Address) or not isinstance(
            self.destination, ipaddress.IPv4Address
        ) or type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("Expected a validated IPv4/TCP target.")

    @property
    def key(self) -> str:
        return f"{self.source} . {self.destination} . {self.port}"

    @classmethod
    def from_lease(cls, lease: Mapping[str, Any]) -> GatewayTarget:
        return cls(
            ipaddress.IPv4Address(lease["src_ip"]),
            ipaddress.IPv4Address(lease["dst_ip"]),
            lease["dst_port"],
        )


def capture_event_id(raw: Mapping[str, Any]) -> str | None:
    evidence = raw.get("capture_evidence")
    if not isinstance(evidence, Mapping):
        return None
    event_id = evidence.get("event_id")
    if isinstance(event_id, str) and OWNER_ID.fullmatch(event_id):
        return event_id
    return None


def select_gateway_target(
    config: GatewayConfig,
    detector: HostProtectionDetector,
    event: IDSAlertEvent,
    raw: Mapping[str, Any],
    *,
    trusted: bool,
    now: float,
) -> tuple[GatewayTarget | None, str]:
    if not trusted or raw.get("origin") != "live":
        return None, "untrusted_or_nonlive_source"
    if event.tier == "none" and raw.get("alert") is False:
        return None, "benign_flow"
    if raw.get("model") != "xgboost" or event.policy != "classifier_only":
        return None, "unsupported_gateway_model_policy"
    if (
        raw.get("alert") is not True or type(raw.get("predicted_label")) is not int
        or event.predicted_label != 1 or event.status != "attack"
        or event.tier not in ("known_threat", "critical_hybrid")
    ):
        return None, "no_confirmed_classifier_alert"
    margin_cutoff = math.log(config.min_attack_score / (1 - config.min_attack_score))
    if event.attack_score < margin_cutoff:
        return None, "below_gateway_confidence"

    evidence = raw.get("capture_evidence")
    if not isinstance(evidence, Mapping) or capture_event_id(raw) is None:
        return None, "missing_capture_evidence"
    if evidence.get("capture_complete") is not True:
        return None, "incomplete_capture"
    session = evidence.get("session_id")
    if (
        evidence.get("interface") != config.ingress
        or not isinstance(session, str) or not OWNER_ID.fullmatch(session)
        or evidence.get("tcp_opener") is not True or evidence.get("tcp_handshake") is not True
        or evidence.get("stopping") is not False
    ):
        return None, "uncertain_capture_direction"
    times = [evidence.get(key) for key in (
        "first_packet_at", "last_packet_at", "completed_at", "scored_at",
    )]
    if not all(type(value) in (int, float) and 0 < value <= now + 1 for value in times):
        return None, "missing_capture_times"
    first, last, completed, scored = times
    if not (first <= last <= completed <= scored and now - completed <= 10):
        return None, "stale_or_inconsistent_capture_times"

    if (
        event.protocol != "tcp"
        or type(raw.get("src_port")) is not int or type(raw.get("dst_port")) is not int
        or not event.src_port or not event.dst_port
    ):
        return None, "unsupported_transport"
    try:
        target = GatewayTarget(
            ipaddress.IPv4Address(event.src_ip), ipaddress.IPv4Address(event.dst_ip), event.dst_port,
        )
    except ValueError:
        return None, "invalid_or_unsupported_address"
    if target.source not in config.clients or target.destination not in config.servers:
        return None, "address_outside_exclusive_scope"
    if target.port not in config.service_ports or event.src_port in ESSENTIAL_PORTS:
        return None, "service_outside_scope"
    for address in (target.source, target.destination):
        protected, reason = detector.is_protected(
            str(address), src_port=event.src_port, dst_port=event.dst_port,
        )
        if protected:
            return None, reason
    return target, "qualified_live_classifier_alert"


class GatewayBackend(Protocol):
    def preflight(self) -> None: ...
    def add(self, target: GatewayTarget, owner: str, ttl_sec: int) -> tuple[str, str]: ...
    def remove(self, target: GatewayTarget, owner: str) -> None: ...


class NftablesGateway:
    """Manage only timeout elements in the administrator-provisioned AEGIS table."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.config = config
        self.runner = runner

    def _run(self, *args: str, statement: str | None = None) -> str:
        try:
            result = self.runner(
                [NFT, *args], input=statement, text=True, capture_output=True, timeout=3,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"nft execution unavailable: {exc}") from exc
        if result.returncode:
            raise RuntimeError(f"nft rejected operation: {result.stderr.strip()[:400]}")
        return result.stdout

    def _objects(self, *args: str) -> list[dict[str, Any]]:
        try:
            objects = json.loads(self._run("-j", *args))["nftables"]
            if not isinstance(objects, list) or not all(isinstance(item, dict) for item in objects):
                raise ValueError("Invalid nftables object list")
            return objects
        except (TypeError, ValueError, KeyError) as exc:
            raise RuntimeError("Unrecognized nft JSON response.") from exc

    def _set(self, objects: list[dict[str, Any]]) -> dict[str, Any]:
        for item in objects:
            spec = item.get("set", {})
            if spec.get("name") == SET and spec.get("family") == "ip" and spec.get("table") == TABLE:
                if spec.get("type") == ["ipv4_addr", "ipv4_addr", "inet_service"] and (
                    set(spec.get("flags", ())) == {"timeout"}
                ):
                    return spec
        raise RuntimeError("The dedicated AEGIS timeout set is missing or incompatible.")

    def preflight(self) -> None:
        ruleset = self._objects("list", "ruleset")
        tables = [item["table"] for item in ruleset if (
            item.get("table", {}).get("family") == "ip" and item["table"].get("name") == TABLE
        )]
        if len(tables) != 1 or tables[0].get("flags"):
            raise RuntimeError("The dedicated AEGIS table must exist and be active without flags.")
        if any("flowtable" in item or item.get("chain", {}).get("type") == "nat" for item in ruleset):
            raise RuntimeError("The reference gateway requires a dedicated ruleset without NAT or flowtables.")
        objects = [
            item for item in ruleset if any(
                item.get(kind, {}).get("family") == "ip" and item[kind].get("table") == TABLE
                for kind in ("chain", "rule", "set")
            )
        ]
        self._set(objects)
        chains = [item["chain"] for item in objects if "chain" in item]
        rules = [item["rule"] for item in objects if "rule" in item]
        if (
            len(chains) != 1 or chains[0].get("name") != CHAIN
            or chains[0].get("hook") != "forward" or chains[0].get("type") != "filter"
            or chains[0].get("prio") != -10 or chains[0].get("policy") != "accept"
            or len(rules) != 4 or any(rule.get("chain") != CHAIN for rule in rules)
            or rules[-1].get("comment") != self.config.chain_tag
            or not self._matches_forward_rules(rules)
        ):
            raise RuntimeError("The AEGIS forward chain does not match the provisioned interface pair.")

    def _matches_forward_rules(self, rules: list[dict[str, Any]]) -> bool:
        def match(left: dict[str, Any], right: Any) -> dict[str, Any]:
            return {"left": left, "right": right, "op": "=="}

        for rule, nat in zip(rules, ("dnat", "snat")):
            expressions = rule.get("expr") or []
            if len(expressions) != 2 or expressions[1] != {"return": None}:
                return False
            status_match = expressions[0].get("match", {})
            if status_match.get("op") not in ("==", "in") or (
                status_match.get("left") != {"ct": {"key": "status"}}
                or status_match.get("right") not in (nat, [nat])
            ):
                return False

        port_expressions = rules[2].get("expr") or []
        if len(port_expressions) != 2 or port_expressions[1] != {"return": None}:
            return False
        port_match = port_expressions[0].get("match", {})
        right = port_match.get("right")
        ports = right.get("set", []) if isinstance(right, dict) else []
        if (
            port_match.get("left") != {"payload": {"protocol": "tcp", "field": "sport"}}
            or port_match.get("op") not in ("==", "in") or not isinstance(ports, list)
            or not all(type(port) is int for port in ports) or set(ports) != ESSENTIAL_PORTS
        ):
            return False

        expressions = rules[-1].get("expr") or []
        expected = [
            match({"meta": {"key": "iifname"}}, self.config.ingress),
            match({"meta": {"key": "oifname"}}, self.config.egress),
            match({"ct": {"key": "direction"}}, "original"),
        ]
        key = {"concat": [
            {"payload": {"protocol": "ip", "field": "saddr"}},
            {"payload": {"protocol": "ip", "field": "daddr"}},
            {"payload": {"protocol": "tcp", "field": "dport"}},
        ]}
        if len(expressions) != 6 or [item.get("match") for item in expressions[:3]] != expected:
            return False
        lookup = expressions[3].get("match", {})
        return (
            lookup.get("left") == key and lookup.get("right") == f"@{SET}"
            and lookup.get("op") in ("in", "==")
            and "counter" in expressions[4] and expressions[5] == {"drop": None}
        )

    def _owner(self, target: GatewayTarget) -> str | None:
        spec = self._set(self._objects("list", "set", "ip", TABLE, SET))
        entries = spec.get("elem", [])
        if isinstance(entries, dict):
            entries = [entries]
        for entry in entries:
            if not isinstance(entry, dict):
                raise RuntimeError("Invalid timeout set element.")
            element = entry.get("elem", {})
            value = element.get("val", entry)
            if value.get("concat") == [str(target.source), str(target.destination), target.port]:
                return element.get("comment") or "foreign"
        return None

    def add(self, target: GatewayTarget, owner: str, ttl_sec: int) -> tuple[str, str]:
        if not OWNER_ID.fullmatch(owner) or not 1 <= ttl_sec <= MAX_TTL_SEC:
            raise ValueError("Invalid lease identity or lifetime.")
        try:
            self.preflight()
            if self._owner(target) is not None:
                return "failed", "nft_element_already_exists"
        except RuntimeError as exc:
            return "failed", str(exc)

        failure = "nft_add_unconfirmed"
        try:
            self._run(
                "-f", "-",
                statement=f'create element ip {TABLE} {SET} {{ {target.key} '
                f'timeout {ttl_sec}s comment "{owner}" }}\n',
            )
        except RuntimeError as exc:
            failure = str(exc)
        try:
            observed = self._owner(target)
        except RuntimeError as exc:
            return "uncertain", f"{failure}; {exc}"
        if observed == owner:
            return "applied", "nft_element_confirmed"
        if observed is None:
            return "failed", failure
        return "failed", "nft_element_has_different_owner"

    def remove(self, target: GatewayTarget, owner: str) -> None:
        observed = self._owner(target)
        if observed is None:
            return
        if observed != owner:
            raise RuntimeError("Refusing to remove an nft element with a different owner.")
        error = None
        try:
            self._run("-f", "-", statement=f"delete element ip {TABLE} {SET} {{ {target.key} }}\n")
        except RuntimeError as exc:
            error = exc
        if self._owner(target) == owner:
            raise RuntimeError("Owned nft element is still present after removal.") from error


class GatewayPrevention:
    """Policy and durable lifecycle used under the sidecar enforcement lock."""

    def __init__(
        self,
        config: GatewayConfig,
        store: IPSStore,
        detector: HostProtectionDetector,
        backend: GatewayBackend,
        *,
        enabled: bool,
    ) -> None:
        self.config = config
        self.store = store
        self.detector = detector
        self.backend = backend
        self.enabled = enabled
        self.mode = "dry_run"
        self.recovery_errors: dict[str, str] = {}
        self._confirmation = FlowConfirmation(config.confirmation_flows, config.confirmation_window_sec)
        self._lease_attempts: deque[tuple[float, str]] = deque()
        self._cooldown_until: dict[str, float] = {}

    @property
    def modes(self) -> tuple[str, ...]:
        if self.enabled:
            return "dry_run", "monitor_only", GATEWAY_MODE
        return "dry_run", "monitor_only"

    def set_mode(self, mode: str, now: float) -> int:
        if mode not in self.modes:
            raise ValueError(f"Gateway mode {mode!r} is unavailable.")
        if mode == GATEWAY_MODE:
            if self.mode == mode:
                return 0
            self.backend.preflight()
            self.cleanup(now, reason="before_arming")
            if self.recovery_errors:
                raise RuntimeError("Resolve gateway cleanup failures before arming.")
            self._confirmation.reset()
            self.mode = mode
            return 0
        # Suppress new rules immediately, including when cleanup needs retry.
        if self.mode != mode:
            self._confirmation.reset()
        self.mode = mode
        return len(self.cleanup(now, reason="mode_change")) if self.enabled else 0

    def _lease_suppression(self, target: GatewayTarget, now: float) -> tuple[str, str] | None:
        source = str(target.source)
        leases = self.store.list_gateway_leases()
        clients = [lease for lease in leases if lease["src_ip"] == source]
        if any(GatewayTarget.from_lease(lease) == target for lease in clients):
            return "duplicate_target", "existing_open_lease_not_extended"
        if now < self._cooldown_until.get(source, 0):
            return "alert_only", "gateway_client_cooldown"
        if len(clients) >= self.config.max_active_per_client:
            return "alert_only", "gateway_client_active_limit"
        if len(leases) >= self.config.max_active_leases:
            return "alert_only", "gateway_global_active_limit"
        while self._lease_attempts and self._lease_attempts[0][0] <= now - 60:
            self._lease_attempts.popleft()
        client_attempts = sum(client == source for _, client in self._lease_attempts)
        if client_attempts >= self.config.max_attempts_per_client_per_minute:
            return "alert_only", "gateway_client_rate_limit"
        if len(self._lease_attempts) >= self.config.max_attempts_per_minute:
            return "alert_only", "gateway_global_rate_limit"
        return None

    def decide(
        self,
        event: IDSAlertEvent,
        raw: Mapping[str, Any],
        alert_id: str,
        *,
        trusted: bool,
        now: float,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        target, reason = select_gateway_target(
            self.config, self.detector, event, raw, trusted=trusted, now=now,
        )
        count = 0
        status = "allowed" if reason == "benign_flow" else "alert_only"
        if target is not None:
            suppression = self._lease_suppression(target, now) if self.mode == GATEWAY_MODE else None
            if suppression:
                status, reason = suppression
            else:
                capture = raw["capture_evidence"]
                reason, count, evidence_ids = self._confirmation.observe(
                    (str(target.source), target, capture["session_id"]),
                    (event.src_port, capture["first_packet_at"]), capture["event_id"], now,
                )
                if reason == "distinct_flows_confirmed":
                    status = {
                        GATEWAY_MODE: "planned",
                        "monitor_only": "monitor_only_suppressed",
                        "dry_run": "would_block",
                    }[self.mode]
                    reason += " (capture IDs: " + ", ".join(evidence_ids) + ")"
        confirmed = status in ("planned", "monitor_only_suppressed", "would_block")
        decision = {
            "decision_id": uuid.uuid4().hex,
            "alert_id": alert_id,
            "timestamp": now,
            "mode": self.mode,
            "action": "TEMP_BLOCK_TCP_SERVICE" if confirmed else (
                "ALLOW" if status == "allowed" else "ALERT_ONLY"
            ),
            "execution_status": status,
            "tier": event.tier,
            "target_ip": event.src_ip,
            "src_port": event.src_port,
            "dst_ip": event.dst_ip,
            "dst_port": event.dst_port,
            "protocol": event.protocol,
            "attack_score": event.attack_score,
            "novelty_score": event.novelty_score,
            "ttl_sec": self.config.ttl_sec if confirmed else 0,
            "rolling_alert_count": count,
            "reason": reason,
            "origin": raw.get("origin"),
        }
        self.store.record_decision(decision)
        if status != "planned" or target is None:
            return decision, None

        lease = {
            "id": uuid.uuid4().hex,
            "decision_id": decision["decision_id"],
            "src_ip": str(target.source),
            "dst_ip": str(target.destination),
            "dst_port": target.port,
            "created_at": now,
            "expires_at": now + self.config.ttl_sec,
        }
        if not self.store.plan_gateway_lease(lease):
            status, detail = "duplicate_target", "existing_open_lease_not_extended"
            self.store.update_gateway_result(decision["decision_id"], status, detail, time.time())
            decision.update(execution_status=status, reason=detail)
            return decision, None

        self._lease_attempts.append((now, str(target.source)))
        try:
            status, detail = self.backend.add(target, lease["id"], self.config.ttl_sec)
            if status not in ("applied", "failed", "uncertain"):
                raise RuntimeError("The gateway backend returned an unrecognized outcome.")
        except Exception as exc:
            status, detail = "uncertain", str(exc)
        detail = f"{detail}; {reason}"
        try:
            self.store.update_gateway_result(
                decision["decision_id"], status, detail, time.time(), lease_id=lease["id"],
            )
        except Exception:
            # The committed intent remains discoverable even if result logging fails.
            self.mode = "dry_run"
            raise
        decision.update(execution_status=status, reason=detail)
        lease.update(status=status, detail=detail)
        if status == "uncertain":
            self.mode = "dry_run"
        return decision, lease

    def cleanup(
        self, now: float, *, reason: str, due_only: bool = False, lease_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        released = []
        for lease in self.store.list_gateway_leases():
            if lease_id is not None and lease["id"] != lease_id:
                continue
            if due_only and lease["status"] == "applied" and lease["expires_at"] > now:
                continue
            try:
                self.backend.remove(GatewayTarget.from_lease(lease), lease["id"])
                self.store.release_gateway_lease(lease["id"], reason, reason, now)
            except Exception as exc:
                self.recovery_errors[lease["id"]] = str(exc)
                self.mode = "dry_run"
                logger.warning("Gateway lease %s cleanup failed: %s", lease["id"], exc)
            else:
                source = lease["src_ip"]
                self._confirmation.discard_source(source)
                self._cooldown_until[source] = now + self.config.cooldown_sec
                self.recovery_errors.pop(lease["id"], None)
                released.append(dict(lease, status=reason, updated_at=now))
        return released


def load_gateway_config() -> GatewayConfig | None:
    config_path = os.environ.get("AEGIS_IPS_GATEWAY_CONFIG")
    if not config_path:
        return None
    if not sys.platform.startswith("linux"):
        raise ValueError("The nftables gateway deployment requires Linux.")
    return GatewayConfig.model_validate_json(Path(config_path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    config = GatewayConfig.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(config.ruleset(), end="")
