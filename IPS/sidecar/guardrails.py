"""Safety guardrails, allowlist protection, TTL expiry, and lifecycle rollback."""

from __future__ import annotations

import ipaddress
import logging
import os
import socket
import subprocess
import threading
import time
import uuid
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple, Union

import psutil
from pydantic import BaseModel, Field

from IPS.sidecar.enforcer import (
    BaseEnforcer,
    DryRunEnforcer,
    EnforcementResult,
    SimulatedEnforcer,
    WindowsFirewallEnforcer,
    rule_names_for_ip,
    validate_ip,
)
from IPS.sidecar.policy import PolicyDecision

logger = logging.getLogger("aegis.ips.guardrails")


class RollbackFailedError(RuntimeError):
    """Raised when switching IPS mode fails to roll back one or more active blocks."""

    def __init__(
        self,
        message: str,
        *,
        rolled_back: List["ActiveBlock"],
        failed_ips: List[str],
    ) -> None:
        super().__init__(message)
        self.rolled_back = rolled_back
        self.failed_ips = failed_ips

IPSMode = Literal["monitor_only", "dry_run", "simulated", "active_windows_firewall"]
VALID_IPS_MODES: Tuple[IPSMode, ...] = (
    "monitor_only",
    "dry_run",
    "simulated",
    "active_windows_firewall",
)

DEFAULT_PROTECTED_PORTS: frozenset[int] = frozenset({22, 3389, 5985, 5986, 8000, 8001})

IPNetwork = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]

_SPECIAL_NETWORKS: Tuple[Tuple[str, str], ...] = (
    ("0.0.0.0/32", "Unspecified IPv4"),
    ("255.255.255.255/32", "Limited broadcast"),
    ("::/128", "Unspecified IPv6"),
    ("169.254.0.0/16", "IPv4 link-local"),
    ("fe80::/10", "IPv6 link-local"),
    ("224.0.0.0/4", "IPv4 multicast"),
    ("ff00::/8", "IPv6 multicast"),
)

_LOOPBACK_NETWORKS: Tuple[Tuple[str, str], ...] = (
    ("127.0.0.0/8", "Loopback IPv4 (protected outside simulated mode)"),
    ("::1/128", "Loopback IPv6 (protected outside simulated mode)"),
)

def _strip_zone_id(raw: str) -> str:
    return raw.strip().split("%", 1)[0].strip()


def _parse_network_safe(raw: str) -> Optional[IPNetwork]:
    cleaned = _strip_zone_id(raw)
    if not cleaned:
        return None
    try:
        return ipaddress.ip_network(cleaned, strict=False)
    except ValueError:
        return None


def _parse_ip_safe(raw: str) -> Optional[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]]:
    cleaned = _strip_zone_id(raw)
    if not cleaned or "/" in cleaned:
        return None
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        return None


def _default_system_detector() -> Dict[str, List[str]]:
    """Detect local NIC IPs, gateways, DNS, and DHCP servers without invoking netsh."""
    local_ips: Set[str] = set()
    gateways: Set[str] = set()
    dns_servers: Set[str] = set()
    dhcp_servers: Set[str] = set()

    # 1. Local NIC addresses via psutil (strip Windows IPv6 %<zone> before parsing).
    try:
        for _iface, addrs in psutil.net_if_addrs().items():
            for snic in addrs:
                if snic.family in (socket.AF_INET, socket.AF_INET6) and snic.address:
                    parsed = _parse_ip_safe(snic.address)
                    if parsed is not None:
                        local_ips.add(str(parsed))
    except Exception:
        pass

    # Resolve the local hostname only when interface discovery found no addresses.
    if not local_ips:
        try:
            hostname = socket.gethostname()
            for info in socket.getaddrinfo(hostname, None):
                sockaddr = info[4]
                if sockaddr and isinstance(sockaddr[0], str):
                    parsed = _parse_ip_safe(sockaddr[0])
                    if parsed is not None:
                        local_ips.add(str(parsed))
        except OSError:
            pass

    # 3. Best-effort gateway / DNS / DHCP via ipconfig /all on Windows (never netsh).
    if os.name == "nt":
        try:
            proc = subprocess.run(
                ["ipconfig", "/all"],
                capture_output=True,
                text=True,
                shell=False,
                timeout=3,
            )
            if proc.returncode == 0 and proc.stdout:
                sections = {
                    "default gateway": gateways,
                    "dns servers": dns_servers,
                    "dhcp server": dhcp_servers,
                }
                addresses = None
                for line in proc.stdout.splitlines():
                    text = line.strip()
                    parsed = _parse_ip_safe(text)
                    if parsed is None:
                        label, _, value = text.partition(":")
                        addresses = sections.get(label.rstrip(" .").lower())
                        parsed = _parse_ip_safe(value)
                    if addresses is not None and parsed is not None and not parsed.is_unspecified:
                        addresses.add(str(parsed))
        except Exception:
            pass

    return {
        "local_ips": sorted(local_ips),
        "gateways": sorted(gateways),
        "dns_servers": sorted(dns_servers),
        "dhcp_servers": sorted(dhcp_servers),
    }


class AllowlistEntry(BaseModel):
    """Protected IP/CIDR entry exposed by the allowlist API."""

    entry: str
    source: Literal["auto", "manual"]
    category: str
    note: str = ""


class GuardrailsConfig(BaseModel):
    """Configuration for host protection and operational mode."""

    default_mode: IPSMode = "dry_run"
    protected_ports: Set[int] = Field(default_factory=lambda: set(DEFAULT_PROTECTED_PORTS))
    protected_ips: List[str] = Field(default_factory=list)


class ActiveBlock(BaseModel):
    """State record for an active or released IP block."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    ip: str
    mode: IPSMode
    status: Literal["active", "expired", "unblocked", "rolled_back"] = "active"
    rule_names: List[str] = Field(default_factory=list)
    reason: str = ""
    tier: str = "known_threat"
    ttl_sec: int = 300
    created_at: float
    expires_at: float
    released_at: Optional[float] = None
    release_reason: Optional[str] = None

    def to_block_record(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        ts = float(now if now is not None else time.time())
        remaining = max(0.0, float(self.expires_at) - ts) if self.status == "active" else 0.0
        return {
            "id": self.id,
            "ip": self.ip,
            "mode": self.mode,
            "status": self.status,
            "rule_names": list(self.rule_names),
            "reason": self.reason,
            "tier": self.tier,
            "ttl_sec": int(self.ttl_sec),
            "created_at": float(self.created_at),
            "expires_at": float(self.expires_at),
            "remaining_sec": round(remaining, 3),
            "released_at": self.released_at,
            "release_reason": self.release_reason,
        }


class GuardrailOutcome(BaseModel):
    """Result of evaluating and enforcing a PolicyDecision through GuardrailsManager."""

    execution_status: Literal[
        "allowed",
        "alert_only",
        "blocked",
        "refreshed",
        "blocked_by_guard",
        "monitor_only_suppressed",
        "unblocked",
        "failed",
    ]
    reason: str
    block: Optional[ActiveBlock] = None
    enforcement: Optional[EnforcementResult] = None


class HostProtectionDetector:
    """Tracks auto-detected host infrastructure IPs and operator-managed allowlist entries."""

    def __init__(
        self,
        *,
        protected_ports: Optional[Iterable[int]] = None,
        extra_protected_ips: Optional[Sequence[str]] = None,
        system_detector: Optional[Callable[[], Dict[str, Sequence[str]]]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.protected_ports: Set[int] = (
            set(int(p) for p in protected_ports)
            if protected_ports is not None
            else set(DEFAULT_PROTECTED_PORTS)
        )
        self._system_detector = system_detector or _default_system_detector
        self._auto_entries: List[Tuple[IPNetwork, AllowlistEntry]] = []
        self._manual_entries: Dict[str, Tuple[IPNetwork, AllowlistEntry]] = {}

        self._populate_auto_entries(extra_protected_ips or ())

    def _add_auto(self, raw_entry: str, *, category: str, note: str) -> None:
        net = _parse_network_safe(raw_entry)
        if net is None:
            return
        canonical = str(net)
        for existing_net, existing_entry in self._auto_entries:
            if existing_net == net and existing_entry.category == category:
                return
        self._auto_entries.append(
            (
                net,
                AllowlistEntry(
                    entry=canonical,
                    source="auto",
                    category=category,
                    note=note,
                ),
            )
        )

    def _populate_auto_entries(self, extra_protected_ips: Sequence[str]) -> None:
        detected: Dict[str, Sequence[str]] = {}
        try:
            detected = self._system_detector() or {}
        except Exception:
            detected = {}

        for raw_ip in detected.get("local_ips", ()):
            parsed = _parse_ip_safe(str(raw_ip))
            if parsed is not None and not parsed.is_loopback:
                self._add_auto(str(parsed), category="local_nic", note="Local host interface IP")

        for raw_ip in detected.get("gateways", ()):
            parsed = _parse_ip_safe(str(raw_ip))
            if parsed is not None:
                self._add_auto(str(parsed), category="gateway", note="Detected default gateway")

        for raw_ip in detected.get("dns_servers", ()):
            parsed = _parse_ip_safe(str(raw_ip))
            if parsed is not None:
                self._add_auto(str(parsed), category="dns_dhcp", note="Detected DNS server")

        for raw_ip in detected.get("dhcp_servers", ()):
            parsed = _parse_ip_safe(str(raw_ip))
            if parsed is not None:
                self._add_auto(str(parsed), category="dns_dhcp", note="Detected DHCP server")

        for raw_ip in extra_protected_ips:
            self._add_auto(str(raw_ip), category="configured_protected", note="Configured protected IP/CIDR")

        for cidr, note in _LOOPBACK_NETWORKS:
            self._add_auto(cidr, category="loopback", note=note)

        for cidr, note in _SPECIAL_NETWORKS:
            self._add_auto(cidr, category="special", note=note)

    def add_manual(self, raw_entry: str, *, note: str = "") -> AllowlistEntry:
        if not isinstance(raw_entry, str) or not raw_entry.strip() or "%" in raw_entry:
            raise ValueError(f"Invalid IP or CIDR entry: {raw_entry!r}")
        cleaned = raw_entry.strip()
        if any(ch.isspace() for ch in cleaned):
            raise ValueError(f"Invalid IP or CIDR entry: {raw_entry!r}")
        try:
            net = ipaddress.ip_network(cleaned, strict=False)
        except ValueError as exc:
            raise ValueError(f"Invalid IP or CIDR entry: {raw_entry!r}") from exc

        canonical = str(net)
        item = AllowlistEntry(
            entry=canonical,
            source="manual",
            category="manual",
            note=note.strip() or "Operator manual allowlist",
        )
        with self._lock:
            self._manual_entries[canonical] = (net, item)
        return item

    def remove_manual(self, raw_entry: str) -> AllowlistEntry:
        if not isinstance(raw_entry, str) or not raw_entry.strip() or "%" in raw_entry:
            raise ValueError(f"Invalid IP or CIDR entry: {raw_entry!r}")
        cleaned = raw_entry.strip()
        try:
            net = ipaddress.ip_network(cleaned, strict=False)
        except ValueError as exc:
            raise ValueError(f"Invalid IP or CIDR entry: {raw_entry!r}") from exc
        canonical = str(net)

        with self._lock:
            if canonical in self._manual_entries:
                _, removed = self._manual_entries.pop(canonical)
                return removed
            # Also match bare IP input against /32 or /128 manual entries if user omitted mask.
            for key, (existing_net, existing_entry) in list(self._manual_entries.items()):
                if existing_net == net:
                    self._manual_entries.pop(key)
                    return existing_entry
            for existing_net, auto_entry in self._auto_entries:
                if existing_net == net or auto_entry.entry == cleaned:
                    raise PermissionError(
                        f"Cannot remove auto-protected allowlist entry: {auto_entry.entry}"
                    )
        raise KeyError(f"Allowlist entry not found: {raw_entry!r}")

    def list_entries(self) -> List[AllowlistEntry]:
        with self._lock:
            entries = [item.model_copy() for _, item in self._auto_entries]
            entries.extend(item.model_copy() for _, item in self._manual_entries.values())
            return entries

    def is_protected(
        self,
        ip: str,
        *,
        src_port: Optional[int] = None,
        dst_port: Optional[int] = None,
        mode: IPSMode = "dry_run",
    ) -> Tuple[bool, str]:
        norm_ip = validate_ip(ip)
        addr = ipaddress.ip_address(norm_ip)
        candidates: List[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]] = [addr]
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            candidates.append(addr.ipv4_mapped)

        if any(cand.is_loopback for cand in candidates) and mode != "simulated":
            return True, "protected_loopback"

        with self._lock:
            # Manual operator allowlist applies across all modes.
            for net, _ in self._manual_entries.values():
                for cand in candidates:
                    if cand.version == net.version and cand in net:
                        return True, "protected_manual_allowlist"

            # Check auto-detected infrastructure categories in deterministic priority order.
            reason_by_category = {
                "local_nic": "protected_local_nic",
                "gateway": "protected_gateway",
                "dns_dhcp": "protected_dns_dhcp",
                "configured_protected": "protected_configured_allowlist",
                "special": "protected_special_address",
            }
            for net, entry in self._auto_entries:
                if entry.category == "loopback":
                    continue
                for cand in candidates:
                    if cand.version == net.version and cand in net:
                        return True, reason_by_category.get(
                            entry.category, "protected_auto_allowlist"
                        )

        if any(
            cand.is_unspecified or cand.is_multicast or cand.is_link_local
            for cand in candidates
        ):
            return True, "protected_special_address"

        if (src_port is not None and int(src_port) in self.protected_ports) or (
            dst_port is not None and int(dst_port) in self.protected_ports
        ):
            return True, "protected_management_port"

        return False, ""


class GuardrailsManager:
    """Thread-safe coordinator for IPS modes, safety checks, TTL expiry, and rollback."""

    def __init__(
        self,
        *,
        config: Optional[GuardrailsConfig] = None,
        detector: Optional[HostProtectionDetector] = None,
        enforcer_factory: Optional[Callable[[IPSMode], BaseEnforcer]] = None,
    ) -> None:
        self.config = config or GuardrailsConfig()
        if self.config.default_mode not in VALID_IPS_MODES:
            raise ValueError(f"Unsupported default IPS mode: {self.config.default_mode!r}")

        self.detector = detector or HostProtectionDetector(
            protected_ports=self.config.protected_ports,
            extra_protected_ips=self.config.protected_ips,
        )
        self._enforcer_factory = enforcer_factory or self._default_enforcer_factory
        self._lock = threading.RLock()
        self.mode: IPSMode = self.config.default_mode
        self._enforcer: BaseEnforcer = self._enforcer_factory(self.mode)
        self._active_blocks: Dict[str, ActiveBlock] = {}

    @staticmethod
    def _default_enforcer_factory(mode: IPSMode) -> BaseEnforcer:
        if mode == "simulated":
            return SimulatedEnforcer()
        if mode == "active_windows_firewall":
            return WindowsFirewallEnforcer()
        return DryRunEnforcer()

    @property
    def enforcer(self) -> BaseEnforcer:
        with self._lock:
            return self._enforcer

    def set_mode(
        self,
        new_mode: IPSMode,
        *,
        enforcer_override: Optional[BaseEnforcer] = None,
        now: Optional[float] = None,
    ) -> List[ActiveBlock]:
        if new_mode not in VALID_IPS_MODES:
            raise ValueError(
                f"Invalid IPS mode {new_mode!r}; expected one of {VALID_IPS_MODES}"
            )
        with self._lock:
            if new_mode == self.mode and enforcer_override is None:
                return []
            next_enforcer = enforcer_override or self._enforcer_factory(new_mode)
            rolled_back = self.rollback_all(reason="mode_change", now=now)
            failed_ips = sorted(
                set(self._active_blocks.keys()) | set(self._enforcer.list_active_ips())
            )
            if failed_ips:
                raise RollbackFailedError(
                    f"Failed to roll back active blocks before switching mode: {', '.join(failed_ips)}",
                    rolled_back=rolled_back,
                    failed_ips=failed_ips,
                )
            self.mode = new_mode
            self._enforcer = next_enforcer
            return rolled_back

    def apply_decision(
        self,
        decision: PolicyDecision,
        *,
        now: Optional[float] = None,
        record_intent: Optional[Callable[[ActiveBlock], None]] = None,
    ) -> GuardrailOutcome:
        ts = float(now if now is not None else time.time())
        with self._lock:
            if decision.action == "ALLOW":
                return GuardrailOutcome(execution_status="allowed", reason=decision.reason)
            if decision.action == "ALERT_ONLY":
                return GuardrailOutcome(execution_status="alert_only", reason=decision.reason)

            if self.mode == "monitor_only":
                return GuardrailOutcome(
                    execution_status="monitor_only_suppressed",
                    reason="monitor_only_mode",
                )

            if not decision.target_ip:
                return GuardrailOutcome(
                    execution_status="failed",
                    reason="invalid_or_missing_src_ip",
                )

            try:
                norm_ip = validate_ip(decision.target_ip)
            except ValueError as exc:
                return GuardrailOutcome(execution_status="failed", reason=str(exc))

            protected, guard_reason = self.detector.is_protected(
                norm_ip,
                src_port=decision.src_port,
                dst_port=decision.dst_port,
                mode=self.mode,
            )
            if protected:
                return GuardrailOutcome(execution_status="blocked_by_guard", reason=guard_reason)

            ttl_sec = max(1, int(decision.ttl_sec or 300))
            if norm_ip in self._active_blocks:
                existing = self._active_blocks[norm_ip]
                if existing.expires_at <= ts:
                    return GuardrailOutcome(execution_status="failed", reason="block_expiry_cleanup_pending")
                if ts + ttl_sec >= existing.expires_at:
                    existing.expires_at = ts + ttl_sec
                    existing.ttl_sec = ttl_sec
                return GuardrailOutcome(
                    execution_status="refreshed",
                    reason="block_ttl_refreshed",
                    block=existing.model_copy(),
                )

            block = ActiveBlock(
                ip=norm_ip,
                mode=self.mode,
                status="active",
                reason=decision.reason,
                tier=decision.tier,
                ttl_sec=ttl_sec,
                created_at=ts,
                expires_at=ts + ttl_sec,
            )
            if self.mode != "active_windows_firewall":
                record_intent = None
            has_intent = record_intent is not None
            if record_intent is not None:
                block.rule_names = rule_names_for_ip(norm_ip)
                record_intent(block)

            try:
                res = self._enforcer.block_ip(norm_ip, ttl_sec=ttl_sec, reason=decision.reason)
            except Exception as exc:
                logger.warning("Failed to block %s: %s", norm_ip, exc)
                res = EnforcementResult(
                    success=False, mode=self.mode, action="block", ip=norm_ip,
                    rule_names=block.rule_names, message=str(exc), cleanup_pending=has_intent,
                )

            block.rule_names = list(res.rule_names)
            if not res.success:
                block.reason = res.message or "enforcer_block_failed"
                if res.cleanup_pending:
                    block.expires_at = ts
                    self._active_blocks[norm_ip] = block
                elif has_intent:
                    block.status = "rolled_back"
                    block.released_at = ts
                    block.release_reason = "enforcement_failed"
                return GuardrailOutcome(
                    execution_status="failed", reason=block.reason, enforcement=res,
                    block=block.model_copy() if has_intent or res.cleanup_pending else None,
                )

            self._active_blocks[norm_ip] = block
            return GuardrailOutcome(
                execution_status="blocked",
                reason=decision.reason,
                block=block.model_copy(),
                enforcement=res,
            )

    def unblock_ip(
        self,
        ip: str,
        *,
        reason: str = "manual_unblock",
        now: Optional[float] = None,
    ) -> GuardrailOutcome:
        ts = float(now if now is not None else time.time())
        norm_ip = validate_ip(ip)
        with self._lock:
            existing = self._active_blocks.get(norm_ip)
            try:
                res = self._enforcer.unblock_ip(norm_ip)
            except Exception as exc:
                logger.warning("Failed to unblock %s: %s", norm_ip, exc)
                res = EnforcementResult(
                    success=False,
                    mode=self.mode,
                    action="unblock",
                    ip=norm_ip,
                    rule_names=list(existing.rule_names) if existing is not None else [],
                    message=str(exc),
                )

            if not res.success:
                return GuardrailOutcome(
                    execution_status="failed",
                    reason=res.message or "unblock_failed",
                    block=existing.model_copy() if existing else None,
                    enforcement=res,
                )

            existing = self._active_blocks.pop(norm_ip, None)
            if existing is not None:
                existing.status = "unblocked"
                existing.released_at = ts
                existing.release_reason = reason

            return GuardrailOutcome(
                execution_status="unblocked",
                reason=reason,
                block=existing.model_copy() if existing else None,
                enforcement=res,
            )

    def expire_due(self, now: Optional[float] = None, *, ip: Optional[str] = None) -> List[ActiveBlock]:
        ts = float(now if now is not None else time.time())
        expired_blocks: List[ActiveBlock] = []
        with self._lock:
            candidates = self._active_blocks if ip is None else (ip,)
            due_ips = [
                target for target in candidates
                if target in self._active_blocks and self._active_blocks[target].expires_at <= ts
            ]
            for ip in due_ips:
                blk = self._active_blocks[ip]
                try:
                    res = self._enforcer.unblock_ip(ip)
                except Exception as exc:
                    logger.warning("Failed to expire block for %s: %s", ip, exc)
                    continue
                if not res.success:
                    logger.warning(
                        "Failed to expire block for %s: %s",
                        ip,
                        res.message or "unblock_failed",
                    )
                    continue
                self._active_blocks.pop(ip, None)
                blk.status = "expired"
                blk.released_at = ts
                blk.release_reason = "ttl_expired"
                expired_blocks.append(blk.model_copy())
        return expired_blocks

    def rollback_all(
        self,
        reason: str = "shutdown",
        *,
        now: Optional[float] = None,
    ) -> List[ActiveBlock]:
        ts = float(now if now is not None else time.time())
        rolled_back: List[ActiveBlock] = []
        with self._lock:
            if not self._active_blocks and not self._enforcer.list_active_ips():
                return []
            try:
                results = self._enforcer.rollback_all()
            except Exception as exc:
                logger.warning("Failed during rollback_all (%s): %s", reason, exc)
                return []
            result_by_ip = {r.ip: r for r in results}
            still_active = set(self._enforcer.list_active_ips())
            for ip, blk in list(self._active_blocks.items()):
                succeeded = (
                    bool(result_by_ip[ip].success) if ip in result_by_ip else True
                ) and (ip not in still_active)
                if succeeded:
                    self._active_blocks.pop(ip, None)
                    blk.status = "rolled_back"
                    blk.released_at = ts
                    blk.release_reason = reason
                    rolled_back.append(blk.model_copy())
                else:
                    msg = (
                        result_by_ip[ip].message
                        if ip in result_by_ip
                        else "still_active_in_enforcer"
                    )
                    logger.warning("Failed to roll back block for %s: %s", ip, msg)
        return rolled_back

    def list_active_blocks(self, *, now: Optional[float] = None) -> List[Dict[str, Any]]:
        ts = float(now if now is not None else time.time())
        with self._lock:
            return [blk.to_block_record(now=ts) for blk in self._active_blocks.values()]

    def add_manual_allowlist(self, entry: str, *, note: str = "") -> AllowlistEntry:
        return self.detector.add_manual(entry, note=note)

    def remove_manual_allowlist(self, entry: str) -> AllowlistEntry:
        return self.detector.remove_manual(entry)

    def list_allowlist(self) -> List[Dict[str, Any]]:
        return [item.model_dump() for item in self.detector.list_entries()]

    def get_protected_ports(self) -> List[int]:
        return sorted(self.detector.protected_ports)
