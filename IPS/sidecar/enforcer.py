"""Firewall enforcement abstractions and implementations (DryRun, Simulated, Windows Firewall)."""

from __future__ import annotations

import ipaddress
import subprocess
import threading
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field

_FORBIDDEN_IP_CHARS = frozenset({"%", "/", "\\", "&", "|", ";", "$", "`", "<", ">", "=", '"', "'", "\x00"})


def validate_ip(ip: str) -> str:
    """Validate and normalize an IPv4/IPv6 address, rejecting zone IDs, CIDRs, flags, and hostnames."""
    if not isinstance(ip, str):
        raise ValueError(f"IP address must be a string, got {type(ip).__name__}")
    raw = ip.strip()
    if not raw:
        raise ValueError("IP address must not be empty")
    if raw.startswith("-"):
        raise ValueError(f"Invalid IP address (flag-like prefix): {ip!r}")
    if any(ch.isspace() for ch in raw):
        raise ValueError(f"Invalid IP address (contains whitespace): {ip!r}")
    if any(ch in _FORBIDDEN_IP_CHARS for ch in raw):
        raise ValueError(f"Invalid IP address (forbidden character or zone/CIDR): {ip!r}")
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid IP address: {ip!r}") from exc
    return str(addr)


def rule_names_for_ip(normalized_ip: str) -> List[str]:
    """Return canonical inbound and outbound Windows Firewall rule names for an IP."""
    return [
        f"AEGIS_IPS_BLOCK_{normalized_ip}_IN",
        f"AEGIS_IPS_BLOCK_{normalized_ip}_OUT",
    ]


def build_netsh_add_commands(normalized_ip: str) -> List[List[str]]:
    """Build exact netsh advfirewall add-rule argv lists for inbound and outbound blocks."""
    rule_in, rule_out = rule_names_for_ip(normalized_ip)
    return [
        [
            "netsh",
            "advfirewall",
            "firewall",
            "add",
            "rule",
            f"name={rule_in}",
            "dir=in",
            "action=block",
            f"remoteip={normalized_ip}",
            "enable=yes",
        ],
        [
            "netsh",
            "advfirewall",
            "firewall",
            "add",
            "rule",
            f"name={rule_out}",
            "dir=out",
            "action=block",
            f"remoteip={normalized_ip}",
            "enable=yes",
        ],
    ]


def build_netsh_delete_commands(normalized_ip: str) -> List[List[str]]:
    """Build exact netsh advfirewall delete-rule argv lists for inbound and outbound blocks."""
    rule_in, rule_out = rule_names_for_ip(normalized_ip)
    return [
        [
            "netsh",
            "advfirewall",
            "firewall",
            "delete",
            "rule",
            f"name={rule_in}",
        ],
        [
            "netsh",
            "advfirewall",
            "firewall",
            "delete",
            "rule",
            f"name={rule_out}",
        ],
    ]


class EnforcementResult(BaseModel):
    """Structured result emitted by an enforcer block, unblock, or rollback call."""

    success: bool
    mode: str
    action: Literal["block", "unblock", "rollback"]
    ip: str
    rule_names: List[str] = Field(default_factory=list)
    commands: List[List[str]] = Field(default_factory=list)
    message: str = ""
    cleanup_pending: bool = False


class BaseEnforcer(ABC):
    """Abstract interface for host IPS enforcement backends."""

    mode: str

    @abstractmethod
    def block_ip(self, ip: str, *, ttl_sec: int, reason: str = "") -> EnforcementResult:
        """Apply a block for the specified IP address."""

    @abstractmethod
    def unblock_ip(self, ip: str) -> EnforcementResult:
        """Remove any block for the specified IP address."""

    @abstractmethod
    def list_active_ips(self) -> List[str]:
        """Return currently active blocked IP addresses."""

    @abstractmethod
    def rollback_all(self) -> List[EnforcementResult]:
        """Remove all active blocks created by this enforcer."""


class DryRunEnforcer(BaseEnforcer):
    """Records intended firewall rules and planned netsh commands without touching the OS."""

    mode: str = "dry_run"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active: Dict[str, Dict[str, Any]] = {}

    def block_ip(self, ip: str, *, ttl_sec: int, reason: str = "") -> EnforcementResult:
        norm_ip = validate_ip(ip)
        rules = rule_names_for_ip(norm_ip)
        cmds = build_netsh_add_commands(norm_ip)
        with self._lock:
            if norm_ip in self._active:
                return EnforcementResult(
                    success=True,
                    mode=self.mode,
                    action="block",
                    ip=norm_ip,
                    rule_names=rules,
                    commands=[],
                    message="already_blocked_dry_run",
                )
            self._active[norm_ip] = {"ttl_sec": int(ttl_sec), "reason": reason, "rule_names": rules}
        return EnforcementResult(
            success=True,
            mode=self.mode,
            action="block",
            ip=norm_ip,
            rule_names=rules,
            commands=cmds,
            message="dry_run_block_planned",
        )

    def unblock_ip(self, ip: str) -> EnforcementResult:
        norm_ip = validate_ip(ip)
        rules = rule_names_for_ip(norm_ip)
        cmds = build_netsh_delete_commands(norm_ip)
        with self._lock:
            existed = self._active.pop(norm_ip, None) is not None
        return EnforcementResult(
            success=True,
            mode=self.mode,
            action="unblock",
            ip=norm_ip,
            rule_names=rules,
            commands=cmds,
            message="dry_run_unblock_planned" if existed else "dry_run_unblock_not_active",
        )

    def list_active_ips(self) -> List[str]:
        with self._lock:
            return list(self._active.keys())

    def rollback_all(self) -> List[EnforcementResult]:
        with self._lock:
            ips = list(self._active.keys())
        results: List[EnforcementResult] = []
        for ip in ips:
            res = self.unblock_ip(ip)
            results.append(
                EnforcementResult(
                    success=res.success,
                    mode=self.mode,
                    action="rollback",
                    ip=ip,
                    rule_names=res.rule_names,
                    commands=res.commands,
                    message="dry_run_rollback",
                )
            )
        return results


class SimulatedEnforcer(BaseEnforcer):
    """In-memory simulated enforcement backend supporting loopback testing without OS calls."""

    mode: str = "simulated"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active: Dict[str, Dict[str, Any]] = {}

    def block_ip(self, ip: str, *, ttl_sec: int, reason: str = "") -> EnforcementResult:
        norm_ip = validate_ip(ip)
        rules = rule_names_for_ip(norm_ip)
        with self._lock:
            if norm_ip in self._active:
                return EnforcementResult(
                    success=True,
                    mode=self.mode,
                    action="block",
                    ip=norm_ip,
                    rule_names=rules,
                    commands=[],
                    message="already_blocked_simulated",
                )
            self._active[norm_ip] = {"ttl_sec": int(ttl_sec), "reason": reason, "rule_names": rules}
        return EnforcementResult(
            success=True,
            mode=self.mode,
            action="block",
            ip=norm_ip,
            rule_names=rules,
            commands=[],
            message="simulated_block_applied",
        )

    def unblock_ip(self, ip: str) -> EnforcementResult:
        norm_ip = validate_ip(ip)
        rules = rule_names_for_ip(norm_ip)
        with self._lock:
            existed = self._active.pop(norm_ip, None) is not None
        return EnforcementResult(
            success=True,
            mode=self.mode,
            action="unblock",
            ip=norm_ip,
            rule_names=rules,
            commands=[],
            message="simulated_unblock_applied" if existed else "simulated_unblock_not_active",
        )

    def list_active_ips(self) -> List[str]:
        with self._lock:
            return list(self._active.keys())

    def rollback_all(self) -> List[EnforcementResult]:
        with self._lock:
            ips = list(self._active.keys())
        results: List[EnforcementResult] = []
        for ip in ips:
            res = self.unblock_ip(ip)
            results.append(
                EnforcementResult(
                    success=res.success,
                    mode=self.mode,
                    action="rollback",
                    ip=ip,
                    rule_names=res.rule_names,
                    commands=[],
                    message="simulated_rollback",
                )
            )
        return results


def _default_command_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        shell=False,
        timeout=10,
    )


def _interpret_runner_output(result: Any) -> tuple[int, str, str]:
    if isinstance(result, int) and not isinstance(result, bool):
        return result, "", ""
    if isinstance(result, tuple) and len(result) == 3:
        rc, out, err = result
        return int(rc), str(out or ""), str(err or "")
    rc = getattr(result, "returncode", None)
    if rc is not None:
        out = getattr(result, "stdout", "") or ""
        err = getattr(result, "stderr", "") or ""
        return int(rc), str(out), str(err)
    raise TypeError(f"Unsupported command_runner return value: {result!r}")


class WindowsFirewallEnforcer(BaseEnforcer):
    """Windows Defender Firewall enforcer backed by an injectable command_runner."""

    mode: str = "active_windows_firewall"

    def __init__(
        self,
        *,
        command_runner: Optional[Callable[[List[str]], Any]] = None,
    ) -> None:
        self._runner = command_runner or _default_command_runner
        self._lock = threading.RLock()
        self._active: Dict[str, List[str]] = {}

    def _run_cmd(self, cmd: List[str]) -> tuple[Optional[int], str]:
        try:
            raw = self._runner(cmd)
            rc, stdout, stderr = _interpret_runner_output(raw)
            detail = (stderr or stdout).strip()
            return rc, detail
        except Exception as exc:
            return None, str(exc)

    def block_ip(self, ip: str, *, ttl_sec: int, reason: str = "") -> EnforcementResult:
        norm_ip = validate_ip(ip)
        rules = rule_names_for_ip(norm_ip)
        cmd_in, cmd_out = build_netsh_add_commands(norm_ip)

        with self._lock:
            if norm_ip in self._active:
                return EnforcementResult(
                    success=True,
                    mode=self.mode,
                    action="block",
                    ip=norm_ip,
                    rule_names=rules,
                    commands=[],
                    message="already_blocked",
                )

            executed: List[List[str]] = [cmd_in]
            rc_in, msg_in = self._run_cmd(cmd_in)
            if rc_in != 0:
                if rc_in is None:
                    self._active[norm_ip] = [rules[0]]
                return EnforcementResult(
                    success=False,
                    mode=self.mode,
                    action="block",
                    ip=norm_ip,
                    rule_names=rules,
                    commands=executed,
                    message=f"failed_add_inbound_rule: {msg_in or f'exit={rc_in}'}",
                    cleanup_pending=rc_in is None,
                )

            executed.append(cmd_out)
            rc_out, msg_out = self._run_cmd(cmd_out)
            if rc_out != 0:
                # Track the inbound rule if immediate cleanup fails.
                del_in = build_netsh_delete_commands(norm_ip)[0]
                executed.append(del_in)
                rc_delete, msg_delete = self._run_cmd(del_in)
                remaining = []
                detail = f"failed_add_outbound_rule: {msg_out or f'exit={rc_out}'}"
                if self._delete_failed(rc_delete, msg_delete):
                    remaining.append(rules[0])
                    detail += f"; inbound_rollback_failed: {msg_delete or f'exit={rc_delete}'}"
                if rc_out is None:
                    remaining.append(rules[1])
                if remaining:
                    self._active[norm_ip] = remaining
                return EnforcementResult(
                    success=False,
                    mode=self.mode,
                    action="block",
                    ip=norm_ip,
                    rule_names=remaining,
                    commands=executed,
                    message=detail,
                    cleanup_pending=bool(remaining),
                )

            self._active[norm_ip] = rules
            return EnforcementResult(
                success=True,
                mode=self.mode,
                action="block",
                ip=norm_ip,
                rule_names=rules,
                commands=executed,
                message="windows_firewall_rules_added",
            )

    @staticmethod
    def _delete_failed(returncode: Optional[int], detail: str) -> bool:
        return returncode != 0 and detail.casefold() != "no rules match the specified criteria."

    def unblock_ip(self, ip: str) -> EnforcementResult:
        norm_ip = validate_ip(ip)
        rules = rule_names_for_ip(norm_ip)
        cmd_in, cmd_out = build_netsh_delete_commands(norm_ip)

        with self._lock:
            pending_rules = list(self._active.get(norm_ip, rules))
            commands: List[List[str]] = []
            remaining: List[str] = []
            errors: List[str] = []

            if rules[0] in pending_rules:
                commands.append(cmd_in)
                rc_in, msg_in = self._run_cmd(cmd_in)
                if self._delete_failed(rc_in, msg_in):
                    remaining.append(rules[0])
                    errors.append(f"inbound_delete_failed: {msg_in or f'exit={rc_in}'}")

            if rules[1] in pending_rules:
                commands.append(cmd_out)
                rc_out, msg_out = self._run_cmd(cmd_out)
                if self._delete_failed(rc_out, msg_out):
                    remaining.append(rules[1])
                    errors.append(f"outbound_delete_failed: {msg_out or f'exit={rc_out}'}")

            success = len(errors) == 0
            if success:
                self._active.pop(norm_ip, None)
            else:
                self._active[norm_ip] = remaining

        return EnforcementResult(
            success=success,
            mode=self.mode,
            action="unblock",
            ip=norm_ip,
            rule_names=rules,
            commands=commands,
            message="windows_firewall_rules_deleted" if success else "; ".join(errors),
        )

    def list_active_ips(self) -> List[str]:
        with self._lock:
            return list(self._active.keys())

    def rollback_all(self) -> List[EnforcementResult]:
        with self._lock:
            ips = list(self._active.keys())

        results: List[EnforcementResult] = []
        for ip in ips:
            try:
                res = self.unblock_ip(ip)
                results.append(
                    EnforcementResult(
                        success=res.success,
                        mode=self.mode,
                        action="rollback",
                        ip=ip,
                        rule_names=res.rule_names,
                        commands=res.commands,
                        message=res.message,
                    )
                )
            except Exception as exc:
                results.append(
                    EnforcementResult(
                        success=False,
                        mode=self.mode,
                        action="rollback",
                        ip=ip,
                        rule_names=rule_names_for_ip(ip),
                        commands=[],
                        message=str(exc),
                    )
                )

        return results
