"""Black-box acceptance and regression tests for the AEGIS Wave 2 Host IPS Sidecar."""

from __future__ import annotations

import asyncio
import csv
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
import websockets
from fastapi.testclient import TestClient

from IPS.contracts.schemas import AEGIS_DEFAULT_THRESHOLD, IDSAlertEvent
from IPS.sidecar.app import SidecarRuntime, create_app
from IPS.sidecar.enforcer import (
    DryRunEnforcer,
    SimulatedEnforcer,
    WindowsFirewallEnforcer,
    validate_ip,
)
from IPS.sidecar.guardrails import (
    DEFAULT_PROTECTED_PORTS,
    GuardrailsConfig,
    GuardrailsManager,
    HostProtectionDetector,
    RollbackFailedError,
)
from IPS.sidecar.policy import PolicyConfig, PolicyDecision, PolicyEngine
from IPS.sidecar.store import IPSStore


def _make_event(
    *,
    tier: str = "none",
    status: str = "benign",
    attack_score: float = -1.5,
    novelty_score: float | None = 0.02,
    src_ip: str | None = "203.0.113.50",
    dst_ip: str | None = "10.0.2.15",
    src_port: int | None = 54321,
    dst_port: int | None = 443,
    protocol: str | None = "tcp",
    alert: bool = False,
) -> IDSAlertEvent:
    return IDSAlertEvent(
        tier=tier,  # type: ignore[arg-type]
        alert_level=tier,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        attack_score=attack_score,
        novelty_score=novelty_score,
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=src_port,
        dst_port=dst_port,
        protocol=protocol,
        alert=alert,
        timestamp=1700000000.0,
    )


def _mock_detector(
    *,
    local_ips: List[str] | None = None,
    gateways: List[str] | None = None,
    dns_servers: List[str] | None = None,
    dhcp_servers: List[str] | None = None,
    extra_protected_ips: List[str] | None = None,
) -> HostProtectionDetector:
    snapshot = {
        "local_ips": local_ips if local_ips is not None else ["192.168.1.50", "fe80::1%12"],
        "gateways": gateways if gateways is not None else ["192.168.1.1"],
        "dns_servers": dns_servers if dns_servers is not None else ["8.8.8.8"],
        "dhcp_servers": dhcp_servers if dhcp_servers is not None else ["192.168.1.2"],
    }
    return HostProtectionDetector(
        extra_protected_ips=extra_protected_ips,
        system_detector=lambda: snapshot,
    )


class RecordingRunner:
    """In-memory mock subprocess runner; never invokes host netsh."""

    def __init__(self, fail_substrings: Dict[str, int] | None = None) -> None:
        self.commands: List[List[str]] = []
        self.fail_substrings = fail_substrings or {}

    def __call__(self, cmd: List[str]) -> SimpleNamespace:
        self.commands.append(list(cmd))
        joined = " ".join(cmd)
        for token, rc in self.fail_substrings.items():
            if token in joined:
                return SimpleNamespace(returncode=rc, stdout="", stderr=f"mock failure for {token}")
        return SimpleNamespace(returncode=0, stdout="Ok.", stderr="")


# ---------------------------------------------------------------------------
# 1. Policy Tiers & Rolling Escalation
# ---------------------------------------------------------------------------


class TestPolicyEngine:
    def test_benign_none_maps_to_allow(self) -> None:
        engine = PolicyEngine()
        dec = engine.evaluate(_make_event(tier="none", status="benign", attack_score=-2.0), now=100.0)
        assert dec.action == "ALLOW"
        assert dec.ttl_sec == 0
        assert dec.target_ip == "203.0.113.50"

    def test_novel_anomaly_never_auto_blocks_even_repeated_or_high_novelty(self) -> None:
        engine = PolicyEngine(PolicyConfig(repeat_alert_count=2, repeat_window_sec=60.0))
        for i in range(6):
            dec = engine.evaluate(
                _make_event(
                    tier="novel_anomaly",
                    status="suspicious",
                    attack_score=0.1,
                    novelty_score=99.9,
                    alert=True,
                ),
                now=100.0 + i,
            )
            assert dec.action == "ALERT_ONLY"
            assert dec.ttl_sec == 0
            assert dec.reason == "novel_anomaly_alert_only"

        # Novel alerts must not prime the rolling known_threat escalation counter.
        follow_up = engine.evaluate(
            _make_event(
                tier="known_threat",
                status="attack",
                attack_score=AEGIS_DEFAULT_THRESHOLD - 0.1,
                alert=True,
            ),
            now=110.0,
        )
        assert follow_up.action == "ALERT_ONLY"
        assert follow_up.rolling_alert_count == 0

    def test_known_threat_rolling_escalation_and_window_pruning(self) -> None:
        engine = PolicyEngine(
            PolicyConfig(
                block_threshold=0.5,
                repeat_alert_count=3,
                repeat_window_sec=10.0,
                default_ttl_sec=300,
            )
        )
        ev = _make_event(tier="known_threat", status="attack", attack_score=0.55, alert=True)

        d1 = engine.evaluate(ev, now=100.0)
        d2 = engine.evaluate(ev.model_copy(update={"src_port": 54322}), now=104.0)
        assert d1.action == "ALERT_ONLY"
        assert d1.rolling_alert_count == 1
        assert d2.action == "ALERT_ONLY"
        assert d2.rolling_alert_count == 2

        # Advance past window for d1 (100.0 is pruned at now=111.0 since cutoff=101.0).
        d3_outside = engine.evaluate(ev.model_copy(update={"src_port": 54323}), now=111.0)
        assert d3_outside.action == "ALERT_ONLY"
        assert d3_outside.rolling_alert_count == 2

        # 3rd alert within [102.0, 112.0] triggers TEMP_BLOCK_IP.
        d4_escalated = engine.evaluate(ev.model_copy(update={"src_port": 54324}), now=112.0)
        assert d4_escalated.action == "TEMP_BLOCK_IP"
        assert d4_escalated.ttl_sec == 300
        assert d4_escalated.rolling_alert_count == 3
        assert d4_escalated.reason == "distinct_flows_confirmed"

    @pytest.mark.parametrize("tier", ["known_threat", "critical_hybrid"])
    def test_confirmation_rejects_replay_and_other_services(self, tier) -> None:
        engine = PolicyEngine(PolicyConfig(repeat_alert_count=2, critical_ttl_sec=600))
        ev = _make_event(tier=tier, status="attack", attack_score=2.0, alert=True)
        ev = ev.model_copy(update={"event_id": "first"})
        assert engine.evaluate(ev, now=100).action == "ALERT_ONLY"
        assert engine.evaluate(ev, now=101).reason == "duplicate_confirmation_flow"
        replay = ev.model_copy(update={"event_id": "new-id"})
        assert engine.evaluate(replay, now=102).reason == "duplicate_confirmation_flow"
        other_service = replay.model_copy(update={"dst_port": 80, "src_port": 50001})
        assert engine.evaluate(other_service, now=103).action == "ALERT_ONLY"
        confirmed = replay.model_copy(update={"src_port": 50001})
        decision = engine.evaluate(confirmed, now=104)
        assert decision.action == "TEMP_BLOCK_IP"
        assert decision.ttl_sec == (600 if tier == "critical_hybrid" else 300)
        assert engine.evaluate(confirmed, now=105).action == "ALERT_ONLY"

    @pytest.mark.parametrize("bad_ip", [None, "", "not-an-ip", "198.51.100.1/24", "fe80::1%12"])
    def test_missing_or_invalid_src_ip_falls_back_to_alert_only(self, bad_ip: str | None) -> None:
        engine = PolicyEngine()
        for tier in ("known_threat", "critical_hybrid"):
            dec = engine.evaluate(
                _make_event(
                    tier=tier,
                    status="attack",
                    attack_score=2.5,
                    novelty_score=0.4,
                    src_ip=bad_ip,
                    alert=True,
                ),
                now=400.0,
            )
            assert dec.action == "ALERT_ONLY"
            assert dec.ttl_sec == 0
            assert dec.reason == "invalid_or_missing_src_ip"

    def test_unknown_tier_falls_back_to_alert_only(self) -> None:
        engine = PolicyEngine()
        unknown_ev = IDSAlertEvent.model_construct(
            tier="experimental_unknown",
            alert_level="experimental_unknown",
            status="suspicious",
            attack_score=3.0,
            novelty_score=0.9,
            src_ip="203.0.113.99",
            dst_ip="10.0.0.5",
            src_port=12345,
            dst_port=80,
            protocol="tcp",
            alert=True,
        )
        dec = engine.evaluate(unknown_ev, now=500.0)
        assert dec.action == "ALERT_ONLY"
        assert dec.ttl_sec == 0
        assert dec.reason == "unknown_tier"


# ---------------------------------------------------------------------------
# 2. Guardrails & Allowlist Protection
# ---------------------------------------------------------------------------


def _block_decision(
    ip: str = "203.0.113.77",
    *,
    src_port: int = 55555,
    dst_port: int = 80,
    ttl_sec: int = 60,
    tier: str = "critical_hybrid",
) -> PolicyDecision:
    return PolicyDecision(
        timestamp=1000.0,
        action="TEMP_BLOCK_IP",
        tier=tier,
        target_ip=ip,
        src_port=src_port,
        dst_ip="10.0.2.15",
        dst_port=dst_port,
        protocol="tcp",
        attack_score=2.0,
        novelty_score=0.5,
        ttl_sec=ttl_sec,
        rolling_alert_count=1,
        reason="critical_hybrid_block",
    )


class TestGuardrailsAndAllowlist:
    def test_default_mode_is_dry_run_and_monitor_only_suppresses(self) -> None:
        mgr = GuardrailsManager(detector=_mock_detector())
        assert mgr.mode == "dry_run"

        mgr.set_mode("monitor_only")
        outcome = mgr.apply_decision(_block_decision("203.0.113.77"), now=1000.0)
        assert outcome.execution_status == "monitor_only_suppressed"
        assert mgr.list_active_blocks(now=1000.0) == []

    def test_protected_infrastructure_and_windows_zone_id_stripped(self) -> None:
        detector = _mock_detector(
            local_ips=["192.168.1.50", "fe80::abcd:1234%12"],
            gateways=["192.168.1.1"],
            dns_servers=["8.8.8.8"],
            dhcp_servers=["192.168.1.2"],
        )
        mgr = GuardrailsManager(detector=detector)
        mgr.add_manual_allowlist("198.51.100.0/24", note="partner subnet")

        protected_cases = [
            ("192.168.1.50", "protected_local_nic"),
            ("fe80::abcd:1234", "protected_local_nic"),
            ("192.168.1.1", "protected_gateway"),
            ("8.8.8.8", "protected_dns_dhcp"),
            ("192.168.1.2", "protected_dns_dhcp"),
            ("198.51.100.42", "protected_manual_allowlist"),
        ]
        for ip, expected_reason in protected_cases:
            outcome = mgr.apply_decision(_block_decision(ip), now=1000.0)
            assert outcome.execution_status == "blocked_by_guard"
            assert outcome.reason == expected_reason

    @pytest.mark.parametrize("port", sorted(DEFAULT_PROTECTED_PORTS))
    def test_protected_management_ports_bypassed_while_http_https_are_enforced(self, port: int) -> None:
        mgr = GuardrailsManager(detector=_mock_detector())

        dst_protected = mgr.apply_decision(
            _block_decision("203.0.113.10", src_port=50000, dst_port=port), now=1000.0
        )
        assert dst_protected.execution_status == "blocked_by_guard"
        assert dst_protected.reason == "protected_management_port"

        src_protected = mgr.apply_decision(
            _block_decision("203.0.113.11", src_port=port, dst_port=80), now=1000.0
        )
        assert src_protected.execution_status == "blocked_by_guard"
        assert src_protected.reason == "protected_management_port"

    @pytest.mark.parametrize("web_port", [80, 443])
    def test_http_and_https_flows_are_not_bypassed(self, web_port: int) -> None:
        mgr = GuardrailsManager(detector=_mock_detector())
        target_ip = "203.0.113.80" if web_port == 80 else "203.0.113.143"
        outcome = mgr.apply_decision(
            _block_decision(target_ip, src_port=51000, dst_port=web_port),
            now=1000.0,
        )
        assert outcome.execution_status == "blocked"
        assert outcome.block is not None

    @pytest.mark.parametrize("loopback_ip", ["127.0.0.1", "::1"])
    def test_loopback_protected_outside_simulated_and_allowed_only_in_simulated(
        self, loopback_ip: str
    ) -> None:
        runner = RecordingRunner()
        mgr = GuardrailsManager(
            detector=_mock_detector(),
            enforcer_factory=lambda m: (
                SimulatedEnforcer()
                if m == "simulated"
                else WindowsFirewallEnforcer(command_runner=runner)
                if m == "active_windows_firewall"
                else DryRunEnforcer()
            ),
        )

        # dry_run -> protected
        res_dry = mgr.apply_decision(_block_decision(loopback_ip), now=1000.0)
        assert res_dry.execution_status == "blocked_by_guard"
        assert res_dry.reason == "protected_loopback"

        # monitor_only -> detector reports loopback protected, manager suppresses
        assert mgr.detector.is_protected(loopback_ip, mode="monitor_only") == (
            True,
            "protected_loopback",
        )
        mgr.set_mode("monitor_only")
        res_mon = mgr.apply_decision(_block_decision(loopback_ip), now=1001.0)
        assert res_mon.execution_status == "monitor_only_suppressed"

        # active_windows_firewall -> protected, zero netsh calls
        mgr.set_mode("active_windows_firewall")
        res_win = mgr.apply_decision(_block_decision(loopback_ip), now=1002.0)
        assert res_win.execution_status == "blocked_by_guard"
        assert res_win.reason == "protected_loopback"
        assert runner.commands == []

        # simulated -> explicitly permitted
        mgr.set_mode("simulated")
        res_sim = mgr.apply_decision(_block_decision(loopback_ip, ttl_sec=45), now=1003.0)
        assert res_sim.execution_status == "blocked"
        assert res_sim.block is not None
        assert res_sim.block.ip == loopback_ip

    def test_ttl_expiry_mode_switch_and_shutdown_rollback(self) -> None:
        runner = RecordingRunner()
        mgr = GuardrailsManager(
            config=GuardrailsConfig(default_mode="active_windows_firewall"),
            detector=_mock_detector(),
            enforcer_factory=lambda m: (
                WindowsFirewallEnforcer(command_runner=runner)
                if m == "active_windows_firewall"
                else DryRunEnforcer()
            ),
        )

        # Block two IPs with different TTLs.
        b1 = mgr.apply_decision(_block_decision("203.0.113.20", ttl_sec=30), now=1000.0)
        b2 = mgr.apply_decision(_block_decision("203.0.113.21", ttl_sec=120), now=1000.0)
        assert b1.execution_status == "blocked"
        assert b2.execution_status == "blocked"
        assert len(mgr.list_active_blocks(now=1005.0)) == 2

        # Expire only the first block at t=1030.
        expired = mgr.expire_due(now=1030.0)
        assert [blk.ip for blk in expired] == ["203.0.113.20"]
        assert expired[0].status == "expired"
        assert [blk["ip"] for blk in mgr.list_active_blocks(now=1030.0)] == ["203.0.113.21"]

        # Mode switch rolls back remaining active block via mocked netsh delete.
        rolled_mode = mgr.set_mode("dry_run", now=1040.0)
        assert [blk.ip for blk in rolled_mode] == ["203.0.113.21"]
        assert rolled_mode[0].status == "rolled_back"
        assert mgr.list_active_blocks(now=1040.0) == []

        # Block again in dry_run and test shutdown rollback_all.
        mgr.apply_decision(_block_decision("203.0.113.22", ttl_sec=60), now=1050.0)
        rolled_shutdown = mgr.rollback_all(reason="shutdown", now=1055.0)
        assert [blk.ip for blk in rolled_shutdown] == ["203.0.113.22"]
        assert rolled_shutdown[0].release_reason == "shutdown"
        assert mgr.list_active_blocks(now=1055.0) == []


# ---------------------------------------------------------------------------
# 3. Enforcer & Mocked netsh Safety
# ---------------------------------------------------------------------------


class TestEnforcerAndValidation:
    @pytest.mark.parametrize(
        "bad_ip",
        [
            "",
            "   ",
            "1.2.3.4 & calc.exe",
            "1.2.3.4; whoami",
            "10.0.0.1/24",
            "fe80::1%12",
            "-remoteip=1.2.3.4",
            "malicious.example.com",
            "1.2.3.4\n5.6.7.8",
        ],
    )
    def test_validate_ip_rejects_unsafe_inputs(self, bad_ip: str) -> None:
        with pytest.raises(ValueError):
            validate_ip(bad_ip)

    def test_validate_ip_normalizes_ipv6(self) -> None:
        assert validate_ip("2001:0db8:0000:0000:0000:0000:0000:0001") == "2001:db8::1"
        assert validate_ip(" 203.0.113.9 ") == "203.0.113.9"

    def test_windows_firewall_enforcer_exact_netsh_commands_and_partial_rollback(self) -> None:
        runner = RecordingRunner()
        enforcer = WindowsFirewallEnforcer(command_runner=runner)

        res = enforcer.block_ip("203.0.113.42", ttl_sec=300, reason="known_threat")
        assert res.success is True
        assert res.rule_names == [
            "AEGIS_IPS_BLOCK_203.0.113.42_IN",
            "AEGIS_IPS_BLOCK_203.0.113.42_OUT",
        ]
        assert runner.commands == [
            [
                "netsh",
                "advfirewall",
                "firewall",
                "add",
                "rule",
                "name=AEGIS_IPS_BLOCK_203.0.113.42_IN",
                "dir=in",
                "action=block",
                "remoteip=203.0.113.42",
                "enable=yes",
            ],
            [
                "netsh",
                "advfirewall",
                "firewall",
                "add",
                "rule",
                "name=AEGIS_IPS_BLOCK_203.0.113.42_OUT",
                "dir=out",
                "action=block",
                "remoteip=203.0.113.42",
                "enable=yes",
            ],
        ]

        # Partial failure when _OUT add fails: must roll back _IN and not retain active IP.
        partial_runner = RecordingRunner(fail_substrings={"AEGIS_IPS_BLOCK_203.0.113.99_OUT": 1})
        partial_enforcer = WindowsFirewallEnforcer(command_runner=partial_runner)
        fail_res = partial_enforcer.block_ip("203.0.113.99", ttl_sec=300)
        assert fail_res.success is False
        assert partial_enforcer.list_active_ips() == []
        assert partial_runner.commands[-1] == [
            "netsh",
            "advfirewall",
            "firewall",
            "delete",
            "rule",
            "name=AEGIS_IPS_BLOCK_203.0.113.99_IN",
        ]

    def test_windows_firewall_unblock_and_rollback_continue_across_failures(self) -> None:
        runner = RecordingRunner()
        enforcer = WindowsFirewallEnforcer(command_runner=runner)
        enforcer.block_ip("203.0.113.10", ttl_sec=300)
        enforcer.block_ip("203.0.113.11", ttl_sec=300)
        runner.commands.clear()

        # Fail inbound delete for 203.0.113.10; outbound delete still runs, and .10 remains tracked.
        runner.fail_substrings = {"AEGIS_IPS_BLOCK_203.0.113.10_IN": 1}
        unblock_res = enforcer.unblock_ip("203.0.113.10")
        assert unblock_res.success is False
        assert runner.commands == [
            [
                "netsh",
                "advfirewall",
                "firewall",
                "delete",
                "rule",
                "name=AEGIS_IPS_BLOCK_203.0.113.10_IN",
            ],
            [
                "netsh",
                "advfirewall",
                "firewall",
                "delete",
                "rule",
                "name=AEGIS_IPS_BLOCK_203.0.113.10_OUT",
            ],
        ]
        assert set(enforcer.list_active_ips()) == {"203.0.113.10", "203.0.113.11"}

        # Retry after failure clears: only the remaining _IN rule should be deleted.
        runner.commands.clear()
        runner.fail_substrings = {}
        retry_res = enforcer.unblock_ip("203.0.113.10")
        assert retry_res.success is True
        assert runner.commands == [
            [
                "netsh",
                "advfirewall",
                "firewall",
                "delete",
                "rule",
                "name=AEGIS_IPS_BLOCK_203.0.113.10_IN",
            ],
        ]
        assert enforcer.list_active_ips() == ["203.0.113.11"]

        # Re-add .10 cleanly and verify rollback_all continues past .10 failure to delete .11
        # while retaining .10 until retry succeeds.
        readd_res = enforcer.block_ip("203.0.113.10", ttl_sec=300)
        assert readd_res.success is True
        assert readd_res.message == "windows_firewall_rules_added"
        runner.commands.clear()
        runner.fail_substrings = {"AEGIS_IPS_BLOCK_203.0.113.10_IN": 1}

        rb_results = enforcer.rollback_all()
        assert len(rb_results) == 2
        rb_by_ip = {r.ip: r for r in rb_results}
        assert rb_by_ip["203.0.113.11"].success is True
        assert rb_by_ip["203.0.113.10"].success is False
        assert enforcer.list_active_ips() == ["203.0.113.10"]
        assert any("AEGIS_IPS_BLOCK_203.0.113.10_OUT" in " ".join(c) for c in runner.commands)
        assert any("AEGIS_IPS_BLOCK_203.0.113.11_OUT" in " ".join(c) for c in runner.commands)

        # Follow-up rollback after failure clears deletes only remaining _IN and empties active IPs.
        runner.commands.clear()
        runner.fail_substrings = {}
        rb_retry = enforcer.rollback_all()
        assert len(rb_retry) == 1
        assert rb_retry[0].ip == "203.0.113.10"
        assert rb_retry[0].success is True
        assert rb_retry[0].commands == [
            [
                "netsh",
                "advfirewall",
                "firewall",
                "delete",
                "rule",
                "name=AEGIS_IPS_BLOCK_203.0.113.10_IN",
            ],
        ]
        assert enforcer.list_active_ips() == []


# ---------------------------------------------------------------------------
# 4. SQLite Persistence (store.py & schema.sql)
# ---------------------------------------------------------------------------


class TestStoreAndSchema:
    def test_schema_sql_is_sqlite_and_postgres_portable(self) -> None:
        schema_path = Path(__file__).resolve().parents[1] / "sidecar" / "schema.sql"
        ddl = schema_path.read_text(encoding="utf-8")
        assert not re.search(r"\bAUTOINCREMENT\b", ddl, re.IGNORECASE)
        assert not re.search(r"\bSERIAL\b", ddl, re.IGNORECASE)
        for table in ("ingested_alerts", "ips_decisions", "ip_blocks", "cage_runs"):
            assert f"CREATE TABLE IF NOT EXISTS {table}" in ddl

    def test_store_lifecycle_preserves_history_and_reconciles_stale_blocks(self, tmp_path: Path) -> None:
        store = IPSStore(db_path=tmp_path / "ips_test.db")
        store.init_db()

        alert_id = store.record_alert(
            {
                "received_at": 1000.0,
                "src_ip": "203.0.113.5",
                "dst_ip": "10.0.0.1",
                "tier": "known_threat",
                "status": "attack",
                "attack_score": 1.8,
                "novelty_score": 0.05,
                "alert": True,
                "origin": "live",
            }
        )
        store.record_decision(
            {
                "decision_id": "dec-1",
                "alert_id": alert_id,
                "timestamp": 1000.0,
                "mode": "dry_run",
                "action": "TEMP_BLOCK_IP",
                "execution_status": "blocked",
                "tier": "known_threat",
                "target_ip": "203.0.113.5",
                "attack_score": 1.8,
                "ttl_sec": 60,
                "rolling_alert_count": 1,
                "reason": "known_threat_score_above_threshold",
                "origin": "live",
            }
        )

        # First block lifecycle: active -> expired
        store.upsert_active_block(
            {
                "id": "blk-1",
                "ip": "203.0.113.5",
                "mode": "dry_run",
                "status": "active",
                "rule_names": ["AEGIS_IPS_BLOCK_203.0.113.5_IN", "AEGIS_IPS_BLOCK_203.0.113.5_OUT"],
                "reason": "first",
                "tier": "known_threat",
                "ttl_sec": 60,
                "created_at": 1000.0,
                "expires_at": 1060.0,
            }
        )
        assert store.mark_block_released(
            "203.0.113.5", status="expired", released_at=1060.0, release_reason="ttl_expired"
        ) == 1

        # Second block for the same IP: active -> unblocked; must NOT overwrite blk-1!
        store.upsert_active_block(
            {
                "id": "blk-2",
                "ip": "203.0.113.5",
                "mode": "dry_run",
                "status": "active",
                "rule_names": ["AEGIS_IPS_BLOCK_203.0.113.5_IN", "AEGIS_IPS_BLOCK_203.0.113.5_OUT"],
                "reason": "second",
                "tier": "critical_hybrid",
                "ttl_sec": 300,
                "created_at": 1100.0,
                "expires_at": 1400.0,
            }
        )
        assert store.mark_block_released(
            "203.0.113.5", status="unblocked", released_at=1120.0, release_reason="manual_unblock"
        ) == 1

        all_blocks = {b["id"]: b for b in store.list_blocks(active_only=False)}
        assert all_blocks["blk-1"]["status"] == "expired"
        assert all_blocks["blk-1"]["release_reason"] == "ttl_expired"
        assert all_blocks["blk-2"]["status"] == "unblocked"
        assert all_blocks["blk-2"]["release_reason"] == "manual_unblock"

        # Stale active block reconciliation
        store.upsert_active_block(
            {
                "id": "blk-stale",
                "ip": "203.0.113.88",
                "mode": "active_windows_firewall",
                "status": "active",
                "rule_names": ["AEGIS_IPS_BLOCK_203.0.113.88_IN"],
                "reason": "crashed_prior_run",
                "tier": "critical_hybrid",
                "ttl_sec": 300,
                "created_at": 1200.0,
                "expires_at": 1500.0,
            }
        )
        reconciled = store.reconcile_stale_active_blocks(now=1250.0)
        assert reconciled == 1
        stale_row = next(b for b in store.list_blocks() if b["id"] == "blk-stale")
        assert stale_row["status"] == "rolled_back"
        assert stale_row["release_reason"] == "startup_reconcile"

        # CAGE run persistence + metrics
        store.upsert_cage_run(
            {
                "id": "cage-1",
                "run_name": "smoke_eval",
                "source_path": "smoke_eval/eval_results.json",
                "env_backend": "mock",
                "red_agent": "b_line",
                "reward_mode": "disruption_aware",
                "agent_name": "ppo_ids_bridge",
                "use_ids_bridge": True,
                "mean_reward": 12.5,
                "mean_standard_reward": 10.0,
                "compromise_rate": 0.08,
                "restoration_disruption_rate": 0.02,
                "mean_service_availability": 0.99,
                "mean_response_latency_ms": 1.2,
                "summary": {"agent_name": "ppo_ids_bridge"},
                "recorded_at": 1300.0,
            }
        )
        assert len(store.list_cage_runs()) == 1
        assert len(store.list_alerts()) == 1
        assert len(store.list_decisions(action="TEMP_BLOCK_IP")) == 1
        assert store.get_metrics()["total_decisions"] == 1
        store.close()


# ---------------------------------------------------------------------------
# 5. FastAPI REST & WebSocket Endpoints (app.py)
# ---------------------------------------------------------------------------


def _seed_cage_outputs(outputs_dir: Path) -> None:
    # Directory A has BOTH eval_results.json and eval_summary.csv -> CSV must be deduplicated!
    dir_a = outputs_dir / "eval_with_json"
    dir_a.mkdir(parents=True)
    (dir_a / "eval_results.json").write_text(
        json.dumps(
            {
                "config": {
                    "env": "mock",
                    "red": "b_line",
                    "reward_mode": "disruption_aware",
                    "seeds": [42],
                    "max_steps": 30,
                },
                "summary": [
                    {
                        "agent_name": "ppo_ids_bridge",
                        "num_episodes": 1,
                        "mean_reward": 15.0,
                        "std_reward": 0.0,
                        "mean_standard_reward": 11.0,
                        "std_standard_reward": 0.0,
                        "mean_compromise_count": 0.5,
                        "mean_compromise_rate": 0.04,
                        "mean_total_restores": 1.0,
                        "mean_unnecessary_restores": 0.0,
                        "mean_restoration_disruption_rate": 0.0,
                        "mean_service_availability": 0.99,
                        "mean_response_latency_ms": 0.9,
                        "p95_response_latency_ms": 1.5,
                        "mean_ids_alerts": 4.0,
                    }
                ],
                "episodes": {},
            }
        ),
        encoding="utf-8",
    )
    with (dir_a / "eval_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["agent_name", "num_episodes", "mean_reward"])
        writer.writeheader()
        writer.writerow({"agent_name": "ppo_ids_bridge", "num_episodes": 1, "mean_reward": 15.0})

    # Directory B has ONLY eval_summary.csv -> must be included.
    dir_b = outputs_dir / "eval_csv_only"
    dir_b.mkdir(parents=True)
    with (dir_b / "eval_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["agent_name", "num_episodes", "mean_reward"])
        writer.writeheader()
        writer.writerow({"agent_name": "rule_based", "num_episodes": 2, "mean_reward": 8.2})


class TestFastAPISidecarEndpoints:
    def test_rest_lifecycle_allowlist_cage_dedup_and_ws_streaming(self, tmp_path: Path) -> None:
        db_path = tmp_path / "sidecar_api.db"
        outputs_dir = tmp_path / "outputs"
        _seed_cage_outputs(outputs_dir)

        # Pre-seed a stale active block to verify startup_reconcile on app lifespan boot.
        pre_store = IPSStore(db_path=db_path)
        pre_store.init_db()
        pre_store.upsert_active_block(
            {
                "id": "stale-boot-block",
                "ip": "198.51.100.200",
                "mode": "dry_run",
                "status": "active",
                "rule_names": ["AEGIS_IPS_BLOCK_198.51.100.200_IN"],
                "reason": "prior_crash",
                "tier": "critical_hybrid",
                "ttl_sec": 300,
                "created_at": 500.0,
                "expires_at": 800.0,
            }
        )
        pre_store.close()

        runner = RecordingRunner()
        app = create_app(
            db_path=db_path,
            enable_ids_subscriber=False,
            outputs_dir=outputs_dir,
            enforcer_factory=lambda m: (
                SimulatedEnforcer()
                if m == "simulated"
                else WindowsFirewallEnforcer(command_runner=runner)
                if m == "active_windows_firewall"
                else DryRunEnforcer()
            ),
        )

        with TestClient(app) as client:
            # 1. Dashboard HTML
            home = client.get("/")
            assert home.status_code == 200
            assert "text/html" in home.headers["content-type"]

            # 2. Initial status & reconciled stale block
            status_resp = client.get("/api/ips/status")
            assert status_resp.status_code == 200
            status_data = status_resp.json()
            assert status_data["mode"] == "dry_run"
            assert status_data["bound_host"] == "127.0.0.1"
            assert status_data["port"] == 8001

            blocks_boot = client.get("/api/ips/blocks").json()
            stale = next(b for b in blocks_boot["blocks"] if b["id"] == "stale-boot-block")
            assert stale["status"] == "rolled_back"
            assert stale["release_reason"] == "startup_reconcile"

            # 3. Allowlist GET/POST/DELETE (query param, JSON body, and 403 on auto-protected)
            al_get = client.get("/api/ips/allowlist").json()
            assert "protected_ports" in al_get
            assert any(item["source"] == "auto" for item in al_get["allowlist"])

            assert client.post("/api/ips/allowlist", json={"entry": "203.0.113.250", "note": "qa"}).status_code == 200
            assert client.delete("/api/ips/allowlist?entry=203.0.113.250").status_code == 200

            assert client.post("/api/ips/allowlist", json={"entry": "198.51.100.0/24", "note": "qa2"}).status_code == 200
            del_body = client.request(
                "DELETE", "/api/ips/allowlist", json={"entry": "198.51.100.0/24"}
            )
            assert del_body.status_code == 200

            del_auto = client.delete("/api/ips/allowlist?entry=127.0.0.0/8")
            assert del_auto.status_code == 403

            # 4. CAGE runs deduplication check
            cage_data = client.get("/api/ips/cage-runs").json()
            summary_agents = [item["agent_name"] for item in cage_data["comparative_summaries"]]
            assert summary_agents.count("ppo_ids_bridge") == 1
            assert summary_agents.count("rule_based") == 1

            # Seed confirmation before observing the final decision on WebSocket.
            payload = {
                "id": 42,
                "timestamp": 1700000100.0,
                "src_ip": "203.0.113.66",
                "src_port": 51234,
                "dst_ip": "10.0.2.15",
                "dst_port": 443,
                "protocol": "TCP",
                "attack_score": 2.1,
                "novelty_score": 0.45,
                "predicted_label": 1,
                "is_unknown": True,
                "alert": True,
                "alert_level": "critical_hybrid",
                "status": "attack",
                "model": "hybrid",
                "policy": "hybrid_conservative",
                "latency_ms": 0.35,
                "origin": "live",
            }
            for port in (51232, 51233):
                assert app.state.process_ids_event(dict(payload, src_port=port))["execution_status"] == "alert_only"
            with client.websocket_connect("/ws/ips") as ws:
                snap_msg = ws.receive_json()
                assert snap_msg["type"] == "ips_snapshot"
                result = app.state.process_ids_event(payload)
                assert result["execution_status"] == "blocked"

                received_types: Dict[str, Any] = {}
                for _ in range(3):
                    frame = ws.receive_json()
                    received_types[frame["type"]] = frame["data"]

                assert set(received_types.keys()) == {
                    "alert_ingested",
                    "block_created",
                    "ips_decision",
                }
                assert received_types["block_created"]["ip"] == "203.0.113.66"
                assert len(received_types["block_created"]["rule_names"]) == 2

            # Verify /api/ips/blocks & /api/ips/decisions
            blocks_resp = client.get("/api/ips/blocks?active_only=true").json()
            assert blocks_resp["active_count"] == 1
            blk = blocks_resp["blocks"][0]
            assert blk["ip"] == "203.0.113.66"
            assert blk["rule_names"] == [
                "AEGIS_IPS_BLOCK_203.0.113.66_IN",
                "AEGIS_IPS_BLOCK_203.0.113.66_OUT",
            ]
            assert blk["remaining_sec"] >= 0.0

            decisions_resp = client.get("/api/ips/decisions").json()
            assert decisions_resp["counts"]["total"] == 3
            assert decisions_resp["decisions"][0]["action"] == "TEMP_BLOCK_IP"
            assert decisions_resp["decisions"][0]["target_ip"] == "203.0.113.66"

            # 6. Mode switch rolls back active block and reports rolled_back_count
            mode_resp = client.post("/api/ips/mode", json={"mode": "active_windows_firewall"})
            assert mode_resp.status_code == 200
            mode_json = mode_resp.json()
            assert mode_json["mode"] == "active_windows_firewall"
            assert mode_json["rolled_back_count"] == 1
            assert client.post("/api/ips/mode", json={"mode": "invalid"}).status_code == 400

            # Block in mocked active_windows_firewall mode & manually unblock
            for port in (51232, 51233, 51234):
                app.state.process_ids_event(
                    {
                        "src_ip": "203.0.113.70",
                        "dst_ip": "10.0.2.15",
                        "dst_port": 80,
                        "src_port": port,
                        "protocol": "tcp",
                        "attack_score": 1.9,
                        "novelty_score": 0.3,
                        "alert": True,
                        "alert_level": "critical_hybrid",
                        "status": "attack",
                    }
                )
            assert len(runner.commands) == 2

            unblock_resp = client.post(
                "/api/ips/unblock", json={"ip": "203.0.113.70", "reason": "qa_unblock"}
            )
            assert unblock_resp.status_code == 200
            unblock_json = unblock_resp.json()
            assert unblock_json["success"] is True
            assert unblock_json["status"] == "unblocked"
            assert unblock_json["active_count"] == 0
            assert len(runner.commands) == 4  # 2 add + 2 delete

            # 7. Subscriber frame isolation: snapshot does NOT auto-block; malformed frames do not crash
            sidecar = app.state.sidecar
            decisions_before = client.get("/api/ips/decisions").json()["counts"]["total"]

            sidecar.handle_ws_message(
                json.dumps(
                    {
                        "type": "snapshot",
                        "data": {
                            "model": {"active": "hybrid"},
                            "monitoring": {"status": "running"},
                            "detections": [
                                {
                                    "src_ip": "203.0.113.222",
                                    "alert_level": "critical_hybrid",
                                    "attack_score": 5.0,
                                }
                            ],
                        },
                    }
                )
            )
            assert client.get("/api/ips/decisions").json()["counts"]["total"] == decisions_before
            assert sidecar.get_ids_link_snapshot()["upstream_model"] == {"active": "hybrid"}

            # Malformed JSON & malformed flow_scored frames must be isolated cleanly
            sidecar.handle_ws_message("{malformed-json")
            assert sidecar.get_ids_link_snapshot()["last_error"] is not None

            sidecar.handle_ws_message(json.dumps({"type": "flow_scored", "data": "not-an-object"}))
            assert "flow_scored data must be a JSON object" in str(
                sidecar.get_ids_link_snapshot()["last_error"]
            )

            # Subsequent valid frame still succeeds
            sidecar.handle_ws_message(
                json.dumps(
                    {
                        "type": "flow_scored",
                        "data": {
                            "src_ip": "203.0.113.71",
                            "dst_ip": "10.0.2.15",
                            "dst_port": 443,
                            "src_port": 50000 + step,
                            "protocol": "tcp",
                            "attack_score": 0.1,
                            "novelty_score": 0.85,
                            "alert": True,
                            "alert_level": "novel_anomaly",
                            "status": "suspicious",
                        },
                    }
                )
            )
            assert client.get("/api/ips/decisions").json()["counts"]["total"] == decisions_before + 1


# ---------------------------------------------------------------------------
# 6. Gate 2 Bug-Fix Regressions (BUG-1, BUG-2, BUG-3)
# ---------------------------------------------------------------------------


class TestGate2Regressions:
    def test_bug1_concurrent_enforcement_keeps_memory_and_sqlite_in_sync(
        self, tmp_path: Path
    ) -> None:
        """BUG-1: Concurrent events, mode switches, TTL expiries, and unblocks leave zero ghost active rows."""
        runtime = SidecarRuntime(
            db_path=tmp_path / "bug1_stress.db",
            enable_ids_subscriber=False,
            outputs_dir=tmp_path / "outputs",
            policy_config=PolicyConfig(default_ttl_sec=5, critical_ttl_sec=5),
        )
        runtime.store.init_db()

        errors: List[Exception] = []
        consistency_mismatches: List[tuple[set[str], set[str]]] = []
        stop = threading.Event()
        candidate_ips = [f"203.0.113.{10 + i}" for i in range(12)]

        def _assert_synchronized() -> None:
            with runtime._enforcement_lock:
                mem_ips = {b["ip"] for b in runtime.guardrails.list_active_blocks()}
                db_ips = {b["ip"] for b in runtime.store.list_blocks(active_only=True)}
                if mem_ips != db_ips:
                    consistency_mismatches.append((mem_ips, db_ips))

        def ingest_worker(worker_idx: int) -> None:
            try:
                for step in range(40):
                    ip = candidate_ips[(worker_idx * 7 + step) % len(candidate_ips)]
                    runtime.process_ids_event(
                        {
                            "src_ip": ip,
                            "dst_ip": "10.0.2.15",
                            "dst_port": 443,
                            "protocol": "tcp",
                            "attack_score": 2.0,
                            "novelty_score": 0.4,
                            "alert": True,
                            "alert_level": "critical_hybrid",
                            "status": "attack",
                        },
                        now=1000.0 + step * 0.25,
                    )
                    _assert_synchronized()
            except Exception as exc:
                errors.append(exc)

        def lifecycle_worker() -> None:
            try:
                step = 0
                while not stop.is_set():
                    if step % 3 == 0:
                        runtime.expire_due_blocks(now=1000.0 + (step % 20) * 0.5)
                    elif step % 3 == 1:
                        runtime.set_mode("simulated" if (step // 3) % 2 == 0 else "dry_run")
                    else:
                        runtime.unblock_ip(candidate_ips[step % len(candidate_ips)])
                    _assert_synchronized()
                    step += 1
            except Exception as exc:
                errors.append(exc)

        try:
            workers = [threading.Thread(target=ingest_worker, args=(i,)) for i in range(3)]
            lifecycle = threading.Thread(target=lifecycle_worker)
            lifecycle.start()
            for t in workers:
                t.start()
            for t in workers:
                t.join(timeout=15.0)
            stop.set()
            lifecycle.join(timeout=5.0)

            assert not errors, f"Worker thread errors: {errors!r}"
            assert not consistency_mismatches, f"Memory/DB desync observed: {consistency_mismatches[:3]!r}"

            final_mem = {b["ip"] for b in runtime.guardrails.list_active_blocks()}
            final_db = {b["ip"] for b in runtime.store.list_blocks(active_only=True)}
            assert final_mem == final_db

            runtime.rollback_all_blocks(reason="test_cleanup")
            assert runtime.guardrails.list_active_blocks() == []
            assert runtime.store.list_blocks(active_only=True) == []
        finally:
            runtime.store.close()

    @pytest.mark.parametrize(
        ("mapped_ip", "expected_reason"),
        [
            ("::ffff:127.0.0.1", "protected_loopback"),
            ("::ffff:192.168.1.50", "protected_local_nic"),
            ("::ffff:192.168.1.1", "protected_gateway"),
            ("::ffff:198.51.100.42", "protected_manual_allowlist"),
            ("::ffff:169.254.169.254", "protected_special_address"),
        ],
    )
    def test_bug2_ipv4_mapped_ipv6_protected_in_dry_run(
        self, mapped_ip: str, expected_reason: str
    ) -> None:
        """BUG-2: IPv4-mapped IPv6 addresses cannot bypass IPv4 host/allowlist/loopback guardrails."""
        detector = _mock_detector(
            local_ips=["192.168.1.50"],
            gateways=["192.168.1.1"],
            dns_servers=["8.8.8.8"],
            dhcp_servers=["192.168.1.2"],
        )
        mgr = GuardrailsManager(detector=detector)
        mgr.add_manual_allowlist("198.51.100.0/24", note="IPv4 manual subnet")

        outcome = mgr.apply_decision(_block_decision(mapped_ip), now=1000.0)
        assert outcome.execution_status == "blocked_by_guard"
        assert outcome.reason == expected_reason

    def test_bug2_ipv4_mapped_loopback_allowed_only_in_simulated_mode(self) -> None:
        mgr = GuardrailsManager(detector=_mock_detector())
        assert mgr.apply_decision(_block_decision("::ffff:127.0.0.1"), now=1000.0).execution_status == "blocked_by_guard"

        mgr.set_mode("simulated")
        sim_outcome = mgr.apply_decision(_block_decision("::ffff:127.0.0.1", ttl_sec=30), now=1001.0)
        assert sim_outcome.execution_status == "blocked"
        assert sim_outcome.block is not None

    def test_bug3_clean_ws_close_triggers_backoff_not_reconnect_storm(
        self, tmp_path: Path
    ) -> None:
        """BUG-3: Upstream WS clean close (code=1000) sets disconnected state and waits for backoff."""

        async def _run() -> None:
            connections = 0

            async def _handler(ws: Any) -> None:
                nonlocal connections
                connections += 1
                await ws.send(json.dumps({"type": "snapshot", "data": {"model": {"active": "hybrid"}}}))
                await ws.close(code=1000, reason="normal_close")

            async with websockets.serve(_handler, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                app = create_app(
                    db_path=tmp_path / "bug3.db",
                    ids_ws_url=f"ws://127.0.0.1:{port}/ws/events",
                    enable_ids_subscriber=True,
                    outputs_dir=tmp_path / "outputs",
                )
                async with app.router.lifespan_context(app):
                    await asyncio.sleep(0.35)
                    snap = app.state.sidecar.get_ids_link_snapshot()
                    assert connections <= 2
                    assert snap["state"] == "disconnected"
                    assert snap["reconnect_attempts"] >= 1
                    assert snap["last_error"] == "upstream_closed"

        asyncio.run(_run())


# ---------------------------------------------------------------------------
# 7. Cleanup-Failure Non-Orphaning Regressions
# ---------------------------------------------------------------------------


class TestCleanupFailureRegressions:
    def test_guardrails_unblock_failure_keeps_block_active_until_retry(self) -> None:
        runner = RecordingRunner()
        mgr = GuardrailsManager(
            config=GuardrailsConfig(default_mode="active_windows_firewall"),
            detector=_mock_detector(),
            enforcer_factory=lambda m: (
                WindowsFirewallEnforcer(command_runner=runner)
                if m == "active_windows_firewall"
                else DryRunEnforcer()
            ),
        )
        assert mgr.apply_decision(_block_decision("203.0.113.30", ttl_sec=60), now=1000.0).execution_status == "blocked"

        runner.fail_substrings = {"AEGIS_IPS_BLOCK_203.0.113.30_IN": 1}
        fail_outcome = mgr.unblock_ip("203.0.113.30", reason="manual", now=1010.0)
        assert fail_outcome.execution_status == "failed"
        assert fail_outcome.block is not None
        assert fail_outcome.block.status == "active"
        active = mgr.list_active_blocks(now=1010.0)
        assert [b["ip"] for b in active] == ["203.0.113.30"]
        assert active[0]["status"] == "active"

        runner.fail_substrings = {}
        ok_outcome = mgr.unblock_ip("203.0.113.30", reason="manual_retry", now=1020.0)
        assert ok_outcome.execution_status == "unblocked"
        assert ok_outcome.block is not None
        assert ok_outcome.block.status == "unblocked"
        assert mgr.list_active_blocks(now=1020.0) == []

    def test_guardrails_expire_due_failure_and_exception_keep_block_active(self) -> None:
        class FlakyUnblockEnforcer(DryRunEnforcer):
            def __init__(self) -> None:
                super().__init__()
                self.raise_on: set[str] = set()
                self.fail_on: set[str] = set()

            def unblock_ip(self, ip: str):  # type: ignore[override]
                if ip in self.raise_on:
                    raise RuntimeError("transient_netsh_crash")
                if ip in self.fail_on:
                    from IPS.sidecar.enforcer import EnforcementResult

                    return EnforcementResult(
                        success=False,
                        mode=self.mode,
                        action="unblock",
                        ip=ip,
                        message="access_denied",
                    )
                return super().unblock_ip(ip)

        enforcer = FlakyUnblockEnforcer()
        mgr = GuardrailsManager(
            config=GuardrailsConfig(default_mode="dry_run"),
            detector=_mock_detector(),
            enforcer_factory=lambda _m: enforcer,
        )
        mgr.apply_decision(_block_decision("203.0.113.40", ttl_sec=10), now=1000.0)
        mgr.apply_decision(_block_decision("203.0.113.41", ttl_sec=10), now=1000.0)

        enforcer.fail_on.add("203.0.113.40")
        enforcer.raise_on.add("203.0.113.41")
        expired = mgr.expire_due(now=1020.0)
        assert expired == []
        assert {b["ip"] for b in mgr.list_active_blocks(now=1020.0)} == {
            "203.0.113.40",
            "203.0.113.41",
        }

        enforcer.fail_on.clear()
        enforcer.raise_on.clear()
        expired_retry = mgr.expire_due(now=1025.0)
        assert {b.ip for b in expired_retry} == {"203.0.113.40", "203.0.113.41"}
        assert all(b.status == "expired" for b in expired_retry)
        assert mgr.list_active_blocks(now=1025.0) == []

    def test_guardrails_rollback_all_partial_failure_retains_failed_ip(self) -> None:
        runner = RecordingRunner()
        mgr = GuardrailsManager(
            config=GuardrailsConfig(default_mode="active_windows_firewall"),
            detector=_mock_detector(),
            enforcer_factory=lambda m: (
                WindowsFirewallEnforcer(command_runner=runner)
                if m == "active_windows_firewall"
                else DryRunEnforcer()
            ),
        )
        mgr.apply_decision(_block_decision("203.0.113.51", ttl_sec=60), now=1000.0)
        mgr.apply_decision(_block_decision("203.0.113.52", ttl_sec=60), now=1000.0)

        runner.fail_substrings = {"AEGIS_IPS_BLOCK_203.0.113.52_OUT": 1}
        rolled = mgr.rollback_all(reason="shutdown", now=1010.0)
        assert [b.ip for b in rolled] == ["203.0.113.51"]
        assert rolled[0].status == "rolled_back"
        remaining = mgr.list_active_blocks(now=1010.0)
        assert [b["ip"] for b in remaining] == ["203.0.113.52"]
        assert remaining[0]["status"] == "active"

    def test_set_mode_and_api_return_409_when_rollback_fails(self, tmp_path: Path) -> None:
        runner = RecordingRunner()
        app = create_app(
            db_path=tmp_path / "rollback_409.db",
            enable_ids_subscriber=False,
            outputs_dir=tmp_path / "outputs",
            enforcer_factory=lambda m: (
                WindowsFirewallEnforcer(command_runner=runner)
                if m == "active_windows_firewall"
                else DryRunEnforcer()
            ),
        )
        with TestClient(app) as client:
            assert client.post("/api/ips/mode", json={"mode": "active_windows_firewall"}).status_code == 200
            for ip in ("203.0.113.61", "203.0.113.62"):
                for port in (51232, 51233, 51234):
                    res = app.state.process_ids_event(
                        {
                            "src_ip": ip,
                            "dst_ip": "10.0.2.15",
                            "dst_port": 443,
                            "src_port": port,
                            "protocol": "tcp",
                            "attack_score": 2.5,
                            "novelty_score": 0.4,
                            "alert": True,
                            "alert_level": "critical_hybrid",
                            "status": "attack",
                        }
                    )
                assert res["execution_status"] == "blocked"

            # Direct GuardrailsManager.set_mode raises RollbackFailedError if failed.
            runner.fail_substrings = {"AEGIS_IPS_BLOCK_203.0.113.62_IN": 1}
            resp = client.post("/api/ips/mode", json={"mode": "dry_run"})
            assert resp.status_code == 409
            assert "203.0.113.62" in resp.json()["detail"]

            # Mode stayed active_windows_firewall; .61 was rolled back in DB, .62 stays active.
            assert client.get("/api/ips/status").json()["mode"] == "active_windows_firewall"
            blocks = {b["ip"]: b for b in client.get("/api/ips/blocks").json()["blocks"]}
            assert blocks["203.0.113.61"]["status"] == "rolled_back"
            assert blocks["203.0.113.62"]["status"] == "active"
            assert [b["ip"] for b in app.state.sidecar.guardrails.list_active_blocks()] == ["203.0.113.62"]

            # Direct RollbackFailedError check on GuardrailsManager.set_mode
            with pytest.raises(RollbackFailedError) as exc_info:
                app.state.sidecar.guardrails.set_mode("simulated")
            assert exc_info.value.failed_ips == ["203.0.113.62"]
            assert app.state.sidecar.guardrails.mode == "active_windows_firewall"

            # Clearing the failure allows mode switch & clean shutdown rollback.
            runner.fail_substrings = {}
            ok_resp = client.post("/api/ips/mode", json={"mode": "dry_run"})
            assert ok_resp.status_code == 200
            assert ok_resp.json()["mode"] == "dry_run"
            assert ok_resp.json()["rolled_back_count"] == 1
            assert client.get("/api/ips/blocks?active_only=true").json()["active_count"] == 0

    def test_startup_recovery_reconciles_firewall_rules_only_when_delete_succeeds(
        self, tmp_path: Path
    ) -> None:
        # Case A: mocked netsh delete succeeds -> both dry_run & active_windows_firewall marked rolled_back.
        db_ok = tmp_path / "startup_ok.db"
        pre_ok = IPSStore(db_path=db_ok)
        pre_ok.init_db()
        for bid, ip, mode in (
            ("stale-dry-ok", "203.0.113.81", "dry_run"),
            ("stale-fw-ok", "203.0.113.82", "active_windows_firewall"),
        ):
            pre_ok.upsert_active_block(
                {
                    "id": bid,
                    "ip": ip,
                    "mode": mode,
                    "status": "active",
                    "rule_names": [f"AEGIS_IPS_BLOCK_{ip}_IN", f"AEGIS_IPS_BLOCK_{ip}_OUT"],
                    "reason": "prior_crash",
                    "tier": "critical_hybrid",
                    "ttl_sec": 300,
                    "created_at": 500.0,
                    "expires_at": 800.0,
                }
            )
        pre_ok.close()

        runner_ok = RecordingRunner()
        app_ok = create_app(
            db_path=db_ok,
            enable_ids_subscriber=False,
            outputs_dir=tmp_path / "outputs_ok",
            enforcer_factory=lambda m: (
                WindowsFirewallEnforcer(command_runner=runner_ok)
                if m == "active_windows_firewall"
                else DryRunEnforcer()
            ),
        )
        with TestClient(app_ok) as client_ok:
            status_ok = client_ok.get("/api/ips/status").json()
            assert status_ok["startup_recovery_warnings"] == []
            blocks_ok = {b["id"]: b for b in client_ok.get("/api/ips/blocks").json()["blocks"]}
            assert blocks_ok["stale-dry-ok"]["status"] == "rolled_back"
            assert blocks_ok["stale-fw-ok"]["status"] == "rolled_back"
            assert any(
                "AEGIS_IPS_BLOCK_203.0.113.82_IN" in " ".join(c) for c in runner_ok.commands
            )

        # Case B: mocked netsh delete fails -> dry_run rolled back, active_windows_firewall stays active with warning.
        db_fail = tmp_path / "startup_fail.db"
        pre_fail = IPSStore(db_path=db_fail)
        pre_fail.init_db()
        for bid, ip, mode in (
            ("stale-dry-b", "203.0.113.91", "dry_run"),
            ("stale-fw-b", "203.0.113.92", "active_windows_firewall"),
        ):
            pre_fail.upsert_active_block(
                {
                    "id": bid,
                    "ip": ip,
                    "mode": mode,
                    "status": "active",
                    "rule_names": [f"AEGIS_IPS_BLOCK_{ip}_IN", f"AEGIS_IPS_BLOCK_{ip}_OUT"],
                    "reason": "prior_crash",
                    "tier": "critical_hybrid",
                    "ttl_sec": 300,
                    "created_at": 500.0,
                    "expires_at": 800.0,
                }
            )
        pre_fail.close()

        runner_fail = RecordingRunner(fail_substrings={"AEGIS_IPS_BLOCK_203.0.113.92_IN": 1})
        app_fail = create_app(
            db_path=db_fail,
            enable_ids_subscriber=False,
            outputs_dir=tmp_path / "outputs_fail",
            enforcer_factory=lambda m: (
                WindowsFirewallEnforcer(command_runner=runner_fail)
                if m == "active_windows_firewall"
                else DryRunEnforcer()
            ),
        )
        with TestClient(app_fail) as client_fail:
            status_fail = client_fail.get("/api/ips/status").json()
            assert len(status_fail["startup_recovery_warnings"]) == 1
            assert status_fail["startup_recovery_warnings"][0]["ip"] == "203.0.113.92"
            blocks_fail = {b["id"]: b for b in client_fail.get("/api/ips/blocks").json()["blocks"]}
            assert blocks_fail["stale-dry-b"]["status"] == "rolled_back"
            assert blocks_fail["stale-fw-b"]["status"] == "active"
