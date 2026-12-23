"""Regression checks using synthetic events and in-process enforcement doubles."""

import json
import socket
from types import SimpleNamespace

import pytest

from demo.backend.state import StateStore
from IPS.contracts.schemas import IDSAlertEvent
from IPS.sidecar import guardrails
from IPS.sidecar.app import SidecarRuntime, scan_cage_outputs
from IPS.sidecar.enforcer import DryRunEnforcer, WindowsFirewallEnforcer
from IPS.sidecar.policy import PolicyConfig


def make_runtime(db_path=":memory:", **kwargs):
    return SidecarRuntime(
        db_path=db_path, enable_ids_subscriber=False,
        protection_detector=guardrails.HostProtectionDetector(system_detector=lambda: {}),
        **kwargs,
    )


def scored_event(**updates):
    return {
        "src_ip": "192.0.2.42", "dst_ip": "198.51.100.20", "src_port": 50000, "dst_port": 443,
        "protocol": "tcp", "alert": True, "alert_level": "known_threat",
        "status": "attack", "attack_score": 0.9, "latency_ms": 1.25,
        **updates,
    }


def test_ids_producer_event_replay_is_idempotent():
    ids = StateStore()
    other_process = StateStore()
    runtime = make_runtime(policy_config=PolicyConfig(block_threshold=0.75))
    try:
        first = ids.record_flows([scored_event()], 1.25)[0]
        second = other_process.record_flows([scored_event()], 1.25)[0]
        assert first["id"] == second["id"]
        assert first["event_id"] != second["event_id"]

        frame = json.dumps({"type": "flow_scored", "data": first})
        runtime.handle_ws_message(frame)
        assert runtime.guardrails.mode == "dry_run"
        runtime.handle_ws_message(frame)
        assert runtime.store.get_metrics()["total_alerts"] == 1
        assert runtime.store.get_metrics()["total_decisions"] == 1
        assert runtime.store.list_blocks(active_only=True) == []

        distinct_id = runtime.process_ids_event(second)
        assert distinct_id["alert"]["latency_ms"] == 1.25
        assert distinct_id["decision"]["reason"] == "duplicate_confirmation_flow"
        for port in (50001, 50002):
            outcome = runtime.process_ids_event(scored_event(src_port=port))
        assert outcome["execution_status"] == "blocked"
        original = outcome["block"]
        for port in (50003, 50004, 50005):
            outcome = runtime.process_ids_event(scored_event(src_port=port), now=original["expires_at"])
        assert outcome["execution_status"] == "blocked"
        current = outcome["block"]
        statuses = {block["id"]: block["status"] for block in runtime.store.list_blocks()}
        assert statuses == {original["id"]: "expired", current["id"]: "active"}

        rolled = runtime.rollback_all_blocks(reason="test_cleanup")
        assert len(rolled) == 1
        assert runtime.store.get_metrics()["active_blocks"] == 0
    finally:
        runtime.store.close()


@pytest.mark.parametrize("value", ["false", "0", False])
def test_alert_record_preserves_false_booleans(value):
    event = IDSAlertEvent.from_aegis_record({"alert": value, "is_unknown": value})
    assert event.alert is False
    assert event.is_unknown is False


def test_ipconfig_ipv6_continuations_are_protected(monkeypatch):
    output = """
Ethernet adapter fixture:
   Default Gateway . . . . . . . . . : 192.0.2.1
                                       2001:db8:1::1
   DNS Servers . . . . . . . . . . . : 192.0.2.53
                                       2001:db8:2::53
   DHCP Server . . . . . . . . . . . : 192.0.2.254
"""
    monkeypatch.setattr(guardrails, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(guardrails.psutil, "net_if_addrs", lambda: {
        "fixture": [SimpleNamespace(family=socket.AF_INET, address="192.0.2.100")],
    })
    monkeypatch.setattr(guardrails.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        returncode=0, stdout=output,
    ))
    detector = guardrails.HostProtectionDetector(system_detector=guardrails._default_system_detector)
    assert detector.is_protected("2001:db8:1::1")[0]
    assert detector.is_protected("2001:db8:2::53")[0]
    assert not detector.is_protected("2001:db8:2::54")[0]


def test_mode_factory_failure_preserves_existing_mode_and_block():
    def factory(mode):
        if mode == "simulated":
            raise RuntimeError("factory failed")
        return DryRunEnforcer()

    runtime = make_runtime(enforcer_factory=factory, policy_config=PolicyConfig(block_threshold=0.75))
    try:
        for port in (50000, 50001, 50002):
            runtime.process_ids_event(scored_event(src_port=port), now=100)
        with pytest.raises(RuntimeError, match="factory failed"):
            runtime.set_mode("simulated", now=101)
        assert runtime.guardrails.mode == "dry_run"
        assert runtime.store.get_metrics()["active_blocks"] == 1
        assert len(runtime.guardrails.list_active_blocks(now=102)) == 1
    finally:
        runtime.store.close()


def test_failed_partial_rule_cleanup_survives_restart(tmp_path):
    calls = []
    allow_delete = False
    first_runtime = None

    def runner(command):
        calls.append(command)
        if command[3] == "add":
            assert first_runtime.store.list_blocks(active_only=True)[0]["reason"] == "awaiting_enforcement"
            return (0, "", "") if command[5].endswith("_IN") else (1, "", "add failed")
        if command[5].endswith("_OUT"):
            return 1, "No rules match the specified criteria.", ""
        return (0, "", "") if allow_delete else (1, "", "delete failed")

    def factory(mode):
        if mode == "active_windows_firewall":
            return WindowsFirewallEnforcer(command_runner=runner)
        return DryRunEnforcer()

    db_path = tmp_path / "journal.sqlite"
    first_runtime = make_runtime(
        db_path, enforcer_factory=factory, policy_config=PolicyConfig(block_threshold=0.75)
    )
    try:
        first_runtime.set_mode("active_windows_firewall", now=100)
        for port in (50000, 50001, 50002):
            result = first_runtime.process_ids_event(scored_event(src_port=port), now=101)
        assert result["execution_status"] == "failed"
        assert first_runtime.store.get_metrics()["active_blocks"] == 1
        assert first_runtime.expire_due_blocks(now=102) == []
    finally:
        first_runtime.store.close()

    restarted = make_runtime(db_path, enforcer_factory=factory)
    try:
        assert restarted.reconcile_startup_blocks(now=200)["failed_count"] == 1
        status = restarted.build_status_payload()
        assert status["mode"] == "dry_run"
        assert status["counts"]["active_blocks"] == 1
        assert "active_windows_firewall" not in status["available_modes"]
        assert restarted.unblock_ip("192.0.2.42", now=201)["success"] is False

        allow_delete = True
        assert restarted.unblock_ip("192.0.2.42", now=202)["success"] is True
        status = restarted.build_status_payload()
        assert status["counts"]["active_blocks"] == 0
        assert status["startup_recovery_warnings"] == []
        assert "active_windows_firewall" in status["available_modes"]
        assert all(command[3] == "delete" for command in calls[3:])
    finally:
        restarted.store.close()


@pytest.mark.parametrize("invalid_report", ["[]", '{"config":{"seeds":["bad"]}}'])
def test_invalid_cage_report_uses_csv_fallback(tmp_path, invalid_report):
    (tmp_path / "eval_results.json").write_text(invalid_report, encoding="utf-8")
    (tmp_path / "eval_summary.csv").write_text("agent_name,mean_reward\nrule_based,5\n", encoding="utf-8")
    runs = scan_cage_outputs(tmp_path)
    assert runs["comparative_summaries"][0]["mean_reward"] == 5
