import asyncio
import json
from ipaddress import IPv4Address
import queue
import subprocess
import time
import uuid
from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from IPS.sidecar.app import create_app
from IPS.sidecar.gateway import (
    CHAIN, ESSENTIAL_PORTS, GATEWAY_MODE, SET, TABLE, GatewayConfig, NftablesGateway,
)
from IPS.sidecar.policy import PolicyConfig


class MemoryGateway:
    def __init__(self):
        self.rules = {}
        self.add_count = 0
        self.fail_remove = False
        self.add_result = "applied"

    def preflight(self):
        pass

    def add(self, target, owner, ttl_sec):
        self.add_count += 1
        if self.add_result != "failed":
            self.rules[target] = (owner, ttl_sec)
        return self.add_result, f"fake_{self.add_result}"

    def remove(self, target, owner):
        if self.fail_remove:
            raise RuntimeError("injected cleanup failure")
        if target in self.rules:
            assert self.rules[target][0] == owner
            del self.rules[target]


@pytest.fixture
def config(tmp_path):
    return GatewayConfig(
        ingress="client0", egress="server0", client_network="10.31.0.0/24",
        server_network="10.32.0.0/24", clients={"10.31.0.10"}, servers={"10.32.0.20"},
        service_ports={8080}, protected_networks={"10.31.0.1/32", "10.32.0.1/32"},
        ids_socket=tmp_path / "ids.sock", ttl_sec=10,
    )


SENSOR_SESSION = uuid.uuid4().hex


def alert(now=None, *, source_port=50000, client="10.31.0.10", port=8080):
    now = time.time() if now is None else now
    return {
        "origin": "live", "model": "xgboost", "policy": "classifier_only",
        "status": "attack", "attack_score": 4.0,
        "predicted_label": 1, "alert_level": "known_threat", "alert": True,
        "src_ip": client, "src_port": source_port, "dst_ip": "10.32.0.20",
        "dst_port": port, "protocol": "tcp",
        "capture_evidence": {
            "interface": "client0", "first_packet_at": now - 1, "last_packet_at": now - 0.2,
            "completed_at": now - 0.1, "scored_at": now, "event_id": uuid.uuid4().hex,
            "session_id": SENSOR_SESSION, "tcp_opener": True, "tcp_handshake": True,
            "stopping": False, "capture_complete": True,
        },
    }


def confirm(runtime, now=None, **kwargs):
    now = time.time() if now is None else now
    first = alert(now, **kwargs)
    assert runtime.process_ids_event(first, _trusted_sensor=True, now=now)["execution_status"] == "alert_only"
    second = alert(now, source_port=50001, **kwargs)
    return runtime.process_ids_event(second, _trusted_sensor=True, now=now)


def test_gateway_opt_in_and_precise_lifecycle(config, tmp_path):
    backend = MemoryGateway()
    kwargs = dict(gateway_config=config, gateway_backend=backend, enable_ids_subscriber=False)
    passive = create_app(**kwargs, db_path=":memory:")
    with TestClient(passive) as client:
        assert client.post("/api/ips/mode", json={"mode": GATEWAY_MODE}).status_code == 400
        assert confirm(passive.state.sidecar)["execution_status"] == "would_block"
    assert backend.add_count == 0

    app = create_app(**kwargs, enable_gateway=True, db_path=tmp_path / "journal.db")
    runtime = app.state.sidecar
    with TestClient(app) as client:
        assert client.get("/api/ips/status").json()["mode"] == "dry_run"
        assert client.post("/api/ips/mode", json={"mode": GATEWAY_MODE}).status_code == 200
        now = time.time()
        first = alert(now)
        pending = runtime.process_ids_event(first, _trusted_sensor=True, now=now)
        assert pending["decision"]["rolling_alert_count"] == 1
        assert backend.add_count == 0
        replay = alert(now)
        assert runtime.process_ids_event(replay, _trusted_sensor=True, now=now)["decision"]["reason"] == "duplicate_confirmation_flow"
        row = alert(now, source_port=50001)
        result = runtime.process_ids_event(row, _trusted_sensor=True, now=now)
        lease = result["block"]
        assert result["execution_status"] == "applied"
        assert lease["decision_id"] == result["decision"]["decision_id"]
        assert result["decision"]["alert_id"] == row["capture_evidence"]["event_id"]
        target = next(iter(backend.rules))
        assert (str(target.source), str(target.destination), target.port) == ("10.31.0.10", "10.32.0.20", 8080)
        assert backend.rules[target] == (lease["id"], config.ttl_sec)
        assert runtime.process_ids_event(row, _trusted_sensor=True)["execution_status"] == "duplicate"
        assert runtime.process_ids_event(alert(), _trusted_sensor=True)["execution_status"] == "duplicate_target"
        assert backend.add_count == 1
        assert runtime.expire_due_blocks(now=lease["expires_at"] - 0.1) == []
        assert runtime.expire_due_blocks(now=lease["expires_at"])[0]["status"] == "expired"
        assert not backend.rules

        cooldown = runtime.process_ids_event(alert(), _trusted_sensor=True)
        assert cooldown["decision"]["reason"] == "gateway_client_cooldown"
        next_at = lease["expires_at"] + config.cooldown_sec
        lease = confirm(runtime, next_at)["block"]
        response = client.post("/api/ips/gateway/rollback", json={"lease_id": lease["id"]})
        assert response.json()["released"][0]["status"] == "manual_rollback"
        assert not backend.rules
        assert first["capture_evidence"]["event_id"] in result["decision"]["reason"]
        persisted = next(row for row in runtime.store.list_decisions()
                         if row["decision_id"] == result["decision"]["decision_id"])
        assert persisted["reason"] == result["decision"]["reason"]
        assert runtime.process_ids_event(alert(), _trusted_sensor=True)["decision"]["reason"] == "gateway_client_cooldown"
        assert not backend.rules
    assert not backend.rules


@pytest.mark.parametrize(("settings", "client", "reason"), [
    ({"max_active_per_client": 1}, "10.31.0.10", "gateway_client_active_limit"),
    ({"max_active_leases": 1}, "10.31.0.11", "gateway_global_active_limit"),
    ({"max_attempts_per_client_per_minute": 1}, "10.31.0.10", "gateway_client_rate_limit"),
    ({"max_attempts_per_minute": 1}, "10.31.0.11", "gateway_global_rate_limit"),
])
def test_gateway_budgets(config, settings, client, reason):
    config = config.model_copy(update={
        "clients": config.clients | {IPv4Address("10.31.0.11")},
        "service_ports": frozenset({8080, 8081}), **settings,
    })
    backend = MemoryGateway()
    runtime = create_app(gateway_config=config, gateway_backend=backend, enable_gateway=True,
                         db_path=":memory:", enable_ids_subscriber=False).state.sidecar
    try:
        runtime.set_mode(GATEWAY_MODE, now=100)
        assert confirm(runtime, 101)["execution_status"] == "applied"
        now = 102
        if "rate" in reason:
            runtime.expire_due_blocks(now=111)
            now = 145
        result = runtime.process_ids_event(alert(now, client=client, port=8081), _trusted_sensor=True, now=now)
        assert result["decision"]["reason"] == reason
        assert backend.add_count == 1
        if "rate" in reason:
            assert confirm(runtime, 162, client=client, port=8081)["execution_status"] == "applied"
    finally:
        runtime.rollback_all_blocks(reason="test_cleanup")
        runtime.store.close()


def test_gateway_confirmation_window_scope_and_mode(config):
    config = config.model_copy(update={"service_ports": frozenset({8080, 8081})})
    backend = MemoryGateway()
    runtime = create_app(gateway_config=config, gateway_backend=backend, enable_gateway=True,
                         db_path=":memory:", enable_ids_subscriber=False).state.sidecar
    try:
        def ingest(row, now):
            return runtime.process_ids_event(row, _trusted_sensor=True, now=now)["decision"]

        assert ingest(alert(100), 100)["rolling_alert_count"] == 1
        runtime.set_mode(GATEWAY_MODE, now=101)
        assert ingest(alert(102), 102)["rolling_alert_count"] == 1
        assert ingest(alert(103, port=8081), 103)["rolling_alert_count"] == 1
        new_session = alert(104)
        new_session["capture_evidence"]["session_id"] = uuid.uuid4().hex
        assert ingest(new_session, 104)["rolling_alert_count"] == 1
        assert ingest(alert(118), 118)["rolling_alert_count"] == 1
        assert backend.add_count == 0
        assert ingest(alert(119, source_port=50001), 119)["execution_status"] == "applied"
    finally:
        runtime.rollback_all_blocks(reason="test_cleanup")
        runtime.store.close()


def test_production_gateway_refuses_tcp_control(config, tmp_path):
    app = create_app(
        gateway_config=config, db_path=tmp_path / "journal.db", enable_ids_subscriber=False,
    )

    async def without_client_address(scope, receive, send):
        await app(dict(scope, client=None), receive, send)

    with TestClient(without_client_address) as client:
        assert client.get("/api/ips/status").status_code == 403
        with pytest.raises(WebSocketDisconnect) as denied:
            with client.websocket_connect("/ws/ips"):
                pytest.fail("A TCP client reached the private gateway control socket.")
        assert denied.value.code == 1008


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("origin", "offline_replay", "untrusted_or_nonlive_source"),
    ("origin", "simulated", "untrusted_or_nonlive_source"),
    ("origin", None, "untrusted_or_nonlive_source"),
    ("model", "hybrid", "unsupported_gateway_model_policy"),
    ("policy", "hybrid_full", "unsupported_gateway_model_policy"),
    ("alert_level", "novel_anomaly", "no_confirmed_classifier_alert"),
    ("attack_score", 2.9, "below_gateway_confidence"),
    ("interface", "server0", "uncertain_capture_direction"),
    ("tcp_handshake", False, "uncertain_capture_direction"),
    ("capture_complete", False, "incomplete_capture"),
    ("stopping", True, "uncertain_capture_direction"),
    ("protocol", "udp", "unsupported_transport"),
    ("dst_port", 22, "service_outside_scope"),
    ("src_port", 53, "service_outside_scope"),
    ("src_ip", "10.31.0.40", "address_outside_exclusive_scope"),
    ("dst_ip", "10.31.0.10", "address_outside_exclusive_scope"),
    ("completed_at", 1, "stale_or_inconsistent_capture_times"),
    ("scored_at", "bad", "missing_capture_times"),
])
def test_gateway_suppresses_ambiguous_events(config, field, value, reason):
    backend = MemoryGateway()
    runtime = create_app(
        gateway_config=config, gateway_backend=backend, enable_gateway=True, db_path=":memory:",
        enable_ids_subscriber=False,
    ).state.sidecar
    row = alert()
    (row if field in row else row["capture_evidence"])[field] = value
    runtime.set_mode(GATEWAY_MODE)
    assert runtime.process_ids_event(row, _trusted_sensor=True)["decision"]["reason"] == reason
    assert not backend.rules
    runtime.store.close()


def test_uncertain_add_fails_safe_and_restart_retries(config, tmp_path):
    backend = MemoryGateway()
    backend.add_result = "uncertain"
    backend.fail_remove = True
    app_args = dict(gateway_config=config, gateway_backend=backend, enable_gateway=True,
                    db_path=tmp_path / "journal.db", enable_ids_subscriber=False)
    first_app = create_app(**app_args)
    first = first_app.state.sidecar
    first.set_mode(GATEWAY_MODE)
    lease = confirm(first)["block"]
    assert lease["status"] == "uncertain"
    assert first.gateway.mode == "dry_run"
    first.store.close()  # Model an interrupted process with a committed intent.

    second_app = create_app(**app_args)
    second = second_app.state.sidecar
    with TestClient(second_app) as client:
        assert client.get("/api/ips/status").json()["gateway"]["cleanup_errors"]
        assert client.post("/api/ips/mode", json={"mode": GATEWAY_MODE}).status_code == 409
        backend.fail_remove = False
        assert second.expire_due_blocks()[0]["id"] == lease["id"]
        assert second.store.list_decisions(action="TEMP_BLOCK_TCP_SERVICE")[0]["execution_status"] == "reconciled_uncertain"
        assert not backend.rules


def test_restart_recovers_apply_after_journal_write_failure(config, tmp_path, monkeypatch):
    backend = MemoryGateway()
    app_args = dict(
        gateway_config=config, gateway_backend=backend, enable_gateway=True,
        db_path=tmp_path / "journal.db", enable_ids_subscriber=False,
    )
    runtime = create_app(**app_args).state.sidecar
    runtime.set_mode(GATEWAY_MODE)

    def fail_result_write(*args, **kwargs):
        raise OSError("injected result write failure")

    monkeypatch.setattr(runtime.store, "update_gateway_result", fail_result_write)
    with pytest.raises(OSError, match="result write failure"):
        confirm(runtime)
    assert runtime.gateway.mode == "dry_run"
    assert backend.rules
    assert runtime.store.list_gateway_leases()[0]["status"] == "planned"
    runtime.store.close()

    restarted = create_app(**app_args)
    with TestClient(restarted) as client:
        assert not backend.rules
        assert client.get("/api/ips/gateway/leases").json()["leases"] == []
        assert restarted.state.sidecar.store.list_decisions(action="TEMP_BLOCK_TCP_SERVICE")[0]["execution_status"] == "reconciled_uncertain"


@pytest.mark.parametrize("evicted", [False, True])
def test_capture_worker_to_gateway_subscriber(config, monkeypatch, evicted):
    import pandas as pd
    from scapy.all import IP, TCP

    from demo.backend.capture.manager import CaptureManager
    from demo.backend.state import StateStore

    backend = MemoryGateway()
    frames = queue.Queue()

    class SensorLink:
        async def __aiter__(self):
            while True:
                try:
                    yield frames.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.01)

    @asynccontextmanager
    async def connect(*, path, uri):
        assert path == str(config.ids_socket)
        assert uri.endswith("/ws/events")
        yield SensorLink()

    monkeypatch.setattr(GatewayConfig, "private_sensor_socket", lambda self: str(self.ids_socket))
    monkeypatch.setattr("IPS.sidecar.app.websockets.unix_connect", connect)

    class Scorer:
        def score_flows(self, rows):
            assert len(rows) == 1
            return {
                "predictions": pd.DataFrame([{"attack_score": 4.0, "novelty_score": None,
                    "label": 1, "is_unknown": False, "alert": True,
                    "alert_level": "known_threat", "status": "attack"}]),
                "model": "xgboost", "policy": "classifier_only", "per_flow_latency_ms": 0.4,
                "total_latency_ms": 0.4,
            }

    class Wire:
        def emit_sync(self, event_type, data):
            frames.put(json.dumps({"type": event_type, "data": data}))
            manager._stop_event.set()

    state = StateStore()
    manager = CaptureManager(Scorer(), state, Wire(), gateway_interface=config.ingress)
    manager._capture_session = uuid.uuid4().hex
    src, dst = "10.31.0.10", "10.32.0.20"
    packets = [
        IP(src=src, dst=dst) / TCP(sport=50000, dport=8080, flags="S", seq=10),
        IP(src=dst, dst=src) / TCP(sport=8080, dport=50000, flags="SA", seq=20, ack=11),
        IP(src=src, dst=dst) / TCP(sport=50000, dport=8080, flags="A", seq=11, ack=21),
        IP(src=src, dst=dst) / TCP(sport=50000, dport=8080, flags="R", seq=11),
    ]
    if evicted:
        manager._aggregator._tracker.max_active_flows = 1
        packets[-1] = IP(src=src, dst=dst) / TCP(sport=50001, dport=8080, flags="S", seq=30)
    finalized = []
    for packet in packets:
        finalized.extend(manager._aggregator.ingest_packet(packet))
    assert len(finalized) == 1

    app = create_app(gateway_config=config, gateway_backend=backend, enable_gateway=True, db_path=":memory:")
    runtime = app.state.sidecar
    with TestClient(app) as client:
        assert client.post("/api/ips/mode", json={"mode": GATEWAY_MODE}).status_code == 200
        manager._enqueue_flows(finalized)
        manager._inference_worker()
        captured = state.get_flows()[0]
        assert captured["capture_evidence"]["tcp_handshake"] is True
        assert captured["capture_evidence"]["capture_complete"] is not evicted
        deadline = time.monotonic() + 3
        decisions = runtime.store.list_decisions()
        while time.monotonic() < deadline and (not decisions or decisions[0]["execution_status"] == "planned"):
            time.sleep(0.01)
            decisions = runtime.store.list_decisions()
        leases = client.get("/api/ips/gateway/leases").json()["leases"]
        if evicted:
            assert leases == []
            assert decisions[0]["reason"] == "incomplete_capture"
            return
        assert leases == []
        assert decisions[0]["reason"] == "awaiting_distinct_flows"
        result = runtime.process_ids_event(captured)
        assert result["decision"]["reason"] == "untrusted_or_nonlive_source"
        assert backend.add_count == 0


def test_windows_production_gate_refuses_replay_with_injected_runner():
    from IPS.sidecar.enforcer import WindowsFirewallEnforcer

    calls = []

    def runner(args):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="Ok.", stderr="")

    runtime = create_app(
        enforcer_factory=lambda mode: WindowsFirewallEnforcer(command_runner=runner),
        enable_ids_subscriber=False, db_path=":memory:", policy_config=PolicyConfig(block_threshold=5.0),
    ).state.sidecar
    runtime.windows_is_injected = False  # Apply the production provenance gate to the fake runner.
    row = alert()
    row["origin"] = "offline_pcap_replay"
    for _ in range(2):
        assert runtime.process_ids_event(row, _trusted_sensor=True)["execution_status"] == "alert_only"
    runtime.set_mode("active_windows_firewall")
    replay = runtime.process_ids_event(row, _trusted_sensor=True)
    assert replay["execution_status"] == "alert_only"
    assert replay["decision"]["tier"] == "known_threat"
    assert calls == []
    row["origin"] = "live"
    assert runtime.process_ids_event(row)["execution_status"] == "alert_only"
    assert runtime.process_ids_event(row, _trusted_sensor=True)["execution_status"] == "alert_only"
    assert calls == []
    row["attack_score"] = 6.0
    assert runtime.process_ids_event(row, _trusted_sensor=True)["execution_status"] == "blocked"
    assert len(calls) == 2
    runtime.rollback_all_blocks()
    runtime.store.close()


def test_nft_validates_scope_and_owns_elements(config):
    from ipaddress import IPv4Address

    from IPS.sidecar.gateway import GatewayTarget

    def match(left, right, op="=="):
        return {"match": {"left": left, "right": right, "op": op}}

    def rule(*expressions, **extras):
        return {"rule": {"family": "ip", "table": TABLE, "chain": CHAIN,
                         "expr": list(expressions), **extras}}

    spec = {"family": "ip", "table": TABLE, "name": SET,
            "type": ["ipv4_addr", "ipv4_addr", "inet_service"], "flags": ["timeout"]}
    target = GatewayTarget(IPv4Address("10.31.0.10"), IPv4Address("10.32.0.20"), 8080)
    owner = uuid.uuid4().hex
    ruleset = [
        {"table": {"family": "ip", "name": TABLE}},
        {"set": spec},
        {"chain": {"family": "ip", "table": TABLE, "name": CHAIN, "hook": "forward",
                   "type": "filter", "prio": -10, "policy": "accept"}},
        rule(match({"ct": {"key": "status"}}, "dnat", "in"), {"return": None}),
        rule(match({"ct": {"key": "status"}}, "snat", "in"), {"return": None}),
        rule(match({"payload": {"protocol": "tcp", "field": "sport"}},
                   {"set": sorted(ESSENTIAL_PORTS)}), {"return": None}),
        rule(match({"meta": {"key": "iifname"}}, "client0"),
             match({"meta": {"key": "oifname"}}, "server0"),
             match({"ct": {"key": "direction"}}, "original"),
             match({"concat": [{"payload": {"protocol": proto, "field": field}}
                               for proto, field in [("ip", "saddr"), ("ip", "daddr"), ("tcp", "dport")]]},
                   f"@{SET}", "in"), {"counter": {"packets": 0, "bytes": 0}}, {"drop": None},
             comment=config.chain_tag),
    ]
    calls = []

    def runner(args, *, input, **kwargs):
        calls.append((args, input))
        if args[-1] == "ruleset":
            return subprocess.CompletedProcess(args, 0, json.dumps({"nftables": ruleset}), "")
        if args[-1] == SET:
            return subprocess.CompletedProcess(args, 0, json.dumps({"nftables": [{"set": spec}]}), "")
        if input.startswith("create element"):
            assert target.key in input and f'timeout 10s comment "{owner}"' in input
            spec["elem"] = [{"elem": {"val": {"concat": ["10.31.0.10", "10.32.0.20", 8080]},
                                      "comment": owner, "timeout": 10}}]
            raise subprocess.TimeoutExpired(args, 3)
        assert input.startswith("delete element") and target.key in input
        del spec["elem"]
        return subprocess.CompletedProcess(args, 0, "", "")

    backend = NftablesGateway(config, runner=runner)
    assert backend.add(target, owner, 10) == ("applied", "nft_element_confirmed")
    assert backend.add(target, uuid.uuid4().hex, 10) == ("failed", "nft_element_already_exists")
    with pytest.raises(RuntimeError, match="different owner"):
        backend.remove(target, uuid.uuid4().hex)
    assert spec["elem"]
    backend.remove(target, owner)
    assert "elem" not in spec
    assert all(args[0] == "/usr/sbin/nft" for args, _ in calls)

    ruleset[0]["table"]["flags"] = ["dormant"]
    with pytest.raises(RuntimeError, match="must exist and be active"):
        backend.preflight()
    del ruleset[0]["table"]["flags"]
    ruleset[-1]["rule"]["expr"][-1] = {"accept": None}
    with pytest.raises(RuntimeError, match="forward chain"):
        backend.preflight()
    ruleset.append({"flowtable": {}})
    with pytest.raises(RuntimeError, match="without NAT or flowtables"):
        backend.preflight()
