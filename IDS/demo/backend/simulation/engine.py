"""Safe localhost traffic simulation and offline PCAP evaluation engine."""

from __future__ import annotations

import ipaddress
import socket
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from scapy.all import IP, ICMP, TCP, UDP, DNS, DNSQR, Raw, rdpcap, send, wrpcap

from data.scapy.utils.flows import flow_row, read_flows
from demo.backend.capture.interfaces import resolve_interface
from demo.backend.capture.manager import CaptureManager
from demo.backend.inference.engine import ModelEngine
from demo.backend.state import EventBroadcaster, StateStore

SCENARIOS: Dict[str, Dict[str, Any]] = {
    # Attack scenarios (ground_truth = 1)
    "port_scan": {
        "id": "port_scan",
        "name": "Port Scan",
        "category": "attack",
        "ground_truth": 1,
        "description": "Controlled TCP SYN/connect scan across local test ports",
        "default_packets": 40,
        "default_rate_pps": 25,
    },
    "syn_burst": {
        "id": "syn_burst",
        "name": "SYN Burst",
        "category": "attack",
        "ground_truth": 1,
        "description": "Controlled burst of half-open TCP SYN packets to localhost",
        "default_packets": 60,
        "default_rate_pps": 40,
    },
    "udp_burst": {
        "id": "udp_burst",
        "name": "UDP Burst",
        "category": "attack",
        "ground_truth": 1,
        "description": "Controlled high-rate UDP datagram burst to local discard port",
        "default_packets": 60,
        "default_rate_pps": 40,
    },
    "http_abuse": {
        "id": "http_abuse",
        "name": "HTTP Abuse",
        "category": "attack",
        "ground_truth": 1,
        "description": "Rapid repeated HTTP requests to a local test server",
        "default_packets": 30,
        "default_rate_pps": 20,
    },
    "beaconing": {
        "id": "beaconing",
        "name": "C2 Beaconing",
        "category": "attack",
        "ground_truth": 1,
        "description": "Periodic fixed-interval TCP connections simulating beaconing",
        "default_packets": 15,
        "default_rate_pps": 5,
    },
    "windows_service_scan": {
        "id": "windows_service_scan",
        "name": "Windows Service Scan",
        "category": "attack",
        "ground_truth": 1,
        "description": "Controlled probe of common Windows service ports on 127.0.0.1",
        "default_packets": 20,
        "default_rate_pps": 15,
    },
    # Benign scenarios (ground_truth = 0)
    "normal_http": {
        "id": "normal_http",
        "name": "Normal HTTP",
        "category": "benign",
        "ground_truth": 0,
        "description": "Ordinary HTTP GET/200 requests to a local test server",
        "default_packets": 12,
        "default_rate_pps": 4,
    },
    "tcp_session": {
        "id": "tcp_session",
        "name": "HTTPS/TCP Session",
        "category": "benign",
        "ground_truth": 0,
        "description": "Complete bidirectional TCP client-server exchange with clean FIN close",
        "default_packets": 10,
        "default_rate_pps": 4,
    },
    "dns_queries": {
        "id": "dns_queries",
        "name": "DNS Queries",
        "category": "benign",
        "ground_truth": 0,
        "description": "Normal UDP DNS query/response exchange against local test responder",
        "default_packets": 10,
        "default_rate_pps": 4,
    },
    "udp_comm": {
        "id": "udp_comm",
        "name": "UDP Communication",
        "category": "benign",
        "ground_truth": 0,
        "description": "Normal bidirectional UDP echo communication",
        "default_packets": 12,
        "default_rate_pps": 5,
    },
    "file_transfer": {
        "id": "file_transfer",
        "name": "File Transfer",
        "category": "benign",
        "ground_truth": 0,
        "description": "Controlled local TCP payload transfer between client and server",
        "default_packets": 16,
        "default_rate_pps": 8,
    },
    "health_checks": {
        "id": "health_checks",
        "name": "Health Checks",
        "category": "benign",
        "ground_truth": 0,
        "description": "Periodic application heartbeat requests",
        "default_packets": 8,
        "default_rate_pps": 2,
    },
    "mixed_normal": {
        "id": "mixed_normal",
        "name": "Mixed Normal Traffic",
        "category": "benign",
        "ground_truth": 0,
        "description": "Combination of normal HTTP, TCP, and UDP sessions",
        "default_packets": 18,
        "default_rate_pps": 5,
    },
}


def validate_safe_target(target_ip: str) -> str:
    """Ensure simulation targets only localhost (127.0.0.0/8)."""
    if target_ip.strip().lower() == "localhost":
        return "127.0.0.1"
    addr = ipaddress.ip_address(target_ip.strip())
    if not addr.is_loopback:
        raise ValueError(
            f"Target IP {target_ip!r} is rejected: attack/benign simulations are restricted to loopback (127.0.0.1)."
        )
    return str(addr)


class _QuietHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"status":"ok","service":"aegis-sim-target"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


class SimulationManager:
    """Runs controlled packet simulations through the live capture + inference pipeline."""

    def __init__(
        self,
        capture_manager: CaptureManager,
        model_engine: ModelEngine,
        state_store: StateStore,
        broadcaster: EventBroadcaster,
    ) -> None:
        self.capture_manager = capture_manager
        self.model_engine = model_engine
        self.state_store = state_store
        self.broadcaster = broadcaster

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._active_run: Optional[Dict[str, Any]] = None
        self._logs: List[str] = []
        self._auto_started_capture = False

    def list_scenarios(self) -> List[Dict[str, Any]]:
        return list(SCENARIOS.values())

    def _log(self, msg: str) -> None:
        entry = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self._logs.append(entry)
        if len(self._logs) > 200:
            self._logs = self._logs[-200:]
        self.broadcaster.emit_sync("simulation_log", {"message": entry})

    def start(
        self,
        *,
        scenario_id: str,
        target_ip: str = "127.0.0.1",
        packet_count: Optional[int] = None,
        rate_pps: Optional[float] = None,
        duration_sec: float = 10.0,
        interface_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if scenario_id not in SCENARIOS:
            raise ValueError(f"Unknown simulation scenario: {scenario_id!r}")
        safe_ip = validate_safe_target(target_ip)
        spec = SCENARIOS[scenario_id]

        count = max(1, min(int(packet_count or spec["default_packets"]), 500))
        pps = max(1.0, min(float(rate_pps or spec["default_rate_pps"]), 100.0))
        max_dur = max(1.0, min(float(duration_sec), 30.0))

        with self._lock:
            if self._running:
                raise RuntimeError("A simulation is already running. Stop it before starting another.")

            # Ensure live capture is active on loopback before generating traffic
            capture_status = self.capture_manager.get_status()
            if capture_status["status"] == "stopped":
                target_iface = interface_id or resolve_interface("Loopback")["id"]
                resolved = resolve_interface(target_iface)
                if not resolved.get("is_loopback"):
                    raise RuntimeError(
                        "Traffic Simulation uses Loopback only. Select Loopback capture before running a simulation."
                    )
                self.capture_manager.start(resolved["id"])
                self._auto_started_capture = True
            else:
                active_iface = capture_status.get("interface") or {}
                if not active_iface.get("is_loopback"):
                    raise RuntimeError(
                        "Traffic Simulation uses Loopback only. Stop Wi-Fi/Ethernet capture before running a simulation."
                    )
                if capture_status["status"] == "paused":
                    self.capture_manager.resume()
                self._auto_started_capture = False

            self._stop_event.clear()
            self._running = True
            self._logs = []
            run_id = f"sim-{int(time.time())}"
            self._active_run = {
                "run_id": run_id,
                "scenario_id": scenario_id,
                "scenario_name": spec["name"],
                "category": spec["category"],
                "ground_truth": spec["ground_truth"],
                "target_ip": safe_ip,
                "target_packets": count,
                "rate_pps": pps,
                "packets_generated": 0,
                "started_at": time.time(),
                "completed_at": None,
                "status": "running",
            }

            origin_tag = "simulation_attack" if spec["ground_truth"] == 1 else "simulation_benign"
            self.capture_manager.set_origin_resolver(
                lambda row: {
                    "origin": origin_tag,
                    "scenario": scenario_id,
                    "ground_truth": spec["ground_truth"],
                }
                if (row.get("src_ip") == safe_ip or row.get("dst_ip") == safe_ip)
                else {"origin": "live"}
            )

            self._thread = threading.Thread(
                target=self._run_worker,
                args=(spec, safe_ip, count, pps, max_dur),
                name="aegis-sim-worker",
                daemon=True,
            )
            self._thread.start()

        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        with self._lock:
            self._running = False
            if self._active_run and self._active_run["status"] == "running":
                self._active_run["status"] = "stopped"
                self._active_run["completed_at"] = time.time()
        self.capture_manager.set_origin_resolver(None)
        return self.get_status()

    def _run_worker(self, spec: Dict[str, Any], target_ip: str, count: int, pps: float, max_dur: float) -> None:
        sid = spec["id"]
        interval = 1.0 / pps
        deadline = time.time() + max_dur
        self._log(f"Starting {spec['name']} ({spec['category']}) -> {target_ip} (max {count} ops @ {pps:.1f}/s)")

        httpd = None
        http_port = None
        tcp_server = None
        tcp_port = None
        udp_server = None
        udp_port = None

        try:
            if sid in {"http_abuse", "normal_http", "health_checks", "mixed_normal"}:
                httpd = ThreadingHTTPServer(("127.0.0.1", 0), _QuietHandler)
                http_port = httpd.server_address[1]
                threading.Thread(target=httpd.serve_forever, daemon=True).start()

            if sid in {"tcp_session", "file_transfer", "beaconing", "mixed_normal"}:
                tcp_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                tcp_server.bind(("127.0.0.1", 0))
                tcp_server.listen(16)
                tcp_server.settimeout(0.5)
                tcp_port = tcp_server.getsockname()[1]

                def _tcp_echo():
                    while not self._stop_event.is_set():
                        try:
                            conn, _ = tcp_server.accept()
                            with conn:
                                data = conn.recv(4096)
                                if data:
                                    conn.sendall(data[:128])
                        except socket.timeout:
                            continue
                        except Exception:
                            break

                threading.Thread(target=_tcp_echo, daemon=True).start()

            if sid in {"udp_comm", "dns_queries", "mixed_normal"}:
                udp_server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                udp_server.bind(("127.0.0.1", 0))
                udp_server.settimeout(0.5)
                udp_port = udp_server.getsockname()[1]

                def _udp_echo():
                    while not self._stop_event.is_set():
                        try:
                            data, addr = udp_server.recvfrom(2048)
                            if data:
                                udp_server.sendto(b"ack:" + data[:64], addr)
                        except socket.timeout:
                            continue
                        except Exception:
                            break

                threading.Thread(target=_udp_echo, daemon=True).start()

            generated = 0
            for i in range(count):
                if self._stop_event.is_set() or time.time() >= deadline:
                    break

                if sid == "port_scan":
                    port = 10000 + (i % 64)
                    self._tcp_probe(target_ip, port, timeout=0.05)
                elif sid == "windows_service_scan":
                    ports = [135, 139, 445, 3389, 5985, 5986, 1433, 5040]
                    self._tcp_probe(target_ip, ports[i % len(ports)], timeout=0.05)
                elif sid == "syn_burst":
                    pkt = IP(dst=target_ip) / TCP(sport=40000 + (i % 1000), dport=18080, flags="S")
                    send(pkt, verbose=False)
                elif sid == "udp_burst":
                    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    try:
                        sock.sendto(b"AEGIS_SIM_UDP_" + str(i).encode(), (target_ip, 19090))
                    finally:
                        sock.close()
                elif sid in {"http_abuse", "normal_http", "health_checks"}:
                    try:
                        urllib.request.urlopen(f"http://127.0.0.1:{http_port}/health?i={i}", timeout=0.5).read()
                    except Exception:
                        pass
                elif sid in {"beaconing", "tcp_session", "file_transfer"}:
                    payload = (b"X" * 1024) if sid == "file_transfer" else b"PING"
                    self._tcp_exchange(target_ip, tcp_port, payload)
                elif sid in {"udp_comm", "dns_queries"}:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    sock.settimeout(0.3)
                    try:
                        sock.sendto(b"query:example.local", (target_ip, udp_port))
                        sock.recvfrom(1024)
                    except Exception:
                        pass
                    finally:
                        sock.close()
                elif sid == "mixed_normal":
                    mod = i % 3
                    if mod == 0 and http_port:
                        try:
                            urllib.request.urlopen(f"http://127.0.0.1:{http_port}/", timeout=0.5).read()
                        except Exception:
                            pass
                    elif mod == 1 and tcp_port:
                        self._tcp_exchange(target_ip, tcp_port, b"HELLO")
                    elif udp_port:
                        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                        sock.settimeout(0.2)
                        try:
                            sock.sendto(b"heartbeat", (target_ip, udp_port))
                            sock.recvfrom(512)
                        except Exception:
                            pass
                        finally:
                            sock.close()

                generated += 1
                if self._active_run:
                    self._active_run["packets_generated"] = generated
                time.sleep(interval)

            self._log(f"Traffic generation finished ({generated} operations). Waiting briefly for flow finalization...")
            time.sleep(1.2)
            with self._lock:
                self._running = False
                if self._active_run:
                    self._active_run["status"] = "completed"
                    self._active_run["completed_at"] = time.time()
            self._log("Simulation completed.")
        except Exception as exc:
            self._log(f"Simulation error: {exc}")
            with self._lock:
                self._running = False
                if self._active_run:
                    self._active_run["status"] = "error"
                    self._active_run["error"] = str(exc)
        finally:
            if httpd is not None:
                httpd.shutdown()
                httpd.server_close()
            if tcp_server is not None:
                tcp_server.close()
            if udp_server is not None:
                udp_server.close()
            # Keep origin resolver briefly so trailing flows are attributed, then clear
            time.sleep(1.0)
            self.capture_manager.set_origin_resolver(None)
            if self._auto_started_capture:
                self._auto_started_capture = False
                self.capture_manager.stop()
            self.broadcaster.emit_sync("simulation_status", self.get_status())

    @staticmethod
    def _tcp_probe(ip: str, port: int, timeout: float = 0.05) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.connect_ex((ip, port))
        except Exception:
            pass
        finally:
            s.close()

    @staticmethod
    def _tcp_exchange(ip: str, port: int, payload: bytes) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.5)
        try:
            s.connect((ip, port))
            s.sendall(payload)
            s.recv(512)
        except Exception:
            pass
        finally:
            s.close()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            run = dict(self._active_run) if self._active_run else None
            logs = list(self._logs[-50:])

        # Compute ground-truth comparison from captured simulation flows
        sim_flows = [
            f for f in self.state_store.get_flows(limit=500)
            if f.get("origin") in {"simulation_attack", "simulation_benign"}
            and (run is None or f.get("scenario") == run.get("scenario_id"))
        ]
        gt = run["ground_truth"] if run else None
        tp = fp = fn = tn = 0
        for f in sim_flows:
            pred_alert = bool(f.get("alert"))
            y = f.get("ground_truth", gt)
            if y == 1:
                if pred_alert:
                    tp += 1
                else:
                    fn += 1
            elif y == 0:
                if pred_alert:
                    fp += 1
                else:
                    tn += 1

        return {
            "running": self._running,
            "run": run,
            "logs": logs,
            "metrics": {
                "flows_extracted": len(sim_flows),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            },
        }

    def evaluate_offline_pcap(
        self,
        pcap_path: Path,
        *,
        model: Optional[str] = None,
        policy: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Load an offline PCAP file, extract canonical flows, and score via XGBoost/Hybrid."""
        if not pcap_path.is_file():
            raise FileNotFoundError(f"PCAP file not found: {pcap_path}")
        packets = rdpcap(str(pcap_path))
        diag: Dict[str, Any] = {}
        flows = read_flows(packets, strict=False, diagnostics=diag)
        rows = [
            flow_row(f, {"source_dataset": f"offline_pcap:{pcap_path.name}"})
            for f in flows
            if not f.get("event_only")
        ]
        if not rows:
            return {
                "source": str(pcap_path),
                "origin": "offline_pcap_replay",
                "live_capture": False,
                "diagnostics": diag,
                "flows": [],
            }
        df = pd.DataFrame(rows)
        scored = self.model_engine.score_flows(df, model=model, policy=policy)
        preds = scored["predictions"]
        results: List[Dict[str, Any]] = []
        for idx, row in enumerate(rows):
            pred = preds.iloc[idx]
            results.append({
                "timestamp": row.get("timestamp"),
                "src_ip": row.get("src_ip"),
                "src_port": row.get("src_port"),
                "dst_ip": row.get("dst_ip"),
                "dst_port": row.get("dst_port"),
                "protocol": row.get("protocol"),
                "fwd_packets": row.get("fwd_packets"),
                "bwd_packets": row.get("bwd_packets"),
                "attack_score": float(pred["attack_score"]),
                "novelty_score": None if pd.isna(pred["novelty_score"]) else float(pred["novelty_score"]),
                "predicted_label": int(pred["label"]),
                "is_unknown": bool(pred["is_unknown"]),
                "alert": bool(pred["alert"]),
                "alert_level": str(pred["alert_level"]),
                "status": str(pred["status"]),
                "origin": "offline_pcap_replay",
                "latency_ms": scored["per_flow_latency_ms"],
            })
        return {
            "source": pcap_path.name,
            "origin": "offline_pcap_replay",
            "live_capture": False,
            "model": scored["model"],
            "policy": scored["policy"],
            "total_latency_ms": scored["total_latency_ms"],
            "diagnostics": diag,
            "flows": results,
        }
