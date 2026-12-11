"""Reusable offline Scapy packet generation with scenario labels."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from functools import partial
from ipaddress import IPv4Address, IPv4Network
import json
from time import perf_counter
from urllib.parse import urlencode
from xmlrpc.client import Fault, dumps as xmlrpc_dumps

import numpy as np
from scapy.all import ARP, ICMP, DNS, DNSQR, DNSRR, Ether, IP, Raw, TCP, UDP, fragment

HOSTS_PER_SUBNET = 200
PRIVATE_NETWORKS = tuple(IPv4Network(cidr) for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
TCP_PORTS = [80, 443, 8000, 8080, 8443, 9000]
UDP_PORTS = [443, 8000, 8080, 9000]
SCAN_PORTS = np.array(sorted(set(range(1, 1025)) | set(TCP_PORTS)))
NETWORK_PROFILES = {"lan": 0.002, "wan": 0.018, "distant": 0.060}
LOAD_PROFILES = {"quiet": (0.08, 0.8), "busy": (0.003, 0.08), "burst": (0.0002, 0.02)}
IMPAIRMENTS = {
    "syn_loss_probability": 0.04,       # per successful TCP opening
    "data_loss_probability": 0.04,      # per client transfer; at most one segment lost
    "reorder_probability": 0.04,        # per server data window
    "capture_loss_rate": 0.005,         # per eligible data/ACK packet, after simulation
    "reset_probability": 0.04,          # per completed TCP conversation
}
SCENARIOS = {
    "normal_tcp": (0, "benign"),
    "normal_udp": (0, "benign"),
    "benign_burst": (0, "benign"),
    "port_scan": (1, "synthetic:port_scan"),
    "syn_burst": (1, "synthetic:syn_burst"),
    "udp_burst": (1, "synthetic:udp_burst"),
    "benign_dns": (0, "benign"),
    "benign_long_lived": (0, "benign"),
    "benign_service_restart": (0, "benign"),
    "benign_transfer": (0, "benign"),
}

# Each behavior has a benign counterpart built with the same packet primitives.
SCENARIO_PAIRS = {
    "host_discovery": "benign_monitoring",
    "connection_churn": "benign_reconnects",
    "http_abuse": "benign_http",
    "credential_attempts": "benign_auth",
    "web_attempts": "benign_web",
    "protocol_fuzzing": "benign_protocol",
    "beaconing": "benign_telemetry",
    "exfiltration": "benign_backup",
    "multi_stage": "benign_admin",
}
# Append only: scenario indices are part of the reproducible capture seed.
_TARGETED_PAIRS = {
    "mining": "benign_mining",
    "arp_interception": "benign_arp_failover",
    "lateral_access": "benign_lateral_admin",
    "ransomware_proxy": "benign_file_maintenance",
    "worm_proxy": "benign_software_rollout",
    "smtp_abuse": "benign_smtp",
    "xmlrpc_abuse": "benign_xmlrpc",
    "icmp_flood": "benign_icmp",
    "land_pattern": "benign_loopback_diagnostic",
    "fragment_overlap": "benign_fragmentation",
    "https_auth": "benign_https_auth",
    "https_xmlrpc": "benign_https_xmlrpc",
    "fragmented_udp": "benign_fragmented_udp",
    "reaper_scan": "benign_reaper_monitoring",
    "windows_service_scan": "benign_windows_discovery",
    "smtp_connections": "benign_mail_connections",
}
SCENARIO_PAIRS.update(_TARGETED_PAIRS)
for attack, benign in SCENARIO_PAIRS.items():
    SCENARIOS[attack] = (1, f"synthetic:{attack}")
    SCENARIOS[benign] = (0, "benign")
SCENARIO_FAMILIES = {name: attack for attack, benign in SCENARIO_PAIRS.items()
                     for name in (attack, benign)}
TARGETED_SCENARIOS = tuple(name for pair in _TARGETED_PAIRS.items() for name in pair)

_TECHNIQUES = {
    "mining": "dummy_stratum_json_rpc_no_computation",
    "arp_interception": "conflicting_arp_binding_and_observed_frame_relay",
    "lateral_access": "discovery_authentication_access_with_host_handoff_proxy",
    "ransomware_proxy": "webdav_file_rewrite_and_rename_network_proxy_no_encryption",
    "worm_proxy": "causal_multihost_propagation_proxy_no_exploitation",
    "smtp_abuse": "smtp_recipient_repetition_protocol_fixture",
    "xmlrpc_abuse": "xmlrpc_repeated_authentication_protocol_fixture",
    "icmp_flood": "icmp_echo_request_volume_pattern",
    "land_pattern": "same_source_destination_tcp_syn_diagnostic",
    "fragment_overlap": "overlapping_ipv4_fragments_diagnostic",
    "https_auth": "actual_tls12_encrypted_http_authentication_fixture",
    "https_xmlrpc": "actual_tls12_encrypted_xmlrpc_authentication_fixture",
    "fragmented_udp": "experimental_valid_udp_fragment_volume_pattern",
    "reaper_scan": "experimental_tcp_port81_probe_pattern_no_compromise",
    "windows_service_scan": "experimental_tcp_ports445_139_discovery_pattern",
    "smtp_connections": "experimental_tcp_port25_connection_pattern_no_spam_claim",
}
SCENARIO_INFO = {}
for name, (label, _) in SCENARIOS.items():
    family = SCENARIO_FAMILIES.get(name, name)
    proxy = family in {"arp_interception", "lateral_access", "ransomware_proxy", "worm_proxy"}
    ambiguous = family in {"beaconing", "exfiltration", "multi_stage", "mining", "smtp_abuse"}
    SCENARIO_INFO[name] = {
        "attack_family": f"scapy_{family}" if label else "benign",
        "attack_technique": _TECHNIQUES.get(family, f"offline_{family}_fixture"),
        "coverage_level": "network_proxy" if proxy else (
            "protocol_simulation" if family in {"mining", "smtp_abuse", "xmlrpc_abuse", "https_auth", "https_xmlrpc", "http_abuse",
                                                "credential_attempts", "web_attempts", "protocol_fuzzing"}
            else "flow_pattern"),
        "requires_context": proxy or ambiguous,
        "training_eligible": not (family in {"arp_interception", "multi_stage", "mining", "land_pattern", "fragment_overlap"}),
    }


@dataclass
class GenerationConfig:
    """Settings for an independent offline generation run."""

    flows_per_capture: int = 20
    packet_limit: int = 5000
    mtu: int = 1500
    base_time: Decimal = Decimal("1767225600")
    concurrent_clients: int = 4
    long_session_seconds: tuple = (90.0, 300.0)
    transfer_bytes: tuple = (512, 262144)
    impairments: dict = field(default_factory=lambda: IMPAIRMENTS.copy())
    network_profiles: dict = field(default_factory=lambda: NETWORK_PROFILES.copy())
    load_profiles: dict = field(default_factory=lambda: LOAD_PROFILES.copy())
    # Opt in to identical endpoint/network/load seeds for each attack/control pair.
    paired_network_conditions: bool = False


MASK = 0xFFFFFFFF


def skewed(rng, median, sigma=0.6, low=0.0, high=float("inf")):
    return float(np.clip(rng.lognormal(np.log(median), sigma), low, high))


def endpoint_pools(seed):
    """Two private /24s per capture; the same address rules apply to every label."""
    rng = np.random.default_rng(seed)
    network = PRIVATE_NETWORKS[int(rng.integers(len(PRIVATE_NETWORKS)))]
    pools, subnets = [], []
    for offset in rng.choice(network.num_addresses // 256, size=2, replace=False):
        base = int(network.network_address) + int(offset) * 256
        subnets.append(str(IPv4Network((base, 24))))
        # Stable host identities within a capture, excluding network/broadcast addresses.
        hosts = rng.choice(np.arange(1, 255), size=HOSTS_PER_SUBNET, replace=False)
        pools.append([str(IPv4Address(base + int(host))) for host in hosts])
    return pools, subnets


class Host:
    """A stable synthetic stack profile for one host during one capture."""

    def __init__(self, rng, ip):
        self.ip = ip
        self.mac = "02:00:" + ":".join(f"{int(x):02x}" for x in ip.split("."))
        self.ttl = int(rng.choice([64, 128])) - int(rng.integers(1, 10))
        self.ipid = int(rng.integers(0, 65536))
        self.ts_base = int(rng.integers(0, 2**32))
        self.timestamps = bool(rng.random() < 0.85)
        self.mss = int(rng.choice([1200, 1360, 1460]))
        self.window = int(rng.choice([32768, 64240, 65535]))
        self.scale = int(rng.choice([4, 6, 7]))

    def tick(self, t):
        return (self.ts_base + int(t * 1000)) & MASK


class Hosts(dict):
    def __init__(self, seed):
        super().__init__()
        self.rng = np.random.default_rng(seed)

    def __missing__(self, ip):
        self[ip] = Host(self.rng, ip)
        return self[ip]


def frame(src, dst, transport, t, payload=b"", *, base_time):
    packet = Ether(src=src.mac, dst=dst.mac) / IP(
        src=src.ip, dst=dst.ip, ttl=src.ttl, flags="DF") / transport
    if payload:
        packet /= Raw(load=payload)
    packet.time = base_time + Decimal(f"{t:.6f}")
    return packet


class TCPFlow:
    """Track unwrapped byte positions internally; serialize 32-bit TCP fields."""

    def __init__(self, rng, hosts, src, dst, sport, dport, rtt_median, config):
        self.rng = rng
        self.config = config
        self.hosts = (hosts[src], hosts[dst])
        self.ports = (int(sport), int(dport))
        self.rtt = skewed(rng, rtt_median, low=0.0003, high=0.25)
        self.nxt = [int(x) for x in rng.integers(0, 2**32, size=2)]
        self.received = self.nxt.copy()
        self.pending = [[], []]
        self.timestamps = all(host.timestamps for host in self.hosts)
        self.packets = []
        self.last = 0.0

    def delay(self, replying_side):
        if replying_side == 1:
            return self.rtt * float(self.rng.uniform(0.93, 1.07)) + 0.00005
        return float(self.rng.uniform(0.00005, 0.0003))

    def options(self, side, t, flags):
        if "R" in flags:
            return []
        options = []
        if "S" in flags:
            options = [("MSS", min(self.hosts[side].mss, self.config.mtu - 40)),
                       ("SAckOK", b""), ("WScale", self.hosts[side].scale)]
        if self.timestamps:
            peer = [p for p in self.packets if p[IP].src == self.hosts[1-side].ip
                    and float(p.time - self.config.base_time) <= t and "R" not in str(p[TCP].flags)]
            echo = max(peer, key=lambda p: p.time) if peer else None
            tsecr = dict(echo[TCP].options).get("Timestamp", (0, 0))[0] if echo else 0
            options += [("NOP", None), ("NOP", None),
                        ("Timestamp", (self.hosts[side].tick(t), tsecr))]
        return options

    def _receive(self, side, seq, length):
        if length:
            self.pending[side].append((seq, seq + length))
        for begin, end in sorted(self.pending[side]):
            if begin <= self.received[side]:
                self.received[side] = max(self.received[side], end)
        self.pending[side] = [(begin, end) for begin, end in self.pending[side]
                              if end > self.received[side]]

    def emit(self, side, t, flags, payload=b"", seq=None, ack=None, advance=True, delivered=True):
        seq = self.nxt[side] if seq is None else seq
        ack = self.received[1-side] if ack is None and "A" in flags else (ack or 0)
        host = self.hosts[side]
        window = host.window if "S" in flags else max(1, host.window >> host.scale)
        transport = TCP(sport=self.ports[side], dport=self.ports[1-side], flags=flags,
                        seq=seq & MASK, ack=ack & MASK, window=0 if "R" in flags else window,
                        options=self.options(side, t, flags))
        packet = frame(host, self.hosts[1-side], transport, t, payload, base_time=self.config.base_time)
        self.packets.append(packet)
        consumed = len(payload) + int("S" in flags) + int("F" in flags)
        if advance and seq == self.nxt[side]:
            self.nxt[side] += consumed
        if delivered:
            self._receive(side, seq, consumed)
        self.last = max(self.last, t)

    def open(self, t, outcome="connected"):
        original = self.nxt[0]
        lost = outcome == "connected" and self.rng.random() < self.config.impairments["syn_loss_probability"]
        self.emit(0, t, "S", delivered=not lost and outcome != "unanswered")
        if lost or outcome == "unanswered":
            for timeout in ([1.0] if lost else [1.0, 3.0]):
                t += timeout * float(self.rng.uniform(0.98, 1.02))
                self.emit(0, t, "S", seq=original, advance=False, delivered=lost)
        if outcome == "unanswered":
            return
        t += self.delay(1)
        if outcome == "refused":
            self.emit(1, t, "RA", seq=0, advance=False)
            return
        self.emit(1, t, "SA")
        self.emit(0, t + self.delay(0), "A")

    def transfer(self, side, t, payload, piggyback=False):
        # Account for the actual padded options, IP header and peer's advertised MSS.
        header = len(bytes(IP() / TCP(options=self.options(side, t, "PA"))))
        limit = min(self.hosts[1-side].mss, self.config.mtu - header)
        chunks = [payload[i:i+limit] for i in range(0, len(payload), limit)]
        loss = side == 0 and bool(chunks) and self.rng.random() < self.config.impairments["data_loss_probability"]
        lost_segment = None
        offset = 0
        while offset < len(chunks):
            window = chunks[offset:offset + int(self.rng.integers(2, 6))]
            segments = []
            for body in window:
                segments.append((self.nxt[side], body))
                self.nxt[side] += len(body)
            times = t + np.cumsum(self.rng.uniform(0.00001, 0.00008, size=len(window)))
            if side == 1 and len(window) > 1 and self.rng.random() < self.config.impairments["reorder_probability"]:
                times[0], times[1] = times[1], times[0]
            arrivals = sorted(zip(times.tolist(), segments), key=lambda item: item[0])
            acknowledgments = []
            for index, (when, (seq, body)) in enumerate(arrivals):
                dropped = loss
                self.emit(side, when, "PA", body, seq=seq, advance=False, delivered=not dropped)
                if dropped:
                    lost_segment = (seq, body)
                    loss = False
                expected = self.received[side]
                gap = expected < seq + len(body) and not dropped
                final = offset + len(window) == len(chunks) and index == len(arrivals)-1
                if gap or (index+1) % 2 == 0 or index == len(arrivals)-1:
                    if not (final and piggyback and lost_segment is None):
                        delayed = skewed(self.rng, 0.04, 0.1, 0.025, 0.05) if len(window) % 2 and not gap else 0
                        acknowledgments.append((when + self.delay(1-side) + delayed, expected))
            ack_clock = 0.0
            for when, expected in acknowledgments:
                ack_clock = max(when, ack_clock + 0.00001)
                self.emit(1-side, ack_clock, "A", ack=expected)
            if lost_segment is not None:
                seq, body = lost_segment
                retry = self.last + max(0.2, self.rtt * 3)
                self.emit(side, retry, "PA", body, seq=seq, advance=False)
                self.emit(1-side, retry + self.delay(1-side), "A")
                lost_segment = None
            t = self.last + self.rng.uniform(0.00001, 0.0002)
            offset += len(window)

    def close(self, t):
        t += skewed(self.rng, 0.025, high=0.5)
        side = int(self.rng.random() < 0.3)
        peer = 1-side
        if self.rng.random() < self.config.impairments["reset_probability"]:
            self.emit(side, t, "RA")
            return "reset"
        self.emit(side, t, "FA")
        t += self.delay(peer)
        if self.rng.random() < 0.5:
            self.emit(peer, t, "FA")
        else:
            self.emit(peer, t, "A")
            t += skewed(self.rng, 0.002, high=0.02)
            self.emit(peer, t, "FA")
        self.emit(side, t + self.delay(side), "A")
        return "graceful_close"


def application_payloads(rng, behavior, http):
    medians = {"small_exchange": (140, 700), "upload": (10000, 180),
               "download": (180, 10000), "periodic": (100, 300),
               "idle": (180, 1500), "burst": (2500, 8000)}
    req, rsp = [int(skewed(rng, median, 0.9, 20, 20000)) for median in medians[behavior]]
    if not http:
        return rng.bytes(req), rng.bytes(rsp)
    request_body = b"x" * req if behavior == "upload" else b""
    method = "POST" if request_body else "GET"
    request = http_request(method, f"/api/items/{int(rng.integers(0, 1000000))}", request_body)
    body = rng.integers(97, 123, size=rsp, dtype=np.uint8).tobytes()
    return request, http_response(200, body)


def tcp_conversation(flow, start, burst=False):
    rng = flow.rng
    behavior = str(rng.choice(["small_exchange", "upload", "download", "periodic", "idle", "failed", "burst"],
                             p=[0.10, 0.15, 0.20, 0.08, 0.07, 0.05, 0.35] if burst
                             else [0.30, 0.15, 0.15, 0.12, 0.10, 0.10, 0.08]))
    outcome = str(rng.choice(["refused", "unanswered"])) if behavior == "failed" else "connected"
    flow.open(start, outcome)
    http = flow.ports[1] in (80, 8000, 8080) and rng.random() < 0.65
    if outcome == "connected":
        cycles = int(rng.integers(2, 5)) if behavior in ("periodic", "idle", "burst") else 1
        for _ in range(cycles):
            request, response = application_payloads(rng, behavior, http)
            t = flow.last + skewed(rng, 0.001, high=0.05)
            flow.transfer(0, t, request, piggyback=True)
            t = flow.last + flow.delay(1) + skewed(rng, 0.003, high=0.1)
            flow.transfer(1, t, response)
            if behavior in ("periodic", "idle"):
                t = flow.last + skewed(rng, 1.0 if behavior == "periodic" else 3.0, high=8.0)
                if behavior == "idle":
                    flow.emit(0, t, "A", seq=flow.nxt[0]-1, advance=False)
                    flow.emit(1, t + flow.delay(1), "A")
                else:
                    flow.last = t
        outcome = flow.close(flow.last)
    return behavior, outcome


def udp_packets(rng, hosts, src, dst, sport, dport, start, fast=False, rtt_median=0.012, *, config, behavior=None):
    behavior = behavior or ("burst" if fast else str(rng.choice(["dns", "exchange", "telemetry", "upload"])))
    # Port 53 must carry DNS messages, including ordinary UDP exchanges.
    if dport == 53 and not fast:
        behavior = "dns"
    dport = 53 if behavior == "dns" else dport
    count = int(rng.integers(8, 40) if fast else rng.integers(1, 6))
    if behavior == "dns":
        count = int(rng.integers(6, 13))
    payload_scale = skewed(rng, 500 if fast or behavior == "upload" else 100, high=1400)
    gap = skewed(rng, 0.001 if fast else (0.5 if behavior == "telemetry" else 0.04), high=2.0)
    rtt = skewed(rng, rtt_median, low=0.0003, high=0.25)
    packets, t = [], start
    # Client-to-resolver view: repeated queries may hit a simulated resolver cache.
    names = [f"item{int(rng.integers(10000))}.example.test", "missing.example.test"]
    cache = {}
    for index in range(count):
        dns = behavior == "dns" or (fast and dport == 53)
        if dns:
            name = names[index % 2] if index < 4 else str(rng.choice(names))
            query = DNS(id=int(rng.integers(0, 65536)), rd=1, qd=DNSQR(qname=name))
            body = bytes(query)
        else:
            body = rng.bytes(int(skewed(rng, payload_scale, 0.8, 20, config.mtu-28)))
        packets.append(frame(hosts[src], hosts[dst], UDP(sport=sport, dport=dport), t, body, base_time=config.base_time))
        reply = not fast and behavior != "upload" and rng.random() < 0.93
        if dns and not fast and (not reply or rng.random() < 0.12):
            # Lose the first response, then retry the identical question/transaction.
            t += skewed(rng, 1.0, 0.15, 0.5, 2.0)
            packets.append(frame(hosts[src], hosts[dst], UDP(sport=sport, dport=dport), t, body, base_time=config.base_time))
            reply = True
        if reply:
            cached = dns and cache.get(name, 0) > t
            response_t = t + rtt * rng.uniform(0.93, 1.07) + skewed(rng, 0.0001 if cached else 0.002, high=0.05)
            if dns:
                missing = name == "missing.example.test"
                if not cached:
                    cache[name] = t + 60
                answer = DNS(id=query.id, qr=1, rd=1, ra=1, qd=query.qd,
                             rcode=3 if missing else 0,
                             an=None if missing else DNSRR(rrname=query.qd.qname, ttl=max(1, int(cache[name] - t)), rdata=dst))
                response = bytes(answer)
            else:
                response = rng.bytes(int(skewed(rng, payload_scale * 1.5, 0.8, 20, config.mtu-28)))
            packets.append(frame(hosts[dst], hosts[src], UDP(sport=dport, dport=sport), response_t, response, base_time=config.base_time))
            if dns:
                t = response_t
        t += max(0.00001, float(rng.exponential(gap)))
    return packets, behavior


def tcp_probe(flow, start, outcome, *, reset=True):
    """A SYN probe with an open, closed, or silent simulated destination."""
    flow.emit(0, start, "S")
    reply_t = start + flow.delay(1)
    if outcome == "open":
        flow.emit(1, reply_t, "SA")
        if reset:
            flow.emit(0, reply_t + flow.delay(0), "RA")
    elif outcome == "closed":
        flow.emit(1, reply_t, "RA", seq=0, advance=False)


def http_request(method, path, body=b"", headers=None):
    fields = {"Host": "svc.local", "Content-Length": str(len(body)), **(headers or {})}
    head = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{key}: {value}\r\n" for key, value in fields.items())
    return head.encode() + b"\r\n" + body


def http_response(status, body=b"lab response", *, content_type="text/plain"):
    reasons = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 403: "Forbidden",
               408: "Request Timeout", 429: "Too Many Requests"}
    return (f"HTTP/1.1 {status} {reasons[status]}\r\nContent-Length: {len(body)}\r\n"
            f"Content-Type: {content_type}\r\n\r\n").encode() + body


def tcp_session(flow, start, exchanges, *, chunk_gap=0.0, response_delay=0.003):
    """Reuse the same TCP state for complete, repeated, and slowly sent requests."""
    flow.open(start)
    for request, response, pause in exchanges:
        t = flow.last + skewed(flow.rng, 0.001, high=0.03)
        width = int(flow.rng.integers(16, 65)) if chunk_gap else len(request)
        for offset in range(0, len(request), width):
            final = offset + width >= len(request)
            flow.transfer(0, t, request[offset:offset+width], piggyback=final)
            t = flow.last + chunk_gap * float(flow.rng.uniform(0.85, 1.15))
        t = flow.last + flow.delay(1) + skewed(flow.rng, response_delay, high=8.0)
        flow.transfer(1, t, response)
        flow.last += pause
    return flow.close(flow.last)


def file_exchanges(rng, config, *, uploads_only=False, periodic=False):
    """Small files and larger segmented transfers, sharing the same HTTP builders."""
    low, high = config.transfer_bytes
    size = int(round(np.exp(rng.uniform(np.log(low), np.log(high)))))
    upload = uploads_only or rng.random() < 0.5
    count = int(rng.integers(2, 5)) if periodic else 1
    exchanges = []
    for index in range(count):
        body = rng.bytes(size // count + int(index < size % count))
        path = f"/files/lab-{int(rng.integers(10000))}.bin"
        request = http_request("POST" if upload else "GET", path, body if upload else b"",
                               {"Content-Type": "application/octet-stream"})
        response = http_response(200, b"stored" if upload else body,
                                 content_type="text/plain" if upload else "application/octet-stream")
        pause = skewed(rng, 2.0, high=10.0) if periodic else 0
        exchanges.append((request, response, pause))
    return exchanges


def long_session(flow, start):
    """Minutes-long connection with application exchanges and idle keepalive probes."""
    rng = flow.rng
    end = start + float(rng.uniform(*flow.config.long_session_seconds))
    flow.open(start)
    while flow.last < end:
        t = min(end, flow.last + float(rng.uniform(5.0, 20.0)))
        if rng.random() < 0.35:
            flow.emit(0, t, "A", seq=flow.nxt[0] - 1, advance=False)
            flow.emit(1, t + flow.delay(1), "A")
        else:
            flow.transfer(0, t, http_request("GET", "/health"), piggyback=True)
            flow.transfer(1, flow.last + flow.delay(1), http_response(200, b"healthy"))
    return flow.close(flow.last)


def application_session(flow, start, family, attack, variant):
    """Plaintext HTTP fixtures; status codes are simulated, never evidence of compromise."""
    rng = flow.rng
    slow = family == "http_abuse" and variant == "slow_headers"
    cycles = 1 if slow else int(rng.integers(2, 7) if attack else rng.integers(1, 5))
    exchanges = []
    for _ in range(cycles):
        status = 200
        if family == "credential_attempts":
            body = urlencode({"username": f"lab-user-{int(rng.integers(1, 50))}",
                              "password": f"dummy-{int(rng.integers(1000, 9999))}"}).encode()
            request = http_request("POST", "/login", body, {"Content-Type": "application/x-www-form-urlencoded"})
            status = 401 if attack or rng.random() < 0.25 else 200
        elif family == "web_attempts":
            inputs = ["' OR '1'='1", "<script>lab_fixture()</script>"] if attack else ["O'Reilly", "2 < 3", "ordinary search"]
            query = str(rng.choice(inputs))
            request = http_request("GET", "/search?" + urlencode({"q": query}))
            status = int(rng.choice([200, 400, 403] if attack else [200, 200, 400]))
        elif family == "protocol_fuzzing":
            if attack:
                request = str(rng.choice([
                    "GE T / HTTP/1.1\r\nHost: svc.local\r\n\r\n",
                    "GET / HTTP/1.1\r\nHeaderWithoutColon\r\n\r\n",
                    "POST / HTTP/1.1\r\nContent-Length: invalid\r\n\r\n",
                ])).encode()
                status = 400
            else:
                request = http_request("OPTIONS", "/", headers={"X-Lab": "x" * int(rng.integers(20, 1200))})
                status = int(rng.choice([200, 400]))
        else:
            request = http_request("GET", f"/api/items/{int(rng.integers(1000000))}")
            if slow and rng.random() < (0.5 if attack else 0.15):
                request = request[:-4]  # partial headers; construct a timeout response
                status = 408
            elif attack and rng.random() < 0.25:
                status = 429
        pause = skewed(rng, 0.08 if attack else 0.3, high=3.0)
        if variant == "spaced":
            pause += skewed(rng, 1.0, high=4.0)
        response = http_response(status, rng.bytes(int(rng.integers(40, 800))))
        exchanges.append((request, response, pause))
    tcp_session(flow, start, exchanges, chunk_gap=float(rng.uniform(0.1, 0.8)) if slow else 0,
                response_delay=1.0 if slow else 0.003)
    return family, "simulated_http_" + str(status)


def extended_conversation(flow, start, family, attack, variant, stage=None, *, response_probability=1.0):
    """Run one TCP scenario using the shared flow and application builders."""
    rng = flow.rng
    behavior = stage if family == "multi_stage" else family
    if family in ("normal_tcp", "benign_burst"):
        return tcp_conversation(flow, start, burst=family == "benign_burst")
    if family == "benign_long_lived":
        return "long_lived", long_session(flow, start)
    if family == "benign_transfer":
        variant = "periodic_chunks" if rng.random() < 0.5 else "sustained"
        behavior = "periodic_file_transfer" if variant == "periodic_chunks" else "file_transfer"
    if family == "benign_service_restart" and stage != "unavailable":
        return "service_restart", tcp_session(flow, start, [(http_request("GET", "/health"), http_response(200, b"healthy"), 0)])
    if family == "benign_service_restart" or (behavior == "connection_churn" and not attack and rng.random() < 0.3):
        outcome = str(rng.choice(["refused", "unanswered"]))
        flow.open(start, outcome)
        return "service_restart" if family == "benign_service_restart" else behavior, outcome
    if family == "syn_burst":
        answered = rng.random() < response_probability
        tcp_probe(flow, start, "open" if answered else "filtered", reset=False)
        return "incomplete_connection", "half_open" if answered else "unanswered"
    if behavior in ("host_discovery", "discovery", "port_scan"):
        probabilities = [0.25, 0.5, 0.25] if behavior == "port_scan" else [0.35, 0.4, 0.25]
        outcome = str(rng.choice(["open", "closed", "filtered"], p=probabilities))
        tcp_probe(flow, start, outcome)
        return "scan_probe" if behavior == "port_scan" else behavior, outcome
    if behavior in ("http_abuse", "credential_attempts", "web_attempts", "protocol_fuzzing", "authentication"):
        app = "credential_attempts" if behavior == "authentication" else behavior
        return application_session(flow, start, app, attack, variant)
    if family == "benign_transfer" or behavior in ("exfiltration", "transfer"):
        exchanges = file_exchanges(rng, flow.config, uploads_only=family != "benign_transfer", periodic=variant == "periodic_chunks")
    elif behavior == "beaconing":
        exchanges = [(rng.bytes(int(rng.integers(20, 201))), rng.bytes(int(rng.integers(20, 401))), 0)]
    else:  # connection churn or the connection stage of an administrative sequence
        exchanges = [(rng.bytes(int(rng.integers(10, 81))), rng.bytes(int(rng.integers(20, 201))), 0)]
    return behavior, tcp_session(flow, start, exchanges)


def finalize_packets(packets, hosts, noise, config, *, preserve_ids=False):
    """Apply capture loss without corrupting fragment IDs or assuming TCP/IP."""
    if len(packets) > config.packet_limit:
        raise ValueError(f"Capture has {len(packets)} packets; lower config.flows_per_capture or raise config.packet_limit.")
    packets.sort(key=lambda packet: packet.time)
    kept = []
    fragment_ids = {}
    for packet in packets:
        if IP in packet:
            ip = packet[IP]
            host = hosts[ip.src]
            fragmented = bool(ip.frag or int(ip.flags) & 1)
            if fragmented:
                key = (ip.src, ip.dst, ip.proto, ip.id)
                if key not in fragment_ids:
                    fragment_ids[key] = host.ipid
                    host.ipid = (host.ipid + 1) & 0xFFFF
                ip.id = fragment_ids[key]
            elif not preserve_ids:
                ip.id = host.ipid
                host.ipid = (host.ipid + 1) & 0xFFFF
        # Materialize once: validate the same wire bytes that extraction reads.
        # Keeping the parsed packet avoids serializing all layers a second time.
        observed_time = packet.time
        packet = packet.__class__(bytes(packet), stop_dissection_after=(TCP, UDP, ICMP, ARP))
        packet.time = observed_time
        if IP in packet and int(packet[IP].len) > config.mtu:
            raise ValueError("A generated IPv4 packet exceeds config.mtu.")
        # Keep complete fragment groups and ARP/ICMP diagnostic evidence. Loss of
        # ordinary data packets still represents loss at the capture interface.
        eligible = IP in packet and not (packet[IP].frag or int(packet[IP].flags) & 1) and (
            UDP in packet or (TCP in packet and not (int(packet[TCP].flags) & (1 | 2 | 4))))
        if not eligible or noise.random() >= config.impairments["capture_loss_rate"]:
            kept.append(packet)
    if not kept:
        raise ValueError("Capture loss removed every packet; reduce capture_loss_rate.")
    return kept, len(packets) - len(kept)


def json_line(value):
    return json.dumps(value, separators=(",", ":")).encode() + b"\n"


def mining_exchanges(rng):
    """XMRig-style Stratum JSON-RPC shapes; blobs/hashes are inert dummy bytes.

    Field/state reference: github.com/xmrig/xmrig-proxy/blob/master/doc/STRATUM.md
    This fixture accepts dummy shares without computing or validating any work.
    """
    session = f"lab-session-{int(rng.integers(1, 2**31))}"

    def new_job():
        return {"blob": rng.bytes(76).hex(), "job_id": f"lab-job-{int(rng.integers(1, 2**31))}",
                "target": "b88d0600"}

    job = new_job()
    exchanges = [(json_line({"id": 1, "jsonrpc": "2.0", "method": "login", "params":
                             {"login": "offline-lab-worker", "pass": "dummy", "agent": "lab-fixture/1"}}),
                  json_line({"id": 1, "jsonrpc": "2.0", "error": None, "result":
                             {"id": session, "job": job, "status": "OK"}}), float(rng.uniform(2, 8)))]
    for request_id in range(2, int(rng.integers(4, 7))):
        request = json_line({"id": request_id, "jsonrpc": "2.0", "method": "submit", "params":
                             {"id": session, "job_id": job["job_id"], "nonce": rng.bytes(4).hex(),
                              "result": rng.bytes(32).hex()}})
        job = new_job()
        response = json_line({"id": request_id, "jsonrpc": "2.0", "error": None,
                              "result": {"status": "OK"}}) + json_line({"jsonrpc": "2.0", "method": "job", "params": job})
        exchanges.append((request, response, float(rng.uniform(2, 8))))
    return exchanges


def smtp_session(flow, start, *, recipients=None):
    """Native SMTP greeting, command/reply sequence and dot-terminated DATA."""
    flow.open(start)
    flow.transfer(1, flow.last + flow.delay(1), b"220 mail.example.test ESMTP lab\r\n")
    exchanges = [(b"EHLO client.example.test\r\n", b"250-mail.example.test\r\n250 SIZE 1048576\r\n"),
                 (b"MAIL FROM:<sender@example.test>\r\n", b"250 2.1.0 Sender OK\r\n")]
    # Broad overlap: recipient count alone does not prove unsolicited mail.
    recipient_count = int(flow.rng.integers(2, 9)) if recipients is None else recipients
    for index in range(recipient_count):
        exchanges.append((f"RCPT TO:<user{index}@example.test>\r\n".encode(), b"250 2.1.5 Recipient OK\r\n"))
    exchanges += [(b"DATA\r\n", b"354 End data with <CRLF>.<CRLF>\r\n"),
                  (b"From: sender@example.test\r\nTo: list@example.test\r\nSubject: Offline fixture\r\n"
                   b"\r\nInert lab message.\r\n.\r\n", b"250 2.0.0 Message queued\r\n"),
                  (b"QUIT\r\n", b"221 2.0.0 Bye\r\n")]
    for request, response in exchanges:
        flow.transfer(0, flow.last + 0.002, request, piggyback=True)
        flow.transfer(1, flow.last + flow.delay(1), response)
    return flow.close(flow.last)


def auth_exchanges(rng, attack, *, xmlrpc=False):
    """Overlapping login retry counts and outcomes; all credentials are dummy."""
    exchanges = []
    for attempt in range(int(rng.integers(3, 9) if attack else rng.integers(1, 7))):
        success = rng.random() < (0.08 if attack else 0.65)
        username = f"lab-user-{int(rng.integers(1, 9))}"
        password = f"dummy-password-{attempt}-{int(rng.integers(1000))}"
        if xmlrpc:
            body = xmlrpc_dumps((username, password), methodname="wp.getUsersBlogs").encode()
            result = ([{"isAdmin": False, "url": "http://svc.local/", "blogid": "1",
                        "blogName": "Offline lab", "xmlrpc": "http://svc.local/xmlrpc.php"}],)
            response = xmlrpc_dumps(result if success else Fault(403, "Incorrect username or password."),
                                    methodresponse=True).encode()
            request = http_request("POST", "/xmlrpc.php", body, {"Content-Type": "text/xml"})
            response = http_response(200, response, content_type="text/xml")
        else:
            body = urlencode({"log": username, "pwd": password, "wp-submit": "Log In"}).encode()
            request = http_request("POST", "/wp-login.php", body, {"Content-Type": "application/x-www-form-urlencoded"})
            response = http_response(200 if success else 401, b"session issued" if success else b"retry login")
        exchanges.append((request, response, float(rng.uniform(0.01, 0.3))))
    return exchanges


def generate_litnet_capture(scenario, start, config, rng, noise, hosts, sources, destinations, network, details):
    """Experimental packet patterns; no exploitation or real service execution."""
    family = SCENARIO_FAMILIES[scenario]
    attack = bool(SCENARIOS[scenario][0])
    # Choose the whole endpoint/schedule plan before label-dependent draws.
    # Unique directed host pairs preserve separate grouped fragment flows.
    pairs = rng.choice(len(sources) * len(destinations), config.flows_per_capture, replace=False)
    sports = rng.choice(np.arange(32768, 61000), config.flows_per_capture, replace=False)
    starts = float(start) + np.cumsum(rng.uniform(0.01, 0.3, config.flows_per_capture))
    ports = rng.choice([445, 139], config.flows_per_capture, p=[0.8, 0.2])
    udp_port = int(rng.choice([8000, 9000]))
    flow_rngs = [np.random.default_rng(int(value)) for value in rng.integers(0, 2**32, config.flows_per_capture)]
    packets, annotations = [], []
    for index, (pair, sport, when, frng) in enumerate(zip(pairs, sports, starts, flow_rngs)):
        src, dst = sources[int(pair) // len(destinations)], destinations[int(pair) % len(destinations)]
        src_port, dst_port, protocol = int(sport), 81, "TCP"
        if family == "fragmented_udp":
            protocol, src_port, dst_port = "UDP", 0, 0
            # Several complete, nonoverlapping datagrams per conversation.
            # Transfer and flood controls intentionally overlap in volume/rate.
            count = int(frng.integers(8, 25) if attack else frng.integers(4, 19))
            gap = float(frng.uniform(0.001, 0.025) if attack else frng.uniform(0.003, 0.04))
            part = []
            for datagram_index in range(count):
                body = frng.bytes(int(frng.integers(config.mtu, 2 * config.mtu)))
                datagram = IP(src=src, dst=dst, id=datagram_index + 1) / UDP(sport=int(sport), dport=udp_port) / Raw(body)
                # Serialize first so the UDP length/checksum cover the complete payload.
                datagram = IP(bytes(datagram))
                for offset, piece in enumerate(fragment(datagram, fragsize=((config.mtu - 20) // 8) * 8)):
                    packet = Ether(src=hosts[src].mac, dst=hosts[dst].mac) / piece
                    packet.time = config.base_time + Decimal(f"{when + datagram_index * gap + offset * 0.0001:.6f}")
                    part.append(packet)
        else:
            dst_port = 25 if family == "smtp_connections" else int(ports[index]) if family == "windows_service_scan" else 81
            flow = TCPFlow(frng, hosts, src, dst, src_port, dst_port, config.network_profiles[network], config)
            if family == "smtp_connections" and frng.random() < (0.8 if attack else 0.6):
                # Proper SMTP fixtures with overlapping list sizes. These model
                # connection/session patterns, not proof of unsolicited mail.
                recipients = int(frng.choice([1, 2, 4, 6], p=[0.1, 0.2, 0.4, 0.3]
                                             if attack else [0.4, 0.3, 0.2, 0.1]))
                smtp_session(flow, float(when), recipients=recipients)
            else:
                # Repeated SYNs retain the original sequence in one connection.
                # Both labels include retries and failed service connections;
                # their mixtures differ in observable per-flow count/duration.
                windows = family == "windows_service_scan"
                counts = [1, 5, 10, 15] if windows else [1, 2, 3, 4]
                probabilities = ([0.1, 0.55, 0.25, 0.1] if attack else [0.35, 0.45, 0.15, 0.05]) if windows else (
                    [0.1, 0.6, 0.2, 0.1] if attack else [0.5, 0.3, 0.15, 0.05])
                count = int(frng.choice(counts, p=probabilities))
                gap = float(frng.choice([0.0, 0.02, 0.1, 0.2], p=[0.4, 0.3, 0.2, 0.1]
                                        if attack else [0.2, 0.3, 0.3, 0.2]))
                initial_seq = flow.nxt[0]
                flow.timestamps = False
                for retry in range(count):
                    flow.emit(0, float(when) + retry * gap, "S", seq=initial_seq, advance=retry == 0,
                              delivered=False)
                    if not windows:
                        # Bare SYNs match the 40-byte IPv4 probes in the local
                        # port81 reference; port445/139 retains MSS/SACK/scale.
                        flow.packets[-1][TCP].options = []
                if frng.random() < 0.55:
                    flow.emit(1, flow.last + flow.delay(1), "RA", seq=0,
                              ack=(initial_seq + 1) & MASK, advance=False)
            part = flow.packets
        annotations.append({"protocol": protocol, "src_ip": src, "dst_ip": dst,
                            "src_port": src_port, "dst_port": dst_port,
                            "label": int(attack), "attack_category": SCENARIOS[scenario][1],
                            "attack_family": SCENARIO_INFO[scenario]["attack_family"],
                            "attack_technique": _TECHNIQUES[family], "stage": family,
                            "start": float(min(packet.time for packet in part)),
                            "end": float(max(packet.time for packet in part))})
        packets.extend(part)
    kept, dropped = finalize_packets(packets, hosts, noise, config)
    details.update(SCENARIO_INFO[scenario])
    if family == "fragmented_udp":
        details.update(wire_udp_destination_port=udp_port,
                       fragment_port_convention="LITNET grouped fragment rows export ports zero; wire UDP ports are nonzero")
    details.update(family=family, variant="experimental_packet_pattern", measurement_profile="litnet",
                   capture_dropped_packets=dropped, flow_annotations=annotations,
                   stage_counts={family: config.flows_per_capture}, behavior_counts={family: config.flows_per_capture},
                   outcome_counts={"offline_fixture_constructed": config.flows_per_capture})
    return kept, details


def generate_targeted_capture(scenario, start, config, rng, noise, hosts, sources, destinations, network, details):
    """Bounded offline protocol fixtures and explicitly labelled network proxies."""
    family = SCENARIO_FAMILIES[scenario]
    if family in {"fragmented_udp", "reaper_scan", "windows_service_scan", "smtp_connections"}:
        return generate_litnet_capture(scenario, start, config, rng, noise, hosts,
                                      sources, destinations, network, details)
    attack = bool(SCENARIOS[scenario][0])
    if family in {"lateral_access", "worm_proxy"} and config.flows_per_capture < 7:
        raise ValueError("Lateral/propagation proxies require at least seven conversations for two host stages and a benign control.")
    if family in {"arp_interception", "ransomware_proxy"} and config.flows_per_capture < 2:
        raise ValueError("ARP/file-service proxies require at least two conversations including a benign control.")
    packets, annotations, stages = [], [], Counter()
    rtt = config.network_profiles[network]
    actor, target = str(rng.choice(sources)), str(rng.choice(destinations))
    relay = str(rng.choice([ip for ip in sources if ip != actor]))
    if family == "arp_interception":
        # ARP neighbors share a broadcast domain. Other scenario destinations
        # retain the independent server subnet used by the original generator.
        target = str(rng.choice([ip for ip in sources if ip not in {actor, relay}]))
    t = float(start)
    sport_pool = rng.choice(np.arange(32768, 61000), size=config.flows_per_capture, replace=False)
    # Identical endpoint, port and schedule distributions for each pair.
    service = int(rng.choice([80, 8000, 8080]))
    next_target = target
    token = None
    for index, sport in enumerate(sport_pool):
        src, dst = actor, target
        stage, label = family, int(attack)
        background = family in {"lateral_access", "worm_proxy", "ransomware_proxy", "arp_interception"} and index == len(sport_pool) - 1
        if background:
            src, dst, stage, label = str(rng.choice(sources)), str(rng.choice(destinations)), "background_http", 0
        elif family in {"lateral_access", "worm_proxy"}:
            stage = ("discovery", "authentication", "access" if family == "lateral_access" else "artifact_transfer")[index % 3]
            dst = next_target
        elif family not in {"arp_interception", "ransomware_proxy", "land_pattern"}:
            src, dst = str(rng.choice(sources)), str(rng.choice(destinations))

        protocol, src_port, dst_port = "TCP", int(sport), service
        part = []
        if background:
            flow = TCPFlow(rng, hosts, src, dst, src_port, dst_port, rtt, config)
            tcp_session(flow, t, [(http_request("GET", "/health"), http_response(200, b"healthy"), 0)])
            part = flow.packets
            if family == "arp_interception":
                for packet in part:
                    sender = hosts[packet[IP].src]
                    packet[IP].id = sender.ipid
                    sender.ipid = (sender.ipid + 1) & 0xFFFF
        elif family == "arp_interception":
            protocol, src_port, dst_port = "ARP", None, None
            victim, gateway, intermediary = hosts[actor], hosts[target], hosts[relay]
            # Both paths announce an alternate binding. The attack additionally
            # conflicts with the live owner; legitimate failover withdraws it.
            for owner_ip, recipient in ((gateway, victim), (victim, gateway)):
                for offset, owner_mac in ((0.0, owner_ip.mac), (0.015, intermediary.mac)):
                    arp = Ether(src=owner_mac, dst=recipient.mac) / ARP(
                        op=2, hwsrc=owner_mac, psrc=owner_ip.ip, hwdst=recipient.mac, pdst=recipient.ip)
                    arp.time = config.base_time + Decimal(f"{t + offset:.6f}")
                    part.append(arp)
                if attack:
                    conflict = part[-2].copy()
                    conflict.time = config.base_time + Decimal(f"{t + 0.03:.6f}")
                    part.append(conflict)
            src, dst = gateway.ip, victim.ip
            flow = TCPFlow(rng, hosts, victim.ip, gateway.ip, int(sport), service, rtt, config)
            tcp_session(flow, t + 0.04, [(http_request("GET", "/health"), http_response(200, b"healthy"), 0)])
            # Capture sees ingress and egress at the forwarding bridge. TCP/IP
            # bytes are retained; only link addresses and capture time change.
            for original in flow.packets:
                sender = hosts[original[IP].src]
                original[IP].id = sender.ipid
                sender.ipid = (sender.ipid + 1) & 0xFFFF
                ingress, egress = original.copy(), original.copy()
                forward = original[IP].src == victim.ip
                ingress[Ether].dst = intermediary.mac
                egress[Ether].src = intermediary.mac
                if forward:
                    egress[Ether].dst = gateway.mac
                egress.time += Decimal("0.000050")
                if not forward:
                    ingress[Ether].src = gateway.mac
                    egress[Ether].dst = victim.mac
                part.extend((ingress, egress))
            annotations.append({"protocol": "TCP", "src_ip": victim.ip, "dst_ip": gateway.ip,
                                "src_port": int(sport), "dst_port": service, "label": int(attack),
                                "attack_category": SCENARIOS[scenario][1],
                                "attack_family": SCENARIO_INFO[scenario]["attack_family"],
                                "attack_technique": _TECHNIQUES[family], "stage": "frame_relay"})
        elif family == "icmp_flood":
            protocol, src_port, dst_port = "ICMP", None, None
            identifier = int(rng.integers(1, 65536))
            count = int(rng.integers(24, 65) if attack else rng.integers(4, 33))
            gap = float(rng.uniform(0.0005, 0.025) if attack else rng.uniform(0.002, 0.08))
            for seq in range(count):
                body = rng.bytes(int(rng.integers(24, min(config.mtu - 28, 256))))
                when = t + seq * gap
                part.append(frame(hosts[src], hosts[dst], ICMP(type=8, id=identifier, seq=seq), when, body, base_time=config.base_time))
                if rng.random() < 0.85:
                    part.append(frame(hosts[dst], hosts[src], ICMP(type=0, id=identifier, seq=seq), when + rtt, body, base_time=config.base_time))
        elif family == "land_pattern":
            # Diagnostic packet fixture, never transmitted. A same-host control
            # is inherently overlapping; this pair is excluded from training.
            src = dst = actor
            src_port = dst_port = int(sport)
            flow = TCPFlow(rng, hosts, src, dst, src_port, dst_port, rtt, config)
            flow.emit(0, t, "S")
            if not attack:
                flow.emit(1, t + rtt, "RA", seq=0, advance=False)
            part = flow.packets
        elif family == "fragment_overlap":
            protocol, dst_port = "ipv4_fragment", int(rng.choice(UDP_PORTS))
            body = rng.bytes(int(rng.integers(config.mtu, config.mtu * 2)))
            datagram = IP(src=src, dst=dst, id=index + 1) / UDP(sport=src_port, dport=dst_port) / Raw(body)
            pieces = fragment(datagram, fragsize=max(8, ((config.mtu - 20) // 16) * 8))
            for offset, piece in enumerate(pieces):
                packet = Ether(src=hosts[src].mac, dst=hosts[dst].mac) / piece
                packet.time = config.base_time + Decimal(f"{t + offset * 0.0002:.6f}")
                part.append(packet)
                if attack and offset == 0:
                    overlap = piece.copy()
                    overlap.frag = 1
                    overlap.remove_payload()
                    overlap /= Raw(b"conflicting-fragment-fixture".ljust(32, b"x"))
                    overlap.len = overlap.chksum = None
                    packet = Ether(src=hosts[src].mac, dst=hosts[dst].mac) / overlap
                    packet.time = config.base_time + Decimal(f"{t + 0.0001:.6f}")
                    part.append(packet)
            # Transport ports are unavailable on noninitial fragments; export
            # the complete group as fragment evidence rather than invent UDP flows.
            src_port = dst_port = None
        else:
            dst_port = (int(rng.choice([3333, 4444, 8332])) if family == "mining" else
                        25 if family == "smtp_abuse" else int(rng.choice([443, 8443]))
                        if family in {"https_auth", "https_xmlrpc"} else service)
            flow = TCPFlow(rng, hosts, src, dst, src_port, dst_port, rtt, config)
            if family == "mining":
                tcp_session(flow, t, mining_exchanges(rng))
            elif family == "smtp_abuse":
                smtp_session(flow, t)
            elif family in {"xmlrpc_abuse", "https_auth", "https_xmlrpc"}:
                exchanges = auth_exchanges(rng, attack, xmlrpc=family != "https_auth")
                if family == "xmlrpc_abuse":
                    tcp_session(flow, t, exchanges)
                else:
                    from .tls import tls_session
                    details.update(tls_session(flow, t, exchanges))
            elif family in {"lateral_access", "worm_proxy"}:
                if stage == "discovery":
                    tcp_probe(flow, t, "open")
                    token = None
                elif stage == "authentication":
                    token = f"lab-session-{int(rng.integers(1, 2**31))}"
                    tcp_session(flow, t, [(http_request("POST", "/lab/session", b"user=lab&password=dummy"),
                                           http_response(200, token.encode()), 0)])
                else:
                    if token is None:
                        raise ValueError("Access proxy has no completed authentication stage.")
                    body = b"Inert deployment artifact; no executable code.\n" * int(rng.integers(10, 50))
                    tcp_session(flow, t, [(http_request("PUT", "/lab/share/artifact.txt", body,
                                                       {"Cookie": f"session={token}"}), http_response(200, b"stored"), 0)])
                    # A completed transfer enables the next synthetic host to
                    # initiate discovery, making propagation causally ordered.
                    actor = dst
                    choices = [ip for ip in destinations if ip != actor]
                    next_target = str(rng.choice(choices))
                    token = None
            elif family == "ransomware_proxy":
                path = f"/lab/share/document-{index}.txt"
                body = (b"Offline document fixture.\n" * int(rng.integers(20, 100)))
                exchanges = [(http_request("GET", path), http_response(200, body), 0),
                             (http_request("PUT", path, body, {"Content-Type": "application/octet-stream"}),
                              http_response(200, b"stored"), 0),
                             (http_request("MOVE", path, headers={"Destination": f"http://svc.local{path}.processed"}),
                              http_response(200, b"renamed"), 0)]
                tcp_session(flow, t, exchanges)
                stage = "read_write_rename_proxy"
            part = flow.packets

        annotation = {"protocol": protocol, "src_ip": src, "dst_ip": dst,
                      "src_port": src_port, "dst_port": dst_port, "label": label,
                      "attack_category": SCENARIOS[scenario][1] if label else "benign",
                      "attack_family": SCENARIO_INFO[scenario]["attack_family"] if label else "benign",
                      "attack_technique": _TECHNIQUES[family] if not background else "ordinary_http_health",
                      "stage": stage,
                      "start": float(min(packet.time for packet in part)),
                      "end": float(max(packet.time for packet in part))}
        # ARP events share a bidirectional host pair across the capture. One
        # annotation below labels that pair without overlapping time windows.
        if protocol != "ARP":
            annotations.append(annotation)
        packets.extend(part)
        stages[stage] += 1
        t = max(float(packet.time - config.base_time) for packet in part) + skewed(rng, 0.05, high=0.5)
    if family == "arp_interception":
        annotations.append({"protocol": "ARP", "src_ip": actor, "dst_ip": target,
                            "src_port": None, "dst_port": None, "label": int(attack),
                            "attack_category": SCENARIOS[scenario][1],
                            "attack_family": SCENARIO_INFO[scenario]["attack_family"],
                            "attack_technique": _TECHNIQUES[family], "stage": "arp_binding_sequence"})
    kept, dropped = finalize_packets(packets, hosts, noise, config, preserve_ids=family == "arp_interception")
    details.update(SCENARIO_INFO[scenario])
    details.update(family=family, variant="offline_fixture", capture_dropped_packets=dropped,
                   stage_counts=dict(stages), behavior_counts=dict(stages),
                   outcome_counts={"offline_fixture_constructed": config.flows_per_capture},
                   flow_annotations=annotations)
    return kept, details


def generate_capture(scenario, seed, start, config=None):
    """Return timestamped packets and a compact capture summary; never sends traffic."""
    config = config or GenerationConfig()
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    if not 1 <= config.flows_per_capture <= 1000 or config.packet_limit < 1:
        raise ValueError("Use 1-1000 conversations per capture and a positive packet limit.")
    if config.mtu < 576 or any(not 0 <= value <= 1 for value in config.impairments.values()):
        raise ValueError("Use config.mtu >= 576 and impairment probabilities between zero and one.")
    if not isinstance(config.concurrent_clients, int) or not 1 <= config.concurrent_clients <= HOSTS_PER_SUBNET:
        raise ValueError(f"Use 1-{HOSTS_PER_SUBNET} concurrent clients.")
    if not 0 < config.long_session_seconds[0] <= config.long_session_seconds[1]:
        raise ValueError("Long-session bounds must be positive and in increasing order.")
    if (any(not isinstance(value, int) for value in config.transfer_bytes)
            or not 1 <= config.transfer_bytes[0] <= config.transfer_bytes[1]):
        raise ValueError("Transfer byte bounds must be positive integers in increasing order.")
    family = SCENARIO_FAMILIES.get(scenario)
    attack = bool(SCENARIOS[scenario][0])
    if family == "multi_stage" and config.flows_per_capture < 4:
        raise ValueError("Multi-stage captures require at least four conversations.")
    if scenario == "benign_service_restart" and config.flows_per_capture < 3:
        raise ValueError("Service restart captures require at least three connection attempts.")

    capture_seed, host_seed, flow_seed, noise_seed, address_seed = np.random.SeedSequence(seed).spawn(5)
    rng, noise = np.random.default_rng(capture_seed), np.random.default_rng(noise_seed)
    (sources, destinations), subnets = endpoint_pools(address_seed)
    hosts = Hosts(host_seed)
    network = str(rng.choice(list(config.network_profiles)))
    probabilities = [0.5, 0.3, 0.2] if scenario in TARGETED_SCENARIOS or scenario in ("normal_tcp", "normal_udp") or (family and not attack) else [0.05, 0.35, 0.6]
    if config.paired_network_conditions and family in SCENARIO_PAIRS:
        probabilities = [0.5, 0.3, 0.2]
    load = str(rng.choice(list(config.load_profiles), p=probabilities))
    lo, hi = config.load_profiles[load]
    mean_gap = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    details = {"network_profile": network, "load_profile": load,
               "client_subnet": subnets[0], "server_subnet": subnets[1]}
    if scenario in TARGETED_SCENARIOS:
        return generate_targeted_capture(scenario, start, config, rng, noise, hosts,
                                         sources, destinations, network, details)

    flow_seeds = flow_seed.spawn(config.flows_per_capture)
    scan_ports = rng.choice(SCAN_PORTS, size=config.flows_per_capture, replace=False)
    if scenario == "port_scan":
        order = str(rng.choice(["sequential", "shuffled"]))
        speed = str(rng.choice(["fast", "slow"]))
        if order == "sequential":
            scan_ports.sort()
        mean_gap = float(rng.uniform(0.0005, 0.02) if speed == "fast" else rng.uniform(0.15, 1.5))
        details.update(scan_order=order, scan_speed=speed)
    scanner, target = str(rng.choice(sources)), str(rng.choice(destinations))
    senders = rng.choice(sources, size=int(rng.integers(1, min(12, config.flows_per_capture)+1)), replace=False)
    sports = rng.choice(np.arange(32768, 61000), size=config.flows_per_capture, replace=False)
    response_probability = float(rng.uniform(0.25, 0.85))
    if scenario == "syn_burst":
        details["syn_response_probability"] = response_probability

    variant = ""
    stage_counts = Counter()
    if family:
        discovery_hosts = rng.choice(destinations, size=min(config.flows_per_capture, len(destinations)), replace=False)
        service_port = int(rng.choice([80, 8000, 8080]))
        variants = {"http_abuse": ["rapid_requests", "slow_headers"],
                    "credential_attempts": ["rapid", "spaced"],
                    "beaconing": ["periodic", "intermittent"],
                    "exfiltration": ["sustained", "periodic_chunks"]}
        variant = str(rng.choice(variants.get(family, ["varied"])))
        if family == "multi_stage":
            target = str(discovery_hosts[0])
        if family == "beaconing":
            mean_gap = skewed(rng, 2.0, 0.7, 0.2, 8.0)
        elif family == "connection_churn":
            mean_gap = skewed(rng, 0.04 if attack else 0.1, 1.0, 0.001, 1.0)
        elif family == "host_discovery":
            mean_gap = skewed(rng, 0.02 if attack else 0.08, 1.0, 0.001, 1.0)
        elif family == "credential_attempts" and variant == "spaced":
            mean_gap = skewed(rng, 2.0, high=8.0)
        details.update(family=family, variant=variant)

    # Each lane is one client with at most one active conversation. Attack timing
    # and ordered monitoring/administration sequences retain their own schedules.
    bounded_clients = (not attack and family not in ("multi_stage", "host_discovery", "beaconing")
                       and scenario != "benign_service_restart")
    client_ips = rng.choice(sources, size=min(config.concurrent_clients, config.flows_per_capture), replace=False)
    ready = np.full(len(client_ips), float(start))
    if bounded_clients:
        details["concurrent_client_limit"] = len(client_ips)

    fixed_service = bool(family) or scenario in ("benign_long_lived", "benign_service_restart", "benign_transfer")
    stages = {
        "benign_service_restart": ("healthy", "unavailable", "recovered"),
        "multi_stage": ("discovery", "connection", "authentication", "transfer"),
    }.get(family or scenario, ())
    packets, behaviors, outcomes = [], Counter(), Counter()
    t = float(start)
    for index, sport in enumerate(sports):
        lane = int(np.argmin(ready))
        if bounded_clients:
            t = max(t, float(ready[lane]))
        frng = np.random.default_rng(flow_seeds[index])
        stage = stages[index * len(stages) // config.flows_per_capture] if stages else None
        use_udp = benign_bulk = False
        if fixed_service:
            dst = str(discovery_hosts[index % len(discovery_hosts)]) if family == "host_discovery" or stage == "discovery" else target
            src = str(client_ips[lane]) if bounded_clients else scanner
            dport = service_port if family else 8080
        else:
            src = (str(client_ips[lane]) if bounded_clients else scanner if scenario == "port_scan"
                   else str(rng.choice(senders if scenario in ("syn_burst", "udp_burst") else sources)))
            dst = target if scenario in ("port_scan", "syn_burst", "udp_burst") else str(rng.choice(destinations))
            benign_bulk = scenario == "benign_burst" and frng.random() < 0.35
            use_udp = scenario in ("normal_udp", "udp_burst", "benign_dns") or benign_bulk
            pool = [53, *UDP_PORTS] if use_udp else TCP_PORTS
            dport = int(scan_ports[index]) if scenario == "port_scan" else int(rng.choice(pool))
            if scenario == "benign_dns":
                dport = 53
            if not use_udp and scenario in ("normal_tcp", "benign_burst") and frng.random() < 0.15:
                # Generic TCP payloads are not length-prefixed DNS messages.
                dport = int(frng.choice(SCAN_PORTS))
                if dport == 53:
                    dport = int(frng.choice(TCP_PORTS))

        if use_udp:
            part, behavior = udp_packets(frng, hosts, src, dst, int(sport), dport, t,
                                         fast=scenario == "udp_burst" or benign_bulk,
                                         rtt_median=config.network_profiles[network], config=config,
                                         behavior="dns" if scenario == "benign_dns" else None)
            outcome = "datagrams_constructed"
        else:
            flow = TCPFlow(frng, hosts, src, dst, int(sport), dport, config.network_profiles[network], config=config)
            behavior, outcome = extended_conversation(
                flow, t, family or scenario, attack, variant, stage, response_probability=response_probability)
            part = flow.packets
        packets.extend(part)
        behaviors[behavior] += 1
        outcomes[outcome] += 1
        ready[lane] = flow.last if fixed_service else max(float(packet.time - config.base_time) for packet in part)
        if stage:
            stage_counts[stage] += 1
        if scenario == "benign_service_restart":
            t = flow.last + skewed(frng, 1.0 if stage == "unavailable" else 0.3, high=4.0)
        elif family == "beaconing":
            skipped = int(variant == "intermittent" and rng.random() < 0.2)
            t = max(t + mean_gap * (1 + skipped) * float(rng.uniform(0.85, 1.15)), flow.last + 0.001)
        else:
            t = (flow.last if family == "multi_stage" else t) + float(rng.exponential(mean_gap))

    kept, dropped = finalize_packets(packets, hosts, noise, config)
    details.update(SCENARIO_INFO[scenario])
    details.update(mean_start_gap_seconds=mean_gap, capture_dropped_packets=dropped,
                   behavior_counts=dict(behaviors), outcome_counts=dict(outcomes))
    if stage_counts:
        details["stage_counts"] = dict(stage_counts)
    return kept, details


def generate_captures(*, seed=42, captures_per_scenario=3, config=None, scenarios=None,
                      progress=False, deferred=False):
    """Yield captures without saving packets; deferred jobs build inside export workers."""
    config = config or GenerationConfig()
    if captures_per_scenario < 1:
        raise ValueError("Use at least one capture per scenario.")
    selected = list(SCENARIOS) if scenarios is None else list(scenarios)
    if not selected or len(selected) != len(set(selected)) or any(name not in SCENARIOS for name in selected):
        raise ValueError("Choose a nonempty list of unique scenario names from SCENARIOS.")
    scenario_indices = {name: index for index, name in enumerate(SCENARIOS)}
    capture_count = len(selected) * captures_per_scenario
    scheduler = np.random.default_rng(seed)
    started = perf_counter()
    if progress:
        print(f"Generating {capture_count:,} captures ({len(selected)} scenarios); streaming export publishes completed files at the end.", flush=True)
    for completed, position in enumerate(scheduler.permutation(capture_count), 1):
        scenario_position, run = divmod(int(position), captures_per_scenario)
        scenario = selected[scenario_position]
        family = SCENARIO_FAMILIES.get(scenario)
        seed_scenario = family if config.paired_network_conditions and family in SCENARIO_PAIRS else scenario
        capture_seed = int(np.random.SeedSequence([seed, scenario_indices[seed_scenario], run]).generate_state(1)[0])
        label, category = SCENARIOS[scenario]
        capture_id = f"{scenario}-seed{seed}-run{run + 1:02d}"
        build = partial(generate_capture, scenario, capture_seed, float(scheduler.uniform(0, 86400)), config=config)
        metadata = {
            "capture_id": capture_id, "scenario": scenario, "seed": capture_seed,
            "label": label, "attack_category": category,
            "source_dataset": f"scapy/{scenario}/{capture_id}",
        }
        if deferred:
            yield build, metadata
        else:
            packets, details = build()
            yield packets, dict(metadata, packet_count=len(packets),
                                start_utc=datetime.fromtimestamp(float(packets[0].time), timezone.utc).isoformat(),
                                end_utc=datetime.fromtimestamp(float(packets[-1].time), timezone.utc).isoformat(),
                                **details)
        if progress and (completed == 1 or completed % 25 == 0 or completed == capture_count):
            action = "Queued" if deferred else "Processed"
            print(f"\r{action} {completed:,}/{capture_count:,} captures | {(perf_counter() - started) / 60:.1f} min",
                  end="\n" if completed == capture_count else "", flush=True)
