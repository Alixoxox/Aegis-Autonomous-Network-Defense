"""Reusable offline Scapy packet generation with scenario labels."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from ipaddress import IPv4Address, IPv4Network
from time import perf_counter
from urllib.parse import urlencode

import numpy as np
from scapy.all import DNS, DNSQR, DNSRR, Ether, IP, Raw, TCP, UDP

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
for attack, benign in SCENARIO_PAIRS.items():
    SCENARIOS[attack] = (1, f"synthetic:{attack}")
    SCENARIOS[benign] = (0, "benign")
SCENARIO_FAMILIES = {name: attack for attack, benign in SCENARIO_PAIRS.items()
                     for name in (attack, benign)}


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
            flow.emit(0, reply_t + flow.delay(0), "R")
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
    flow_seeds = flow_seed.spawn(config.flows_per_capture)
    network = str(rng.choice(list(config.network_profiles)))
    probabilities = [0.5, 0.3, 0.2] if scenario in ("normal_tcp", "normal_udp") or (family and not attack) else [0.05, 0.35, 0.6]
    load = str(rng.choice(list(config.load_profiles), p=probabilities))
    lo, hi = config.load_profiles[load]
    mean_gap = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    details = {"network_profile": network, "load_profile": load,
               "client_subnet": subnets[0], "server_subnet": subnets[1]}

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

    if len(packets) > config.packet_limit:
        raise ValueError(f"Capture has {len(packets)} packets; lower config.flows_per_capture or raise config.packet_limit.")
    packets.sort(key=lambda packet: packet.time)
    kept = []
    for packet in packets:
        host = hosts[packet[IP].src]
        packet[IP].id = host.ipid
        host.ipid = (host.ipid + 1) & 0xFFFF
        if len(bytes(packet[IP])) > config.mtu:
            raise ValueError("A generated IPv4 packet exceeds config.mtu.")
        eligible = UDP in packet or not (int(packet[TCP].flags) & (1 | 2 | 4))
        if not eligible or noise.random() >= config.impairments["capture_loss_rate"]:
            kept.append(packet)
    if not kept:
        raise ValueError("Capture loss removed every packet; reduce capture_loss_rate.")
    details.update(mean_start_gap_seconds=mean_gap, capture_dropped_packets=len(packets)-len(kept),
                   behavior_counts=dict(behaviors), outcome_counts=dict(outcomes))
    if stage_counts:
        details["stage_counts"] = dict(stage_counts)
    return kept, details


def generate_captures(*, seed=42, captures_per_scenario=3, config=None, scenarios=None, progress=False):
    """Yield one capture's packets and label metadata at a time, without writing files."""
    config = config or GenerationConfig()
    if captures_per_scenario < 1:
        raise ValueError("Use at least one capture per scenario.")
    selected = list(SCENARIOS) if scenarios is None else list(scenarios)
    if not selected or len(selected) != len(set(selected)) or any(name not in SCENARIOS for name in selected):
        raise ValueError("Choose a nonempty list of unique scenario names from SCENARIOS.")
    jobs = []
    for scenario in selected:
        scenario_index = list(SCENARIOS).index(scenario)
        for run in range(captures_per_scenario):
            capture_seed = int(np.random.SeedSequence([seed, scenario_index, run]).generate_state(1)[0])
            jobs.append((scenario, run, capture_seed))
    scheduler = np.random.default_rng(seed)
    started = perf_counter()
    if progress:
        print(f"Generating {len(jobs):,} captures ({len(selected)} scenarios); dataset files are saved at the end.", flush=True)
    for completed, position in enumerate(scheduler.permutation(len(jobs)), 1):
        scenario, run, capture_seed = jobs[int(position)]
        label, category = SCENARIOS[scenario]
        capture_id = f"{scenario}-seed{seed}-run{run + 1:02d}"
        packets, details = generate_capture(scenario, capture_seed, float(scheduler.uniform(0, 86400)), config=config)
        yield packets, {
            "capture_id": capture_id, "scenario": scenario, "seed": capture_seed, "packet_count": len(packets),
            "label": label, "attack_category": category,
            "source_dataset": f"scapy/{scenario}/{capture_id}",
            "start_utc": datetime.fromtimestamp(float(packets[0].time), timezone.utc).isoformat(),
            "end_utc": datetime.fromtimestamp(float(packets[-1].time), timezone.utc).isoformat(),
            **details,
        }
        # This runs after the caller has extracted the yielded capture's flows.
        if progress and (completed == 1 or completed % 25 == 0 or completed == len(jobs)):
            print(f"\rProcessed {completed:,}/{len(jobs):,} captures | {(perf_counter() - started) / 60:.1f} min",
                  end="\n" if completed == len(jobs) else "", flush=True)
