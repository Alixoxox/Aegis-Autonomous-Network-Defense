"""Capture-local, causal context derived from observable traffic only.

Rows are evaluated at their last packet time. Connection history contains only
TCP/UDP/ICMP flows that ended strictly earlier, within the trailing window;
flows ending together cannot observe one another. IPs are grouping keys only.
Byte counts measure transport payload, gaps use seconds, and standard deviation
is population standard deviation. These observations do not prove compromise.
Real captures can use this same extractor; absent real context must stay null
when combining datasets, rather than being replaced with synthetic zeroes.
"""

from collections import defaultdict, deque
from math import isfinite
from statistics import mean, pstdev

from scapy.layers.inet import IP
from scapy.layers.l2 import ARP


CONTEXT_COLUMNS = (
    "ctx_recent_connections",
    "ctx_recent_dst_hosts",
    "ctx_recent_dst_ports",
    "ctx_recent_connection_gap_mean",
    "ctx_recent_connection_gap_std",
    "ctx_recent_outbound_bytes",
    "ctx_recent_unanswered_fraction",
    "ctx_recent_arp_conflicts",
    "ctx_recent_fragment_packets",
)


def extract_context(flows, packets, window_seconds=60.0):
    """Return aligned float/null context rows without reading annotation fields.

    ARP conflicts count observed sender-IP/MAC binding changes for the source
    host where both bindings were observed within the window. Legitimate host
    replacement/failover can also produce them. This feature is null until the
    capture has supplied an ARP sender binding. Fragment counts cover raw IPv4
    fragments sent by the source host, including fragments in the current flow.
    Packet events at the decision time are observable; future events are not.
    All state resets on each call, so pass one complete capture per call.
    """
    window_seconds = float(window_seconds)
    if not isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be finite and positive")

    flows = list(flows)
    rows = [None] * len(flows)
    ordered = sorted(enumerate(flows),
                     key=lambda item: float(item[1]["packets"][-1][0].time))
    packet_events = iter(sorted(packets, key=lambda packet: float(packet.time)))
    next_packet = next(packet_events, None)
    history = defaultdict(deque)
    arp_changes, fragments = defaultdict(deque), defaultdict(deque)
    bindings = {}
    arp_observed = False
    cursor = 0

    while cursor < len(ordered):
        decision = float(ordered[cursor][1]["packets"][-1][0].time)
        cutoff = decision - window_seconds
        batch_end = cursor + 1
        while (batch_end < len(ordered) and
               float(ordered[batch_end][1]["packets"][-1][0].time) == decision):
            batch_end += 1

        while next_packet is not None and float(next_packet.time) <= decision:
            timestamp = float(next_packet.time)
            if ARP in next_packet:
                arp = next_packet[ARP]
                # Ignore probes and non-IPv4 bindings; their sender is unknown.
                if int(arp.ptype) == 0x0800 and str(arp.psrc) != "0.0.0.0":
                    source, mac = str(arp.psrc), str(arp.hwsrc).lower()
                    if mac != "00:00:00:00:00:00":
                        arp_observed = True
                        previous = bindings.get(source)
                        if (previous and previous[0] != mac and
                                previous[1] >= timestamp - window_seconds):
                            arp_changes[source].append(timestamp)
                        bindings[source] = (mac, timestamp)
            if IP in next_packet:
                ip = next_packet[IP]
                if int(ip.frag) or bool(ip.flags.MF):
                    fragments[str(ip.src)].append(timestamp)
            next_packet = next(packet_events, None)

        for index, flow in ordered[cursor:batch_end]:
            source = flow["origin"][0]
            recent = history[source]
            while recent and recent[0][0] < cutoff:
                recent.popleft()
            for events in (arp_changes[source], fragments[source]):
                while events and events[0] < cutoff:
                    events.popleft()
            starts = sorted(item[1] for item in recent)
            gaps = [later - earlier for earlier, later in zip(starts, starts[1:])]
            byte_values = [item[4] for item in recent]
            values = (
                float(len(recent)),
                float(len({item[2] for item in recent})),
                float(len({item[3] for item in recent if item[3] is not None})),
                float(mean(gaps)) if gaps else None,
                float(pstdev(gaps)) if gaps else None,
                float(sum(byte_values)) if all(value is not None for value in byte_values) else None,
                float(sum(item[5] for item in recent) / len(recent)) if recent else None,
                float(len(arp_changes[source])) if arp_observed else None,
                float(len(fragments[source])),
            )
            rows[index] = dict(zip(CONTEXT_COLUMNS, values))

        # Publish an entire timestamp batch only after every row was evaluated.
        for _, flow in ordered[cursor:batch_end]:
            if flow["protocol"] not in {"tcp", "udp", "icmp"}:
                continue
            entries = flow["packets"]
            outbound = [length for _, forward, length, _ in entries if forward]
            payload_bytes = sum(outbound) if all(value is not None for value in outbound) else None
            history[flow["origin"][0]].append((
                decision, float(entries[0][0].time), flow["peer"][0],
                flow["peer"][1], payload_bytes,
                not any(not forward for _, forward, _, _ in entries),
            ))
        cursor = batch_end
    return rows
