"""Observed bidirectional flows and bounded supplement exports.

Bytes normally count transport payload. The explicit LITNET profile measures
observed IPv4 bytes and forward duration; its UDP fragments use zero flow ports.
Other ARP/fragment captures remain diagnostic event rows.
"""

import csv
import json
import math
import struct
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from functools import partial
from itertools import islice
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scapy.all import ARP, ICMP, IP, TCP, UDP
from scapy.error import Scapy_Exception

from data.preProcessing.utils.schema import CANONICAL_COLUMNS

METADATA_COLUMNS = [
    "capture_id", "scenario", "attack_family", "coverage_level", "requires_context",
    "training_eligible", "is_synthetic", "stage", "reference_dataset", "parent_capture_id",
    "target_attack_family",
]
_STRINGS = {
    "timestamp", "src_ip", "dst_ip", "protocol", "attack_category", "attack_technique",
    "source_dataset", "capture_id", "scenario", "attack_family", "coverage_level",
    "stage", "reference_dataset", "parent_capture_id", "target_attack_family",
}
_COUNTS = {
    "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes", "syn_flag", "ack_flag",
    "rst_flag", "fin_flag", "psh_flag",
}


def _column_type(name):
    if name in _STRINGS:
        return pa.string()
    if name in _COUNTS:
        return pa.uint64()
    if name in {"src_port", "dst_port"}:
        return pa.uint16()
    if name == "label":
        return pa.uint8()
    if name in {"requires_context", "training_eligible", "is_synthetic"}:
        return pa.bool_()
    return pa.float64()


FLOW_SCHEMA = pa.schema([(name, _column_type(name)) for name in CANONICAL_COLUMNS + METADATA_COLUMNS])
MEASUREMENT_COLUMNS = set(CANONICAL_COLUMNS) - _STRINGS - {"label"}


class _UnsupportedPacket(ValueError):
    pass


def _elapsed(later, earlier):
    # Captures use Decimal/eDecimal; generated packets can use ordinary floats.
    return float(Decimal(str(later)) - Decimal(str(earlier)))


def _packet_fields(original, *, measurement_profile="payload"):
    """Parse constructed packets once; retain already decoded capture packets."""
    if not math.isfinite(float(original.time)):
        raise ValueError("Packet timestamp must be finite.")
    packet = original
    if not getattr(original, "original", b""):
        packet = original.__class__(bytes(original), stop_dissection_after=(TCP, UDP, ICMP, ARP))
        packet.time = original.time
    if ARP in packet and IP not in packet:
        arp = packet[ARP]
        if int(arp.ptype) != 0x0800 or int(arp.plen) != 4 or int(arp.op) not in (1, 2):
            raise _UnsupportedPacket("Only IPv4 ARP requests/replies are supported.")
        origin, peer = (str(arp.psrc), None), (str(arp.pdst), None)
        return packet, "arp", origin, peer, ("arp", *sorted((origin, peer))), None, 0, None
    if IP not in packet:
        raise _UnsupportedPacket("Packet has no supported IPv4 or ARP layer.")
    ip = packet[IP]
    header = int(ip.ihl) * 4
    if int(ip.version) != 4 or header < 20 or int(ip.len) < header or len(ip.original) < int(ip.len):
        raise ValueError("Truncated or invalid IPv4 length.")
    if int(ip.frag) or int(ip.flags) & 1:
        if measurement_profile == "litnet" and int(ip.proto) == 17:
            # This source exports fragmented UDP as zero-port NetFlow records.
            # Count observed IP fragments, without inventing transport payload
            # sizes or treating these as reassembled application messages.
            origin, peer = (str(ip.src), 0), (str(ip.dst), 0)
            key = ("udp", *sorted((origin, peer)))
            return packet, "udp", origin, peer, key, int(ip.len), 0, None
        origin, peer = (str(ip.src), None), (str(ip.dst), None)
        key = ("ipv4_fragment", ip.src, ip.dst, int(ip.id), int(ip.proto))
        return packet, "ipv4_fragment", origin, peer, key, None, 0, None
    transport = ip.payload
    expected = {6: TCP, 17: UDP, 1: ICMP}.get(int(ip.proto))
    if expected is not None and not isinstance(transport, expected):
        raise ValueError("Truncated or invalid transport header.")
    if isinstance(transport, TCP):
        protocol, flags = "tcp", int(transport.flags)
        transport_header = int(transport.dataofs) * 4
        if transport_header < 20 or transport_header > int(ip.len) - header:
            raise ValueError("Truncated or invalid TCP header.")
        length = int(ip.len) - header - transport_header
        opening_seq = int(transport.seq) if flags & 2 and not flags & 16 else None
        origin, peer = (str(ip.src), int(transport.sport)), (str(ip.dst), int(transport.dport))
        key = (protocol, *sorted((origin, peer)))
    elif isinstance(transport, UDP):
        protocol, flags, opening_seq = "udp", 0, None
        if int(transport.len) < 8 or int(transport.len) > int(ip.len) - header:
            raise ValueError("Truncated or invalid UDP length.")
        length = int(transport.len) - 8
        origin, peer = (str(ip.src), int(transport.sport)), (str(ip.dst), int(transport.dport))
        key = (protocol, *sorted((origin, peer)))
    elif isinstance(transport, ICMP) and int(transport.type) in (0, 8) and int(transport.code) == 0:
        protocol, flags, opening_seq = "icmp", 0, None
        if int(ip.len) - header < 8:
            raise ValueError("Truncated ICMP echo header.")
        length = int(ip.len) - header - 8
        origin, peer = (str(ip.src), None), (str(ip.dst), None)
        key = (protocol, *sorted((origin, peer)), int(transport.id))
    else:
        raise _UnsupportedPacket("Only TCP, UDP, ICMP echo, ARP, and IPv4 fragments are supported.")
    if measurement_profile == "litnet":
        length = int(ip.len)
    return packet, protocol, origin, peer, key, length, flags, opening_seq


class IncrementalFlowTracker:
    """Shared incremental bidirectional flow state machine for offline and live capture."""

    def __init__(
        self,
        *,
        idle_timeout=30.0,
        active_timeout=120.0,
        max_active_flows=None,
        measurement_profile="payload",
    ):
        self.idle_timeout = float(idle_timeout)
        self.active_timeout = float(active_timeout)
        self.max_active_flows = int(max_active_flows) if max_active_flows is not None else None
        if measurement_profile not in {"payload", "litnet"}:
            raise ValueError("measurement_profile must be 'payload' or 'litnet'.")
        if not all(math.isfinite(value) and value > 0 for value in (self.idle_timeout, self.active_timeout)):
            raise ValueError("Flow timeouts must be positive finite seconds.")
        self.measurement_profile = measurement_profile
        self.active = {}
        self.diagnostics = {
            "packets_seen": 0,
            "packets_supported": 0,
            "packets_skipped": 0,
            "unsupported_packets": 0,
            "malformed_packets": 0,
            "tcp_packets": 0,
            "udp_packets": 0,
            "icmp_packets": 0,
            "completed_flows": 0,
            "evicted_flows": 0,
            "skip_reasons": {},
        }

    def ingest_packet(self, original, *, strict=False):
        """Process one packet and return any flows finalized by this packet."""
        self.diagnostics["packets_seen"] += 1
        try:
            packet, protocol, endpoint, peer, key, length, flags, opening_seq = _packet_fields(
                original, measurement_profile=self.measurement_profile)
        except (ValueError, TypeError, AttributeError, IndexError, OverflowError, struct.error, Scapy_Exception) as error:
            kind = "unsupported_packets" if isinstance(error, _UnsupportedPacket) else "malformed_packets"
            self.diagnostics[kind] += 1
            self.diagnostics["packets_skipped"] += 1
            reason = str(error) or type(error).__name__
            self.diagnostics["skip_reasons"][reason] = self.diagnostics["skip_reasons"].get(reason, 0) + 1
            if strict:
                raise ValueError(f"Packet {self.diagnostics['packets_seen']}: {reason}") from error
            return []

        self.diagnostics["packets_supported"] += 1
        if protocol == "tcp":
            self.diagnostics["tcp_packets"] += 1
        elif protocol == "udp":
            self.diagnostics["udp_packets"] += 1
        elif protocol == "icmp":
            self.diagnostics["icmp_packets"] += 1

        finalized = []
        flow = self.active.get(key)
        continuation = None
        if flow:
            idle = _elapsed(packet.time, flow["packets"][-1][0].time)
            duration = _elapsed(packet.time, flow["packets"][0][0].time)
            # Identical opening-SYN retransmissions remain in this flow after SYNACK.
            new_syn = opening_seq is not None and (endpoint != flow["origin"] or opening_seq != flow["opening_seq"])
            if idle >= self.idle_timeout or duration >= self.active_timeout or new_syn:
                finalized.append(self.active.pop(key))
                self.diagnostics["completed_flows"] += 1
                # Only carry over continuation for active TCP sessions spanning past active_timeout.
                if not new_syn and protocol == "tcp" and duration >= self.active_timeout:
                    continuation = flow
                flow = None
        if flow is None:
            if self.max_active_flows is not None and len(self.active) >= self.max_active_flows:
                oldest_key = next(iter(self.active))
                evicted = self.active.pop(oldest_key)
                evicted["capacity_evicted"] = True
                finalized.append(evicted)
                self.diagnostics["completed_flows"] += 1
                self.diagnostics["evicted_flows"] += 1
            flow = {
                "protocol": protocol,
                "origin": continuation["origin"] if continuation else endpoint,
                "peer": continuation["peer"] if continuation else peer,
                "packets": [], "fin_directions": set(),
                "opening_seq": continuation["opening_seq"] if continuation else opening_seq,
                "event_only": protocol in {"arp", "ipv4_fragment"},
            }
            self.active[key] = flow
        else:
            # Refresh insertion order for bounded active-flow LRU eviction
            self.active[key] = self.active.pop(key)

        forward = endpoint == flow["origin"]
        flow["packets"].append((packet, forward, length, flags))
        if flags & 1:
            flow["fin_directions"].add(forward)
        closed = protocol == "tcp" and (bool(flags & 4) or (
            len(flow["fin_directions"]) == 2 and bool(flags & 16) and not bool(flags & 1)))
        if closed:
            finalized.append(self.active.pop(key))
            self.diagnostics["completed_flows"] += 1
        return finalized

    def flush_expired(self, now):
        """Finalize active flows whose idle or active timeout has elapsed."""
        expired = [
            key for key, flow in self.active.items()
            if (float(now) - float(flow["packets"][-1][0].time)) >= self.idle_timeout
            or (float(now) - float(flow["packets"][0][0].time)) >= self.active_timeout
        ]
        finalized = [self.active.pop(key) for key in expired]
        self.diagnostics["completed_flows"] += len(finalized)
        return finalized

    def flush_all(self):
        """Finalize all remaining active flows."""
        finalized = list(self.active.values())
        self.active.clear()
        self.diagnostics["completed_flows"] += len(finalized)
        return finalized


def read_flows(packets, *, idle_timeout=30.0, active_timeout=120.0, strict=True, diagnostics=None,
               measurement_profile="payload"):
    """Return bidirectional flows; lenient imports count every skipped packet.

    The first observed direction establishes origin (captures may start midway
    through a conversation). Timeout segments inherit that origin. A different
    opening SYN or completed TCP session starts a new origin convention.
    """
    tracker = IncrementalFlowTracker(
        idle_timeout=idle_timeout,
        active_timeout=active_timeout,
        measurement_profile=measurement_profile,
    )
    if diagnostics is not None:
        for name, value in tracker.diagnostics.items():
            diagnostics.setdefault(name, value if not isinstance(value, dict) else dict(value))
    finished = []

    def timestamp(packet):
        try:
            value = float(packet.time)
            return value if math.isfinite(value) else math.inf
        except (ValueError, TypeError, AttributeError):
            return math.inf

    for original in sorted(packets, key=timestamp):
        finished.extend(tracker.ingest_packet(original, strict=strict))
    finished.extend(tracker.flush_all())
    if diagnostics is not None:
        diagnostics.update(tracker.diagnostics)
    return sorted(finished, key=lambda flow: float(flow["packets"][0][0].time))


def _annotation_resolver(metadata):
    index = defaultdict(list)
    required = {"protocol", "src_ip", "dst_ip", "src_port", "dst_port"}
    for annotation in metadata.get("flow_annotations", []):
        if not required.issubset(annotation):
            raise ValueError("Each flow annotation needs protocol, src_ip, dst_ip, src_port, and dst_port.")
        annotation = dict(annotation)
        annotation["protocol"] = str(annotation["protocol"]).lower()
        for name in ("start", "end"):
            value = annotation.get(name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (Real, Decimal)) or not math.isfinite(float(value))):
                raise ValueError("Annotation start/end must be finite Unix seconds, not timestamp strings.")
        if annotation.get("start") is not None and annotation.get("end") is not None and annotation["end"] < annotation["start"]:
            raise ValueError("Annotation end must not precede start.")
        key = (annotation["protocol"], annotation["src_ip"], annotation["src_port"], annotation["dst_ip"], annotation["dst_port"])
        reverse = (key[0], key[3], key[4], key[1], key[2])
        index[key].append(annotation)
        if reverse != key:
            index[reverse].append(annotation)

    def resolve(flow):
        key = (flow["protocol"], *flow["origin"], *flow["peer"])
        start = float(flow["packets"][0][0].time)
        matches = [annotation for annotation in index.get(key, ())
                   if (annotation.get("start") is None or start >= annotation["start"])
                   and (annotation.get("end") is None or start <= annotation["end"])]
        if len(matches) > 1:
            raise ValueError(f"Multiple annotations match flow {key} at {start}.")
        return matches[0] if matches else {}

    return resolve


def flow_row(flow, metadata, *, annotation_resolver=None):
    """Build unchanged canonical feature columns plus supplement metadata."""
    annotation = (annotation_resolver or _annotation_resolver(metadata))(flow)
    effective = dict(metadata)
    aliases = {"category": "attack_category", "family": "attack_family", "technique": "attack_technique", "eligibility": "training_eligible"}
    for name, value in annotation.items():
        effective[aliases.get(name, name)] = value
    entries = flow["packets"]
    first_time = entries[0][0].time
    times = np.array([_elapsed(packet.time, first_time) for packet, *_ in entries])
    forward = np.array([direction for _, direction, _, _ in entries], dtype=bool)
    measured_times = times[forward] if effective.get("measurement_profile") == "litnet" else times
    duration = float(measured_times[-1] - measured_times[0]) if len(measured_times) else None
    row = dict.fromkeys(CANONICAL_COLUMNS + METADATA_COLUMNS)
    label = effective.get("label")
    if label is not None and label not in (0, 1):
        raise ValueError("Flow labels must be 0, 1, or null.")
    event_only = flow.get("event_only", False)
    rate_duration = max(float(duration), 0.001) if duration is not None and duration > 0 else None
    row.update(
        timestamp=datetime.fromtimestamp(float(first_time), timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        src_ip=flow["origin"][0], src_port=flow["origin"][1],
        dst_ip=flow["peer"][0], dst_port=flow["peer"][1],
        protocol=flow["protocol"], duration=duration,
        flow_packets_per_sec=float(len(entries)) / rate_duration if rate_duration is not None else None,
        label=int(label) if label is not None else None,
        attack_category=effective.get("attack_category"), attack_technique=effective.get("attack_technique"),
        source_dataset=effective.get("source_dataset"), capture_id=effective.get("capture_id"),
        scenario=effective.get("scenario"), attack_family=effective.get("attack_family"),
        coverage_level="event_only" if event_only else (effective.get("coverage_level") or "flow"),
        requires_context=event_only or bool(effective.get("requires_context", False)),
        training_eligible=label is not None and not event_only and bool(effective.get("training_eligible", True)),
        is_synthetic=True, stage=effective.get("stage"),
        reference_dataset=effective.get("reference_dataset"), parent_capture_id=effective.get("parent_capture_id"),
        target_attack_family=effective.get("target_attack_family"),
    )
    for direction, mask in (("fwd", forward), ("bwd", ~forward)):
        row[f"{direction}_packets"] = int(mask.sum())
    if not event_only:
        lengths = np.array([length for _, _, length, _ in entries], dtype=np.float64)
        total_bytes = sum(length for _, _, length, _ in entries)
        row["flow_bytes_per_sec"] = float(total_bytes) / rate_duration if rate_duration is not None else None
        for direction, mask in (("fwd", forward), ("bwd", ~forward)):
            selected = lengths[mask]
            row[f"{direction}_bytes"] = sum(length for (_, observed_forward, length, _) in entries
                                             if observed_forward == (direction == "fwd"))
            row[f"{direction}_packet_len_mean"] = float(selected.mean()) if len(selected) else None
        row.update({f"packet_len_{name}": float(value) for name, value in (
            ("min", lengths.min()), ("max", lengths.max()), ("mean", lengths.mean()), ("std", lengths.std(ddof=0)))})
    intervals = np.diff(times)
    if len(intervals):
        row.update({f"flow_iat_{name}": float(value) for name, value in (
            ("min", intervals.min()), ("max", intervals.max()), ("mean", intervals.mean()), ("std", intervals.std(ddof=0)))})
    if flow["protocol"] == "tcp":
        for name, bit in (("syn", 2), ("ack", 16), ("rst", 4), ("fin", 1), ("psh", 8)):
            row[f"{name}_flag"] = sum(bool(flags & bit) for _, _, _, flags in entries)
    return row


def _json_default(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize metadata value {type(value).__name__}.")


def _extract_capture(capture, *, idle_timeout, active_timeout, strict, context_columns, context_window):
    packets, original_metadata = capture
    if callable(packets):
        packets, details = packets()
        original_metadata = dict(original_metadata, packet_count=len(packets),
                                 start_utc=datetime.fromtimestamp(float(packets[0].time), timezone.utc).isoformat(),
                                 end_utc=datetime.fromtimestamp(float(packets[-1].time), timezone.utc).isoformat(),
                                 **details)
    packets = packets if isinstance(packets, (list, tuple)) else list(packets)
    metadata = dict(original_metadata, is_synthetic=True)
    unavailable = set(metadata.get("unavailable_features", ()))
    if unavailable - (MEASUREMENT_COLUMNS | {"protocol"}):
        raise ValueError("Only numeric canonical measurements and protocol can be masked as unavailable.")
    measurement_profile = metadata.get("measurement_profile", "payload")
    diagnostics = {}
    flows = read_flows(packets, idle_timeout=idle_timeout, active_timeout=active_timeout,
                       strict=strict, diagnostics=diagnostics, measurement_profile=measurement_profile)
    resolver = _annotation_resolver(metadata)
    context = None
    if context_columns:
        from .context import extract_context
        context_packets = (entry[0] for flow in flows for entry in flow["packets"])
        context = extract_context(flows, context_packets, window_seconds=context_window)
        if len(context) != len(flows):
            raise ValueError("Context rows must align one-to-one with extracted flows.")
    records = []
    protocol_counts, observed_protocol_counts, coverage_counts = defaultdict(int), defaultdict(int), defaultdict(int)
    labeled_count = eligible_count = 0
    for index, flow in enumerate(flows):
        row = flow_row(flow, metadata, annotation_resolver=resolver)
        observed_protocol_counts[row["protocol"]] += 1
        row.update(dict.fromkeys(unavailable))
        if context is not None:
            row.update({name: context[index].get(name) for name in context_columns})
        protocol_counts[row["protocol"] or "missing"] += 1
        coverage_counts[row["coverage_level"]] += 1
        labeled_count += row["label"] is not None
        eligible_count += row["training_eligible"]
        records.append(row)
    metadata.update(
        flow_count=len(flows), diagnostics=diagnostics, protocol_counts=dict(protocol_counts),
        observed_protocol_counts=dict(observed_protocol_counts), measurement_profile=measurement_profile,
        coverage_counts=dict(coverage_counts), labeled_flow_count=labeled_count,
        training_eligible_flow_count=eligible_count,
        byte_scope=("Observed IPv4 bytes, including headers and every captured UDP fragment" if measurement_profile == "litnet"
                    else "TCP/UDP transport payload; ICMP echo data; ARP/IPv4 fragment bytes unavailable"),
        direction_convention=("First observed endpoint; timeout segments retain origin; new TCP sessions reset origin"
                              + ("; duration uses forward packets only" if measurement_profile == "litnet" else "")),
    )
    return records, metadata


def _capture_results(captures, extractor, workers):
    if workers == 1:
        yield from map(extractor, captures)
        return
    # Bound submitted work and return only flow rows; packets stay in workers.
    captures = iter(captures)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(extractor, capture) for capture in islice(captures, workers))
        while pending:
            yield pending.popleft().result()
            capture = next(captures, None)
            if capture is not None:
                pending.append(pool.submit(extractor, capture))


def extract_dataset(captures, output_dir, *, idle_timeout=30.0, active_timeout=120.0,
                    collect=True, include_context=False, write_csv=True,
                    batch_size=65536, strict=True, context_window=60.0, workers=1, progress=False):
    """Incrementally publish a supplement; collect=False returns (None, None).

    Memory is bounded by workers captures plus batch_size rows with collection off.
    Inputs must also yield bounded individual captures. Incomplete .tmp files
    remain after errors and are never overwritten.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer.")
    context_columns = []
    if include_context:
        from .context import CONTEXT_COLUMNS
        context_columns = list(CONTEXT_COLUMNS)
    schema = pa.schema(list(FLOW_SCHEMA) + [pa.field(name, pa.float64()) for name in context_columns])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = ["synthetic.parquet", "scenario_manifest.json", "synthetic.csv"]
    paths = [(output_dir / f"{name}.tmp", output_dir / name) for name in names]
    for temporary, final in paths:
        if final.exists() or temporary.exists():
            raise FileExistsError(f"Refusing to overwrite completed or partial output: {final if final.exists() else temporary}")
    if not write_csv:
        paths = paths[:-1]
    rows, manifest_rows, pending = [], [], []
    extractor = partial(_extract_capture, idle_timeout=idle_timeout, active_timeout=active_timeout,
                        strict=strict, context_columns=context_columns, context_window=context_window)
    total_rows = 0
    parquet_stream = (output_dir / "synthetic.parquet.tmp").open("xb")
    csv_stream = None
    try:
        with pq.ParquetWriter(parquet_stream, schema, compression="snappy") as writer, (output_dir / "scenario_manifest.json.tmp").open("x", encoding="utf-8") as manifest_stream:
            if write_csv:
                csv_stream = (output_dir / "synthetic.csv.tmp").open("x", newline="", encoding="utf-8")
                csv_writer = csv.DictWriter(csv_stream, fieldnames=schema.names)
                csv_writer.writeheader()
            manifest_stream.write("[\n")
            first_capture = True
            for completed, (capture_rows, metadata) in enumerate(_capture_results(captures, extractor, workers), 1):
                for row in capture_rows:
                    pending.append(row)
                    if collect:
                        rows.append(row)
                    if len(pending) >= batch_size:
                        writer.write_table(pa.Table.from_pylist(pending, schema=schema))
                        if csv_stream is not None:
                            csv_writer.writerows(pending)
                        pending.clear()
                total_rows += len(capture_rows)
                if collect:
                    manifest_rows.append(metadata)
                if not first_capture:
                    manifest_stream.write(",\n")
                json.dump(metadata, manifest_stream, default=_json_default, allow_nan=False)
                first_capture = False
                if progress and (completed == 1 or completed % 100 == 0):
                    print(f"Exported {completed:,} captures | {total_rows:,} flow rows", flush=True)
            if pending:
                writer.write_table(pa.Table.from_pylist(pending, schema=schema))
                if csv_stream is not None:
                    csv_writer.writerows(pending)
            manifest_stream.write("\n]\n")
    finally:
        if csv_stream is not None:
            csv_stream.close()
        parquet_stream.close()
    for temporary, final in paths:
        if final.exists():
            raise FileExistsError(f"Refusing to overwrite completed output: {final}")
        temporary.rename(final)
    if not collect:
        return None, None
    dataframe = pa.Table.from_pylist(rows, schema=schema).to_pandas(types_mapper=pd.ArrowDtype)
    return dataframe, pd.DataFrame(manifest_rows)
