"""Reusable bidirectional flow extraction and canonical 32-column CSV/Parquet export."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scapy.all import IP, TCP, UDP, rdpcap

from data.preProcessing.utils.schema import CANONICAL_COLUMNS

def read_flows(pcap_path, *, idle_timeout=30.0, active_timeout=120.0):
    active, finished = {}, []
    packets = sorted(rdpcap(str(pcap_path)), key=lambda packet: packet.time)
    for packet in packets:
        if IP not in packet or packet[IP].frag or packet[IP].flags.MF:
            raise ValueError("Expected complete, unfragmented IPv4 TCP/UDP packets.")
        ip = packet[IP]
        if isinstance(ip.payload, TCP):
            transport, protocol = ip.payload, "tcp"
        elif isinstance(ip.payload, UDP):
            transport, protocol = ip.payload, "udp"
        else:
            raise ValueError("Only TCP and UDP are supported.")
        endpoint = (ip.src, int(transport.sport))
        peer = (ip.dst, int(transport.dport))
        key = (protocol, *sorted((endpoint, peer)))
        flags = int(transport.flags) if protocol == "tcp" else 0
        opening_syn = bool(flags & 2) and not bool(flags & 16)
        flow = active.get(key)
        if flow:
            idle = float(packet.time - flow["packets"][-1][0].time)
            duration = float(packet.time - flow["packets"][0][0].time)
            new_syn = opening_syn and (
                flow["syn_ack_seen"] or endpoint != flow["origin"] or
                int(transport.seq) != flow["opening_seq"]
            )
            if idle >= idle_timeout or duration >= active_timeout or new_syn:
                finished.append(active.pop(key))
                flow = None
        if flow is None:
            flow = {"protocol": protocol, "origin": endpoint, "peer": peer,
                    "packets": [], "fin_directions": set(), "syn_ack_seen": False,
                    "opening_seq": int(transport.seq) if opening_syn else None}
            active[key] = flow
        forward = endpoint == flow["origin"]
        # IP/transport lengths exclude link padding and all headers.
        header_len = int(transport.dataofs) * 4 if protocol == "tcp" else 8
        payload_len = int(ip.len) - int(ip.ihl) * 4 - header_len
        if payload_len < 0 or len(bytes(ip)) < int(ip.len):
            raise ValueError("Truncated or invalid packet length.")
        flow["packets"].append((packet, forward, payload_len, flags))
        flow["syn_ack_seen"] |= bool(flags & 2 and flags & 16)
        if flags & 1:
            flow["fin_directions"].add(forward)
        closed = (protocol == "tcp" and
                  (bool(flags & 4) or (len(flow["fin_directions"]) == 2 and
                   bool(flags & 16) and not bool(flags & 1))))
        if closed:
            finished.append(active.pop(key))
    finished.extend(active.values())
    return sorted(finished, key=lambda flow: flow["packets"][0][0].time)


def flow_row(flow, metadata):
    entries = flow["packets"]
    first_time = entries[0][0].time
    times = np.array([float(packet.time - first_time) for packet, *_ in entries])
    lengths = np.array([length for _, _, length, _ in entries], dtype=float)
    forward = np.array([direction for _, direction, _, _ in entries])
    duration = float(times[-1])
    row = dict.fromkeys(CANONICAL_COLUMNS)
    row.update(
        timestamp=datetime.fromtimestamp(float(first_time), timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        src_ip=flow["origin"][0], src_port=flow["origin"][1],
        dst_ip=flow["peer"][0], dst_port=flow["peer"][1],
        protocol=flow["protocol"], duration=duration,
        flow_bytes_per_sec=float(lengths.sum() / duration) if duration > 0 else None,
        flow_packets_per_sec=len(entries) / duration if duration > 0 else None,
        label=int(metadata["label"]), attack_category=metadata["attack_category"],
        attack_technique=None, source_dataset=metadata["source_dataset"],
    )
    for direction, mask in (("fwd", forward), ("bwd", ~forward)):
        selected = lengths[mask]
        row[f"{direction}_packets"] = int(mask.sum())
        row[f"{direction}_bytes"] = int(selected.sum())
        row[f"{direction}_packet_len_mean"] = float(selected.mean()) if len(selected) else None
    for prefix, values in (("packet_len", lengths), ("flow_iat", np.diff(times))):
        if len(values):
            row.update({f"{prefix}_min": float(values.min()), f"{prefix}_max": float(values.max()),
                        f"{prefix}_mean": float(values.mean()), f"{prefix}_std": float(values.std(ddof=0))})
    if flow["protocol"] == "tcp":
        for name, bit in (("syn", 2), ("ack", 16), ("rst", 4), ("fin", 1), ("psh", 8)):
            row[f"{name}_flag"] = sum(bool(flags & bit) for _, _, _, flags in entries)
    return row

def extract_dataset(manifest, output_dir, *, idle_timeout=30.0, active_timeout=120.0):
    """Write synthetic.csv and synthetic.parquet with the canonical column order."""
    output_dir = Path(output_dir)
    rows = []
    for metadata in manifest.to_dict("records"):
        for flow in read_flows(output_dir / metadata["pcap"], idle_timeout=idle_timeout, active_timeout=active_timeout):
            rows.append(flow_row(flow, metadata))

    df = pd.DataFrame(rows, columns=CANONICAL_COLUMNS)
    text_columns = ["timestamp", "src_ip", "dst_ip"]
    dictionary_columns = ["protocol", "attack_category", "attack_technique", "source_dataset"]
    count_columns = ["fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes",
                     "syn_flag", "ack_flag", "rst_flag", "fin_flag", "psh_flag"]
    for column in CANONICAL_COLUMNS:
        if column in dictionary_columns:
            dtype = pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string()))
        elif column in text_columns:
            dtype = pd.ArrowDtype(pa.string())
        elif column in ("src_port", "dst_port"):
            dtype = pd.ArrowDtype(pa.uint16())
        elif column == "label":
            dtype = pd.ArrowDtype(pa.uint8())
        elif column in count_columns:
            dtype = pd.ArrowDtype(pa.uint32())
        else:
            dtype = pd.ArrowDtype(pa.float64())
        df[column] = df[column].astype(dtype)

    parquet_path = output_dir / "synthetic.parquet"
    # Avoid pandas dictionary dtype metadata that prevents plain pd.read_parquet reloads.
    arrow_table = pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata(None)
    pq.write_table(arrow_table, parquet_path)
    df.to_csv(output_dir / "synthetic.csv", index=False, columns=CANONICAL_COLUMNS)
    return df
