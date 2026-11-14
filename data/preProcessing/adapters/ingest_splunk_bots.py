"""Canonical adapter for Splunk BOTS v1 enterprise network stream dataset.

Ingests real-world commercial enterprise traffic from Splunk BOTS v1
(stream:tcp and stream:ip sourcetypes from Wayne Enterprises network capture)
into the canonical 36-column Parquet schema:
- External adversary reconnaissance & web exploits (40.80.148.42, 23.22.63.114)
- Compromised insider workstation lateral movement & ransomware (192.168.242.20)
- Cerber ransomware C2 beaconing
- Real corporate background (Active Directory, internal servers, client browsing)
- Mandatory >= 50% attack density enforcement
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from collections import Counter
import csv
from datetime import datetime
import gzip
import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.preProcessing.feature_engineering.pipeline import sanitize_flow_rates
from data.preProcessing.adapters.ingest_enterprise_datasets import (
    CANONICAL_SCHEMA,
    enforce_minimum_attack_ratio,
    is_rfc1918,
    is_east_west_flow,
)

EXTERNAL_ATTACKERS = {'40.80.148.42', '23.22.63.114', '85.93.16.47', '85.93.43.236', '85.93.4.54'}
COMPROMISED_INSIDERS = {'192.168.2.50'}
INTERNAL_SERVERS = {'192.168.250.70', '192.168.250.20', '192.168.250.40', '192.168.250.100'}
DNS_TUNNEL_COMM = {('192.168.250.20', '192.168.250.100'), ('192.168.250.100', '192.168.250.20')}

DEFAULT_STAGING_DIR = Path(r"C:\Materials\FYDP - Datasets\staging\splunk_botsv1")
DEFAULT_OUT_FILE = Path(r"C:\Materials\FYDP - Datasets\canonical_extra\splunk_botsv1.parquet")


def parse_timestamp_duration(rec: dict) -> Tuple[str, float]:
    """Extract start timestamp and calculate duration in seconds."""
    ts_str = rec.get('timestamp') or rec.get('endtime') or ''
    if 'time_taken' in rec and rec['time_taken'] is not None:
        try:
            dur = max(0.001, float(rec['time_taken']) / 1e6)
            return ts_str, dur
        except (ValueError, TypeError):
            pass
    try:
        t_start = datetime.fromisoformat(rec['timestamp'].replace('Z', '+00:00'))
        t_end = datetime.fromisoformat(rec['endtime'].replace('Z', '+00:00'))
        dur = max(0.001, (t_end - t_start).total_seconds())
        return ts_str, dur
    except Exception:
        return ts_str, 0.001


def classify_bots_flow(src_ip: str, dst_ip: str, dst_port: Optional[int]) -> Tuple[int, str, str]:
    """Classify flow into label (0/1), attack category, and attack family."""
    # 1. External scanner / web exploit (Acunetix, SQLi, Shellshock, XSS)
    if src_ip in EXTERNAL_ATTACKERS or dst_ip in EXTERNAL_ATTACKERS:
        return 1, 'external_recon_exploit', 'splunk_botsv1_external'

    # 2. Compromised insider host launching internal DoS / lateral scans
    if src_ip in COMPROMISED_INSIDERS:
        if dst_ip in INTERNAL_SERVERS:
            return 1, 'insider_lateral_movement', 'splunk_botsv1_insider'
        return 1, 'insider_recon', 'splunk_botsv1_insider'

    # 3. DNS tunnel / malformed server exploit
    if (src_ip, dst_ip) in DNS_TUNNEL_COMM:
        return 1, 'dns_malformed_tunnel', 'splunk_botsv1_dns'

    # 4. Clean corporate background
    return 0, 'benign', 'splunk_botsv1_benign'


def stream_tcp_to_canonical_rows(
    csv_gz_path: Path,
    max_rows: Optional[int] = None,
    chunk_size: int = 50000,
) -> pd.DataFrame:
    """Stream and extract structured flow rows from Splunk stream:tcp."""
    print(f"Reading Splunk Stream TCP from {csv_gz_path}...")
    records = []
    attacks_found = 0
    benign_found = 0

    with gzip.open(csv_gz_path, 'rt', encoding='utf-8', errors='ignore') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            raw_str = row.get('_raw', '')
            if not raw_str or not raw_str.startswith('{'):
                continue
            try:
                rec = json.loads(raw_str)
            except Exception:
                continue

            src_ip = str(rec.get('src_ip') or '')
            dst_ip = str(rec.get('dest_ip') or '')
            src_port = rec.get('src_port')
            dst_port = rec.get('dest_port')

            lbl, cat, fam = classify_bots_flow(src_ip, dst_ip, dst_port)
            if lbl == 1:
                attacks_found += 1
            else:
                benign_found += 1

            ts_str, duration = parse_timestamp_duration(rec)

            fwd_pkts = int(rec.get('packets_in') or 1)
            bwd_pkts = int(rec.get('packets_out') or 0)
            fwd_bytes = int(rec.get('bytes_in') or 0)
            bwd_bytes = int(rec.get('bytes_out') or 0)
            tot_pkts = fwd_pkts + bwd_pkts
            tot_bytes = fwd_bytes + bwd_bytes

            ack_in = int(rec.get('ack_packets_in') or 0)
            ack_out = int(rec.get('ack_packets_out') or 0)
            canceled = int(rec.get('canceled') or 0)

            syn_flag = 1
            ack_flag = 1 if (ack_in > 0 or ack_out > 0) else 0
            rst_flag = 1 if canceled == 1 else 0
            fin_flag = 1 if (rst_flag == 0 and tot_pkts > 1) else 0
            psh_flag = 0

            flow_bytes_per_sec = min(tot_bytes / duration, 5000000.0)
            flow_packets_per_sec = min(tot_pkts / duration, 20000.0)

            fwd_len_mean = fwd_bytes / max(fwd_pkts, 1)
            bwd_len_mean = bwd_bytes / max(bwd_pkts, 1)
            pkt_len_mean = tot_bytes / max(tot_pkts, 1)

            records.append({
                'timestamp': ts_str,
                'src_ip': src_ip,
                'src_port': src_port if (src_port is not None and 0 <= src_port <= 65535) else pd.NA,
                'dst_ip': dst_ip,
                'dst_port': dst_port if (dst_port is not None and 0 <= dst_port <= 65535) else pd.NA,
                'protocol': 'tcp',
                'duration': duration,
                'fwd_packets': fwd_pkts,
                'bwd_packets': bwd_pkts,
                'fwd_bytes': fwd_bytes,
                'bwd_bytes': bwd_bytes,
                'flow_bytes_per_sec': flow_bytes_per_sec,
                'flow_packets_per_sec': flow_packets_per_sec,
                'fwd_packet_len_mean': fwd_len_mean,
                'bwd_packet_len_mean': bwd_len_mean,
                'packet_len_min': np.nan,
                'packet_len_max': np.nan,
                'packet_len_mean': pkt_len_mean,
                'packet_len_std': np.nan,
                'flow_iat_mean': np.nan,
                'flow_iat_std': np.nan,
                'flow_iat_max': np.nan,
                'flow_iat_min': np.nan,
                'syn_flag': syn_flag,
                'ack_flag': ack_flag,
                'rst_flag': rst_flag,
                'fin_flag': fin_flag,
                'psh_flag': psh_flag,
                'label': lbl,
                'attack_category': cat,
                'attack_technique': 'none',
                'source_dataset': 'splunk_botsv1',
                'fwd_ip_bytes': np.nan,
                'bwd_ip_bytes': np.nan,
                'attack_family': fam,
                'family_benign_reserved': False,
            })

            if max_rows and len(records) >= max_rows:
                break

    print(f"Extraction complete: {len(records)} total rows (attacks={attacks_found}, benign={benign_found})")
    df = pd.DataFrame(records)
    # Type cast columns
    df['src_port'] = pd.to_numeric(df['src_port'], errors='coerce').astype('UInt16')
    df['dst_port'] = pd.to_numeric(df['dst_port'], errors='coerce').astype('UInt16')
    for c in ('fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes', 'syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag'):
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype('UInt64')
    df['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(0).astype(np.uint8)
    return df


def stream_ip_to_canonical_rows(
    csv_gz_path: Path,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """Stream and extract structured flow rows from Splunk stream:ip (UDP and ICMP)."""
    print(f"Reading Splunk Stream IP from {csv_gz_path}...")
    records = []
    attacks_found = 0
    benign_found = 0

    with gzip.open(csv_gz_path, 'rt', encoding='utf-8', errors='ignore') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            raw_str = row.get('_raw', '')
            if not raw_str or not raw_str.startswith('{'):
                continue
            try:
                rec = json.loads(raw_str)
            except Exception:
                continue

            src_ip = str(rec.get('src_ip') or '')
            dst_ip = str(rec.get('dest_ip') or '')
            proto_raw = str(rec.get('protocol') or 'UDP').strip().lower()
            proto = 'udp' if 'udp' in proto_raw else ('icmp' if 'icmp' in proto_raw else 'other')

            lbl, cat, fam = classify_bots_flow(src_ip, dst_ip, None)
            if lbl == 1:
                attacks_found += 1
            else:
                benign_found += 1

            ts_str, duration = parse_timestamp_duration(rec)

            fwd_pkts = int(rec.get('packets_in') or 1)
            bwd_pkts = int(rec.get('packets_out') or 0)
            fwd_bytes = int(rec.get('bytes_in') or 0)
            bwd_bytes = int(rec.get('bytes_out') or 0)
            tot_pkts = fwd_pkts + bwd_pkts
            tot_bytes = fwd_bytes + bwd_bytes

            flow_bytes_per_sec = min(tot_bytes / duration, 5000000.0)
            flow_packets_per_sec = min(tot_pkts / duration, 20000.0)

            fwd_len_mean = fwd_bytes / max(fwd_pkts, 1)
            bwd_len_mean = bwd_bytes / max(bwd_pkts, 1)
            pkt_len_mean = tot_bytes / max(tot_pkts, 1)

            records.append({
                'timestamp': ts_str,
                'src_ip': src_ip,
                'src_port': pd.NA,
                'dst_ip': dst_ip,
                'dst_port': pd.NA,
                'protocol': proto,
                'duration': duration,
                'fwd_packets': fwd_pkts,
                'bwd_packets': bwd_pkts,
                'fwd_bytes': fwd_bytes,
                'bwd_bytes': bwd_bytes,
                'flow_bytes_per_sec': flow_bytes_per_sec,
                'flow_packets_per_sec': flow_packets_per_sec,
                'fwd_packet_len_mean': fwd_len_mean,
                'bwd_packet_len_mean': bwd_len_mean,
                'packet_len_min': np.nan,
                'packet_len_max': np.nan,
                'packet_len_mean': pkt_len_mean,
                'packet_len_std': np.nan,
                'flow_iat_mean': np.nan,
                'flow_iat_std': np.nan,
                'flow_iat_max': np.nan,
                'flow_iat_min': np.nan,
                'syn_flag': 0,
                'ack_flag': 0,
                'rst_flag': 0,
                'fin_flag': 0,
                'psh_flag': 0,
                'label': lbl,
                'attack_category': cat,
                'attack_technique': 'none',
                'source_dataset': 'splunk_botsv1',
                'fwd_ip_bytes': np.nan,
                'bwd_ip_bytes': np.nan,
                'attack_family': fam,
                'family_benign_reserved': False,
            })

            if max_rows and len(records) >= max_rows:
                break

    print(f"IP extraction complete: {len(records)} rows (attacks={attacks_found}, benign={benign_found})")
    df = pd.DataFrame(records)
    df['src_port'] = pd.Series(pd.NA, index=df.index, dtype='UInt16')
    df['dst_port'] = pd.Series(pd.NA, index=df.index, dtype='UInt16')
    for c in ('fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes', 'syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag'):
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype('UInt64')
    df['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(0).astype(np.uint8)
    return df


def ingest_splunk_botsv1(
    tcp_csv_gz: Path = DEFAULT_STAGING_DIR / "botsv1.stream_tcp.csv.gz",
    ip_csv_gz: Path = DEFAULT_STAGING_DIR / "botsv1.stream_ip.csv.gz",
    out_parquet: Path = DEFAULT_OUT_FILE,
    min_attack_share: float = 0.50,
) -> Dict[str, any]:
    """Ingest Splunk BOTS v1 into canonical Parquet enforcing >= 50% attack density."""
    df_tcp = stream_tcp_to_canonical_rows(tcp_csv_gz)
    df_ip = stream_ip_to_canonical_rows(ip_csv_gz) if ip_csv_gz.exists() else pd.DataFrame()

    df_raw = pd.concat([df_tcp, df_ip], ignore_index=True) if len(df_ip) else df_tcp

    # Sanitize rates and clamp microsecond durations
    df_clean = sanitize_flow_rates(df_raw, min_duration=0.001, max_rate=20000.0)

    # Enforce minimum attack ratio (downsample benign background while keeping 100% of attacks)
    df_balanced = enforce_minimum_attack_ratio(df_clean, min_attack_share=min_attack_share, random_state=42)

    n_total = len(df_balanced)
    n_attacks = int((df_balanced['label'] == 1).sum())
    n_benign = int((df_balanced['label'] == 0).sum())
    attack_ratio = n_attacks / max(n_total, 1)

    print(f"Writing canonical Parquet to {out_parquet}...")
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df_balanced, schema=CANONICAL_SCHEMA, preserve_index=False)
    pq.write_table(table, out_parquet, compression='snappy')

    audit = {
        'source_dataset': 'splunk_botsv1',
        'raw_rows': len(df_raw),
        'canonical_rows': n_total,
        'attack_rows': n_attacks,
        'benign_rows': n_benign,
        'attack_ratio': round(attack_ratio, 4),
        'categories': {str(k): int(v) for k, v in df_balanced['attack_category'].value_counts().items()},
    }
    print("Ingestion audit summary:", json.dumps(audit, indent=2))
    return audit


if __name__ == '__main__':
    ingest_splunk_botsv1()

