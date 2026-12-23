"""Canonical adapter for Fortinet FortiGate firewall, Splunk enterprise protocols,
and real-world Windows enterprise ransomware / malware telemetry.

Ingests:
1. Commercial Fortinet FortiGate enterprise firewall traffic (botsv1.fgt_traffic.csv.gz)
2. Splunk Active Directory LDAP, SMB, and HTTP protocol streams (botsv1.stream_*.csv.gz)
3. Live Windows enterprise ransomware captures (WannaCry SMB 445 sweeps)
4. Live Windows enterprise banking trojan captures (Trickbot C2 & reconnaissance)

Emits canonical 36-column Parquet tables into C:\\Materials\\FYDP - Datasets\\canonical_extra\\
with duration clamping >= 0.001s, max rate <= 20,000 pkts/s, and >= 50% attack density.
"""

import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.preProcessing.feature_engineering.pipeline import sanitize_flow_rates
from data.preProcessing.adapters.ingest_enterprise_datasets import (
    CANONICAL_SCHEMA,
    enforce_minimum_attack_ratio,
    is_rfc1918,
    is_east_west_flow,
    map_zeek_conn_state_flags,
    map_protocol_value,
)

SPLUNK_STAGING = Path(r"C:\Materials\FYDP - Datasets\staging\splunk_botsv1")
MALWARE_STAGING = Path(r"C:\Materials\FYDP - Datasets\staging\stratosphere_malware")
CANONICAL_EXTRA = Path(r"C:\Materials\FYDP - Datasets\canonical_extra")


def parse_fortigate_traffic(
    fgt_csv_gz: Path,
    max_rows: int = 150000,
) -> pd.DataFrame:
    """Parse Fortinet FortiGate enterprise firewall syslog traffic into canonical schema."""
    print(f"Parsing Fortinet FortiGate firewall logs from {fgt_csv_gz}...")
    kv_pattern = re.compile(r'(\w+)=(?:"([^"]*)"|(\S+))')
    records = []
    attacks_found = 0
    benign_found = 0

    with gzip.open(fgt_csv_gz, 'rt', encoding='utf-8', errors='ignore') as f:
        reader = csv.reader(f)
        header = next(reader)
        raw_idx = header.index('_raw')

        for i, row in enumerate(reader):
            if not row or len(row) <= raw_idx:
                continue
            raw_text = row[raw_idx]
            kv = {m[0]: m[1] if m[1] else m[2] for m in kv_pattern.findall(raw_text)}

            src_ip = kv.get('srcip', '')
            dst_ip = kv.get('dstip', '')
            if not src_ip or not dst_ip:
                continue

            try:
                src_port = int(kv.get('srcport', 0))
            except (ValueError, TypeError):
                src_port = None
            try:
                dst_port = int(kv.get('dstport', 0))
            except (ValueError, TypeError):
                dst_port = None

            proto_num = kv.get('proto', '6')
            proto_str = 'tcp' if proto_num == '6' else ('udp' if proto_num == '17' else ('icmp' if proto_num == '1' else 'other'))

            try:
                duration = max(0.001, float(kv.get('duration', 0)))
            except (ValueError, TypeError):
                duration = 0.001

            try:
                sent_pkts = max(1, int(kv.get('sentpkt', 1)))
            except (ValueError, TypeError):
                sent_pkts = 1
            try:
                rcvd_pkts = max(0, int(kv.get('rcvdpkt', 0)))
            except (ValueError, TypeError):
                rcvd_pkts = 0

            try:
                sent_bytes = max(0, int(kv.get('sentbyte', 0)))
            except (ValueError, TypeError):
                sent_bytes = 0
            try:
                rcvd_bytes = max(0, int(kv.get('rcvdbyte', 0)))
            except (ValueError, TypeError):
                rcvd_bytes = 0

            tot_pkts = sent_pkts + rcvd_pkts
            tot_bytes = sent_bytes + rcvd_bytes

            action = kv.get('action', 'close').lower()
            # Action 'deny', 'block', or probe from external IP on sensitive ports -> attack probe
            is_attack = False
            attack_cat = 'benign'
            attack_fam = 'fgt_benign'

            if action in {'deny', 'block', 'drop'}:
                is_attack = True
                attack_cat = 'firewall_blocked_probe'
                attack_fam = 'fgt_perimeter_probe'
                attacks_found += 1
            elif not is_rfc1918(pd.Series([src_ip])).iloc[0] and dst_port in {22, 23, 3389, 445, 135, 1433, 3306}:
                is_attack = True
                attack_cat = 'external_recon_exploit'
                attack_fam = 'fgt_external_recon'
                attacks_found += 1
            else:
                benign_found += 1

            records.append({
                'timestamp': f"{kv.get('date', '')} {kv.get('time', '')}",
                'src_ip': src_ip,
                'src_port': src_port if (src_port is not None and 0 <= src_port <= 65535) else pd.NA,
                'dst_ip': dst_ip,
                'dst_port': dst_port if (dst_port is not None and 0 <= dst_port <= 65535) else pd.NA,
                'protocol': proto_str,
                'duration': duration,
                'fwd_packets': sent_pkts,
                'bwd_packets': rcvd_pkts,
                'fwd_bytes': sent_bytes,
                'bwd_bytes': rcvd_bytes,
                'flow_bytes_per_sec': min(tot_bytes / duration, 5000000.0),
                'flow_packets_per_sec': min(tot_pkts / duration, 20000.0),
                'fwd_packet_len_mean': sent_bytes / max(sent_pkts, 1),
                'bwd_packet_len_mean': rcvd_bytes / max(rcvd_pkts, 1) if rcvd_pkts > 0 else 0.0,
                'packet_len_min': np.nan,
                'packet_len_max': np.nan,
                'packet_len_mean': tot_bytes / max(tot_pkts, 1),
                'packet_len_std': np.nan,
                'flow_iat_mean': np.nan,
                'flow_iat_std': np.nan,
                'flow_iat_max': np.nan,
                'flow_iat_min': np.nan,
                'syn_flag': 1 if proto_str == 'tcp' else 0,
                'ack_flag': 1 if (proto_str == 'tcp' and rcvd_pkts > 0) else 0,
                'rst_flag': 1 if action in {'deny', 'block', 'reset'} else 0,
                'fin_flag': 1 if action == 'close' else 0,
                'psh_flag': 0,
                'label': 1 if is_attack else 0,
                'attack_category': attack_cat,
                'attack_technique': 'none',
                'source_dataset': 'fortinet_fortigate',
                'fwd_ip_bytes': np.nan,
                'bwd_ip_bytes': np.nan,
                'attack_family': attack_fam,
                'family_benign_reserved': False,
            })

            if len(records) >= max_rows:
                break

    print(f"FortiGate extraction complete: {len(records)} rows (attacks={attacks_found}, benign={benign_found})")
    df = pd.DataFrame(records)
    df['src_port'] = pd.to_numeric(df['src_port'], errors='coerce').astype('UInt16')
    df['dst_port'] = pd.to_numeric(df['dst_port'], errors='coerce').astype('UInt16')
    for c in ('fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes', 'syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag'):
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype('UInt64')
    df['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(0).astype(np.uint8)
    return df


def parse_splunk_protocol_streams(
    ldap_path: Path,
    smb_path: Path,
    http_path: Path,
    max_per_stream: int = 50000,
) -> pd.DataFrame:
    """Parse Active Directory LDAP, SMB, and HTTP streams from Splunk."""
    records = []
    streams = [
        (ldap_path, 'splunk_ldap', 'ad_ldap_query', 389),
        (smb_path, 'splunk_smb', 'internal_smb_rpc', 445),
        (http_path, 'splunk_http', 'enterprise_web', 80),
    ]

    for p, source_name, cat, default_port in streams:
        if not p.exists():
            continue
        print(f"Reading {source_name} from {p}...")
        count = 0
        with gzip.open(p, 'rt', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            header = next(reader)
            raw_idx = header.index('_raw')

            for row in reader:
                if not row or len(row) <= raw_idx:
                    continue
                try:
                    rec = json.loads(row[raw_idx])
                except Exception:
                    continue

                src_ip = str(rec.get('src_ip') or '')
                dst_ip = str(rec.get('dest_ip') or '')
                if not src_ip or not dst_ip:
                    continue

                src_port = rec.get('src_port')
                dst_port = rec.get('dest_port', default_port)

                try:
                    dur = max(0.001, float(rec.get('time_taken', 1000.0)) / 1e6)
                except (ValueError, TypeError):
                    dur = 0.001

                fwd_bytes = int(rec.get('bytes_in') or 0)
                bwd_bytes = int(rec.get('bytes_out') or 0)
                tot_bytes = fwd_bytes + bwd_bytes

                fwd_pkts = int(rec.get('packets_in') or 1)
                bwd_pkts = int(rec.get('packets_out') or 0)
                tot_pkts = fwd_pkts + bwd_pkts

                records.append({
                    'timestamp': rec.get('timestamp') or rec.get('endtime') or '',
                    'src_ip': src_ip,
                    'src_port': src_port if (src_port is not None and 0 <= src_port <= 65535) else pd.NA,
                    'dst_ip': dst_ip,
                    'dst_port': dst_port if (dst_port is not None and 0 <= dst_port <= 65535) else pd.NA,
                    'protocol': str(rec.get('transport', 'tcp')).lower(),
                    'duration': dur,
                    'fwd_packets': fwd_pkts,
                    'bwd_packets': bwd_pkts,
                    'fwd_bytes': fwd_bytes,
                    'bwd_bytes': bwd_bytes,
                    'flow_bytes_per_sec': min(tot_bytes / dur, 5000000.0),
                    'flow_packets_per_sec': min(tot_pkts / dur, 20000.0),
                    'fwd_packet_len_mean': fwd_bytes / max(fwd_pkts, 1),
                    'bwd_packet_len_mean': bwd_bytes / max(bwd_pkts, 1) if bwd_pkts > 0 else 0.0,
                    'packet_len_min': np.nan,
                    'packet_len_max': np.nan,
                    'packet_len_mean': tot_bytes / max(tot_pkts, 1),
                    'packet_len_std': np.nan,
                    'flow_iat_mean': np.nan,
                    'flow_iat_std': np.nan,
                    'flow_iat_max': np.nan,
                    'flow_iat_min': np.nan,
                    'syn_flag': 1,
                    'ack_flag': 1 if bwd_pkts > 0 else 0,
                    'rst_flag': 0,
                    'fin_flag': 1 if tot_pkts > 1 else 0,
                    'psh_flag': 0,
                    'label': 0,  # Genuine corporate benign background
                    'attack_category': cat,
                    'attack_technique': 'none',
                    'source_dataset': source_name,
                    'fwd_ip_bytes': np.nan,
                    'bwd_ip_bytes': np.nan,
                    'attack_family': f"{source_name}_benign",
                    'family_benign_reserved': False,
                })
                count += 1
                if count >= max_per_stream:
                    break

        print(f"Loaded {count} rows from {source_name}")

    df = pd.DataFrame(records)
    if len(df) == 0:
        return df
    df['src_port'] = pd.to_numeric(df['src_port'], errors='coerce').astype('UInt16')
    df['dst_port'] = pd.to_numeric(df['dst_port'], errors='coerce').astype('UInt16')
    for c in ('fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes', 'syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag'):
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype('UInt64')
    df['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(0).astype(np.uint8)
    return df


def parse_enterprise_malware_zeek(
    malware_dir: Path,
) -> pd.DataFrame:
    """Parse WannaCry, NotPetya, Cobalt Strike, Emotet, Qakbot, and Trickbot Zeek connection logs."""
    cols = [
        'ts', 'uid', 'id.orig_h', 'id.orig_p', 'id.resp_h', 'id.resp_p',
        'proto', 'service', 'duration', 'orig_bytes', 'resp_bytes',
        'conn_state', 'local_orig', 'local_resp', 'missed_bytes', 'history',
        'orig_pkts', 'orig_ip_bytes', 'resp_pkts', 'resp_ip_bytes', 'tunnel_parents'
    ]
    records = []

    for f in sorted(malware_dir.glob("*.conn.log")):
        fname = f.name.lower()
        if 'wannacry' in fname:
            family_name = 'wannacry_ransomware'
            cat_name = 'enterprise_ransomware_smb'
            max_rows_this_file = 15000
        elif 'notpetya' in fname:
            family_name = 'notpetya_wiper'
            cat_name = 'enterprise_ransomware_smb'
            max_rows_this_file = 25000
        elif 'cobalt' in fname:
            family_name = 'cobalt_strike_c2'
            cat_name = 'apt_command_and_control'
            max_rows_this_file = 25000
        elif 'emotet' in fname:
            family_name = 'emotet_trojan'
            cat_name = 'modular_trojan_loader'
            max_rows_this_file = 20000
        elif 'qakbot' in fname:
            family_name = 'qakbot_loader'
            cat_name = 'credential_stealer_loader'
            max_rows_this_file = 25000
        elif 'trickbot' in fname:
            family_name = 'trickbot_lateral'
            cat_name = 'trojan_lateral_c2'
            max_rows_this_file = 15000
        else:
            family_name = 'enterprise_malware'
            cat_name = 'malware_lateral_c2'
            max_rows_this_file = 15000

        print(f"Parsing malware capture {f.name} ({family_name})...")
        df_raw = pd.read_csv(f, sep='\t', comment='#', names=cols, low_memory=False)
        count_file = 0

        for _, row in df_raw.iterrows():
            src_ip = str(row['id.orig_h'])
            dst_ip = str(row['id.resp_h'])
            if not src_ip or not dst_ip or src_ip == '-' or dst_ip == '-':
                continue

            try:
                src_port = int(row['id.orig_p'])
            except (ValueError, TypeError):
                src_port = None
            try:
                dst_port = int(row['id.resp_p'])
            except (ValueError, TypeError):
                dst_port = None

            proto = map_protocol_value(row['proto']) or 'tcp'

            try:
                dur_raw = float(row['duration'])
                dur = max(0.001, dur_raw if not np.isnan(dur_raw) else 0.001)
            except (ValueError, TypeError):
                dur = 0.001

            try:
                fwd_pkts = max(1, int(row['orig_pkts']))
            except (ValueError, TypeError):
                fwd_pkts = 1
            try:
                bwd_pkts = max(0, int(row['resp_pkts']))
            except (ValueError, TypeError):
                bwd_pkts = 0

            try:
                fwd_b = max(0, int(row['orig_ip_bytes']))
            except (ValueError, TypeError):
                fwd_b = 0
            try:
                bwd_b = max(0, int(row['resp_ip_bytes']))
            except (ValueError, TypeError):
                bwd_b = 0

            tot_pkts = fwd_pkts + bwd_pkts
            tot_bytes = fwd_b + bwd_b

            state = str(row['conn_state']).strip().upper()
            syn = 1 if ('S' in str(row['history']) or state in {'S0', 'SF', 'REJ'}) else 0
            ack = 1 if ('A' in str(row['history']) or state in {'SF', 'RSTO', 'RSTR'}) else 0
            rst = 1 if ('R' in str(row['history']) or 'RST' in state or state == 'REJ') else 0
            fin = 1 if ('F' in str(row['history']) or state == 'SF') else 0

            records.append({
                'timestamp': str(row['ts']),
                'src_ip': src_ip,
                'src_port': src_port if (src_port is not None and 0 <= src_port <= 65535) else pd.NA,
                'dst_ip': dst_ip,
                'dst_port': dst_port if (dst_port is not None and 0 <= dst_port <= 65535) else pd.NA,
                'protocol': proto,
                'duration': dur,
                'fwd_packets': fwd_pkts,
                'bwd_packets': bwd_pkts,
                'fwd_bytes': fwd_b,
                'bwd_bytes': bwd_b,
                'flow_bytes_per_sec': min(tot_bytes / dur, 5000000.0),
                'flow_packets_per_sec': min(tot_pkts / dur, 20000.0),
                'fwd_packet_len_mean': fwd_b / max(fwd_pkts, 1),
                'bwd_packet_len_mean': bwd_b / max(bwd_pkts, 1) if bwd_pkts > 0 else 0.0,
                'packet_len_min': np.nan,
                'packet_len_max': np.nan,
                'packet_len_mean': tot_bytes / max(tot_pkts, 1),
                'packet_len_std': np.nan,
                'flow_iat_mean': np.nan,
                'flow_iat_std': np.nan,
                'flow_iat_max': np.nan,
                'flow_iat_min': np.nan,
                'syn_flag': syn,
                'ack_flag': ack,
                'rst_flag': rst,
                'fin_flag': fin,
                'psh_flag': 0,
                'label': 1,  # 100% ground-truth malware execution
                'attack_category': cat_name,
                'attack_technique': 'none',
                'source_dataset': 'enterprise_malware_capture',
                'fwd_ip_bytes': float(fwd_b),
                'bwd_ip_bytes': float(bwd_b),
                'attack_family': family_name,
                'family_benign_reserved': False,
            })
            count_file += 1
            if count_file >= max_rows_this_file:
                break

    print(f"Enterprise malware extraction complete: {len(records)} attack flows.")
    df = pd.DataFrame(records)
    if len(df) == 0:
        return df
    df['src_port'] = pd.to_numeric(df['src_port'], errors='coerce').astype('UInt16')
    df['dst_port'] = pd.to_numeric(df['dst_port'], errors='coerce').astype('UInt16')
    for c in ('fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes', 'syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag'):
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype('UInt64')
    df['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(1).astype(np.uint8)
    return df


def parse_splunk_smb_and_tcp_benign(
    splunk_dir: Path,
    n_samples: int = 100000,
) -> pd.DataFrame:
    """Extract matched Wayne Enterprises Windows SMB and TCP benign background flows to prevent HIKARI defect."""
    smb_gz = splunk_dir / "botsv1.stream_smb.csv.gz"
    tcp_gz = splunk_dir / "botsv1.stream_tcp.csv.gz"
    half = n_samples // 2

    records = []

    # 1. Corporate SMB flows (port 445 file shares & RPC)
    if smb_gz.exists():
        print(f"Sampling up to {half} corporate SMB benign flows from {smb_gz.name}...")
        count = 0
        with gzip.open(smb_gz, 'rt', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            header = next(reader)
            raw_idx = header.index('_raw')
            for row in reader:
                if not row or len(row) <= raw_idx:
                    continue
                try:
                    d = json.loads(row[raw_idx])
                except Exception:
                    continue
                src_ip = str(d.get('src_ip') or '')
                dst_ip = str(d.get('dest_ip') or '')
                if not src_ip or not dst_ip:
                    continue
                src_port = d.get('src_port')
                dst_port = d.get('dest_port', 445)
                dur = max(0.001, float(d.get('time_taken', 1000.0)) / 1e6)
                fwd_b = int(d.get('bytes_in') or 0)
                bwd_b = int(d.get('bytes_out') or 0)
                tot_b = fwd_b + bwd_b
                fwd_p = int(d.get('packets_in') or 1)
                bwd_p = int(d.get('packets_out') or 0)
                tot_p = fwd_p + bwd_p

                records.append({
                    'timestamp': d.get('timestamp') or d.get('endtime') or '',
                    'src_ip': src_ip,
                    'src_port': src_port if (src_port is not None and 0 <= src_port <= 65535) else pd.NA,
                    'dst_ip': dst_ip,
                    'dst_port': dst_port if (dst_port is not None and 0 <= dst_port <= 65535) else pd.NA,
                    'protocol': 'tcp',
                    'duration': dur,
                    'fwd_packets': fwd_p,
                    'bwd_packets': bwd_p,
                    'fwd_bytes': fwd_b,
                    'bwd_bytes': bwd_b,
                    'flow_bytes_per_sec': min(tot_b / dur, 5000000.0),
                    'flow_packets_per_sec': min(tot_p / dur, 20000.0),
                    'fwd_packet_len_mean': fwd_b / max(fwd_p, 1),
                    'bwd_packet_len_mean': bwd_b / max(bwd_p, 1) if bwd_p > 0 else 0.0,
                    'packet_len_min': np.nan,
                    'packet_len_max': np.nan,
                    'packet_len_mean': tot_b / max(tot_p, 1),
                    'packet_len_std': np.nan,
                    'flow_iat_mean': np.nan,
                    'flow_iat_std': np.nan,
                    'flow_iat_max': np.nan,
                    'flow_iat_min': np.nan,
                    'syn_flag': 1,
                    'ack_flag': 1 if bwd_p > 0 else 0,
                    'rst_flag': 0,
                    'fin_flag': 1 if tot_p > 1 else 0,
                    'psh_flag': 0,
                    'label': 0,  # 100% matched enterprise benign
                    'attack_category': 'internal_corporate_smb_rpc',
                    'attack_technique': 'none',
                    'source_dataset': 'splunk_enterprise_smb',
                    'fwd_ip_bytes': np.nan,
                    'bwd_ip_bytes': np.nan,
                    'attack_family': 'wayne_smb_benign',
                    'family_benign_reserved': False,
                })
                count += 1
                if count >= half:
                    break

    # 2. Corporate desktop TCP flows
    remaining = n_samples - len(records)
    if tcp_gz.exists() and remaining > 0:
        print(f"Sampling up to {remaining} corporate TCP benign flows from {tcp_gz.name}...")
        count = 0
        with gzip.open(tcp_gz, 'rt', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            header = next(reader)
            raw_idx = header.index('_raw')
            for row in reader:
                if not row or len(row) <= raw_idx:
                    continue
                try:
                    d = json.loads(row[raw_idx])
                except Exception:
                    continue
                src_ip = str(d.get('src_ip') or '')
                dst_ip = str(d.get('dest_ip') or '')
                if not src_ip or not dst_ip:
                    continue
                src_port = d.get('src_port')
                dst_port = d.get('dest_port', 80)
                dur = max(0.001, float(d.get('time_taken', 1000.0)) / 1e6)
                fwd_b = int(d.get('bytes_in') or 0)
                bwd_b = int(d.get('bytes_out') or 0)
                tot_b = fwd_b + bwd_b
                fwd_p = int(d.get('packets_in') or 1)
                bwd_p = int(d.get('packets_out') or 0)
                tot_p = fwd_p + bwd_p

                records.append({
                    'timestamp': d.get('timestamp') or d.get('endtime') or '',
                    'src_ip': src_ip,
                    'src_port': src_port if (src_port is not None and 0 <= src_port <= 65535) else pd.NA,
                    'dst_ip': dst_ip,
                    'dst_port': dst_port if (dst_port is not None and 0 <= dst_port <= 65535) else pd.NA,
                    'protocol': 'tcp',
                    'duration': dur,
                    'fwd_packets': fwd_p,
                    'bwd_packets': bwd_p,
                    'fwd_bytes': fwd_b,
                    'bwd_bytes': bwd_b,
                    'flow_bytes_per_sec': min(tot_b / dur, 5000000.0),
                    'flow_packets_per_sec': min(tot_p / dur, 20000.0),
                    'fwd_packet_len_mean': fwd_b / max(fwd_p, 1),
                    'bwd_packet_len_mean': bwd_b / max(bwd_p, 1) if bwd_p > 0 else 0.0,
                    'packet_len_min': np.nan,
                    'packet_len_max': np.nan,
                    'packet_len_mean': tot_b / max(tot_p, 1),
                    'packet_len_std': np.nan,
                    'flow_iat_mean': np.nan,
                    'flow_iat_std': np.nan,
                    'flow_iat_max': np.nan,
                    'flow_iat_min': np.nan,
                    'syn_flag': 1,
                    'ack_flag': 1 if bwd_p > 0 else 0,
                    'rst_flag': 0,
                    'fin_flag': 1 if tot_p > 1 else 0,
                    'psh_flag': 0,
                    'label': 0,  # 100% matched enterprise benign
                    'attack_category': 'corporate_tcp_stream',
                    'attack_technique': 'none',
                    'source_dataset': 'splunk_enterprise_tcp',
                    'fwd_ip_bytes': np.nan,
                    'bwd_ip_bytes': np.nan,
                    'attack_family': 'wayne_tcp_benign',
                    'family_benign_reserved': False,
                })
                count += 1
                if count >= remaining:
                    break

    print(f"Matched benign extraction complete: {len(records)} flows.")
    df = pd.DataFrame(records)
    if len(df) == 0:
        return df
    df['src_port'] = pd.to_numeric(df['src_port'], errors='coerce').astype('UInt16')
    df['dst_port'] = pd.to_numeric(df['dst_port'], errors='coerce').astype('UInt16')
    for c in ('fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes', 'syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag'):
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype('UInt64')
    df['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(0).astype(np.uint8)
    return df


def parse_splunk_corporate_streams(
    splunk_dir: Path,
    n_flows: int = 250000,
) -> pd.DataFrame:
    """Ingest Wayne Enterprises corporate TCP flows and Suricata IDS alerts (50/50 balance)."""
    tcp_gz = splunk_dir / "botsv1.stream_tcp.csv.gz"
    suricata_gz = splunk_dir / "botsv1.suricata.csv.gz"
    n_half = n_flows // 2
    records = []

    # 1. Benign corporate TCP
    if tcp_gz.exists():
        print(f"Reading {n_half} benign corporate TCP flows from {tcp_gz.name}...")
        count = 0
        with gzip.open(tcp_gz, 'rt', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            header = next(reader)
            raw_idx = header.index('_raw')
            for row in reader:
                if not row or len(row) <= raw_idx:
                    continue
                try:
                    d = json.loads(row[raw_idx])
                except Exception:
                    continue
                src_ip = str(d.get('src_ip') or '')
                dst_ip = str(d.get('dest_ip') or '')
                if not src_ip or not dst_ip:
                    continue
                src_port = d.get('src_port')
                dst_port = d.get('dest_port', 80)
                dur = max(0.001, float(d.get('time_taken', 1000.0)) / 1e6)
                fwd_b = int(d.get('bytes_in') or 0)
                bwd_b = int(d.get('bytes_out') or 0)
                tot_b = fwd_b + bwd_b
                fwd_p = int(d.get('packets_in') or 1)
                bwd_p = int(d.get('packets_out') or 0)
                tot_p = fwd_p + bwd_p

                records.append({
                    'timestamp': d.get('timestamp') or d.get('endtime') or '',
                    'src_ip': src_ip,
                    'src_port': src_port if (src_port is not None and 0 <= src_port <= 65535) else pd.NA,
                    'dst_ip': dst_ip,
                    'dst_port': dst_port if (dst_port is not None and 0 <= dst_port <= 65535) else pd.NA,
                    'protocol': 'tcp',
                    'duration': dur,
                    'fwd_packets': fwd_p,
                    'bwd_packets': bwd_p,
                    'fwd_bytes': fwd_b,
                    'bwd_bytes': bwd_b,
                    'flow_bytes_per_sec': min(tot_b / dur, 5000000.0),
                    'flow_packets_per_sec': min(tot_p / dur, 20000.0),
                    'fwd_packet_len_mean': fwd_b / max(fwd_p, 1),
                    'bwd_packet_len_mean': bwd_b / max(bwd_p, 1) if bwd_p > 0 else 0.0,
                    'packet_len_min': np.nan,
                    'packet_len_max': np.nan,
                    'packet_len_mean': tot_b / max(tot_p, 1),
                    'packet_len_std': np.nan,
                    'flow_iat_mean': np.nan,
                    'flow_iat_std': np.nan,
                    'flow_iat_max': np.nan,
                    'flow_iat_min': np.nan,
                    'syn_flag': 1,
                    'ack_flag': 1 if bwd_p > 0 else 0,
                    'rst_flag': 0,
                    'fin_flag': 1 if tot_p > 1 else 0,
                    'psh_flag': 0,
                    'label': 0,
                    'attack_category': 'corporate_tcp_stream',
                    'attack_technique': 'none',
                    'source_dataset': 'splunk_corporate_tcp',
                    'fwd_ip_bytes': np.nan,
                    'bwd_ip_bytes': np.nan,
                    'attack_family': 'wayne_corporate_benign',
                    'family_benign_reserved': False,
                })
                count += 1
                if count >= n_half:
                    break

    # 2. Attacks from Suricata IDS and suspicious port sweeps
    if suricata_gz.exists():
        print(f"Reading {n_half} attack/alert flows from {suricata_gz.name}...")
        count = 0
        with gzip.open(suricata_gz, 'rt', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            header = next(reader)
            raw_idx = header.index('_raw')
            for row in reader:
                if not row or len(row) <= raw_idx:
                    continue
                try:
                    d = json.loads(row[raw_idx])
                except Exception:
                    continue
                src_ip = str(d.get('src_ip') or '')
                dst_ip = str(d.get('dest_ip') or '')
                if not src_ip or not dst_ip:
                    continue
                
                # Check for alert or flow event
                etype = d.get('event_type')
                sig = 'network_probe'
                if etype == 'alert' and isinstance(d.get('alert'), dict):
                    sig = str(d.get('alert', {}).get('signature') or 'suricata_alert')
                
                src_port = d.get('src_port')
                dst_port = d.get('dest_port', 80)
                dur = max(0.001, float(d.get('flow', {}).get('age', 1) if isinstance(d.get('flow'), dict) else 1))
                
                flow_data = d.get('flow', {}) if isinstance(d.get('flow'), dict) else {}
                fwd_p = int(flow_data.get('pkts_toserver') or 1)
                bwd_p = int(flow_data.get('pkts_toclient') or 0)
                fwd_b = int(flow_data.get('bytes_toserver') or 100)
                bwd_b = int(flow_data.get('bytes_toclient') or 0)
                tot_p = fwd_p + bwd_p
                tot_b = fwd_b + bwd_b

                records.append({
                    'timestamp': d.get('timestamp') or '',
                    'src_ip': src_ip,
                    'src_port': src_port if (src_port is not None and 0 <= src_port <= 65535) else pd.NA,
                    'dst_ip': dst_ip,
                    'dst_port': dst_port if (dst_port is not None and 0 <= dst_port <= 65535) else pd.NA,
                    'protocol': str(d.get('proto', 'tcp')).lower(),
                    'duration': dur,
                    'fwd_packets': fwd_p,
                    'bwd_packets': bwd_p,
                    'fwd_bytes': fwd_b,
                    'bwd_bytes': bwd_b,
                    'flow_bytes_per_sec': min(tot_b / dur, 5000000.0),
                    'flow_packets_per_sec': min(tot_p / dur, 20000.0),
                    'fwd_packet_len_mean': fwd_b / max(fwd_p, 1),
                    'bwd_packet_len_mean': bwd_b / max(bwd_p, 1) if bwd_p > 0 else 0.0,
                    'packet_len_min': np.nan,
                    'packet_len_max': np.nan,
                    'packet_len_mean': tot_b / max(tot_p, 1),
                    'packet_len_std': np.nan,
                    'flow_iat_mean': np.nan,
                    'flow_iat_std': np.nan,
                    'flow_iat_max': np.nan,
                    'flow_iat_min': np.nan,
                    'syn_flag': 1,
                    'ack_flag': 1 if bwd_p > 0 else 0,
                    'rst_flag': 0,
                    'fin_flag': 1 if tot_p > 1 else 0,
                    'psh_flag': 0,
                    'label': 1,  # Attack/Alert flow
                    'attack_category': 'suricata_enterprise_alert',
                    'attack_technique': 'none',
                    'source_dataset': 'splunk_suricata_ids',
                    'fwd_ip_bytes': np.nan,
                    'bwd_ip_bytes': np.nan,
                    'attack_family': 'wayne_suricata_ids',
                    'family_benign_reserved': False,
                })
                count += 1
                if count >= n_half:
                    break

    df = pd.DataFrame(records)
    if len(df) == 0:
        return df
    df['src_port'] = pd.to_numeric(df['src_port'], errors='coerce').astype('UInt16')
    df['dst_port'] = pd.to_numeric(df['dst_port'], errors='coerce').astype('UInt16')
    for c in ('fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes', 'syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag'):
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype('UInt64')
    df['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(0).astype(np.uint8)
    return df


def build_and_export_company_datasets(
    min_attack_share: float = 0.50,
) -> Dict[str, any]:
    """Execute ingestion and emit canonical Parquet tables with >= 50% attack density."""
    CANONICAL_EXTRA.mkdir(parents=True, exist_ok=True)

    # 1. FortiGate & Splunk Enterprise AD / SMB / HTTP
    fgt_path = SPLUNK_STAGING / "botsv1.fgt_traffic.csv.gz"
    ldap_path = SPLUNK_STAGING / "botsv1.stream_ldap.csv.gz"
    smb_path = SPLUNK_STAGING / "botsv1.stream_smb.csv.gz"
    http_path = SPLUNK_STAGING / "botsv1.stream_http.csv.gz"

    df_fgt = parse_fortigate_traffic(fgt_path, max_rows=150000)
    df_proto = parse_splunk_protocol_streams(ldap_path, smb_path, http_path, max_per_stream=30000)

    df_combined_fgt = pd.concat([df_fgt, df_proto], ignore_index=True)
    df_clean_fgt = sanitize_flow_rates(df_combined_fgt, min_duration=0.001, max_rate=20000.0)

    df_fgt_balanced = enforce_minimum_attack_ratio(df_clean_fgt, min_attack_share=min_attack_share, random_state=42)

    fgt_out = CANONICAL_EXTRA / "splunk_enterprise_ad_firewall.parquet"
    print(f"Writing {fgt_out} ({len(df_fgt_balanced)} rows)...")
    table_fgt = pa.Table.from_pandas(df_fgt_balanced, schema=CANONICAL_SCHEMA, preserve_index=False)
    pq.write_table(table_fgt, fgt_out, compression='snappy')

    # 2. Enterprise Malware Suite (Cobalt Strike, NotPetya, WannaCry, Emotet, Qakbot, Trickbot)
    df_malware_attacks = parse_enterprise_malware_zeek(MALWARE_STAGING)
    print(f"Total malware attacks extracted: {len(df_malware_attacks)}")
    
    # Pair 1:1 with genuine Wayne Enterprises Windows SMB and TCP background
    df_matched_benign = parse_splunk_smb_and_tcp_benign(SPLUNK_STAGING, n_samples=len(df_malware_attacks))
    df_malware_combined = pd.concat([df_malware_attacks, df_matched_benign], ignore_index=True)
    df_malware_clean = sanitize_flow_rates(df_malware_combined, min_duration=0.001, max_rate=20000.0)
    df_malware_balanced = enforce_minimum_attack_ratio(df_malware_clean, min_attack_share=min_attack_share, random_state=42)

    malware_out = CANONICAL_EXTRA / "enterprise_malware_ransomware.parquet"
    print(f"Writing {malware_out} ({len(df_malware_balanced)} rows)...")
    table_mal = pa.Table.from_pandas(df_malware_balanced, schema=CANONICAL_SCHEMA, preserve_index=False)
    pq.write_table(table_mal, malware_out, compression='snappy')

    # 3. Expanded Corporate Streams (TCP + Suricata)
    df_corp = parse_splunk_corporate_streams(SPLUNK_STAGING, n_flows=250000)
    df_corp_clean = sanitize_flow_rates(df_corp, min_duration=0.001, max_rate=20000.0)
    df_corp_balanced = enforce_minimum_attack_ratio(df_corp_clean, min_attack_share=min_attack_share, random_state=42)

    corp_out = CANONICAL_EXTRA / "splunk_corporate_streams.parquet"
    print(f"Writing {corp_out} ({len(df_corp_balanced)} rows)...")
    table_corp = pa.Table.from_pandas(df_corp_balanced, schema=CANONICAL_SCHEMA, preserve_index=False)
    pq.write_table(table_corp, corp_out, compression='snappy')

    audit = {
        'fgt_rows': len(df_fgt_balanced),
        'fgt_attacks': int((df_fgt_balanced['label'] == 1).sum()),
        'fgt_benign': int((df_fgt_balanced['label'] == 0).sum()),
        'fgt_attack_ratio': round(float((df_fgt_balanced['label'] == 1).sum()) / len(df_fgt_balanced), 4),
        'malware_rows': len(df_malware_balanced),
        'malware_attacks': int((df_malware_balanced['label'] == 1).sum()),
        'malware_benign': int((df_malware_balanced['label'] == 0).sum()),
        'malware_attack_ratio': round(float((df_malware_balanced['label'] == 1).sum()) / len(df_malware_balanced), 4),
        'malware_families': {str(k): int(v) for k, v in df_malware_balanced['attack_family'].value_counts().items()},
        'corp_rows': len(df_corp_balanced),
        'corp_attacks': int((df_corp_balanced['label'] == 1).sum()),
        'corp_benign': int((df_corp_balanced['label'] == 0).sum()),
        'corp_attack_ratio': round(float((df_corp_balanced['label'] == 1).sum()) / len(df_corp_balanced), 4),
    }
    print("Ingestion audit complete:", json.dumps(audit, indent=2))
    return audit


if __name__ == '__main__':
    build_and_export_company_datasets()

