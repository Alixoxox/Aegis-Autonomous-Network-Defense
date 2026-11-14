"""Enterprise and commercial dataset ingestion adapter for Aegis IDS.

Ingests commercial enterprise network telemetry (NetFlow v9/IPFIX, Splunk Stream,
Zeek conn logs, LANL authentication/flow traces) into the canonical 36-column
corpus schema with:
1. Schema-invariant mapping to canonical 32/36 features.
2. TCP flag bitmask unpacking (0x02 SYN, 0x10 ACK, 0x04 RST, etc.).
3. Zeek connection state decoding (S0, SF, REJ, RSTO, etc.).
4. RFC 1918 private address & East-West lateral movement identification.
5. Microsecond duration rate clamping (sanitize_flow_rates).
6. Mandatory minimum attack ratio enforcement (>= 50% attack density).
"""

from collections import Counter
import ipaddress
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.preProcessing.feature_engineering.pipeline import sanitize_flow_rates
from data.preProcessing.utils.cleaning import CANONICAL_COLUMNS, PROTOCOLS

_STRING_COLS = (
    'timestamp', 'src_ip', 'dst_ip', 'protocol', 'attack_category',
    'attack_technique', 'source_dataset', 'attack_family',
)
_UINT16_COLS = ('src_port', 'dst_port')
_UINT64_COLS = (
    'fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes',
    'syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag',
)
_FLOAT64_COLS = (
    'duration', 'flow_bytes_per_sec', 'flow_packets_per_sec',
    'fwd_packet_len_mean', 'bwd_packet_len_mean',
    'packet_len_min', 'packet_len_max', 'packet_len_mean', 'packet_len_std',
    'flow_iat_mean', 'flow_iat_std', 'flow_iat_max', 'flow_iat_min',
    'fwd_ip_bytes', 'bwd_ip_bytes',
)

CANONICAL_SCHEMA = pa.schema([
    ('timestamp', pa.string()), ('src_ip', pa.string()), ('src_port', pa.uint16()),
    ('dst_ip', pa.string()), ('dst_port', pa.uint16()), ('protocol', pa.string()),
    ('duration', pa.float64()), ('fwd_packets', pa.uint64()), ('bwd_packets', pa.uint64()),
    ('fwd_bytes', pa.uint64()), ('bwd_bytes', pa.uint64()), ('flow_bytes_per_sec', pa.float64()),
    ('flow_packets_per_sec', pa.float64()), ('fwd_packet_len_mean', pa.float64()),
    ('bwd_packet_len_mean', pa.float64()), ('packet_len_min', pa.float64()),
    ('packet_len_max', pa.float64()), ('packet_len_mean', pa.float64()),
    ('packet_len_std', pa.float64()), ('flow_iat_mean', pa.float64()),
    ('flow_iat_std', pa.float64()), ('flow_iat_max', pa.float64()), ('flow_iat_min', pa.float64()),
    ('syn_flag', pa.uint64()), ('ack_flag', pa.uint64()), ('rst_flag', pa.uint64()),
    ('fin_flag', pa.uint64()), ('psh_flag', pa.uint64()), ('label', pa.uint8()),
    ('attack_category', pa.string()), ('attack_technique', pa.string()),
    ('source_dataset', pa.string()), ('fwd_ip_bytes', pa.float64()),
    ('bwd_ip_bytes', pa.float64()), ('attack_family', pa.string()),
    ('family_benign_reserved', pa.bool_()),
])

TCP_FLAG_MASKS = {
    'fin_flag': 0x01,
    'syn_flag': 0x02,
    'rst_flag': 0x04,
    'psh_flag': 0x08,
    'ack_flag': 0x10,
    'urg_flag': 0x20,
    'ece_flag': 0x40,
    'cwr_flag': 0x80,
}

ZEEK_STATE_FLAGS = {
    'S0': {'syn_flag': 1, 'ack_flag': 0, 'rst_flag': 0, 'fin_flag': 0, 'psh_flag': 0},
    'S1': {'syn_flag': 1, 'ack_flag': 1, 'rst_flag': 0, 'fin_flag': 0, 'psh_flag': 0},
    'SF': {'syn_flag': 1, 'ack_flag': 1, 'rst_flag': 0, 'fin_flag': 1, 'psh_flag': 0},
    'REJ': {'syn_flag': 1, 'ack_flag': 0, 'rst_flag': 1, 'fin_flag': 0, 'psh_flag': 0},
    'S2': {'syn_flag': 1, 'ack_flag': 1, 'rst_flag': 0, 'fin_flag': 0, 'psh_flag': 0},
    'S3': {'syn_flag': 1, 'ack_flag': 1, 'rst_flag': 0, 'fin_flag': 0, 'psh_flag': 0},
    'RSTO': {'syn_flag': 1, 'ack_flag': 1, 'rst_flag': 1, 'fin_flag': 0, 'psh_flag': 0},
    'RSTR': {'syn_flag': 1, 'ack_flag': 1, 'rst_flag': 1, 'fin_flag': 0, 'psh_flag': 0},
    'RSTOS0': {'syn_flag': 1, 'ack_flag': 0, 'rst_flag': 1, 'fin_flag': 0, 'psh_flag': 0},
    'RSTRH': {'syn_flag': 1, 'ack_flag': 0, 'rst_flag': 1, 'fin_flag': 0, 'psh_flag': 0},
    'SH': {'syn_flag': 1, 'ack_flag': 0, 'rst_flag': 1, 'fin_flag': 0, 'psh_flag': 0},
    'SHR': {'syn_flag': 1, 'ack_flag': 0, 'rst_flag': 1, 'fin_flag': 0, 'psh_flag': 0},
    'OTH': {'syn_flag': 0, 'ack_flag': 0, 'rst_flag': 0, 'fin_flag': 0, 'psh_flag': 0},
}


def unpack_tcp_flags_bitmask(series: pd.Series) -> Dict[str, pd.Series]:
    """Unpack an integer or hex TCP flag bitmask into individual flag Series."""
    def to_int_or_none(v):
        if pd.isna(v):
            return None
        try:
            if isinstance(v, str):
                s = v.strip()
                if s.startswith(('0x', '0X')):
                    return int(s, 16)
                return int(float(s))
            return int(v)
        except (ValueError, TypeError, OverflowError):
            return None

    int_vals = [to_int_or_none(x) for x in series]
    unpacked = {}
    for flag_name, mask in TCP_FLAG_MASKS.items():
        flag_list = [
            (1 if (val & mask) != 0 else 0) if val is not None else pd.NA
            for val in int_vals
        ]
        unpacked[flag_name] = pd.Series(flag_list, index=series.index, dtype='UInt64')
    return unpacked


def map_zeek_conn_state_flags(series: pd.Series) -> Dict[str, pd.Series]:
    """Decode Zeek conn_state tokens into canonical TCP flag indicator Series."""
    s = series.astype(str).str.strip().str.upper()
    unpacked = {}
    for flag_name in ('syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag'):
        flag_series = s.map(lambda state: ZEEK_STATE_FLAGS.get(state, {}).get(flag_name, 0))
        unpacked[flag_name] = pd.Series(flag_series, index=series.index, dtype='UInt64')
    return unpacked


def is_rfc1918(ip_series: pd.Series) -> pd.Series:
    """Return boolean Series indicating if IP is in RFC 1918 private range."""
    def check_ip(ip_val):
        if pd.isna(ip_val):
            return False
        try:
            ip_obj = ipaddress.ip_address(str(ip_val).strip())
            return ip_obj.is_private
        except ValueError:
            return False
    return ip_series.map(check_ip).astype(bool)


def is_east_west_flow(src_ip: pd.Series, dst_ip: pd.Series) -> pd.Series:
    """Identify East-West lateral movement flows (internal-to-internal)."""
    return is_rfc1918(src_ip) & is_rfc1918(dst_ip)


def map_protocol_value(val: Union[str, int, float]) -> Optional[str]:
    """Convert raw protocol code or token into canonical protocol string."""
    if pd.isna(val):
        return None
    raw = str(val).strip().lower()
    raw = re.sub(r'\.0$', '', raw)
    if raw in PROTOCOLS:
        return PROTOCOLS[raw]
    if raw in {'tcp', 'udp', 'icmp', 'icmpv6', 'arp', 'gre', 'esp'}:
        return raw
    return 'other' if raw not in {'', '-', '?', 'none', 'null', 'nan'} else None


def enforce_minimum_attack_ratio(
    df: pd.DataFrame,
    min_attack_share: float = 0.50,
    random_state: int = 42,
) -> pd.DataFrame:
    """Ensure dataset cohort maintains at least min_attack_share attack density.

    If current attack share is below target, downsamples benign flows while
    strictly retaining 100% of attack flows.
    """
    if 'label' not in df.columns:
        raise ValueError("DataFrame must contain 'label' column (0 for benign, 1 for attack).")

    y = pd.to_numeric(df['label'], errors='coerce').fillna(0).astype(int)
    attack_mask = (y == 1)
    benign_mask = (y == 0)

    n_attacks = int(attack_mask.sum())
    n_benign = int(benign_mask.sum())
    n_total = n_attacks + n_benign

    if n_total == 0 or n_attacks == 0:
        return df

    current_share = n_attacks / n_total
    if current_share >= min_attack_share:
        return df

    # Downsample benign to achieve min_attack_share
    # n_attacks / (n_attacks + target_benign) >= min_attack_share
    # target_benign <= n_attacks * (1 - min_attack_share) / min_attack_share
    target_benign = int(math.floor(n_attacks * (1.0 - min_attack_share) / min_attack_share))
    target_benign = max(0, min(target_benign, n_benign))

    attack_df = df[attack_mask]
    benign_df = df[benign_mask]

    if target_benign < n_benign:
        benign_df = benign_df.sample(n=target_benign, random_state=random_state)

    combined = pd.concat([attack_df, benign_df], axis=0)
    return combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


class EnterpriseDataIngester:
    """Ingester for commercial NetFlow, Splunk Stream, and Zeek enterprise datasets."""

    def __init__(self, schema: Optional[pa.Schema] = None):
        self.schema = schema or CANONICAL_SCHEMA

    def to_canonical_dataframe(
        self,
        raw_df: pd.DataFrame,
        col_map: Dict[str, str],
        *,
        source_dataset: str,
        labels: Union[pd.Series, int],
        attack_categories: Optional[Union[pd.Series, str]] = None,
        attack_families: Optional[Union[pd.Series, str]] = None,
        tcp_flag_bitmask_col: Optional[str] = None,
        zeek_conn_state_col: Optional[str] = None,
        time_scale: float = 1.0,
    ) -> pd.DataFrame:
        """Map raw enterprise telemetry into a 36-column canonical DataFrame."""
        idx = raw_df.index
        out = pd.DataFrame(index=idx)

        # 1. String identity columns
        for col in ('timestamp', 'src_ip', 'dst_ip'):
            src = col_map.get(col)
            if src and src in raw_df:
                out[col] = raw_df[src].astype('string').where(raw_df[src].notna(), None).astype(object)
            else:
                out[col] = pd.Series([None] * len(raw_df), index=idx, dtype=object)

        # Protocol mapping
        proto_src = col_map.get('protocol')
        if proto_src and proto_src in raw_df:
            out['protocol'] = raw_df[proto_src].map(map_protocol_value).astype(object)
        else:
            out['protocol'] = pd.Series([None] * len(raw_df), index=idx, dtype=object)

        # 2. Ports (UInt16)
        for col in _UINT16_COLS:
            src = col_map.get(col)
            if src and src in raw_df:
                p = pd.to_numeric(raw_df[src], errors='coerce')
                valid = p.notna() & (p >= 0) & (p <= 65535)
                res = pd.Series(pd.NA, index=idx, dtype='UInt16')
                if valid.any():
                    res.iloc[np.flatnonzero(valid)] = p[valid].astype(np.uint16)
                out[col] = res
            else:
                out[col] = pd.Series(pd.NA, index=idx, dtype='UInt16')

        # 3. Packet & byte counters (UInt64)
        for col in ('fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes'):
            src = col_map.get(col)
            if src and src in raw_df:
                c = pd.to_numeric(raw_df[src], errors='coerce')
                valid = c.notna() & (c >= 0)
                res = pd.Series(pd.NA, index=idx, dtype='UInt64')
                if valid.any():
                    res.iloc[np.flatnonzero(valid)] = np.rint(c[valid]).astype(np.uint64)
                out[col] = res
            else:
                out[col] = pd.Series(pd.NA, index=idx, dtype='UInt64')

        # 4. TCP Flags
        if tcp_flag_bitmask_col and tcp_flag_bitmask_col in raw_df:
            unpacked = unpack_tcp_flags_bitmask(raw_df[tcp_flag_bitmask_col])
            for flag in ('syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag'):
                out[flag] = unpacked[flag]
        elif zeek_conn_state_col and zeek_conn_state_col in raw_df:
            unpacked = map_zeek_conn_state_flags(raw_df[zeek_conn_state_col])
            for flag in ('syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag'):
                out[flag] = unpacked[flag]
        else:
            for flag in ('syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag'):
                src = col_map.get(flag)
                if src and src in raw_df:
                    f = pd.to_numeric(raw_df[src], errors='coerce')
                    valid = f.notna() & (f >= 0)
                    res = pd.Series(pd.NA, index=idx, dtype='UInt64')
                    if valid.any():
                        res.iloc[np.flatnonzero(valid)] = np.rint(f[valid]).astype(np.uint64)
                    out[flag] = res
                else:
                    out[flag] = pd.Series(0, index=idx, dtype='UInt64')

        # 5. Continuous floats & flow metrics
        scaled_cols = {'duration', 'flow_iat_mean', 'flow_iat_std', 'flow_iat_max', 'flow_iat_min'}
        for col in _FLOAT64_COLS:
            src = col_map.get(col)
            if src and src in raw_df:
                scale = time_scale if col in scaled_cols else 1.0
                arr = pd.to_numeric(raw_df[src], errors='coerce').to_numpy(dtype=np.float64, copy=True) * scale
                arr[~np.isfinite(arr) | (arr < 0)] = np.nan
                out[col] = arr
            else:
                out[col] = np.full(len(raw_df), np.nan, dtype=np.float64)

        # 6. Sanitize flow rates and clamp microsecond durations
        if 'duration' in out.columns:
            dur = pd.to_numeric(out['duration'], errors='coerce').fillna(0.0).to_numpy(dtype=np.float64)
            out['duration'] = np.maximum(dur, 0.001)
        out = sanitize_flow_rates(out, min_duration=0.001, max_rate=20000.0)

        # 7. Labels and metadata
        if isinstance(labels, pd.Series):
            out['label'] = labels.astype(np.uint8)
        else:
            out['label'] = pd.Series(int(labels), index=idx, dtype=np.uint8)

        if isinstance(attack_categories, pd.Series):
            out['attack_category'] = attack_categories.astype(str)
        else:
            default_cat = str(attack_categories) if attack_categories else 'benign'
            out['attack_category'] = pd.Series(default_cat, index=idx, dtype=str)

        out['attack_technique'] = pd.Series('none', index=idx, dtype=str)
        out['source_dataset'] = pd.Series(source_dataset, index=idx, dtype=str)

        if isinstance(attack_families, pd.Series):
            out['attack_family'] = attack_families.astype(str)
        else:
            default_fam = str(attack_families) if attack_families else source_dataset
            out['attack_family'] = pd.Series(default_fam, index=idx, dtype=str)

        out['family_benign_reserved'] = pd.Series(False, index=idx, dtype=bool)

        return out

    def ingest_netflow(
        self,
        raw_df: pd.DataFrame,
        *,
        source_dataset: str = "enterprise_netflow",
        min_attack_share: float = 0.50,
        label_col: str = "label",
        time_unit: str = "ms",
    ) -> pd.DataFrame:
        """Ingest NetFlow v9/IPFIX tabular flows."""
        col_map = {
            'timestamp': 'FIRST_SWITCHED' if 'FIRST_SWITCHED' in raw_df else 'timestamp',
            'src_ip': 'IPV4_SRC_ADDR' if 'IPV4_SRC_ADDR' in raw_df else 'src_ip',
            'dst_ip': 'IPV4_DST_ADDR' if 'IPV4_DST_ADDR' in raw_df else 'dst_ip',
            'src_port': 'L4_SRC_PORT' if 'L4_SRC_PORT' in raw_df else 'src_port',
            'dst_port': 'L4_DST_PORT' if 'L4_DST_PORT' in raw_df else 'dst_port',
            'protocol': 'PROTOCOL' if 'PROTOCOL' in raw_df else 'protocol',
            'fwd_packets': 'IN_PKTS' if 'IN_PKTS' in raw_df else 'fwd_packets',
            'bwd_packets': 'OUT_PKTS' if 'OUT_PKTS' in raw_df else 'bwd_packets',
            'fwd_bytes': 'IN_BYTES' if 'IN_BYTES' in raw_df else 'fwd_bytes',
            'bwd_bytes': 'OUT_BYTES' if 'OUT_BYTES' in raw_df else 'bwd_bytes',
            'duration': 'duration',
        }

        # Calculate duration if FIRST/LAST switched available
        df_work = raw_df.copy()
        if 'FIRST_SWITCHED' in df_work and 'LAST_SWITCHED' in df_work and 'duration' not in df_work:
            t0 = pd.to_numeric(df_work['FIRST_SWITCHED'], errors='coerce')
            t1 = pd.to_numeric(df_work['LAST_SWITCHED'], errors='coerce')
            scale = 0.001 if time_unit == 'ms' else 1.0
            df_work['duration'] = np.maximum(0.0, (t1 - t0) * scale)

        bitmask_col = 'TCP_FLAGS' if 'TCP_FLAGS' in df_work else None
        labels = df_work[label_col] if label_col in df_work else pd.Series(0, index=df_work.index)

        canonical = self.to_canonical_dataframe(
            df_work,
            col_map,
            source_dataset=source_dataset,
            labels=labels,
            tcp_flag_bitmask_col=bitmask_col,
        )

        return enforce_minimum_attack_ratio(canonical, min_attack_share=min_attack_share)

    def ingest_splunk_stream(
        self,
        raw_df: pd.DataFrame,
        *,
        source_dataset: str = "enterprise_splunk",
        min_attack_share: float = 0.50,
        label_col: str = "label",
    ) -> pd.DataFrame:
        """Ingest Splunk Stream event logs."""
        col_map = {
            'timestamp': 'time' if 'time' in raw_df else 'timestamp',
            'src_ip': 'src_ip',
            'dst_ip': 'dest_ip' if 'dest_ip' in raw_df else 'dst_ip',
            'src_port': 'src_port',
            'dst_port': 'dest_port' if 'dest_port' in raw_df else 'dst_port',
            'protocol': 'transport' if 'transport' in raw_df else 'protocol',
            'fwd_packets': 'packets_in' if 'packets_in' in raw_df else 'fwd_packets',
            'bwd_packets': 'packets_out' if 'packets_out' in raw_df else 'bwd_packets',
            'fwd_bytes': 'bytes_in' if 'bytes_in' in raw_df else 'fwd_bytes',
            'bwd_bytes': 'bytes_out' if 'bytes_out' in raw_df else 'bwd_bytes',
            'duration': 'time_taken' if 'time_taken' in raw_df else 'duration',
        }

        bitmask_col = 'tcp_flag' if 'tcp_flag' in raw_df else None
        labels = raw_df[label_col] if label_col in raw_df else pd.Series(0, index=raw_df.index)

        canonical = self.to_canonical_dataframe(
            raw_df,
            col_map,
            source_dataset=source_dataset,
            labels=labels,
            tcp_flag_bitmask_col=bitmask_col,
        )

        return enforce_minimum_attack_ratio(canonical, min_attack_share=min_attack_share)

    def ingest_zeek_conn(
        self,
        raw_df: pd.DataFrame,
        *,
        source_dataset: str = "enterprise_zeek",
        min_attack_share: float = 0.50,
        label_col: str = "label",
    ) -> pd.DataFrame:
        """Ingest Zeek conn.log telemetry."""
        col_map = {
            'timestamp': 'ts',
            'src_ip': 'id.orig_h',
            'dst_ip': 'id.resp_h',
            'src_port': 'id.orig_p',
            'dst_port': 'id.resp_p',
            'protocol': 'proto',
            'fwd_packets': 'orig_pkts',
            'bwd_packets': 'resp_pkts',
            'fwd_bytes': 'orig_bytes',
            'bwd_bytes': 'resp_bytes',
            'duration': 'duration',
        }

        labels = raw_df[label_col] if label_col in raw_df else pd.Series(0, index=raw_df.index)

        canonical = self.to_canonical_dataframe(
            raw_df,
            col_map,
            source_dataset=source_dataset,
            labels=labels,
            zeek_conn_state_col='conn_state' if 'conn_state' in raw_df else None,
        )

        return enforce_minimum_attack_ratio(canonical, min_attack_share=min_attack_share)

