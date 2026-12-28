"""Audited canonical adapters for non-overlapping Stage B attack datasets."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.preProcessing.utils.cleaning import PROTOCOLS

DEFAULT_CANONICAL_REF = Path('data/data_repair_v5/canonical/train.parquet')
DEFAULT_STAGING_DIR = Path(r'C:\Materials\FYDP - Datasets\staging')
DEFAULT_OUT_DIR = Path(r'C:\Materials\FYDP - Datasets\canonical_extra')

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


def slugify_label(value):
    """Normalize raw label/activity text into compact snake_case identifiers."""
    text = re.sub(r'[^a-z0-9]+', '_', str(value).strip().lower()).strip('_')
    return text or 'unknown'


def map_protocol_series(series):
    """Normalize numeric IANA protocol codes or names into canonical protocol tokens."""
    raw = series.astype('string').str.strip().str.lower()
    raw = raw.str.replace(r'\.0$', '', regex=True)
    mapped = raw.map(lambda v: PROTOCOLS.get(v, v) if pd.notna(v) else None)
    bad = {'', '-', '?', 'nan', 'null', 'none', 'na', 'n/a'}
    return mapped.where(~mapped.isin(bad) & mapped.notna(), None).astype(object)


def _clean_nonnegative_float(series, stats, col_name, *, scale=1.0):
    arr = pd.to_numeric(series, errors='coerce').to_numpy(dtype=np.float64, copy=True)
    if scale != 1.0:
        arr = arr * float(scale)
    inf_mask = np.isinf(arr)
    neg_mask = np.isfinite(arr) & (arr < 0)
    if inf_mask.any():
        stats['inf_cleaned'][col_name] += int(inf_mask.sum())
    if neg_mask.any():
        stats['neg_cleaned'][col_name] += int(neg_mask.sum())
    arr[~np.isfinite(arr) | (arr < 0)] = np.nan
    return arr


def _clean_uint_series(series, stats, col_name, *, max_val=None):
    arr = _clean_nonnegative_float(series, stats, col_name, scale=1.0)
    if max_val is not None:
        too_big = np.isfinite(arr) & (arr > float(max_val))
        arr[too_big] = np.nan
    valid = np.isfinite(arr) & ((arr % 1) == 0)
    out = pd.Series(pd.NA, index=series.index, dtype=('UInt16' if max_val == 65535 else 'UInt64'))
    if valid.any():
        out.iloc[np.flatnonzero(valid)] = np.rint(arr[valid]).astype(np.uint64)
    return out


def _init_stats():
    return {
        'rows': 0,
        'benign_rows': 0,
        'attack_rows': 0,
        'protocols': Counter(),
        'categories': Counter(),
        'inf_cleaned': Counter(),
        'neg_cleaned': Counter(),
        'iat_bug_masked': 0,
        'null_counts': Counter(),
        'class_samples': {0: [], 1: []},
    }


def _record_stats(df, stats, *, sample_cap=5000):
    stats['rows'] += len(df)
    y = df['label'].to_numpy(dtype=np.int8, na_value=-1)
    stats['benign_rows'] += int((y == 0).sum())
    stats['attack_rows'] += int((y == 1).sum())
    stats['protocols'].update(df['protocol'].fillna('missing').value_counts().to_dict())
    stats['categories'].update(df['attack_category'].fillna('unknown').value_counts().to_dict())
    for col in ('src_port', 'dst_port', 'duration', 'flow_iat_mean', 'syn_flag'):
        stats['null_counts'][col] += int(df[col].isna().sum())
    for lbl in (0, 1):
        sub = df.loc[y == lbl, ['duration', 'fwd_packets', 'bwd_packets', 'flow_packets_per_sec', 'syn_flag']]
        if len(sub) and sum(len(s) for s in stats['class_samples'][lbl]) < sample_cap:
            stats['class_samples'][lbl].append(sub.iloc[: max(1, sample_cap // 10)].copy())


def _finalize_stats(stats):
    class_medians = {}
    for lbl, parts in stats['class_samples'].items():
        if not parts:
            continue
        cat = pd.concat(parts, ignore_index=True)
        class_medians[str(lbl)] = {
            k: (None if pd.isna(v) else round(float(v), 6))
            for k, v in cat.median(numeric_only=True).items()
        }
    return {
        'rows': stats['rows'],
        'benign_rows': stats['benign_rows'],
        'attack_rows': stats['attack_rows'],
        'protocols': dict(stats['protocols']),
        'categories': dict(stats['categories']),
        'inf_cleaned': dict(stats['inf_cleaned']),
        'neg_cleaned': dict(stats['neg_cleaned']),
        'iat_bug_masked': stats['iat_bug_masked'],
        'null_rates': {
            col: round(cnt / max(stats['rows'], 1), 4)
            for col, cnt in stats['null_counts'].items()
        },
        'class_medians': class_medians,
    }


def _to_canonical_table(
    raw,
    col_map,
    *,
    source_dataset,
    labels,
    attack_categories,
    attack_families,
    base_schema,
    stats,
    time_scale=1.0,
    iat_epoch_guard=False,
):
    """Map a chunk DataFrame into a schema-validated 36-column Arrow table."""
    idx = raw.index
    out = pd.DataFrame(index=idx)

    for col in ('timestamp', 'src_ip', 'dst_ip'):
        src_col = col_map.get(col)
        if src_col and src_col in raw:
            out[col] = raw[src_col].astype('string').where(raw[src_col].notna(), None).astype(object)
        else:
            out[col] = pd.Series([None] * len(raw), index=idx, dtype=object)

    proto_col = col_map.get('protocol')
    out['protocol'] = map_protocol_series(raw[proto_col]) if (proto_col and proto_col in raw) else pd.Series([None] * len(raw), index=idx, dtype=object)

    for col in _UINT16_COLS:
        src_col = col_map.get(col)
        out[col] = _clean_uint_series(raw[src_col], stats, col, max_val=65535) if (src_col and src_col in raw) else pd.Series(pd.NA, index=idx, dtype='UInt16')

    for col in _UINT64_COLS:
        src_col = col_map.get(col)
        out[col] = _clean_uint_series(raw[src_col], stats, col) if (src_col and src_col in raw) else pd.Series(pd.NA, index=idx, dtype='UInt64')

    scaled_cols = {'duration', 'flow_iat_mean', 'flow_iat_std', 'flow_iat_max', 'flow_iat_min'}
    for col in _FLOAT64_COLS:
        src_col = col_map.get(col)
        if src_col and src_col in raw:
            scale = time_scale if col in scaled_cols else 1.0
            out[col] = _clean_nonnegative_float(raw[src_col], stats, col, scale=scale)
        else:
            out[col] = np.full(len(raw), np.nan, dtype=np.float64)

    if iat_epoch_guard:
        tot_pkts = out['fwd_packets'].astype('float64').fillna(0.0) + out['bwd_packets'].astype('float64').fillna(0.0)
        bad_iat = (tot_pkts <= 1.0) | (out['flow_iat_mean'] > 1e6) | (out['flow_iat_max'] > 1e6)
        if bad_iat.any():
            stats['iat_bug_masked'] += int(bad_iat.sum())
            for col in ('flow_iat_mean', 'flow_iat_std', 'flow_iat_max', 'flow_iat_min'):
                out.loc[bad_iat, col] = np.nan

    out['label'] = pd.Series(pd.array(labels, dtype='UInt8'), index=idx)
    out['attack_category'] = pd.Series(attack_categories, index=idx, dtype=object)
    out['attack_technique'] = pd.Series([None] * len(raw), index=idx, dtype=object)
    out['source_dataset'] = pd.Series(source_dataset, index=idx, dtype=object)
    out['attack_family'] = pd.Series(attack_families, index=idx, dtype=object)
    out['family_benign_reserved'] = False

    ordered = out[base_schema.names]
    table = pa.Table.from_pandas(ordered, schema=base_schema, preserve_index=False)
    _record_stats(ordered, stats)
    return table


def _write_stream(tables_iter, out_path, base_schema):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix('.parquet.tmp')
    writer = None
    try:
        for table in tables_iter:
            if table is None or len(table) == 0:
                continue
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, base_schema, compression='zstd')
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    if tmp_path.exists():
        tmp_path.replace(out_path)
    return out_path


_ACI_MAP = {
    'timestamp': 'Timestamp', 'src_ip': 'Src IP', 'src_port': 'Src Port',
    'dst_ip': 'Dst IP', 'dst_port': 'Dst Port', 'protocol': 'Protocol',
    'duration': 'Flow Duration', 'fwd_packets': 'Total Fwd Packet', 'bwd_packets': 'Total Bwd packets',
    'fwd_bytes': 'Total Length of Fwd Packet', 'bwd_bytes': 'Total Length of Bwd Packet',
    'flow_bytes_per_sec': 'Flow Bytes/s', 'flow_packets_per_sec': 'Flow Packets/s',
    'fwd_packet_len_mean': 'Fwd Packet Length Mean', 'bwd_packet_len_mean': 'Bwd Packet Length Mean',
    'packet_len_min': 'Packet Length Min', 'packet_len_max': 'Packet Length Max',
    'packet_len_mean': 'Packet Length Mean', 'packet_len_std': 'Packet Length Std',
    'flow_iat_mean': 'Flow IAT Mean', 'flow_iat_std': 'Flow IAT Std',
    'flow_iat_max': 'Flow IAT Max', 'flow_iat_min': 'Flow IAT Min',
    'syn_flag': 'SYN Flag Count', 'ack_flag': 'ACK Flag Count',
    'rst_flag': 'RST Flag Count', 'fin_flag': 'FIN Flag Count', 'psh_flag': 'PSH Flag Count',
}


def ingest_aci_iot_2023(csv_path, out_path, base_schema, *, batch_size=250_000):
    """Ingest audited ACI-IoT-2023 CICFlowMeter CSV (microseconds -> seconds) into canonical parquet."""
    stats = _init_stats()
    usecols = list(_ACI_MAP.values()) + ['Label']

    def _chunks():
        for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=batch_size):
            raw_lbl = chunk['Label'].astype(str).str.strip()
            is_benign = raw_lbl.str.lower().eq('benign')
            labels = np.where(is_benign, 0, 1).astype(np.uint8)
            cats = np.where(is_benign, 'benign', 'aci:' + raw_lbl.map(slugify_label))
            fams = np.where(is_benign, 'benign', raw_lbl.map(slugify_label))
            yield _to_canonical_table(
                chunk,
                _ACI_MAP,
                source_dataset='aci-iot-2023/ACI-IoT-2023.csv',
                labels=labels,
                attack_categories=cats,
                attack_families=fams,
                base_schema=base_schema,
                stats=stats,
                time_scale=1e-6,
            )

    _write_stream(_chunks(), out_path, base_schema)
    return _finalize_stats(stats)


_CLOUD_DDOS_MAP = {
    'timestamp': 'timestamp', 'src_ip': 'src_ip', 'src_port': 'src_port',
    'dst_ip': 'dst_ip', 'dst_port': 'dst_port', 'protocol': 'protocol',
    'duration': 'duration', 'fwd_packets': 'fwd_packets_count', 'bwd_packets': 'bwd_packets_count',
    'fwd_bytes': 'fwd_total_payload_bytes', 'bwd_bytes': 'bwd_total_payload_bytes',
    'flow_bytes_per_sec': 'bytes_rate', 'flow_packets_per_sec': 'packets_rate',
    'fwd_packet_len_mean': 'fwd_payload_bytes_mean', 'bwd_packet_len_mean': 'bwd_payload_bytes_mean',
    'packet_len_min': 'payload_bytes_min', 'packet_len_max': 'payload_bytes_max',
    'packet_len_mean': 'payload_bytes_mean', 'packet_len_std': 'payload_bytes_std',
    'flow_iat_mean': 'packets_IAT_mean', 'flow_iat_std': 'packet_IAT_std',
    'flow_iat_max': 'packet_IAT_max', 'flow_iat_min': 'packet_IAT_min',
    'syn_flag': 'syn_flag_counts', 'ack_flag': 'ack_flag_counts',
    'rst_flag': 'rst_flag_counts', 'fin_flag': 'fin_flag_counts', 'psh_flag': 'psh_flag_counts',
}


def ingest_cloud_ddos_2024(csv_path, out_path, base_schema, *, batch_size=250_000):
    """Ingest BCCC-cPacket-Cloud-DDoS-2024 excluding Suspicious/header rows and 1-pkt IAT bug."""
    stats = _init_stats()
    usecols = list(_CLOUD_DDOS_MAP.values()) + ['label', 'activity']

    def _chunks():
        for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=batch_size, low_memory=False):
            raw_lbl = chunk['label'].astype(str).str.strip()
            valid = raw_lbl.isin(('Benign', 'Attack'))
            if not valid.any():
                continue
            sub = chunk.loc[valid].copy()
            is_benign = sub['label'].astype(str).str.strip().eq('Benign')
            labels = np.where(is_benign, 0, 1).astype(np.uint8)
            act = sub['activity'].astype(str).str.strip().map(slugify_label)
            cats = np.where(is_benign, 'benign', 'cloud_ddos:' + act)
            fams = np.where(is_benign, 'benign', act)
            yield _to_canonical_table(
                sub,
                _CLOUD_DDOS_MAP,
                source_dataset='bccc-cpacket-cloud-ddos-2024/merged_CSVs.csv',
                labels=labels,
                attack_categories=cats,
                attack_families=fams,
                base_schema=base_schema,
                stats=stats,
                time_scale=1.0,
                iat_epoch_guard=True,
            )

    _write_stream(_chunks(), out_path, base_schema)
    return _finalize_stats(stats)


_USB_MAP = {
    'protocol': 'Protocol', 'duration': 'Flow Duration',
    'fwd_packets': 'Total Fwd Packet', 'bwd_packets': 'Total Bwd packets',
    'fwd_bytes': 'Total Length of Fwd Packet', 'bwd_bytes': 'Total Length of Bwd Packet',
    'flow_bytes_per_sec': 'Flow Bytes/s', 'flow_packets_per_sec': 'Flow Packets/s',
    'fwd_packet_len_mean': 'Fwd Packet Length Mean', 'bwd_packet_len_mean': 'Bwd Packet Length Mean',
    'packet_len_min': 'Packet Length Min', 'packet_len_max': 'Packet Length Max',
    'packet_len_mean': 'Packet Length Mean', 'packet_len_std': 'Packet Length Std',
    'flow_iat_mean': 'Flow IAT Mean', 'flow_iat_std': 'Flow IAT Std',
    'flow_iat_max': 'Flow IAT Max', 'flow_iat_min': 'Flow IAT Min',
    'syn_flag': 'SYN Flag Count', 'ack_flag': 'ACK Flag Count',
    'rst_flag': 'RST Flag Count', 'fin_flag': 'FIN Flag Count', 'psh_flag': 'PSH Flag Count',
}


_USB_ATTACK_LABELS = frozenset({
    'Hulk-Evasive', 'Hulk-NoDefense', 'Hulk-Reqtimeout', 'Hulk-Security2',
    'Slowhttptest-Evasive', 'Slowhttptest-NoDefense',
    'Slowhttptest-Reqtimeout', 'Slowhttptest-Security2',
    'Slowloris-Evasive', 'Slowloris-NoDefense',
    'Slowloris-Reqtimeout', 'Slowloris-Security2',
    'TCPFlood-Evasive', 'TCPFlood-NoDefense',
    'TCPFlood-Reqtimeout', 'TCPFlood-Security2',
})


def ingest_usb_ids_1(
    staging_dir,
    out_path,
    base_schema,
    *,
    max_flood_per_variant=100_000,
    seed=42,
    batch_size=250_000,
):
    """Ingest USB-IDS-1 author splits (micros->sec), retaining all Benign/SlowDoS and stratified Hulk/TCPFlood."""
    stats = _init_stats()
    split_specs = (
        ('USB-IDS-1-TRAIN.parquet', 'usb-ids-1/USB-IDS-1-TRAIN.parquet', 0.70),
        ('USB-IDS-1-VALIDATION.parquet', 'usb-ids-1/USB-IDS-1-VALIDATION.parquet', 0.15),
        ('USB-IDS-1-TEST.parquet', 'usb-ids-1/USB-IDS-1-TEST.parquet', 0.15),
    )
    rng = np.random.default_rng(seed)

    def _chunks():
        cols = list(_USB_MAP.values()) + ['Label']
        for fname, source_name, split_share in split_specs:
            path = Path(staging_dir) / fname
            if not path.is_file():
                raise FileNotFoundError(f'Missing USB-IDS-1 parquet: {path}')
            pf = pq.ParquetFile(path, memory_map=False)
            all_labels = pf.read(columns=['Label']).column('Label').to_pandas().astype(str).str.strip()
            split_cap = int(round(max_flood_per_variant * split_share)) if max_flood_per_variant else None
            keep_mask = np.ones(len(all_labels), dtype=bool)
            if split_cap is not None:
                keep_mask[:] = False
                for lbl_name in pd.unique(all_labels):
                    idx = np.flatnonzero(all_labels.to_numpy() == lbl_name)
                    is_flood = lbl_name.startswith(('Hulk-', 'TCPFlood-'))
                    if is_flood and len(idx) > split_cap:
                        idx = np.sort(rng.choice(idx, size=split_cap, replace=False))
                    keep_mask[idx] = True

            offset = 0
            for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
                end = offset + len(batch)
                batch_keep = keep_mask[offset:end]
                offset = end
                if not batch_keep.any():
                    continue
                sub = batch.to_pandas()
                if not batch_keep.all():
                    sub = sub.iloc[np.flatnonzero(batch_keep)].copy()
                raw_lbl = sub['Label'].astype(str).str.strip()
                is_benign = raw_lbl.str.casefold().eq('benign')
                is_attack = raw_lbl.isin(_USB_ATTACK_LABELS)

                labels = pd.Series(
                    pd.array([
                        0 if benign else 1 if attack else pd.NA
                        for benign, attack in zip(is_benign, is_attack)
                    ], dtype='UInt8'),
                    index=sub.index,
                )
                slug = raw_lbl.map(slugify_label)
                cats = [
                    'benign' if benign else f'usb_ids:{family}' if attack else None
                    for benign, attack, family in zip(is_benign, is_attack, slug)
                ]
                fams = [
                    'benign' if benign else family if attack else None
                    for benign, attack, family in zip(is_benign, is_attack, slug)
                ]
                yield _to_canonical_table(
                    sub,
                    _USB_MAP,
                    source_dataset=source_name,
                    labels=labels,
                    attack_categories=cats,
                    attack_families=fams,
                    base_schema=base_schema,
                    stats=stats,
                    time_scale=1e-6,
                )

    _write_stream(_chunks(), out_path, base_schema)
    return _finalize_stats(stats)


_INSDN_ATTACK_LABELS = frozenset({
    'DDoS', 'DoS', 'Probe', 'BFA', 'Web-Attack', 'BOTNET', 'U2R',
})


_INSDN_MAP = {
    'timestamp': 'Timestamp',
    'src_ip': 'Src IP',
    'src_port': 'Src Port',
    'dst_ip': 'Dst IP',
    'dst_port': 'Dst Port',
    'protocol': 'Protocol',
    'duration': 'Flow Duration',
    'fwd_packets': 'Tot Fwd Pkts',
    'bwd_packets': 'Tot Bwd Pkts',
    'fwd_bytes': 'TotLen Fwd Pkts',
    'bwd_bytes': 'TotLen Bwd Pkts',
    'flow_bytes_per_sec': 'Flow Byts/s',
    'flow_packets_per_sec': 'Flow Pkts/s',
    'fwd_packet_len_mean': 'Fwd Pkt Len Mean',
    'bwd_packet_len_mean': 'Bwd Pkt Len Mean',
    'packet_len_min': 'Pkt Len Min',
    'packet_len_max': 'Pkt Len Max',
    'packet_len_mean': 'Pkt Len Mean',
    'packet_len_std': 'Pkt Len Std',
    'flow_iat_mean': 'Flow IAT Mean',
    'flow_iat_std': 'Flow IAT Std',
    'flow_iat_max': 'Flow IAT Max',
    'flow_iat_min': 'Flow IAT Min',
    'syn_flag': 'SYN Flag Cnt',
    'ack_flag': 'ACK Flag Cnt',
    'rst_flag': 'RST Flag Cnt',
    'fin_flag': 'FIN Flag Cnt',
    'psh_flag': 'PSH Flag Cnt',
}


def ingest_insdn(insdn_dir, out_path, base_schema, *, batch_size=250_000):
    """Ingest audited InSDN (SDN reconnaissance, probes, botnet C2, web exploits) into canonical parquet."""
    stats = _init_stats()
    insdn_dir = Path(insdn_dir)
    csv_files = sorted(insdn_dir.glob('*.csv'))
    if not csv_files:
        csv_files = sorted(insdn_dir.glob('*/*.csv'))
    if not csv_files:
        raise FileNotFoundError(f'No CSV files found in InSDN directory: {insdn_dir}')

    usecols = list(_INSDN_MAP.values()) + ['Label']

    def _chunks():
        for csv_file in csv_files:
            source_name = f'insdn/{csv_file.name}'
            for chunk in pd.read_csv(csv_file, usecols=usecols, chunksize=batch_size):
                raw_lbl = chunk['Label'].astype(str).str.strip()
                is_benign = raw_lbl.str.casefold().eq('normal')
                is_attack = raw_lbl.isin(_INSDN_ATTACK_LABELS)

                labels = pd.Series(
                    pd.array([
                        0 if benign else 1 if attack else pd.NA
                        for benign, attack in zip(is_benign, is_attack)
                    ], dtype='UInt8'),
                    index=chunk.index,
                )
                slug = raw_lbl.map(slugify_label)
                cats = [
                    'benign' if benign else f'insdn:{family}' if attack else None
                    for benign, attack, family in zip(is_benign, is_attack, slug)
                ]
                fams = [
                    'benign' if benign else family if attack else None
                    for benign, attack, family in zip(is_benign, is_attack, slug)
                ]
                yield _to_canonical_table(
                    chunk,
                    _INSDN_MAP,
                    source_dataset=source_name,
                    labels=labels,
                    attack_categories=cats,
                    attack_families=fams,
                    base_schema=base_schema,
                    stats=stats,
                    time_scale=1e-6,
                )

    _write_stream(_chunks(), out_path, base_schema)
    return _finalize_stats(stats)


def ingest_all(
    staging_dir=DEFAULT_STAGING_DIR,
    out_dir=DEFAULT_OUT_DIR,
    reference_canonical=DEFAULT_CANONICAL_REF,
    *,
    max_usb_flood_per_variant=100_000,
    seed=42,
):
    """Build audited Stage B canonical parquets and emit verification manifest."""
    base_schema = pq.read_schema(reference_canonical).remove_metadata()
    staging = Path(staging_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {}

    aci_csv = staging / 'aci_iot_2023' / 'ACI-IoT-2023.csv'
    print(f'[1/4] Ingesting ACI-IoT-2023 from {aci_csv}...', flush=True)
    report['aci_iot_2023'] = ingest_aci_iot_2023(aci_csv, out / 'aci_iot_2023.parquet', base_schema)
    print(f'      {report["aci_iot_2023"]}', flush=True)

    cloud_csv = staging / 'cloud_ddos_2024' / 'merged_CSVs.csv'
    print(f'[2/4] Ingesting BCCC-cPacket-Cloud-DDoS-2024 from {cloud_csv}...', flush=True)
    report['cloud_ddos_2024'] = ingest_cloud_ddos_2024(cloud_csv, out / 'cloud_ddos_2024.parquet', base_schema)
    print(f'      {report["cloud_ddos_2024"]}', flush=True)

    usb_dir = staging / 'usb_ids_1'
    print(f'[3/4] Ingesting USB-IDS-1 from {usb_dir}...', flush=True)
    report['usb_ids_1'] = ingest_usb_ids_1(
        usb_dir,
        out / 'usb_ids_1.parquet',
        base_schema,
        max_flood_per_variant=max_usb_flood_per_variant,
        seed=seed,
    )
    print(f'      {report["usb_ids_1"]}', flush=True)

    insdn_dir = staging / 'insdn'
    if insdn_dir.exists():
        print(f'[4/4] Ingesting InSDN from {insdn_dir}...', flush=True)
        report['insdn'] = ingest_insdn(insdn_dir, out / 'insdn.parquet', base_schema)
        print(f'      {report["insdn"]}', flush=True)

    audit_path = out / 'ingestion_audit.json'
    audit_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Saved canonical parquets and audit report -> {audit_path}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staging-dir', type=Path, default=DEFAULT_STAGING_DIR)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument('--reference-canonical', type=Path, default=DEFAULT_CANONICAL_REF)
    parser.add_argument('--max-usb-flood-per-variant', type=int, default=100_000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    ingest_all(
        args.staging_dir,
        args.out_dir,
        args.reference_canonical,
        max_usb_flood_per_variant=args.max_usb_flood_per_variant,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()

