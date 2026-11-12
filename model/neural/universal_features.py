"""Shared universal feature selection, true-missingness masking, family balancing, and calibration."""

from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .data import source_group

UNIVERSAL_NUMERIC_FEATURES = (
    'numeric__src_port',
    'numeric__dst_port',
    'numeric__duration',
    'numeric__fwd_packets',
    'numeric__bwd_packets',
    'numeric__flow_packets_per_sec',
    'numeric__total_packets',
    'numeric__fwd_packet_fraction',
)

UNIVERSAL_BYTE_FEATURES = (
    'numeric__total_bytes',
    'numeric__bytes_per_packet',
)

UNIVERSAL_PROTO_FEATURES = (
    'protocol__protocol_hopopt',
    'protocol__protocol_icmp',
    'protocol__protocol_missing',
    'protocol__protocol_tcp',
    'protocol__protocol_udp',
)

UNIVERSAL_NO_BYTES_FEATURES = UNIVERSAL_NUMERIC_FEATURES + UNIVERSAL_PROTO_FEATURES
UNIVERSAL_FULL_FEATURES = UNIVERSAL_NUMERIC_FEATURES + UNIVERSAL_BYTE_FEATURES + UNIVERSAL_PROTO_FEATURES

TRUE_MISSING_INDICATOR_PAIRS = (
    ('numeric__src_port', 'missing__missingindicator_src_port'),
    ('numeric__dst_port', 'missing__missingindicator_dst_port'),
    ('numeric__duration', 'missing__missingindicator_duration'),
    ('numeric__flow_packets_per_sec', 'missing__missingindicator_flow_packets_per_sec'),
    ('numeric__total_bytes', 'missing__missingindicator_total_bytes'),
    ('numeric__bytes_per_packet', 'missing__missingindicator_bytes_per_packet'),
)

DEFAULT_SUPPORT_FLOOR = 2000


def canonical_family(source_name):
    """Map raw source_dataset paths to canonical training-weight families."""
    text = str(source_name).lower().replace('\\', '/')
    if 'network_dataset' in text:
        return 'ToN-IoT'
    if 'uwf' in text:
        return 'UWF'
    return source_group(str(source_name))


def evaluation_family(source_name):
    """Map source_dataset paths to fine-grained evaluation dataset families."""
    text = str(source_name).lower().replace('\\', '/')
    if 'hikari2022' in text:
        return 'HIKARI-2022'
    if 'hikari' in text:
        return 'HIKARI-2021'
    if 'network_dataset_22' in text:
        return 'ToN-N22'
    if 'network_dataset' in text:
        return 'ToN-Other'
    if 'uwf-hostdata25' in text:
        return 'UWF-Host25'
    if 'sum25-1' in text:
        return 'UWF-Sum25-1'
    if 'sum25-2' in text:
        return 'UWF-Sum25-2'
    if 'uwf-zeek' in text:
        return 'UWF-Zeek'
    if 'cic-2017' in text and 'portscan' in text:
        return 'CIC17-PortScan'
    if 'cic-2017' in text and 'ddos' in text:
        return 'CIC17-DDoS'
    if 'cic-2017' in text and 'morning' in text:
        return 'CIC17-Bot'
    if 'cic-2017' in text:
        return 'CIC-IDS2017'
    if 'cic-2018' in text:
        return 'CSE-CIC-IDS2018'
    if 'pdmfc' in text:
        return 'PDMFC'
    return source_group(str(source_name))


def is_ton_source(sources):
    """Return boolean mask identifying ToN-IoT processed captures."""
    series = pd.Series(np.asarray(sources, dtype=object), copy=False).astype(str)
    return series.str.contains('Network_dataset', regex=False, na=False).to_numpy(dtype=bool)


def _extract_column(table_or_frame, name):
    if isinstance(table_or_frame, pd.DataFrame):
        return table_or_frame[name].to_numpy(dtype=np.float32, copy=False)
    return table_or_frame.column(name).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)


def _has_column(table_or_frame, name):
    if isinstance(table_or_frame, pd.DataFrame):
        return name in table_or_frame.columns
    return table_or_frame.schema.get_field_index(name) >= 0


def ton_nonzero_mask(table_or_frame, zero_byte_threshold):
    """Exclude ToN-IoT zero-byte rows where 97.6% attacks conflict with non-ToN benign zeros."""
    if zero_byte_threshold is None:
        return np.ones(len(table_or_frame), dtype=bool)
    sources = (
        table_or_frame['source_dataset'].to_numpy()
        if isinstance(table_or_frame, pd.DataFrame)
        else table_or_frame.column('source_dataset').to_pylist()
    )
    ton = is_ton_source(sources)
    if not ton.any():
        return np.ones(len(table_or_frame), dtype=bool)
    total_bytes = _extract_column(table_or_frame, 'numeric__total_bytes')
    if _has_column(table_or_frame, 'missing__missingindicator_total_bytes'):
        miss_tb = _extract_column(table_or_frame, 'missing__missingindicator_total_bytes') >= 0.5
    else:
        miss_tb = np.isnan(total_bytes)
    is_zero = (~miss_tb) & np.isfinite(total_bytes) & (total_bytes <= float(zero_byte_threshold))
    return ~(ton & is_zero)


def apply_true_missingness(
    table_or_frame,
    feature_names,
    *,
    numeric_clip=10.0,
    true_missing_to_nan=True,
    zero_byte_threshold=None,
    mask_zero_bytes=False,
):
    """Build float32 feature array converting mean-imputed true missing indicators into NaN."""
    names = list(feature_names)
    columns = []
    for name in names:
        arr = np.asarray(_extract_column(table_or_frame, name), dtype=np.float32).copy()
        if np.isinf(arr).any():
            raise ValueError(f'Nonfinite +/-inf value in feature column {name}')
        if numeric_clip is not None and name.startswith('numeric__'):
            if not np.isfinite(numeric_clip) or numeric_clip <= 0:
                raise ValueError('Numeric clip must be positive or null')
            finite = np.isfinite(arr)
            arr[finite] = np.clip(arr[finite], -float(numeric_clip), float(numeric_clip))
        columns.append(arr)
    matrix = np.column_stack(columns).astype(np.float32, copy=False) if columns else np.empty((len(table_or_frame), 0), dtype=np.float32)

    if true_missing_to_nan:
        for col, miss_col in TRUE_MISSING_INDICATOR_PAIRS:
            if col in names and _has_column(table_or_frame, miss_col):
                idx = names.index(col)
                miss = _extract_column(table_or_frame, miss_col) >= 0.5
                if miss.any():
                    matrix[miss, idx] = np.nan

    if mask_zero_bytes and zero_byte_threshold is not None and _has_column(table_or_frame, 'numeric__total_bytes'):
        total_bytes = _extract_column(table_or_frame, 'numeric__total_bytes')
        if _has_column(table_or_frame, 'missing__missingindicator_total_bytes'):
            measured = _extract_column(table_or_frame, 'missing__missingindicator_total_bytes') < 0.5
        else:
            measured = np.isfinite(total_bytes)
        zero_mask = measured & (total_bytes <= float(zero_byte_threshold))
        if zero_mask.any():
            for col in UNIVERSAL_BYTE_FEATURES:
                if col in names:
                    matrix[zero_mask, names.index(col)] = np.nan
    return np.ascontiguousarray(matrix, dtype=np.float32)


def compute_family_weight_lookup(
    train_path,
    *,
    filter_ton_zero_bytes=True,
    zero_byte_threshold=None,
    support_floor=DEFAULT_SUPPORT_FLOOR,
    batch_size=500_000,
):
    """Stream train parquet once to build normalized (source_dataset, label) -> weight table."""
    if support_floor <= 0:
        raise ValueError('support_floor must be positive')
    path = Path(train_path)
    cols = ['source_dataset', 'label']
    if filter_ton_zero_bytes and zero_byte_threshold is not None:
        cols = cols + ['numeric__total_bytes', 'missing__missingindicator_total_bytes']
    pf = pq.ParquetFile(path, memory_map=False)
    counts = {}
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        sources = batch.column('source_dataset').to_pylist()
        labels = batch.column('label').to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
        if filter_ton_zero_bytes and zero_byte_threshold is not None:
            keep = ton_nonzero_mask(batch, zero_byte_threshold)
            sources = [s for s, k in zip(sources, keep) if k]
            labels = labels[keep]
        if not len(labels):
            continue
        series = pd.Series(sources, dtype='object')
        for (src, y), cnt in pd.DataFrame({'s': series, 'y': labels}).groupby(['s', 'y'], sort=False).size().items():
            key = (str(src), int(y))
            counts[key] = counts.get(key, 0) + int(cnt)
    return normalize_family_weight_lookup(counts, support_floor=support_floor)


def normalize_family_weight_lookup(counts, *, support_floor=DEFAULT_SUPPORT_FLOOR):
    """Convert (source_dataset, label) row counts into balanced mean-1 weights."""
    if not counts:
        raise ValueError('Cannot compute family weights from empty counts')
    raw_weights = {key: 1.0 / max(int(n), int(support_floor)) for key, n in counts.items()}
    family_totals = {}
    for (src, y), n in counts.items():
        fy = (canonical_family(src), int(y))
        family_totals[fy] = family_totals.get(fy, 0.0) + n * raw_weights[(src, int(y))]
    unnorm = {}
    total_mass = 0.0
    total_rows = 0
    for (src, y), n in counts.items():
        fy = (canonical_family(src), int(y))
        w = raw_weights[(src, int(y))] / max(family_totals[fy], 1.0)
        unnorm[(src, int(y))] = w
        total_mass += n * w
        total_rows += int(n)
    scale = total_rows / max(total_mass, 1e-12)
    return {key: float(w * scale) for key, w in unnorm.items()}, int(total_rows)


def batch_weights_from_lookup(sources, labels, weight_lookup):
    """Vectorized lookup of normalized training weights for one streaming batch."""
    src_series = pd.Series(sources, dtype='object').astype(str)
    lbl_arr = np.asarray(labels, dtype=np.int8)
    out = np.full(len(lbl_arr), np.nan, dtype=np.float32)
    for y in (0, 1):
        mask = lbl_arr == y
        if not mask.any():
            continue
        mapping = {src: w for (src, lbl), w in weight_lookup.items() if lbl == y}
        mapped = src_series.iloc[mask].map(mapping).to_numpy(dtype=np.float32)
        out[mask] = mapped
    if len(out) and not np.isfinite(out).all():
        raise ValueError('Missing (source_dataset, label) entry in training weight lookup')
    return out


def infer_zero_byte_threshold(train_path, batch_size=500_000, eps=1e-4):
    """Infer standardized numeric__total_bytes floor separating zero-byte flows from positive flows."""
    pf = pq.ParquetFile(train_path, memory_map=False)
    min_measured = float('inf')
    for batch in pf.iter_batches(batch_size=batch_size, columns=['numeric__total_bytes', 'missing__missingindicator_total_bytes']):
        tb = batch.column(0).to_numpy(zero_copy_only=False)
        miss = batch.column(1).to_numpy(zero_copy_only=False) >= 0.5
        measured = tb[~miss & np.isfinite(tb)]
        if len(measured):
            cur = float(measured.min())
            if cur < min_measured:
                min_measured = cur
    if not np.isfinite(min_measured):
        raise ValueError('Could not infer zero-byte threshold from training data')
    return float(min_measured + eps)


def select_operating_points(scores, labels, sources):
    """Compute leak-free operating thresholds purely from calibration/selection margins."""
    from .training import select_threshold

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    if scores.ndim != 1 or scores.shape != labels.shape or len(scores) != len(sources):
        raise ValueError('Operating-point calibration requires aligned 1D arrays')
    neg = labels == 0
    if not neg.any():
        raise ValueError('Calibration split must contain benign rows')

    pooled_5 = float(select_threshold(scores, labels, max_fpr=0.05))
    pooled_1 = float(select_threshold(scores, labels, max_fpr=0.01))

    fam_arr = np.array([canonical_family(s) for s in sources], dtype=object)
    fam_1, fam_5 = [], []
    for fam in sorted(set(fam_arr[neg])):
        sel = fam_arr == fam
        if (labels[sel] == 0).any():
            fam_5.append(float(select_threshold(scores[sel], labels[sel], max_fpr=0.05)))
            fam_1.append(float(select_threshold(scores[sel], labels[sel], max_fpr=0.01)))

    med_5 = float(np.median(fam_5))
    med_1 = float(np.median(fam_1))

    # Optimize macro family F1 under a calibration median-source FPR <= 5% and pooled FPR <= 15% guard.
    candidates = np.unique(
        np.concatenate([np.quantile(scores, np.linspace(0.10, 0.99, 90)), [0.0, pooled_5, pooled_1, med_5, med_1]])
    )
    best_thr, best_obj = 0.0, -1.0
    src_arr = np.array([evaluation_family(s) for s in sources], dtype=object)
    unique_srcs = sorted(set(src_arr))
    for thr in candidates:
        f1_list, fpr_list = [], []
        for src in unique_srcs:
            m = src_arr == src
            ym, pm = labels[m], scores[m] >= thr
            pos_m, neg_m = (ym == 1), (ym == 0)
            if neg_m.any():
                fpr_list.append(float((pm & neg_m).sum() / neg_m.sum()))
            if pos_m.any():
                tp = int((pm & pos_m).sum())
                fp = int((pm & neg_m).sum())
                fn = int((~pm & pos_m).sum())
                f1_list.append((2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0)
        med_fpr = float(np.median(fpr_list)) if fpr_list else 1.0
        pooled_fpr = float(np.mean(scores[neg] >= thr))
        if med_fpr <= 0.05 and pooled_fpr <= 0.15:
            obj = float(np.mean(f1_list)) - 0.5 * pooled_fpr
            if obj > best_obj:
                best_obj = obj
                best_thr = float(thr)

    return {
        'default_p05': 0.0,
        'calibrated_5pct_fpr': pooled_5,
        'calibrated_1pct_fpr': pooled_1,
        'macro_median_5pct_fpr': med_5,
        'macro_median_1pct_fpr': med_1,
        'optimal_balanced': best_thr if best_obj >= 0.0 else med_5,
    }
