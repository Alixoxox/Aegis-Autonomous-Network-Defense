"""Shared universal feature selection, true-missingness masking, family balancing, and calibration."""

from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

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

UNIVERSAL_TIMING_AND_FLAG_FEATURES = (
    'numeric__flow_iat_mean',
    'numeric__flow_iat_std',
    'numeric__flow_iat_max',
    'numeric__flow_iat_min',
    'numeric__syn_flag',
    'numeric__ack_flag',
    'numeric__rst_flag',
    'numeric__fin_flag',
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

UNIVERSAL_PROTO_BUCKET_COLUMNS = (
    ('tcp', 'protocol__protocol_tcp'),
    ('udp', 'protocol__protocol_udp'),
    ('icmp', 'protocol__protocol_icmp'),
    ('hopopt', 'protocol__protocol_hopopt'),
    ('missing', 'protocol__protocol_missing'),
)

UNIVERSAL_NO_BYTES_FEATURES = UNIVERSAL_NUMERIC_FEATURES + UNIVERSAL_PROTO_FEATURES
UNIVERSAL_BEHAVIORAL_FEATURES = (
    UNIVERSAL_NUMERIC_FEATURES + UNIVERSAL_TIMING_AND_FLAG_FEATURES + UNIVERSAL_PROTO_FEATURES
)
UNIVERSAL_FULL_FEATURES = UNIVERSAL_NUMERIC_FEATURES + UNIVERSAL_BYTE_FEATURES + UNIVERSAL_PROTO_FEATURES
UNIVERSAL_FEATURE_SETS = {
    'no_bytes_13': UNIVERSAL_NO_BYTES_FEATURES,
    'behavioral_21': UNIVERSAL_BEHAVIORAL_FEATURES,
}
UNIVERSAL_REQUIRED_RAW_COLS = (
    'src_port',
    'dst_port',
    'duration',
    'fwd_packets',
    'bwd_packets',
    'flow_packets_per_sec',
    'protocol',
)
CORRUPT_DIAGNOSTIC_PATTERNS = ('cic-2018', 'uwf-hostdata25')
CORRUPT_CAPTURE_PATTERNS = (
    'friday-16-02-2018',
    'wednesday-21-02-2018',
    'wednesday-28-02-2018',
    'thursday-01-03-2018',
    'uwf-hostdata25',
)

TRUE_MISSING_INDICATOR_PAIRS = (
    ('numeric__src_port', 'missing__missingindicator_src_port'),
    ('numeric__dst_port', 'missing__missingindicator_dst_port'),
    ('numeric__duration', 'missing__missingindicator_duration'),
    ('numeric__flow_packets_per_sec', 'missing__missingindicator_flow_packets_per_sec'),
    ('numeric__fwd_packet_fraction', 'missing__missingindicator_fwd_packet_fraction'),
    ('numeric__flow_iat_mean', 'missing__missingindicator_flow_iat_mean'),
    ('numeric__flow_iat_std', 'missing__missingindicator_flow_iat_std'),
    ('numeric__flow_iat_max', 'missing__missingindicator_flow_iat_max'),
    ('numeric__flow_iat_min', 'missing__missingindicator_flow_iat_min'),
    ('numeric__syn_flag', 'missing__missingindicator_syn_flag'),
    ('numeric__ack_flag', 'missing__missingindicator_ack_flag'),
    ('numeric__rst_flag', 'missing__missingindicator_rst_flag'),
    ('numeric__fin_flag', 'missing__missingindicator_fin_flag'),
    ('numeric__total_bytes', 'missing__missingindicator_total_bytes'),
    ('numeric__bytes_per_packet', 'missing__missingindicator_bytes_per_packet'),
)


def resolve_universal_features(feature_set='behavioral_21', *, drop_src_port=False):
    """Return ordered universal feature tuple for a named feature set."""
    if feature_set not in UNIVERSAL_FEATURE_SETS:
        valid = ', '.join(sorted(UNIVERSAL_FEATURE_SETS))
        raise ValueError(f'Unknown feature_set {feature_set!r}; expected one of: {valid}')
    cols = UNIVERSAL_FEATURE_SETS[feature_set]
    if drop_src_port:
        cols = tuple(col for col in cols if col != 'numeric__src_port')
    return cols

DEFAULT_SUPPORT_FLOOR = 2000
DEFAULT_MAX_WEIGHT_RATIO = 2500.0


def canonical_family(source_name):
    """Map raw source_dataset paths to canonical training-weight families."""
    text = str(source_name).lower().replace('\\', '/')
    if 'network_dataset' in text:
        return 'ToN-IoT'
    if 'uwf' in text:
        return 'UWF'
    if 'insdn' in text:
        return 'InSDN'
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
    if text.startswith('aci-iot-2023/'):
        return 'ACI-IoT-2023'
    if text.startswith('bccc-cpacket-cloud-ddos-2024/') or 'cloud-ddos' in text or 'cloud_ddos' in text:
        return 'BCCC-CloudDDoS-2024'
    if text.startswith('usb-ids-1/'):
        return 'USB-IDS-1'
    if 'insdn' in text:
        return 'InSDN'
    if 'enterprise_malware' in text:
        return 'Enterprise-Malware'
    if 'fortinet' in text:
        return 'Fortinet-FortiGate'
    if 'splunk_botsv1' in text:
        return 'Splunk-BOTSv1'
    if 'splunk' in text:
        return 'Splunk-Corporate'
    return source_group(str(source_name))


def is_ton_source(sources):
    """Return boolean mask identifying ToN-IoT processed captures."""
    series = pd.Series(np.asarray(sources, dtype=object), copy=False).astype(str)
    return series.str.contains('Network_dataset', regex=False, na=False).to_numpy(dtype=bool)


def is_corrupt_source(sources, patterns=CORRUPT_CAPTURE_PATTERNS):
    """Return boolean mask identifying known label-corrupted or label-inverted captures."""
    series = pd.Series(np.asarray(sources, dtype=object), copy=False).astype(str).str.lower().str.replace('\\', '/', regex=False)
    mask = np.zeros(len(series), dtype=bool)
    for pat in patterns:
        mask |= series.str.contains(str(pat).lower(), regex=False, na=False).to_numpy(dtype=bool)
    return mask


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


def extract_protocol_labels(table_or_frame):
    """Map one-hot protocol columns into compact string bucket names."""
    n_rows = len(table_or_frame)
    protos = np.full(n_rows, 'other', dtype=object)
    assigned = np.zeros(n_rows, dtype=bool)
    for label, col_name in UNIVERSAL_PROTO_BUCKET_COLUMNS:
        if not _has_column(table_or_frame, col_name):
            continue
        hit = (~assigned) & (_extract_column(table_or_frame, col_name) >= 0.5)
        if hit.any():
            protos[hit] = label
            assigned |= hit
    return protos


def compute_family_weight_lookup(
    train_path,
    *,
    filter_ton_zero_bytes=True,
    zero_byte_threshold=None,
    support_floor=DEFAULT_SUPPORT_FLOOR,
    max_weight_ratio=DEFAULT_MAX_WEIGHT_RATIO,
    weight_by_protocol=False,
    balance_class_mass=False,
    attack_mass_share=0.5,
    cap_anchor='min',
    batch_size=500_000,
):
    """Stream train parquet once to build normalized weight table over source/label(/protocol)."""
    if support_floor <= 0:
        raise ValueError('support_floor must be positive')
    path = Path(train_path)
    cols = ['source_dataset', 'label']
    if filter_ton_zero_bytes and zero_byte_threshold is not None:
        cols = cols + ['numeric__total_bytes', 'missing__missingindicator_total_bytes']
    if weight_by_protocol:
        cols = list(dict.fromkeys(cols + [col for _lbl, col in UNIVERSAL_PROTO_BUCKET_COLUMNS]))
    pf = pq.ParquetFile(path, memory_map=False)
    counts = {}
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        sources = batch.column('source_dataset').to_pylist()
        labels = batch.column('label').to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
        protos = extract_protocol_labels(batch) if weight_by_protocol else None
        if filter_ton_zero_bytes and zero_byte_threshold is not None:
            keep = ton_nonzero_mask(batch, zero_byte_threshold)
            sources = [s for s, k in zip(sources, keep) if k]
            labels = labels[keep]
            if protos is not None:
                protos = protos[keep]
        if not len(labels):
            continue
        series = pd.Series(sources, dtype='object')
        if weight_by_protocol:
            df_g = pd.DataFrame({'s': series, 'y': labels, 'p': pd.Series(protos, dtype='object')})
            for (src, y, proto), cnt in df_g.groupby(['s', 'y', 'p'], sort=False).size().items():
                key = (str(src), int(y), str(proto))
                counts[key] = counts.get(key, 0) + int(cnt)
        else:
            for (src, y), cnt in pd.DataFrame({'s': series, 'y': labels}).groupby(['s', 'y'], sort=False).size().items():
                key = (str(src), int(y))
                counts[key] = counts.get(key, 0) + int(cnt)
    return normalize_family_weight_lookup(
        counts,
        support_floor=support_floor,
        max_weight_ratio=max_weight_ratio,
        balance_class_mass=balance_class_mass,
        attack_mass_share=attack_mass_share,
        cap_anchor=cap_anchor,
    )


def normalize_family_weight_lookup(
    counts,
    *,
    support_floor=DEFAULT_SUPPORT_FLOOR,
    max_weight_ratio=DEFAULT_MAX_WEIGHT_RATIO,
    balance_class_mass=False,
    attack_mass_share=0.5,
    cap_anchor='min',
):
    """Convert (source_dataset, label[, proto]) counts into balanced mean-1 weights."""
    if not counts:
        raise ValueError('Cannot compute family weights from empty counts')
    if max_weight_ratio is not None and (not np.isfinite(max_weight_ratio) or max_weight_ratio < 1.0):
        raise ValueError('max_weight_ratio must be finite and >= 1.0 or None')
    if not np.isfinite(attack_mass_share) or not (0.0 < float(attack_mass_share) < 1.0):
        raise ValueError('attack_mass_share must lie strictly in (0.0, 1.0)')
    if cap_anchor not in ('min', 'median'):
        raise ValueError("cap_anchor must be 'min' or 'median'")

    first_key = next(iter(counts))
    has_proto = len(first_key) == 3
    if any(len(k) != len(first_key) for k in counts):
        raise ValueError('All count keys must share the same tuple arity')

    norm_counts = {
        (k if has_proto else (k[0], int(k[1]), '__all__')): int(n)
        for k, n in counts.items()
    }
    raw_weights = {key: 1.0 / max(n, int(support_floor)) for key, n in norm_counts.items()}

    proto_totals, proto_rows, fam_y_rows = {}, {}, {}
    for (src, y, proto), n in norm_counts.items():
        fam = canonical_family(src)
        fyp = (fam, int(y), proto)
        fy = (fam, int(y))
        proto_totals[fyp] = proto_totals.get(fyp, 0.0) + n * raw_weights[(src, int(y), proto)]
        proto_rows[fyp] = proto_rows.get(fyp, 0) + n
        fam_y_rows[fy] = fam_y_rows.get(fy, 0) + n

    pre_fam_weights, fam_y_mass = {}, {}
    for (src, y, proto), n in norm_counts.items():
        fam = canonical_family(src)
        fyp = (fam, int(y), proto)
        fy = (fam, int(y))
        if has_proto:
            proto_target = min(1.0, proto_rows[fyp] / float(support_floor))
            w = (raw_weights[(src, int(y), proto)] / max(proto_totals[fyp], 1e-12)) * proto_target
        else:
            w = raw_weights[(src, int(y), proto)]
        pre_fam_weights[(src, int(y), proto)] = w
        fam_y_mass[fy] = fam_y_mass.get(fy, 0.0) + n * w

    unnorm = {}
    for (src, y, proto), _n in norm_counts.items():
        fy = (canonical_family(src), int(y))
        target = min(1.0, fam_y_rows[fy] / float(support_floor)) if (has_proto or balance_class_mass) else 1.0
        denom = fam_y_mass[fy] if has_proto else max(fam_y_mass[fy], 1.0)
        unnorm[(src, int(y), proto)] = pre_fam_weights[(src, int(y), proto)] / max(denom, 1e-12) * target

    if max_weight_ratio is not None:
        vals = list(unnorm.values())
        anchor = float(np.median(vals)) if cap_anchor == 'median' else float(min(vals))
        cap = anchor * float(max_weight_ratio)
        unnorm = {key: min(w, cap) for key, w in unnorm.items()}

    total_rows = sum(norm_counts.values())
    if balance_class_mass:
        class_mass = {
            y: sum(n * unnorm[k] for k, n in norm_counts.items() if k[1] == y)
            for y in (0, 1)
        }
        if class_mass[0] > 0.0 and class_mass[1] > 0.0:
            atk_share = float(attack_mass_share)
            ben_share = 1.0 - atk_share
            scaled = {
                k: float(w * ((atk_share if k[1] == 1 else ben_share) * total_rows / class_mass[k[1]]))
                for k, w in unnorm.items()
            }
        else:
            total_mass = sum(n * unnorm[k] for k, n in norm_counts.items())
            scale = total_rows / max(total_mass, 1e-12)
            scaled = {k: float(w * scale) for k, w in unnorm.items()}
    else:
        total_mass = sum(n * unnorm[k] for k, n in norm_counts.items())
        scale = total_rows / max(total_mass, 1e-12)
        scaled = {k: float(w * scale) for k, w in unnorm.items()}

    if not has_proto:
        scaled = {(k[0], k[1]): w for k, w in scaled.items()}
    return scaled, int(total_rows)


def batch_weights_from_lookup(sources, labels, weight_lookup, *, protos=None):
    """Vectorized lookup of normalized training weights for one streaming batch."""
    src_series = pd.Series(sources, dtype='object').astype(str)
    lbl_arr = np.asarray(labels, dtype=np.int8)
    out = np.full(len(lbl_arr), np.nan, dtype=np.float32)
    sample_key = next(iter(weight_lookup), None)
    if sample_key is not None and len(sample_key) == 3:
        if protos is None:
            raise ValueError('Protocol-stratified weight lookup requires protocol labels')
        proto_arr = np.asarray(protos, dtype=object).astype(str)
        for y in (0, 1):
            y_mask = lbl_arr == y
            if not y_mask.any():
                continue
            for proto in np.unique(proto_arr[y_mask]):
                sub_mask = y_mask & (proto_arr == proto)
                mapping = {src: w for (src, lbl, prt), w in weight_lookup.items() if lbl == y and prt == proto}
                out[sub_mask] = src_series.iloc[sub_mask].map(mapping).to_numpy(dtype=np.float32)
    else:
        for y in (0, 1):
            mask = lbl_arr == y
            if not mask.any():
                continue
            mapping = {src: w for (src, lbl), w in weight_lookup.items() if lbl == y}
            out[mask] = src_series.iloc[mask].map(mapping).to_numpy(dtype=np.float32)
    if len(out) and not np.isfinite(out).all():
        raise ValueError('Missing entry in training weight lookup')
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


def weighted_fpr_threshold(scores, labels, source_groups, *, max_fpr=0.01):
    """Lowest score >= threshold keeping group-equalized benign FPR <= max_fpr."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    groups = np.asarray(source_groups, dtype=object)
    if scores.ndim != 1 or scores.shape != labels.shape or scores.shape != groups.shape:
        raise ValueError('Group-balanced calibration requires aligned 1D arrays')
    if not (0.0 < max_fpr < 1.0):
        raise ValueError('max_fpr must be strictly between 0 and 1')
    neg = labels == 0
    if not neg.any():
        raise ValueError('Calibration split must contain benign rows')
    neg_scores = scores[neg]
    if not np.isfinite(neg_scores).all():
        raise ValueError('Nonfinite benign scores in group-balanced calibration')
    neg_groups = groups[neg]
    uniq_groups, inv = np.unique(neg_groups.astype(str), return_inverse=True)
    counts = np.bincount(inv)
    weights = 1.0 / (len(uniq_groups) * counts[inv].astype(np.float64))

    order = np.argsort(neg_scores, kind='mergesort')[::-1]
    sorted_scores = neg_scores[order]
    sorted_weights = weights[order]
    # Group exact ties together so stepping past a tie block skips all tied rows cleanly.
    diff_idx = np.flatnonzero(np.diff(sorted_scores) != 0) + 1
    starts = np.concatenate(([0], diff_idx))
    ends = np.concatenate((diff_idx, [len(sorted_scores)]))

    above = 0.0
    for start, end in zip(starts, ends):
        val = float(sorted_scores[start])
        block_w = float(sorted_weights[start:end].sum())
        if above + block_w <= float(max_fpr) + 1e-12:
            above += block_w
        else:
            return float(np.nextafter(val, np.inf))
    return float(sorted_scores[-1])


def _search_optimal_threshold(
    scores,
    labels,
    src_arr,
    unique_srcs,
    candidates,
    fallback,
    *,
    winsorize_fpr_cap=0.05,
    pooled_mask=None,
):
    """Find threshold maximizing macro F1 subject to tiered median, balanced, and pooled FPR caps."""
    neg_pool = (labels == 0) if pooled_mask is None else ((labels == 0) & pooled_mask)
    if not neg_pool.any() or not unique_srcs:
        return float(fallback)
    for max_med_fpr, max_bal_fpr, max_pooled_fpr in (
        (0.02, 0.02, 0.05),
        (0.03, 0.05, 0.10),
        (0.05, 0.08, 0.15),
    ):
        best_obj, best_thr = -1.0, None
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
            clipped_fprs = (
                np.minimum(fpr_list, float(winsorize_fpr_cap))
                if (fpr_list and winsorize_fpr_cap is not None)
                else fpr_list
            )
            balanced_fpr = float(np.mean(clipped_fprs)) if fpr_list else 1.0
            pooled_fpr = float(np.mean(scores[neg_pool] >= thr))
            if med_fpr <= max_med_fpr and balanced_fpr <= max_bal_fpr and pooled_fpr <= max_pooled_fpr:
                obj = (float(np.mean(f1_list)) if f1_list else 0.0) - 0.5 * max(pooled_fpr, balanced_fpr)
                if obj > best_obj:
                    best_obj = obj
                    best_thr = float(thr)
        if best_thr is not None:
            return best_thr
    return float(fallback)


def select_operating_points(scores, labels, sources, *, winsorize_fpr_cap=0.05, min_calib_auroc=0.65):
    """Compute leak-free operating thresholds purely from calibration/selection margins."""
    from .training import select_threshold

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    if scores.ndim != 1 or scores.shape != labels.shape or len(scores) != len(sources):
        raise ValueError('Operating-point calibration requires aligned 1D arrays')
    if winsorize_fpr_cap is not None and (not np.isfinite(winsorize_fpr_cap) or winsorize_fpr_cap <= 0.0):
        raise ValueError('winsorize_fpr_cap must be positive or None')
    neg = labels == 0
    if not neg.any():
        raise ValueError('Calibration split must contain benign rows')

    pooled_5 = float(select_threshold(scores, labels, max_fpr=0.05))
    pooled_1 = float(select_threshold(scores, labels, max_fpr=0.01))

    fam_arr = np.array([canonical_family(s) for s in sources], dtype=object)
    fam_1, fam_2, fam_5 = [], [], []
    for fam in sorted(set(fam_arr[neg])):
        sel = fam_arr == fam
        if (labels[sel] == 0).any():
            fam_5.append(float(select_threshold(scores[sel], labels[sel], max_fpr=0.05)))
            fam_2.append(float(select_threshold(scores[sel], labels[sel], max_fpr=0.02)))
            fam_1.append(float(select_threshold(scores[sel], labels[sel], max_fpr=0.01)))

    med_5 = float(np.median(fam_5))
    med_2 = float(np.median(fam_2))
    med_1 = float(np.median(fam_1))

    src_arr = np.array([evaluation_family(s) for s in sources], dtype=object)
    macro_weighted_1 = float(weighted_fpr_threshold(scores, labels, src_arr, max_fpr=0.01))

    # Optimize macro family F1 while guarding source-balanced, median-family, and pooled FPR.
    candidates = np.unique(
        np.concatenate([
            np.quantile(scores, np.linspace(0.05, 0.995, 190)),
            [0.0, pooled_5, pooled_1, med_5, med_2, med_1, macro_weighted_1],
        ])
    )
    unique_srcs = sorted(set(src_arr))
    optimal_balanced = _search_optimal_threshold(
        scores,
        labels,
        src_arr,
        unique_srcs,
        candidates,
        macro_weighted_1,
        winsorize_fpr_cap=winsorize_fpr_cap,
    )

    flow_srcs = []
    for src in unique_srcs:
        m = src_arr == src
        ym = labels[m]
        if (ym == 1).any() and (ym == 0).any():
            if float(roc_auc_score(ym, scores[m])) < float(min_calib_auroc):
                continue
        flow_srcs.append(src)
    if not flow_srcs:
        optimal_flow_balanced = optimal_balanced
    elif flow_srcs == unique_srcs:
        optimal_flow_balanced = optimal_balanced
    else:
        flow_mask = np.isin(src_arr, flow_srcs)
        flow_fallback = (
            float(weighted_fpr_threshold(scores[flow_mask], labels[flow_mask], src_arr[flow_mask], max_fpr=0.01))
            if (neg & flow_mask).any()
            else optimal_balanced
        )
        optimal_flow_balanced = _search_optimal_threshold(
            scores,
            labels,
            src_arr,
            flow_srcs,
            candidates,
            flow_fallback,
            winsorize_fpr_cap=winsorize_fpr_cap,
            pooled_mask=flow_mask,
        )

    return {
        'default_p05': 0.0,
        'calibrated_5pct_fpr': pooled_5,
        'calibrated_1pct_fpr': pooled_1,
        'macro_median_5pct_fpr': med_5,
        'macro_median_2pct_fpr': med_2,
        'macro_median_1pct_fpr': med_1,
        'macro_weighted_1pct_fpr': macro_weighted_1,
        'optimal_balanced': optimal_balanced,
        'optimal_flow_balanced': optimal_flow_balanced,
    }


def calibrate_target_threshold(benign_scores, *, max_fpr=0.01):
    """Calibrate an explicit FPR threshold using only benign flows from a target capture."""
    from .training import select_threshold

    scores = np.asarray(benign_scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Target calibration requires a nonempty 1D array of finite benign scores')
    return float(select_threshold(scores, np.zeros(len(scores), dtype=np.int8), max_fpr=max_fpr))
