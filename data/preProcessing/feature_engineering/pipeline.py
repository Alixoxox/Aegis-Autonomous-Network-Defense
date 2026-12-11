"""Canonical flow data -> fixed numerical model observations."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from data.scapy.utils.context import CONTEXT_COLUMNS

BASE_NUMERIC = [
    "src_port", "dst_port", "duration", "fwd_packets", "bwd_packets",
    "fwd_bytes", "bwd_bytes", "flow_bytes_per_sec", "flow_packets_per_sec",
    "fwd_packet_len_mean", "bwd_packet_len_mean", "packet_len_min",
    "packet_len_max", "packet_len_mean", "packet_len_std", "flow_iat_mean",
    "flow_iat_std", "flow_iat_max", "flow_iat_min", "syn_flag", "ack_flag",
    "rst_flag", "fin_flag", "psh_flag",
]
DERIVED = ["total_packets", "total_bytes", "bytes_per_packet",
           "fwd_bwd_packet_ratio", "fwd_bwd_byte_ratio", "fwd_packet_fraction"]
NUMERIC = BASE_NUMERIC + DERIVED
REQUIRED = BASE_NUMERIC + ["protocol"]
LOG_BYTE_FEATURES = ("fwd_bytes", "bwd_bytes", "flow_bytes_per_sec", "total_bytes",
                     "bytes_per_packet", "fwd_bwd_byte_ratio")
COUNTER_POLICY = "captured_volume_v1"


def sanitize_flow_rates(df: pd.DataFrame, min_duration: float = 0.001, max_rate: float = 20000.0) -> pd.DataFrame:
    """Clamps microsecond duration artifacts to prevent astronomical packets/sec explosions."""
    df = df.copy()
    if 'duration' in df.columns:
        dur = pd.to_numeric(df['duration'], errors='coerce').fillna(0.0).to_numpy(dtype=np.float64)
        safe_dur = np.maximum(dur, min_duration)
        if 'total_packets' in df.columns:
            pkts = pd.to_numeric(df['total_packets'], errors='coerce').fillna(0.0).to_numpy(dtype=np.float64)
            recalculated = np.clip(pkts / safe_dur, 0.0, max_rate)
            df['flow_packets_per_sec'] = recalculated
        elif 'fwd_packets' in df.columns and 'bwd_packets' in df.columns:
            fwd = pd.to_numeric(df['fwd_packets'], errors='coerce').fillna(0.0).to_numpy(dtype=np.float64)
            bwd = pd.to_numeric(df['bwd_packets'], errors='coerce').fillna(0.0).to_numpy(dtype=np.float64)
            pkts = fwd + bwd
            recalculated = np.clip(pkts / safe_dur, 0.0, max_rate)
            df['flow_packets_per_sec'] = recalculated
        elif 'flow_packets_per_sec' in df.columns:
            rate = pd.to_numeric(df['flow_packets_per_sec'], errors='coerce').fillna(0.0).to_numpy(dtype=np.float64)
            df['flow_packets_per_sec'] = np.clip(rate, 0.0, max_rate)
    elif 'flow_packets_per_sec' in df.columns:
        rate = pd.to_numeric(df['flow_packets_per_sec'], errors='coerce').fillna(0.0).to_numpy(dtype=np.float64)
        df['flow_packets_per_sec'] = np.clip(rate, 0.0, max_rate)
    return df


def counter_reliability_masks(frame):
    """Contradictions with observed IP bytes; absent evidence stays unassessed."""
    masks = {}
    for direction in ("fwd", "bwd"):
        payload = pd.to_numeric(frame[f"{direction}_bytes"], errors="coerce").astype("float64")
        packets = pd.to_numeric(frame[f"{direction}_packets"], errors="coerce").astype("float64")
        evidence = frame.get(f"{direction}_ip_bytes", pd.Series(np.nan, index=frame.index))
        ip_bytes = pd.to_numeric(evidence, errors="coerce").astype("float64")
        known = np.isfinite(ip_bytes) & (ip_bytes >= 0) & (ip_bytes % 1 == 0)
        masks[direction] = (known & np.isfinite(payload) & (payload >= 0)
                            & ((payload > ip_bytes) | ((packets == 0) & (payload > 0))))
    return pd.DataFrame(masks, index=frame.index)


class FlowFeatures(TransformerMixin, BaseEstimator):
    """Stateless engineering; annotations and identifiers never enter output."""

    def __init__(self, include_context=False, log_byte_features=False, counter_reliability=False):
        self.include_context = include_context
        self.log_byte_features = log_byte_features
        self.counter_reliability = counter_reliability

    def fit(self, X, y=None):
        self.transform(X)
        self.n_features_in_ = len(X.columns)
        return self

    def transform(self, X):
        context = list(CONTEXT_COLUMNS) if getattr(self, "include_context", False) else []
        missing = sorted(set(REQUIRED + context) - set(X.columns))
        if missing:
            raise ValueError(f"Missing canonical inputs: {missing}. Supply unavailable measurements as null.")
        if X.columns.duplicated().any():
            raise ValueError("Duplicate input columns")
        data = X[BASE_NUMERIC].apply(pd.to_numeric, errors="coerce").astype("float64")
        data = data.where(np.isfinite(data) & (data >= 0))
        for col in ("src_port", "dst_port"):
            data[col] = data[col].where((data[col] <= 65535) & (data[col] % 1 == 0))
        if getattr(self, "counter_reliability", False):
            masks = counter_reliability_masks(X)
            for direction in ("fwd", "bwd"):
                name = f"{direction}_bytes"
                data[name] = data[name].mask(masks[direction])
            data['flow_bytes_per_sec'] = data.flow_bytes_per_sec.mask(masks.any(axis=1))
        # Float conversion precedes addition to avoid unsigned integer overflow.
        data["total_packets"] = data.fwd_packets + data.bwd_packets
        data["total_bytes"] = data.fwd_bytes + data.bwd_bytes
        # Sanitize flow_packets_per_sec against microsecond duration rate explosions
        if "duration" in data.columns and "total_packets" in data.columns:
            dur = np.maximum(pd.to_numeric(data["duration"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.001)
            pkts = np.maximum(pd.to_numeric(data["total_packets"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0)
            data["flow_packets_per_sec"] = np.clip(pkts / dur, 0.0, 20000.0)
        for name, numerator, denominator in (
            ("bytes_per_packet", "total_bytes", "total_packets"),
            ("fwd_bwd_packet_ratio", "fwd_packets", "bwd_packets"),
            ("fwd_bwd_byte_ratio", "fwd_bytes", "bwd_bytes"),
            ("fwd_packet_fraction", "fwd_packets", "total_packets"),
        ):
            data[name] = data[numerator] / data[denominator].where(data[denominator] > 0)
        data = data.where(np.isfinite(data))
        if getattr(self, "log_byte_features", False):
            data[list(LOG_BYTE_FEATURES)] = np.log1p(data[list(LOG_BYTE_FEATURES)])
        for name in context:
            values = pd.to_numeric(X[name], errors="coerce").astype("float64")
            data[name] = values.where(np.isfinite(values) & (values >= 0))
        protocol = X["protocol"].astype("string").str.strip().str.lower()
        protocol = protocol.replace({"6": "tcp", "6.0": "tcp", "17": "udp", "17.0": "udp",
                                     "1": "icmp", "1.0": "icmp", "58": "icmpv6", "58.0": "icmpv6"})
        protocol = protocol.mask(protocol.isin(["", "-", "?", "nan", "null", "none"]))
        data["protocol"] = protocol.astype(object).where(protocol.notna(), np.nan)
        return data

    def get_feature_names_out(self, input_features=None):
        context = list(CONTEXT_COLUMNS) if getattr(self, "include_context", False) else []
        return np.array(NUMERIC + context + ["protocol"], dtype=object)


def build_pipeline(include_context=False, log_byte_features=False, counter_reliability=False):
    """Call fit only with Person 2's original training partition."""
    columns = NUMERIC + (list(CONTEXT_COLUMNS) if include_context else [])
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing", keep_empty_features=True)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return Pipeline([
        ("features", FlowFeatures(include_context=include_context, log_byte_features=log_byte_features,
                                  counter_reliability=counter_reliability)),
        ("preprocess", ColumnTransformer([
            ("numeric", numeric, columns),
            ("missing", MissingIndicator(features="all"), columns),
            ("protocol", categorical, ["protocol"]),
        ], remainder="drop", verbose_feature_names_out=True)),
    ])


class StreamingPreprocessor(TransformerMixin, BaseEstimator):
    """Full-training mean imputation and standard scaling with bounded RAM.

    Merge observed moments across batches. Mean-imputed rows contribute zero
    centered deviation, so their variance is observed M2 / total training rows.
    """

    def __init__(self, include_context=False, log_byte_features=False, counter_reliability=False, scaling='standard', extra_numeric=()):
        self.include_context = include_context
        self.log_byte_features = log_byte_features
        self.counter_reliability = counter_reliability
        self.scaling = scaling
        self.extra_numeric = extra_numeric

    def _numeric_columns(self):
        extra = list(getattr(self, 'extra_numeric', ()))
        if len(extra) != len(set(extra)) or any(not isinstance(n, str) or not n.startswith('cic_') for n in extra):
            raise ValueError('Extra measurements must have unique cic_ names; metadata is forbidden')
        return NUMERIC + (list(CONTEXT_COLUMNS) if self.include_context else []) + extra

    def _observations(self, frame):
        data = FlowFeatures(include_context=self.include_context,
                            log_byte_features=getattr(self, 'log_byte_features', False),
                            counter_reliability=getattr(self, 'counter_reliability', False)).transform(frame)
        for name in getattr(self, 'extra_numeric', ()):
            values = pd.to_numeric(frame.get(name, pd.Series(np.nan, index=frame.index)), errors='coerce').astype('float64')
            data[name] = values.where(np.isfinite(values) & (values >= 0))
        return data

    def fit(self, X, y=None):
        return self.fit_batches([X])

    def fit_batches(self, batches):
        if self.scaling not in ('standard', 'robust'):
            raise ValueError('scaling must be standard or robust')
        include_context = getattr(self, "include_context", False)
        columns = self._numeric_columns()
        count = np.zeros(len(columns), dtype=np.int64)
        mean = np.zeros(len(columns), dtype=np.float64)
        m2 = np.zeros(len(columns), dtype=np.float64)
        rows = 0
        protocols = set()
        reservoir = np.empty((0, len(columns)))
        priorities = np.empty(0)
        rng = np.random.default_rng(42)
        for frame in batches:
            data = self._observations(frame)
            if not len(data):
                continue
            values = data[columns].to_numpy()
            if self.scaling == 'robust':
                scores = rng.random(len(values))
                reservoir = np.concatenate((reservoir, values))
                priorities = np.concatenate((priorities, scores))
                if len(priorities) > 100000:
                    indices = np.argpartition(priorities, 99999)[:100000]
                    reservoir, priorities = reservoir[indices], priorities[indices]
            valid = ~np.isnan(values)
            batch_count = valid.sum(axis=0)
            batch_mean = np.divide(np.where(valid, values, 0).sum(axis=0),
                                   batch_count, out=np.zeros(len(columns)), where=batch_count > 0)
            batch_m2 = np.square(np.where(valid, values - batch_mean, 0)).sum(axis=0)
            combined = count + batch_count
            delta = batch_mean - mean
            weight = np.divide(batch_count, combined, out=np.zeros(len(columns)), where=combined > 0)
            m2 += batch_m2 + delta ** 2 * count * weight
            mean += delta * weight
            count = combined
            rows += len(data)
            protocols.update(data["protocol"].fillna("missing").unique())
        if rows == 0:
            raise ValueError("Cannot fit on empty training data")
        variance = np.maximum(m2 / rows, 0)
        if not np.isfinite(mean).all() or not np.isfinite(variance).all():
            raise ValueError("Training moments overflowed; review numeric feature ranges")
        self.mean_ = mean
        self.var_ = variance
        self.scale_ = np.where(variance > 0, np.sqrt(variance), 1)
        if self.scaling == 'robust':
            medians, widths = [], []
            for column in reservoir.T:
                observed = column[np.isfinite(column)]
                quartiles = np.quantile(observed, [.25, .5, .75]) if len(observed) else np.array([0., 0., 0.])
                medians.append(quartiles[1]); widths.append(quartiles[2]-quartiles[0])
            self.mean_ = np.array(medians)
            self.scale_ = np.where(np.array(widths) > 0, widths, 1.)
            self.quantile_sample_rows_ = len(reservoir)
            self.quantile_seed_ = 42
        self.observed_counts_ = count
        self.training_rows_ = rows
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
            pd.DataFrame({"protocol": sorted(protocols)}))
        return self

    def transform(self, X):
        check_is_fitted(self, "mean_")
        include_context = getattr(self, "include_context", False)
        data = self._observations(X)
        if data.empty:
            return np.empty((0, len(self.get_feature_names_out())), dtype=np.float64)
        columns = self._numeric_columns()
        values = data[columns].to_numpy()
        missing = np.isnan(values)
        filled = np.where(missing, self.mean_, values)
        scaled = (filled - self.mean_) / self.scale_
        encoded = self.encoder_.transform(data[["protocol"]].fillna("missing"))
        return np.concatenate([scaled, missing.astype(float), encoded], axis=1)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "mean_")
        columns = self._numeric_columns()
        return np.array([f"numeric__{name}" for name in columns]
                        + [f"missing__missingindicator_{name}" for name in columns]
                        + [f"protocol__{name}" for name in self.encoder_.get_feature_names_out()], dtype=object)


COMMON_NUMERIC = frozenset((
    'duration', 'fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes',
    'dst_port', 'flow_bytes_per_sec', 'flow_packets_per_sec', 'total_packets',
    'total_bytes', 'bytes_per_packet', 'fwd_bwd_packet_ratio',
    'fwd_bwd_byte_ratio', 'fwd_packet_fraction',
))
_METADATA = frozenset(('label', 'attack_family', 'attack_category', 'attack_technique',
                       'source_dataset', 'timestamp', 'src_ip', 'dst_ip',
                       'capture_id', 'is_synthetic', 'dataset'))


def select_feature_names(ordered_names, feature_set='full', drop_ports=False, missing_indicators=True):
    """Choose predictors without reordering an existing preprocessor contract."""
    names = list(ordered_names)
    if feature_set not in ('full', 'common'):
        raise ValueError('feature_set must be full or common')
    if len(names) != len(set(names)) or not names or any(not isinstance(n, str) for n in names):
        raise ValueError('Predictor names must be unique nonempty strings')
    for name in names:
        raw = name.removeprefix('numeric__').removeprefix('missing__missingindicator_')
        if raw in _METADATA:
            raise ValueError('Metadata must remain separate from predictors')
    selected = names if feature_set == 'full' else [n for n in names if n.startswith('protocol__') or
                n.removeprefix('numeric__').removeprefix('missing__missingindicator_') in COMMON_NUMERIC]
    selected = [n for n in selected if not (drop_ports and n.removeprefix('numeric__').removeprefix('missing__missingindicator_') in ('src_port','dst_port'))
                and (missing_indicators or not n.startswith('missing__'))]
    if not selected:
        raise ValueError('No common features in the supplied predictor contract')
    return selected


def select_features(values, ordered_names, feature_set='full'):
    """Return an ablated numerical matrix and its ordered predictor names."""
    names = list(ordered_names)
    chosen = select_feature_names(names, feature_set)
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != len(names):
        raise ValueError('Values must match the ordered predictor contract')
    positions = {n: i for i, n in enumerate(names)}
    return values[:, [positions[n] for n in chosen]], chosen


class SelectedPreprocessor:
    """Save a fixed feature selection around an already training-fitted transform.

    The base still recomputes current-flow derived features and applies its
    original training moments. Selection never fits on inference/evaluation
    rows. Explicit properties keep joblib unpickling independent of delegation.
    """
    def __init__(self, base, feature_set='common', drop_ports=False, missing_indicators=True):
        self.base = base
        self.feature_set = feature_set
        self.drop_ports = drop_ports
        self.missing_indicators = missing_indicators
        self.base_feature_names_ = list(base.get_feature_names_out())
        self.selected_names_ = select_feature_names(self.base_feature_names_, feature_set, drop_ports, missing_indicators)
        positions = {name: index for index, name in enumerate(self.base_feature_names_)}
        self.indices_ = np.array([positions[name] for name in self.selected_names_], dtype=np.int64)

    def transform(self, frame):
        if list(self.base.get_feature_names_out()) != self.base_feature_names_:
            raise ValueError('Base preprocessor feature order changed after selection')
        return self.base.transform(frame)[:, self.indices_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.selected_names_, dtype=object)

    def get_numeric_mask(self):
        return np.array([name.startswith('numeric__') for name in self.selected_names_])

    @property
    def log_byte_features(self):
        return self.base.log_byte_features

    @property
    def counter_reliability(self):
        return self.base.counter_reliability

    @property
    def include_context(self):
        return self.base.include_context

    @property
    def training_rows_(self):
        return self.base.training_rows_
