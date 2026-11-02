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
                data.loc[masks[direction], f"{direction}_bytes"] = np.nan
            data.loc[masks.any(axis=1), "flow_bytes_per_sec"] = np.nan
        # Float conversion precedes addition to avoid unsigned integer overflow.
        data["total_packets"] = data.fwd_packets + data.bwd_packets
        data["total_bytes"] = data.fwd_bytes + data.bwd_bytes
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

    def __init__(self, include_context=False, log_byte_features=False, counter_reliability=False):
        self.include_context = include_context
        self.log_byte_features = log_byte_features
        self.counter_reliability = counter_reliability

    def fit(self, X, y=None):
        return self.fit_batches([X])

    def fit_batches(self, batches):
        include_context = getattr(self, "include_context", False)
        columns = NUMERIC + (list(CONTEXT_COLUMNS) if include_context else [])
        count = np.zeros(len(columns), dtype=np.int64)
        mean = np.zeros(len(columns), dtype=np.float64)
        m2 = np.zeros(len(columns), dtype=np.float64)
        rows = 0
        protocols = set()
        for frame in batches:
            data = FlowFeatures(include_context=include_context,
                                log_byte_features=getattr(self, "log_byte_features", False),
                                counter_reliability=getattr(self, "counter_reliability", False)).transform(frame)
            if not len(data):
                continue
            values = data[columns].to_numpy()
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
        self.observed_counts_ = count
        self.training_rows_ = rows
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
            pd.DataFrame({"protocol": sorted(protocols)}))
        return self

    def transform(self, X):
        check_is_fitted(self, "mean_")
        include_context = getattr(self, "include_context", False)
        data = FlowFeatures(include_context=include_context,
                            log_byte_features=getattr(self, "log_byte_features", False),
                            counter_reliability=getattr(self, "counter_reliability", False)).transform(X)
        if data.empty:
            return np.empty((0, len(self.get_feature_names_out())), dtype=np.float64)
        columns = NUMERIC + (list(CONTEXT_COLUMNS) if include_context else [])
        values = data[columns].to_numpy()
        missing = np.isnan(values)
        filled = np.where(missing, self.mean_, values)
        scaled = (filled - self.mean_) / self.scale_
        encoded = self.encoder_.transform(data[["protocol"]].fillna("missing"))
        return np.concatenate([scaled, missing.astype(float), encoded], axis=1)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "mean_")
        columns = NUMERIC + (list(CONTEXT_COLUMNS) if getattr(self, "include_context", False) else [])
        return np.array([f"numeric__{name}" for name in columns]
                        + [f"missing__missingindicator_{name}" for name in columns]
                        + [f"protocol__{name}" for name in self.encoder_.get_feature_names_out()], dtype=object)
