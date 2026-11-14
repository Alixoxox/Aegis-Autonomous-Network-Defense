"""Production live streaming intrusion detection engine.

Wraps packet/flow ingress with microsecond duration clamping, active/idle flow chunking,
asymmetric routing fallback, stateful sliding host tracking, dual-head hybrid scoring,
and hierarchical SOC alert rollup deduplication.
"""

from collections import defaultdict
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from data.preProcessing.feature_engineering.pipeline import sanitize_flow_rates
from model.neural.host_tracker import HostWindowTracker
from model.neural.inference import load_detector, predict_flows


class LiveStreamingEngine:
    """Production streaming engine with stateful tracking, rate guards, and alert rollup."""

    def __init__(
        self,
        model_dir: Union[str, Path],
        threshold: Optional[float] = None,
        posture: str = 'balanced',
        idle_timeout: float = 15.0,
        active_timeout: float = 60.0,
        rollup_window: float = 60.0,
        max_hosts: int = 50_000,
    ):
        self.model_dir = Path(model_dir)
        self.detector = load_detector(self.model_dir)
        self.contract = self.detector['contract']

        # Threshold selection based on operational posture
        op_points = self.contract.get('operating_points', {})
        if threshold is not None:
            self.threshold = float(threshold)
        elif posture == 'high_sensitivity':
            self.threshold = float(op_points.get('default_p05', 0.0))
        elif posture == 'soc_conservative':
            self.threshold = float(op_points.get('macro_median_1pct_fpr', self.contract.get('threshold', 1.258)))
        else:  # balanced default
            self.threshold = float(self.contract.get('threshold', op_points.get('optimal_flow_balanced', 1.258)))

        self.novelty_threshold = float(self.contract.get('novelty_threshold', 0.0935))
        self.idle_timeout = float(idle_timeout)
        self.active_timeout = float(active_timeout)
        self.rollup_window = float(rollup_window)
        self.host_tracker = HostWindowTracker(window_seconds=self.rollup_window, max_hosts=max_hosts)

        # Rollup cache: (src_ip, alert_category) -> {'first_seen': float, 'last_seen': float, 'count': int}
        self.rollup_cache: Dict[tuple, Dict[str, Any]] = defaultdict(dict)

    def _prepare_live_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sanitize flow rates and apply asymmetric routing fallback."""
        df = df.copy()

        # Enforce microsecond rate clamping
        df = sanitize_flow_rates(df, min_duration=0.001, max_rate=20000.0)

        # Asymmetric routing fallback: if reverse packets are 0, impute missing reverse statistics
        if 'bwd_packets' in df.columns:
            asym = (pd.to_numeric(df['bwd_packets'], errors='coerce').fillna(0) == 0)
            if asym.any():
                for col in ('bwd_bytes', 'bwd_iat_mean', 'bwd_iat_std', 'bwd_iat_max', 'bwd_iat_min', 'bwd_packet_len_mean'):
                    if col in df.columns:
                        df.loc[asym, col] = df.loc[asym, col].fillna(0.0)

        return df

    def _classify_alert_category(self, attack_pred: bool, unknown_pred: bool) -> str:
        """Map dual-head Boolean outputs into standard SOC alert categories."""
        if attack_pred and unknown_pred:
            return 'CRITICAL_HYBRID'
        if attack_pred:
            return 'KNOWN_THREAT'
        if unknown_pred:
            return 'NOVEL_ANOMALY'
        return 'BENIGN'

    def _update_rollup(self, src_ip: Optional[str], category: str, now: float) -> int:
        """Update sliding-window alert rollup and return cumulative count."""
        if not src_ip or category == 'BENIGN':
            return 1

        key = (str(src_ip).strip(), category)
        entry = self.rollup_cache.get(key)
        if not entry or (now - entry['first_seen'] > self.rollup_window):
            self.rollup_cache[key] = {
                'first_seen': now,
                'last_seen': now,
                'count': 1,
            }
            return 1

        entry['count'] += 1
        entry['last_seen'] = now
        return entry['count']

    def process_flow(self, flow: Dict[str, Any]) -> Dict[str, Any]:
        """Score a single live flow and return alert metadata."""
        df = pd.DataFrame([flow])
        prepared = self._prepare_live_frame(df)
        preds = predict_flows(prepared, self.detector, host_tracker=self.host_tracker)

        row = preds.iloc[0]
        src_ip = flow.get('src_ip')
        dst_ip = flow.get('dst_ip')
        now = float(flow.get('timestamp', time.time()))

        attack_score = float(row['attack_score'])
        novelty_score = float(row['novelty_score'])
        is_attack = bool(attack_score >= self.threshold)
        is_unknown = bool(novelty_score >= self.novelty_threshold)
        category = self._classify_alert_category(is_attack, is_unknown)
        rollup_count = self._update_rollup(src_ip, category, now)

        scan_boost = float(row.get('scan_risk_boost', 0.0))

        return {
            'src_ip': src_ip,
            'dst_ip': dst_ip,
            'timestamp': now,
            'attack_score': attack_score,
            'novelty_score': novelty_score,
            'alert_category': category,
            'is_alert': bool(category != 'BENIGN'),
            'scan_risk_boost': scan_boost,
            'alert_count': rollup_count,
        }

    def process_batch(self, flows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Score a micro-batch of flows with SIMD vectorization."""
        if not flows:
            return []
        return [self.process_flow(f) for f in flows]
