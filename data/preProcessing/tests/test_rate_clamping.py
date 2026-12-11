import numpy as np
import pandas as pd
import pytest
from data.preProcessing.feature_engineering.pipeline import sanitize_flow_rates, FlowFeatures, REQUIRED

def test_sanitize_flow_rates_clamps_microsecond_dns():
    # 2 packets in 6 microseconds (typical UWF-Sum25-2 DNS flow)
    df = pd.DataFrame({
        'duration': [0.000006, 1.5, 0.0],
        'total_packets': [2, 150, 5],
        'flow_packets_per_sec': [333333.3, 100.0, np.nan]
    })
    cleaned = sanitize_flow_rates(df, min_duration=0.001, max_rate=20000.0)
    # Duration clamped to 0.001s: 2 / 0.001 = 2000.0 pkts/s (well below 333k)
    assert cleaned.loc[0, 'flow_packets_per_sec'] <= 2000.0
    assert cleaned.loc[1, 'flow_packets_per_sec'] == 100.0
    assert cleaned.loc[2, 'flow_packets_per_sec'] <= 20000.0

def test_flow_features_with_rate_sanitization():
    # Verify FlowFeatures bounds microsecond rate explosion
    row = {c: 0.0 for c in REQUIRED if c != 'protocol'}
    row.update({
        'src_port': 53,
        'dst_port': 54321,
        'protocol': 'udp',
        'duration': 0.000006, # 6 microseconds
        'fwd_packets': 1,
        'bwd_packets': 1,
        'flow_packets_per_sec': 333333.3,
    })
    df = pd.DataFrame([row])
    feats = FlowFeatures().transform(df)
    assert feats.loc[0, 'flow_packets_per_sec'] <= 2000.0
