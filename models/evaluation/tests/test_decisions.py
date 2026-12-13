import numpy as np
import pandas as pd

from models.evaluation.decisions import DecisionPolicy


def test_guardrail_alerts_below_threshold_and_excludes_port_445():
    frame = pd.DataFrame(
        {
            "numeric__duration": [-1.0, -1.0, -1.0],
            "numeric__fwd_packet_fraction": [-1.0, -1.0, -1.0],
            "numeric__dst_port": [0.0, 0.0, 0.0],
            "protocol__protocol_tcp": [1.0, 1.0, 0.0],
            "dst_port": [80, 445, 80],
        }
    )
    policy = DecisionPolicy(
        threshold=0.5,
        guardrail={
            "enabled": True,
            "low_threshold": -2.0,
            "fwd_packet_fraction_max": -0.7,
            "duration_max": 0.0,
            "protocol_feature": "protocol__protocol_tcp",
            "exclude_dst_ports": [445],
        },
        model_features=(
            "numeric__duration",
            "numeric__fwd_packet_fraction",
            "numeric__dst_port",
            "protocol__protocol_tcp",
        ),
    )
    alerts = policy.apply(np.array([0.0, 0.0, 0.0]), frame)
    assert alerts.tolist() == [True, False, False]


def test_threshold_alerts_above_frozen_value():
    frame = pd.DataFrame({"numeric__duration": [0.0, 0.0]})
    policy = DecisionPolicy(threshold=0.25, model_features=("numeric__duration",))
    assert policy.apply(np.array([0.2, 0.3]), frame).tolist() == [False, True]
