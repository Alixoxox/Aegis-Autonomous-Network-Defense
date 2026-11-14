import numpy as np
import pandas as pd

from models.xgb_study import relabel as rl


def frame():
    return pd.DataFrame(dict(
        label=[1, 0, 0, 1, 0, 1],
        timestamp=pd.to_datetime(["2018-02-28 01:00", "2018-02-28 01:01", "2018-02-28 01:02",
                                  "2018-02-28 03:00", "2018-02-28 03:01", "2018-02-28 05:00"]),
        numeric__a=[1., 1., 2., 3., 3., 4.],
        protocol__tcp=[1., 1., 1., 1., 1., 0.],
    ))


def test_policies_are_diagnostic_and_consistent():
    data = frame()
    features = [c for c in data if c.startswith(("numeric__", "protocol__"))]
    frame_out, policies, windows = rl.policy_labels(data, features)
    assert frame_out.label.tolist() == data.label.tolist()

    original, keep, _ = policies["original"]
    assert keep is None and original.tolist() == data.label.tolist()

    labels, keep, _ = policies["drop_mixed_exact"]
    assert keep.sum() == 2
    assert labels[~keep].tolist() == [1, 0, 1, 0]

    labels, keep, _ = policies["majority_exact"]
    grouped = pd.DataFrame(dict(vector=frame_out.vector, label=labels)).groupby("vector")["label"].nunique()
    assert grouped.max() == 1
    assert labels.tolist() == [0, 0, 0, 0, 0, 1]


def test_window_policy_uses_time_windows():
    data = frame()
    features = [c for c in data if c.startswith(("numeric__", "protocol__"))]
    _, policies, windows = rl.policy_labels(data, features)
    labels, keep, _ = policies["window_only"]
    assert keep is None
    assert labels[0] == 1 and labels[4] == 0
    assert len(windows) >= 1
