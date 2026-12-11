"""Unit tests for two-level hybrid alerting in inference.py."""

import unittest
import numpy as np
import pandas as pd
import torch
from torch import nn

from models.neural.inference import predict_features


class DummyClassifier(nn.Module):
    def __init__(self, fixed_score):
        super().__init__()
        self.score = float(fixed_score)

    def forward(self, x):
        return torch.full((len(x), 1), self.score, dtype=torch.float32)


class DummyNovelty(nn.Module):
    def __init__(self, error_offset):
        super().__init__()
        self.offset = float(error_offset)

    def forward(self, x):
        # Emits fixed reconstruction error
        return x + self.offset


class TestHybridAlerting(unittest.TestCase):
    def setUp(self):
        self.names = ['numeric__feature_a']
        self.frame = pd.DataFrame({'numeric__feature_a': [1.0, 2.0]})

    def test_classifier_only_ignores_unknown(self):
        # Classifier says negative (benign), novelty says error is high (unknown anomaly)
        detector = {
            'classifier': DummyClassifier(fixed_score=-1.5),
            'novelty': DummyNovelty(error_offset=1.0),
            'contract': {
                'contract_version': 3,
                'model_features': self.names,
                'threshold': 0.0,
                'novelty_threshold': 0.1,
                'alert_policy': 'classifier_only',
                'operating_points': {'default_p05': 0.0},
            },
        }
        res = predict_features(self.frame, detector)
        self.assertTrue(res['is_unknown'].all())
        self.assertFalse(res['alert'].any())
        self.assertEqual(res['alert_level'].iloc[0], 'novel_anomaly')

    def test_hybrid_full_alerts_on_unknown(self):
        detector = {
            'classifier': DummyClassifier(fixed_score=-1.5),
            'novelty': DummyNovelty(error_offset=1.0),
            'contract': {
                'contract_version': 3,
                'model_features': self.names,
                'threshold': 0.0,
                'novelty_threshold': 0.1,
                'alert_policy': 'hybrid_full',
                'operating_points': {'default_p05': 0.0},
            },
        }
        res = predict_features(self.frame, detector)
        self.assertTrue(res['is_unknown'].all())
        self.assertTrue(res['alert'].all())
        self.assertEqual(res['alert_level'].iloc[0], 'novel_anomaly')

    def test_hybrid_conservative_respects_lower_bound(self):
        # Case 1: score = -2.0 (< default_p05=0.0) -> suppressed
        detector_low = {
            'classifier': DummyClassifier(fixed_score=-2.0),
            'novelty': DummyNovelty(error_offset=1.0),
            'contract': {
                'contract_version': 3,
                'model_features': self.names,
                'threshold': 1.5,
                'novelty_threshold': 0.1,
                'alert_policy': 'hybrid_conservative',
                'operating_points': {'default_p05': 0.0},
            },
        }
        res_low = predict_features(self.frame, detector_low)
        self.assertFalse(res_low['alert'].any())

        # Case 2: score = 0.5 (>= default_p05=0.0, but < threshold=1.5) -> alerts via novelty!
        detector_mid = {
            'classifier': DummyClassifier(fixed_score=0.5),
            'novelty': DummyNovelty(error_offset=1.0),
            'contract': {
                'contract_version': 3,
                'model_features': self.names,
                'threshold': 1.5,
                'novelty_threshold': 0.1,
                'alert_policy': 'hybrid_conservative',
                'operating_points': {'default_p05': 0.0},
            },
        }
        res_mid = predict_features(self.frame, detector_mid)
        self.assertTrue(res_mid['alert'].all())
        self.assertEqual(res_mid['alert_level'].iloc[0], 'novel_anomaly')

    def test_critical_hybrid_level_when_both_trigger(self):
        detector = {
            'classifier': DummyClassifier(fixed_score=2.0),
            'novelty': DummyNovelty(error_offset=1.0),
            'contract': {
                'contract_version': 3,
                'model_features': self.names,
                'threshold': 0.0,
                'novelty_threshold': 0.1,
                'alert_policy': 'hybrid_full',
                'operating_points': {'default_p05': 0.0},
            },
        }
        res = predict_features(self.frame, detector)
        self.assertTrue(res['alert'].all())
        self.assertEqual(res['alert_level'].iloc[0], 'critical_hybrid')


if __name__ == "__main__":
    unittest.main()

