"""Unit tests for the native standalone XGBoost inference engine."""

import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from models.xgboost_final.inference import (
    load_detector,
    prepare_values,
    score_values,
    predict_features,
    predict_flows,
)


class TestXGBoostInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle_path = Path("models/champion")
        cls.detector = load_detector(cls.bundle_path)

    def test_load_detector_integrity(self):
        self.assertIsNotNone(self.detector['classifier'])
        self.assertIsNotNone(self.detector['preprocessor'])
        self.assertIsNone(self.detector['novelty'])
        self.assertEqual(len(self.detector['contract']['model_features']), 21)
        self.assertIn('behavioral_guardrail', self.detector['contract'])

    def test_prepare_values_clipping(self):
        names = ['numeric__duration', 'protocol__protocol_tcp']
        vals = np.array([[100.0, 1.0], [-100.0, 0.0]])
        clipped = prepare_values(vals, names, numeric_clip=10.0)
        self.assertEqual(clipped[0, 0], 10.0)
        self.assertEqual(clipped[1, 0], -10.0)
        self.assertEqual(clipped[0, 1], 1.0)

    def test_predict_features_schema_validation(self):
        df_invalid = pd.DataFrame({'wrong_feature': [1.0, 2.0]})
        with self.assertRaises(ValueError):
            predict_features(df_invalid, self.detector)

    def test_predict_features_behavioral_guardrail(self):
        names = self.detector['contract']['model_features']
        # Synthetic sweep: TCP=1, fwd_packet_fraction <= -0.70, duration <= 0.0
        synthetic_row = {col: 0.0 for col in names}
        synthetic_row['protocol__protocol_tcp'] = 1.0
        synthetic_row['numeric__fwd_packet_fraction'] = -0.85
        synthetic_row['numeric__duration'] = -0.50
        synthetic_row['numeric__dst_port'] = 0.0  # Normal non-445 port

        df_sweep = pd.DataFrame([synthetic_row])
        res = predict_features(df_sweep, self.detector)
        self.assertEqual(len(res), 1)
        self.assertIn('attack_score', res.columns)
        self.assertIn('label', res.columns)
        self.assertIn('alert', res.columns)

    def test_empty_batch_handling(self):
        names = self.detector['contract']['model_features']
        empty_mat = np.empty((0, len(names)), dtype=np.float32)
        prep = prepare_values(empty_mat, names, allow_nan=True)
        self.assertEqual(prep.shape, (0, len(names)))

        scores = score_values(empty_mat, self.detector['classifier'], names, allow_nan=True)
        self.assertEqual(len(scores), 0)
        self.assertEqual(scores.dtype, np.float64)

        from models.xgboost_final.tree_baseline import score_tree
        tree_scores = score_tree(self.detector['classifier'], empty_mat, names, allow_nan=True)
        self.assertEqual(len(tree_scores), 0)
        self.assertEqual(tree_scores.dtype, np.float64)

        df_empty = pd.DataFrame(columns=names)
        res = predict_features(df_empty, self.detector)
        self.assertEqual(len(res), 0)
        self.assertIn('attack_score', res.columns)
        self.assertIn('label', res.columns)

        res_flows = predict_flows(pd.DataFrame(columns=['src_port', 'dst_port', 'protocol']), self.detector)
        self.assertEqual(len(res_flows), 0)

    def test_1d_array_inference(self):
        names = self.detector['contract']['model_features']
        row = np.zeros(len(names), dtype=np.float32)
        prep = prepare_values(row, names, allow_nan=True)
        self.assertEqual(prep.shape, (1, len(names)))

        scores = score_values(row, self.detector['classifier'], names, allow_nan=True)
        self.assertEqual(len(scores), 1)
        self.assertTrue(np.isfinite(scores[0]))

    def test_dataframe_column_order_independence(self):
        names = self.detector['contract']['model_features']
        row = {col: float(i % 5) for i, col in enumerate(names)}
        df_normal = pd.DataFrame([row])
        # Reverse columns order
        df_reversed = df_normal[names[::-1]]

        score_normal = score_values(df_normal, self.detector['classifier'], names, allow_nan=True)
        score_reversed = score_values(df_reversed, self.detector['classifier'], names, allow_nan=True)
        np.testing.assert_allclose(score_normal, score_reversed, rtol=1e-5)

    def test_predict_flows_with_missing_optional_columns(self):
        # A minimal flow with only the 7 universal required raw columns (no byte counts, no flags, no IAT)
        minimal_flow = pd.DataFrame([{
            'src_port': 443,
            'dst_port': 52341,
            'protocol': 'tcp',
            'duration': 1.5,
            'fwd_packets': 5,
            'bwd_packets': 4,
            'flow_packets_per_sec': 6.0,
        }])
        res = predict_flows(minimal_flow, self.detector)
        self.assertEqual(len(res), 1)
        self.assertIn('attack_score', res.columns)
        self.assertIn('label', res.columns)


if __name__ == '__main__':
    unittest.main()

