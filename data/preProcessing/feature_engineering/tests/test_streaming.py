import tempfile
from pathlib import Path
import unittest

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from test_pipeline import flows
from feature_engineering.pipeline import FlowFeatures, NUMERIC, StreamingPreprocessor, build_pipeline


class StreamingTests(unittest.TestCase):
    def test_reliability_masks_before_deriving_and_logging_without_evidence_fallback(self):
        data = flows()
        data.loc[0, ["fwd_bytes", "bwd_bytes", "flow_bytes_per_sec"]] = [1000, 20, 1020]
        data.loc[1, ["fwd_bytes", "fwd_packets"]] = [5, 0]
        data["fwd_ip_bytes"] = [60, 50, np.nan]
        data["bwd_ip_bytes"] = [60, -1, 50]
        data.loc[2, "bwd_bytes"] = 0
        result = FlowFeatures(log_byte_features=True, counter_reliability=True).transform(data)
        self.assertTrue(result.loc[:1, "fwd_bytes"].isna().all())
        self.assertTrue(result.loc[:1, "flow_bytes_per_sec"].isna().all())
        for name in ("total_bytes", "bytes_per_packet", "fwd_bwd_byte_ratio"):
            self.assertTrue(result.loc[:1, name].isna().all())
        self.assertEqual(result.loc[2, "bwd_bytes"], 0)
        self.assertEqual(result.loc[1, "bwd_bytes"], np.log1p(data.loc[1, "bwd_bytes"]))
        np.testing.assert_array_equal(result.duration, data.duration)
        # Canonical sources lacking original IP counters remain unassessed.
        without = data.drop(columns=["fwd_ip_bytes", "bwd_ip_bytes"])
        np.testing.assert_array_equal(
            FlowFeatures(log_byte_features=True, counter_reliability=True).transform(without)[NUMERIC],
            FlowFeatures(log_byte_features=True).transform(without)[NUMERIC])
        fitted = StreamingPreprocessor(log_byte_features=True, counter_reliability=True).fit(data)
        self.assertTrue(np.isfinite(fitted.transform(data)).all())

    def test_byte_logs_follow_derivation_and_preserve_missingness(self):
        data = flows()
        data.loc[0, ["fwd_bytes", "bwd_bytes", "fwd_packets", "bwd_packets"]] = [8, 3, 1, 1]
        data.loc[1, "fwd_bytes"] = np.nan
        data.loc[2, ["fwd_bytes", "bwd_bytes"]] = [0, 0]
        logged = FlowFeatures(log_byte_features=True).transform(data)
        self.assertAlmostEqual(logged.loc[0, "total_bytes"], np.log1p(11))
        self.assertAlmostEqual(logged.loc[0, "bytes_per_packet"], np.log1p(5.5))
        self.assertAlmostEqual(logged.loc[0, "fwd_bwd_byte_ratio"], np.log1p(8 / 3))
        self.assertTrue(np.isnan(logged.loc[1, "fwd_bytes"]))
        self.assertEqual(logged.loc[2, "total_bytes"], 0)
        np.testing.assert_array_equal(logged.duration, data.duration)
        stream = StreamingPreprocessor(log_byte_features=True).fit_batches([data[:1], data[1:]])
        imputed = SimpleImputer(strategy="mean", keep_empty_features=True).fit_transform(logged[NUMERIC])
        np.testing.assert_allclose(stream.transform(data)[:, :len(NUMERIC)],
                                   StandardScaler().fit_transform(imputed), atol=1e-12)
        self.assertTrue(np.isfinite(build_pipeline(log_byte_features=True).fit_transform(data)).all())

    def test_unpickled_legacy_objects_default_to_unlogged_semantics(self):
        data = flows()
        pipeline = StreamingPreprocessor().fit(data)
        expected = pipeline.transform(data)
        del pipeline.log_byte_features
        np.testing.assert_array_equal(pipeline.transform(data), expected)
        features = FlowFeatures()
        expected_features = features.transform(data)
        del features.log_byte_features
        np.testing.assert_array_equal(features.transform(data)[NUMERIC], expected_features[NUMERIC])

    def test_matches_in_memory_mean_imputation_and_scaling(self):
        data = flows()
        data.loc[0, "duration"] = np.nan
        data["syn_flag"] = np.nan
        data.loc[0:1, "ack_flag"] = np.nan
        data.loc[2, "bwd_packets"] = 0
        engineered = FlowFeatures().transform(data)
        expected = StandardScaler().fit_transform(SimpleImputer(
            strategy="mean", keep_empty_features=True).fit_transform(engineered[NUMERIC]))
        pipeline = StreamingPreprocessor().fit_batches([data.iloc[:1], data.iloc[1:2], data.iloc[2:]])
        actual = pipeline.transform(data)
        np.testing.assert_allclose(actual[:, :len(NUMERIC)], expected, atol=1e-12)
        self.assertEqual(pipeline.training_rows_, 3)
        np.testing.assert_allclose(actual, StreamingPreprocessor().fit(data).transform(data), atol=1e-12)
        self.assertEqual(len(pipeline.get_feature_names_out()), actual.shape[1])

    def test_reload_unknown_protocol_and_no_refitting(self):
        pipeline = StreamingPreprocessor().fit(flows())
        means = pipeline.mean_.copy()
        unseen = flows().assign(protocol="unseen", label=999, duration=1000)
        expected = pipeline.transform(unseen)
        self.assertTrue(np.isfinite(expected).all())
        self.assertTrue((expected[:, 2 * len(NUMERIC):] == 0).all())
        np.testing.assert_array_equal(means, pipeline.mean_)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pipeline.joblib"
            joblib.dump(pipeline, path)
            np.testing.assert_array_equal(expected, joblib.load(path).transform(unseen))
        with self.assertRaisesRegex(ValueError, "empty"):
            StreamingPreprocessor().fit_batches([])
