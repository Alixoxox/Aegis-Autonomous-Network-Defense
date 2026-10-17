import tempfile
from pathlib import Path
import unittest

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from test_pipeline import flows
from feature_engineering.pipeline import FlowFeatures, NUMERIC, StreamingPreprocessor


class StreamingTests(unittest.TestCase):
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
