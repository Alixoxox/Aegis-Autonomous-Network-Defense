import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from feature_engineering.pipeline import BASE_NUMERIC, FlowFeatures, build_pipeline


def flows():
    frame = pd.DataFrame({name: [1.0, 2.0, 3.0] for name in BASE_NUMERIC})
    frame["protocol"] = ["tcp", "udp", None]
    frame["label"] = [0, 1, 1]
    frame["attack_category"] = ["benign", "attack", "attack"]
    return frame


class PipelineTests(unittest.TestCase):
    def test_zero_and_missing_are_distinct(self):
        data = flows()
        data.loc[0, "bwd_packets"] = 0
        data.loc[1, "fwd_packets"] = np.nan
        data.loc[2, "duration"] = 0
        result = FlowFeatures().fit_transform(data)
        self.assertTrue(pd.isna(result.loc[0, "fwd_bwd_packet_ratio"]))
        self.assertEqual(result.loc[0, "total_packets"], 1)
        self.assertTrue(pd.isna(result.loc[1, "total_packets"]))
        self.assertEqual(result.loc[2, "duration"], 0)
        self.assertNotIn("label", result.columns)

    def test_unsigned_addition_does_not_wrap(self):
        data = flows()
        data["fwd_bytes"] = np.array([2**32 - 1] * 3, dtype=np.uint32)
        data["bwd_bytes"] = np.array([1] * 3, dtype=np.uint32)
        self.assertEqual(FlowFeatures().transform(data).loc[0, "total_bytes"], 2**32)

    def test_no_refitting_and_unknown_protocol(self):
        train = flows()
        train["syn_flag"] = np.nan
        pipeline = build_pipeline().fit(train)
        preprocess = pipeline.named_steps["preprocess"]
        medians = preprocess.named_transformers_["numeric"].named_steps["imputer"].statistics_.copy()
        self.assertEqual(medians[BASE_NUMERIC.index("duration")], 2.0)
        test = flows()
        test["protocol"] = "unseen"
        test["duration"] = 100000
        test["syn_flag"] = np.nan
        values = pipeline.transform(test)
        np.testing.assert_array_equal(medians, preprocess.named_transformers_["numeric"].named_steps["imputer"].statistics_)
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(values.shape[1], len(pipeline.get_feature_names_out()))
        names = pipeline.get_feature_names_out().tolist()
        self.assertTrue((values[:, names.index("missing__missingindicator_syn_flag")] == 1).all())
        protocol_columns = [i for i, name in enumerate(names) if name.startswith("protocol__")]
        self.assertTrue((values[:, protocol_columns] == 0).all())
        changed = test.assign(label=999, attack_category="secret", source_dataset="other")
        np.testing.assert_array_equal(values, pipeline.transform(changed))

    def test_reload_and_required_schema(self):
        data = flows()
        pipeline = build_pipeline().fit(data)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pipeline.joblib"
            joblib.dump(pipeline, path)
            np.testing.assert_array_equal(pipeline.transform(data), joblib.load(path).transform(data))
        with self.assertRaisesRegex(ValueError, "Missing canonical inputs"):
            pipeline.transform(data.drop(columns="duration"))


if __name__ == "__main__":
    unittest.main()
