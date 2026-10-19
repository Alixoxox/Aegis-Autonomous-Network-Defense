import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from test_pipeline import flows


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "pyarrow is required for Parquet integration")
class ParquetTests(unittest.TestCase):
    def test_profile_fit_transform(self):
        import pandas as pd
        from feature_engineering.cli import fit, profile, transform

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = flows().assign(source_dataset=["a", "a", "b"])
            source = root / "train.parquet"
            data.to_parquet(source, index=False)
            profile(source, root / "audit")
            report = pd.read_csv(root / "audit" / "missing_overall.csv")
            self.assertEqual(int(report.loc[report.column == "protocol", "missing"].iloc[0]), 1)
            artifact = root / "pipeline.joblib"
            fit(source, artifact, 3)
            transformed = root / "transformed.parquet"
            transform(source, artifact, transformed)
            result = pd.read_parquet(transformed)
            manifest = json.loads(artifact.with_suffix(".json").read_text())
            self.assertEqual(len(result), 3)
            self.assertEqual(len(manifest["model_features"]), 63)
            self.assertEqual(result.label.tolist(), data.label.tolist())
            self.assertTrue(result[manifest["model_features"]].notna().all().all())
            with self.assertRaisesRegex(ValueError, "Output exists"):
                transform(source, artifact, transformed)
            with self.assertRaisesRegex(ValueError, "memory guard"):
                fit(source, root / "large.joblib", 2)
            streaming_artifact = root / "streaming.joblib"
            fit(source, streaming_artifact, 2, streaming=True)
            transform(source, streaming_artifact, root / "streamed.parquet")
            self.assertEqual(len(pd.read_parquet(root / "streamed.parquet")), 3)
            data.loc[0, "label"] = None
            data.to_parquet(root / "unknown.parquet", index=False)
            with self.assertRaisesRegex(ValueError, "unknown/invalid"):
                fit(root / "unknown.parquet", root / "invalid.joblib", 3)
            with self.assertRaisesRegex(ValueError, "unknown/invalid"):
                fit(root / "unknown.parquet", root / "invalid_streaming.joblib", 3, streaming=True)
