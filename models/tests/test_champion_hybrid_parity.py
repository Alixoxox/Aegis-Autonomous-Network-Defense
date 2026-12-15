"""Parity, missing-indicator, novelty-head, and schema validation tests for Champion & Hybrid inference."""

import copy
import hashlib
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from models.hybrid.engine import load_hybrid_detector, predict_flows_hybrid
from models.xgboost_final.inference import load_detector, predict_flows


CHAMPION_DIR = Path("models/champion")
FINAL_MODEL_DIR = Path("data/data_repair_v5/tree_behavioral_21/final_model")


def _sample_flows() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "src_port": 51512,
            "dst_port": 443,
            "protocol": "tcp",
            "duration": 1.25,
            "fwd_packets": 10,
            "bwd_packets": 8,
            "flow_packets_per_sec": 14.4,
            "flow_iat_mean": 0.07,
            "flow_iat_std": 0.02,
            "flow_iat_max": 0.15,
            "flow_iat_min": 0.001,
            "syn_flag": 1,
            "ack_flag": 16,
            "rst_flag": 0,
            "fin_flag": 2,
        },
        {
            "src_port": 49152,
            "dst_port": 80,
            "protocol": "tcp",
            "duration": np.nan,
            "fwd_packets": 3,
            "bwd_packets": 0,
            "flow_packets_per_sec": np.nan,
            "flow_iat_mean": np.nan,
            "flow_iat_std": np.nan,
            "flow_iat_max": np.nan,
            "flow_iat_min": np.nan,
            "syn_flag": 3,
            "ack_flag": 0,
            "rst_flag": 0,
            "fin_flag": 0,
        },
        {
            "src_port": np.nan,
            "dst_port": np.nan,
            "protocol": "icmp",
            "duration": 0.05,
            "fwd_packets": 2,
            "bwd_packets": 2,
            "flow_packets_per_sec": 80.0,
            "flow_iat_mean": 0.016,
            "flow_iat_std": 0.005,
            "flow_iat_max": 0.025,
            "flow_iat_min": 0.010,
            "syn_flag": np.nan,
            "ack_flag": np.nan,
            "rst_flag": np.nan,
            "fin_flag": np.nan,
        },
    ])


class ChampionHybridParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.champion = load_detector(CHAMPION_DIR)
        cls.hybrid = load_hybrid_detector(FINAL_MODEL_DIR)

    def test_artifact_hashes_match_and_unchanged(self):
        for fname in ("classifier.ubj", "preprocessor.joblib", "preprocessor.json"):
            h_champ = hashlib.sha256((CHAMPION_DIR / fname).read_bytes()).hexdigest()
            h_final = hashlib.sha256((FINAL_MODEL_DIR / fname).read_bytes()).hexdigest()
            self.assertEqual(h_champ, h_final, f"Hash mismatch between champion and final_model for {fname}")

    def test_66_column_parity_between_champion_and_hybrid(self):
        flows = _sample_flows()
        champ_res = predict_flows(flows, self.champion)
        hybrid_res = predict_flows_hybrid(self.hybrid, flows, alert_policy="classifier_only")

        np.testing.assert_allclose(
            champ_res["attack_score"].to_numpy(),
            hybrid_res["attack_score"].to_numpy(),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            champ_res["label"].to_numpy(),
            hybrid_res["label"].to_numpy(),
        )
        np.testing.assert_array_equal(
            champ_res["alert"].to_numpy(),
            hybrid_res["alert"].to_numpy(),
        )

    def test_missing_indicators_affect_scores_and_are_preserved(self):
        # Row with NaNs must differ from slicing away missingindicator_* columns (which mean-imputes)
        flows = _sample_flows().iloc[[1]].copy()
        canonical_res = predict_flows(flows, self.champion)

        # Simulate the old broken slicing bug
        from models.xgboost_final.inference import _prepare_flow_frame
        prep_df = _prepare_flow_frame(flows, self.hybrid.feature_names, self.hybrid.contract)
        transformed = self.hybrid.preprocessor.transform(prep_df)
        cols = list(self.hybrid.preprocessor.get_feature_names_out())
        self.assertEqual(len(cols), 66)
        full_df = pd.DataFrame(transformed, columns=cols, index=flows.index)
        sliced_df = full_df[self.hybrid.feature_names]
        broken_res = self.hybrid.predict(sliced_df, raw_context=flows, alert_policy="classifier_only")

        self.assertNotAlmostEqual(
            float(canonical_res["attack_score"].iloc[0]),
            float(broken_res["attack_score"].iloc[0]),
            places=4,
            msg="Preserving missing indicators must produce a different score than mean-imputed 21-col slicing",
        )

    def test_hybrid_novelty_head_activates(self):
        self.assertIsNotNone(self.hybrid.novelty)
        flows = _sample_flows()
        res = predict_flows_hybrid(self.hybrid, flows, alert_policy="hybrid_full")
        self.assertIn("novelty_score", res.columns)
        self.assertTrue(np.isfinite(res["novelty_score"].to_numpy()).all())
        self.assertTrue((res["novelty_score"].to_numpy() > 0).all())
        # An extreme outlier flow should exceed novelty_threshold
        extreme = _sample_flows().iloc[[0]].copy()
        extreme["duration"] = 1e6
        extreme["fwd_packets"] = 1_000_000
        extreme["flow_packets_per_sec"] = 1e7
        res_ext = predict_flows_hybrid(self.hybrid, extreme, alert_policy="hybrid_full")
        self.assertTrue(bool(res_ext["is_unknown"].iloc[0]))
        self.assertTrue(bool(res_ext["alert"].iloc[0]))

    def test_behavioral_guardrail_excludes_inbound_https_and_requires_one_sided_flow(self):
        flows = pd.DataFrame([
            {
                "src_port": 443,
                "dst_port": 53392,
                "protocol": "tcp",
                "duration": 0.5706,
                "fwd_packets": 8,
                "bwd_packets": 8,
                "flow_packets_per_sec": 4.42,
                "syn_flag": 0,
                "ack_flag": 16,
                "rst_flag": 0,
                "fin_flag": 2,
            },
            {
                "src_port": 55000,
                "dst_port": 8080,
                "protocol": "tcp",
                "duration": 0.4,
                "fwd_packets": 1,
                "bwd_packets": 5,
                "flow_packets_per_sec": 15.0,
                "syn_flag": 0,
                "ack_flag": 5,
                "rst_flag": 0,
                "fin_flag": 0,
            },
        ])
        champion = copy.deepcopy(self.champion)
        champion["contract"]["threshold"] = 100.0
        hybrid = copy.deepcopy(self.hybrid)
        hybrid.contract["threshold"] = 100.0

        champ_labels = predict_flows(flows, champion)["label"].tolist()
        hybrid_labels = predict_flows_hybrid(hybrid, flows, alert_policy="classifier_only")["label"].tolist()

        self.assertEqual(champ_labels, [0, 1])
        self.assertEqual(hybrid_labels, [0, 1])

    def test_empty_and_invalid_schema_validation(self):
        empty = _sample_flows().iloc[0:0]
        res = predict_flows_hybrid(self.hybrid, empty)
        self.assertEqual(len(res), 0)

        bad = pd.DataFrame({"src_port": [80], "dst_port": [443]})
        with self.assertRaises(ValueError):
            predict_flows_hybrid(self.hybrid, bad)

        dupes = _sample_flows().iloc[[0]].copy()
        dupes = pd.concat([dupes, dupes[["src_port"]]], axis=1)
        with self.assertRaises(ValueError):
            predict_flows_hybrid(self.hybrid, dupes)


if __name__ == "__main__":
    unittest.main()
