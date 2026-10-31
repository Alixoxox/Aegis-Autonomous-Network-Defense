"""Tests for weight budgets, causal benchmark exclusions and bounded streams."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import joblib

from . import data


class DataTests(unittest.TestCase):
    def test_hierarchical_weights_preserve_source_mass_and_equal_class_mass(self):
        counts = {("ToN-IoT", 1, "common"): 8000, ("ToN-IoT", 1, "rare"): 100,
                  ("ToN-IoT", 0, "benign"): 900, ("small", 0, "benign"): 1000}
        weights, benign, audit = data.training_weights(counts)
        total = sum(counts.values())
        self.assertAlmostEqual(sum(counts[k] * weights[data._key(*k)] for k in counts), total)
        ton = [r for r in audit if r["dataset"] == "ToN-IoT"]
        self.assertAlmostEqual(sum(r["weighted_share"] for r in ton), .75)
        self.assertAlmostEqual(sum(r["weighted_share"] for r in ton if r["label"] == 0), .375)
        rare = next(r for r in ton if r["attack_family"] == "rare")
        common = next(r for r in ton if r["attack_family"] == "common")
        self.assertGreater(rare["row_weight"], common["row_weight"])
        self.assertLess(common["weighted_share"] / rare["weighted_share"], 80)
        self.assertAlmostEqual(900 * benign["ToN-IoT"] + 1000 * benign["small"], 1900)

    def test_web_bruteforce_and_technique_aliases_are_credential_holdouts(self):
        frame = pd.DataFrame({"label": [1, 1, 1, 0, 1],
                              "attack_category": ["cic:web_attack_brute_force", "hikari2021:bruteforce_xml",
                                                  "ton_iot:password", "cic:brute_force_web", "cic:bot"],
                              "attack_family": ["web_attack", "hikari2021_bruteforce_xml", "ton_iot_password", "benign", "bot"],
                              "attack_technique": ["", "", "", "", "Password guessing"]})
        np.testing.assert_array_equal(data.credentials_mask(frame), [True, True, True, False, True])

    def test_family_mapper_reads_literals_without_running_script(self):
        family = data._family_mapper()
        self.assertEqual(family("cic:web_attack_brute_force"), "web_attack")
        self.assertEqual(family("mitre:execution;mitre:persistence"), "mitre_multi")
        self.assertEqual(family("ton_iot:password"), "ton_iot_password")

    def _fixture(self, directory):
        path = Path(directory) / "train.parquet"
        table = pa.table({"numeric__duration": [float(i) for i in range(19)],
                          "missing__duration": [0.] * 19,
                          "label": [0, 1] * 9 + [0],
                          "source_dataset": ["Processed_Network_dataset/Network_dataset_1.csv"] * 19,
                          "attack_family": ["benign", "ton_iot_scanning"] * 9 + ["benign"],
                          "attack_category": ["benign", "ton_iot:scanning"] * 9 + ["benign"]})
        pq.write_table(table, path, row_group_size=7)
        weights, benign_weights, _ = data.training_weights({("ToN-IoT", 0, "benign"): 10,
                                                            ("ToN-IoT", 1, "ton_iot_scanning"): 9})
        return dict(training_files={"R": str(path)}, evaluation_files={"test": str(path)},
                    model_features=["numeric__duration", "missing__duration"], real_group_weights=weights,
                    benign_source_weights=benign_weights, seed=42)

    def test_all_rows_once_resume_buffers_and_metadata_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self._fixture(directory)
            with patch.object(data, "SHUFFLE_ROWS", 8), patch.object(data, "BATCH_SIZE", 4):
                buffers = list(data.iter_buffers(config, "raw", 2))
                resumed = list(data.iter_buffers(config, "raw", 2, start_buffer=1))
                self.assertEqual(sum(len(x[2]) for x in buffers), 19)
                self.assertLessEqual(max(len(x[2]) for x in buffers), 11)
                self.assertEqual(len(resumed), len(buffers) - 1)
                for original, restarted in zip(buffers[1:], resumed):
                    for a, b in zip(original[1:], restarted[1:]): np.testing.assert_array_equal(a, b)
                self.assertEqual(buffers[0][1].shape[1], 2)
                self.assertLessEqual(max(float(x[1][:, 0].max()) for x in buffers), 10)
                benign = list(data.iter_buffers(config, "raw", 0, benign_only=True))
                self.assertEqual(sum(len(x[2]) for x in benign), 10)
                self.assertTrue(all((x[2] == 0).all() for x in benign))
            evaluated = list(data.iter_evaluation(config, "test"))
            self.assertEqual(sum(len(y) for _, y, _ in evaluated), 19)
            self.assertEqual(set(evaluated[0][2]["dataset"]), {"ToN-IoT"})

    def test_holdout_protocol_rejects_supplements(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self._fixture(directory)
            with self.assertRaisesRegex(ValueError, "Supplements"):
                list(data.iter_buffers(config, "raw+scapy", 0))

    def test_end_to_end_holdouts_never_fit_excluded_rows_and_preserve_original_positions(self):
        from data.preProcessing.utils import dataset_pool as pool
        from data.preProcessing.feature_engineering.pipeline import BASE_NUMERIC
        def flows(source, attack, offset):
            n = 240
            frame = pd.DataFrame({name: np.full(n, 1., dtype=float) for name in BASE_NUMERIC})
            frame["src_port"] = offset + np.arange(n)
            frame["dst_port"] = 443
            frame["protocol"] = "tcp"
            frame["timestamp"] = "2026-01-01T00:00:00Z"
            frame["src_ip"], frame["dst_ip"] = "10.0.0.1", "10.0.0.2"
            frame["label"] = np.array(([0, 1, 1] * 80), dtype="uint8")
            frame["attack_category"] = ["benign" if y == 0 else attack if i % 3 == 1 else "cic:dos_hulk"
                                         for i, y in enumerate(frame.label)]
            frame["attack_technique"] = ""
            frame["source_dataset"] = source
            return frame
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = flows("cic-2017/capture.csv", "cic:web_attack_brute_force", 1000)
            hikari = flows("ALLFLOWMETER_HIKARI2021.csv", "hikari2021:bruteforce_xml", 3000)
            ton = flows("Processed_Network_dataset/Network_dataset_1.csv", "ton_iot:password", 5000)
            first, second = root / "base.parquet", root / "new.parquet"
            pq.write_table(pa.Table.from_pandas(base, preserve_index=False), first)
            pq.write_table(pa.Table.from_pandas(pd.concat([hikari, ton], ignore_index=True), preserve_index=False), second)
            with patch.object(pool, "INPUTS", [first, second]):
                total, new_sources = pool.source_totals()
                seen = {s: 0 for s in total}
                original = pd.concat([base, hikari, ton], ignore_index=True)
                assignments = pool.split_labels(original, total, seen, new_sources)
                held = data.credentials_mask(original)
                allowed_train = original.loc[(assignments == "train") & ~held]
                credential = data.prepare(root / "credentials", "credentials_holdout")
                canonical_train = pd.concat([pq.read_table(p).to_pandas() for p in
                                             sorted((root / "credentials/canonical").glob("*-train.parquet"))])
                self.assertEqual(set(canonical_train.src_port), set(allowed_train.src_port))
                self.assertFalse(data.credentials_mask(canonical_train).any())
                self.assertEqual(credential["training_rows"]["R"], len(allowed_train))
                preprocessor = joblib.load(credential["preprocessor_path"])
                self.assertEqual(preprocessor.training_rows_, len(allowed_train))
                canonical_unknown = pd.concat([pq.read_table(p).to_pandas() for p in
                                               sorted((root / "credentials/canonical").glob("*-unseen_test.parquet"))])
                self.assertEqual(set(canonical_unknown.loc[canonical_unknown.label == 1, "src_port"]),
                                 set(original.loc[held, "src_port"]))
                reused = data.prepare(root / "credentials", "credentials_holdout")
                self.assertEqual(reused["signature"], credential["signature"])
                domain = data.prepare(root / "hikari", "hikari_holdout")
                self.assertEqual(domain["evaluation_rows"]["unseen_test"], len(hikari))
                for split in ("train", "validation", "test"):
                    frames = [pq.read_table(p).to_pandas() for p in (root / "hikari/canonical").glob(f"*-{split}.parquet")]
                    self.assertFalse(pd.concat(frames).source_dataset.str.contains("HIKARI").any())


if __name__ == "__main__":
    unittest.main()
