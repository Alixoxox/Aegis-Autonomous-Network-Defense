"""Reversible curation policy: conflicts, counts, masks, and fail-closed provenance."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import pyarrow.parquet as pq

from data.preProcessing.utils import data_quality as dq
from data.preProcessing.utils.schema import CANONICAL_COLUMNS


def row(label, source, **changes):
    value = dict(
        timestamp="2020-01-01T00:00:00", src_ip="192.0.2.1", src_port=1234,
        dst_ip="192.0.2.2", dst_port=80, protocol="tcp", duration=1.0,
        fwd_packets=1, bwd_packets=1, fwd_bytes=10, bwd_bytes=10,
        flow_bytes_per_sec=20.0, flow_packets_per_sec=2.0,
        fwd_packet_len_mean=10.0, bwd_packet_len_mean=10.0,
        packet_len_min=10.0, packet_len_max=10.0, packet_len_mean=10.0,
        packet_len_std=0.0, flow_iat_mean=1.0, flow_iat_std=0.0,
        flow_iat_max=1.0, flow_iat_min=1.0, syn_flag=1, ack_flag=1,
        rst_flag=0, fin_flag=0, psh_flag=0, label=label,
        attack_category="benign" if label == 0 else "hikari2021:probing",
        attack_technique=None, source_dataset=source,
    )
    value.update(changes)
    return value


def zero_payload(label, source, **changes):
    values = dict(
        duration=0.0, fwd_packets=0, bwd_packets=0, fwd_bytes=0, bwd_bytes=0,
        flow_bytes_per_sec=0.0, flow_packets_per_sec=0.0,
        fwd_packet_len_mean=0.0, bwd_packet_len_mean=0.0,
        packet_len_min=0.0, packet_len_max=0.0, packet_len_mean=0.0,
        packet_len_std=0.0, flow_iat_mean=0.0, flow_iat_std=0.0,
        flow_iat_max=0.0, flow_iat_min=0.0,
        syn_flag=0, ack_flag=0, rst_flag=0, fin_flag=0, psh_flag=0,
    )
    values.update(changes)
    return row(label, source, **values)


def write(path, rows):
    path = Path(path)
    frame = pd.DataFrame(rows)
    extras = [name for name in frame.columns if name not in CANONICAL_COLUMNS]
    frame = frame.reindex(columns=[*CANONICAL_COLUMNS, *extras])
    frame.to_parquet(path, index=False)
    return path


def build(root, *paths, **kwargs):
    output = Path(root) / "quality"
    batch_size = kwargs.pop("batch_size", 2)
    manifest = dq.build_manifest(list(paths), output, batch_size=batch_size, **kwargs)
    return manifest, output


class DataQualityTests(unittest.TestCase):
    def test_conflicting_labels_across_chunks_quarantine_both(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = write(root / "first.parquet", [
                row(0, "HIKARI2021/chunk-a"),
                row(0, "HIKARI2021/chunk-a", duration=2.0),
            ])
            second = write(root / "second.parquet", [
                row(1, "HIKARI2022/chunk-b", duration=1.0),
                row(1, "HIKARI2022/chunk-b", duration=3.0),
            ])
            manifest, output = build(root, first, second, batch_size=1)
            self.assertEqual(manifest["counts"]["input"], 4)
            self.assertEqual(manifest["counts"]["quarantined"], 2)
            self.assertEqual(manifest["counts"]["retained"], 2)
            self.assertEqual(manifest["counts"]["labels_modified"], 0)
            quarantined = pq.read_table(output / "quarantine.parquet").to_pandas()
            self.assertEqual(len(quarantined), 2)
            self.assertEqual(set(quarantined["label"]), {0, 1})
            quarantines = [item for item in manifest["decisions"] if item["action"] == "quarantine"]
            self.assertTrue(quarantines)
            self.assertTrue(all(item["evidence_ref"] for item in quarantines))
            self.assertTrue(all(item["benign_rows"] == 1 and item["attack_rows"] == 1 for item in quarantines))

    def test_same_label_duplicate_group_is_retained(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write(root / "input.parquet", [
                row(0, "HIKARI2021/duplicates"),
                row(0, "HIKARI2021/duplicates"),
                row(1, "HIKARI2021/duplicates", duration=9.0),
            ])
            manifest, output = build(root, source)
            self.assertEqual(manifest["counts"]["quarantined"], 0)
            self.assertEqual(manifest["counts"]["retained"], 3)
            retained = [item for item in manifest["decisions"]
                        if item["action"] == "retain" and item["benign_rows"] == 2]
            self.assertTrue(retained)
            self.assertIn("same-label", retained[0]["reason"])

    def test_valid_zero_measurements_are_not_quarantined(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write(root / "input.parquet", [
                zero_payload(0, "HIKARI2021/zeros"),
                row(1, "HIKARI2021/zeros", duration=7.0),
                zero_payload(1, "cic-2018/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv"),
            ])
            manifest, output = build(root, source)
            self.assertEqual(manifest["counts"]["quarantined"], 0)
            self.assertEqual(manifest["counts"]["retained"], 3)
            self.assertGreaterEqual(manifest["counts"]["unresolved"], 1)
            unresolved = [item for item in manifest["unresolved"] if "zero" in item["reason"].lower()]
            self.assertTrue(unresolved)
            self.assertTrue(all(item["evidence_ref"] for item in unresolved))

    def test_projection_only_collision_is_unresolved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write(root / "input.parquet", [
                row(0, "HIKARI2021/projection", protocol="6"),
                row(1, "HIKARI2021/projection", protocol="tcp"),
            ])
            manifest, output = build(root, source)
            self.assertEqual(manifest["counts"]["quarantined"], 0)
            self.assertEqual(manifest["counts"]["unresolved"], 2)
            projections = [item for item in manifest["unresolved"]
                           if "projection" in item["reason"].lower()]
            self.assertTrue(projections)
            self.assertTrue(projections[0]["canonical_key"])
            self.assertIsNone(projections[0]["raw_key"])
            self.assertTrue(projections[0]["evidence_ref"])

    def test_manifest_count_conservation_and_labels_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = write(root / "first.parquet", [
                row(0, "HIKARI2021/conservation"),
                row(1, "HIKARI2021/conservation"),
                row(0, "HIKARI2021/conservation", duration=4.0),
            ])
            second = write(root / "second.parquet", [
                zero_payload(1, "cic-2018/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv"),
                row(0, "UWF-ZeekData/conservation"),
            ])
            manifest, output = build(root, first, second)
            counts = manifest["counts"]
            self.assertEqual(counts["input"], counts["retained"] + counts["quarantined"])
            self.assertLessEqual(counts["masked"], counts["retained"])
            self.assertLessEqual(counts["unresolved"], counts["retained"])
            for grouping in ("by_source", "by_label", "by_family"):
                for name, item in counts[grouping].items():
                    self.assertEqual(item["input"], item["retained"] + item["quarantined"], (grouping, name))
                    self.assertLessEqual(item["masked"], item["retained"], (grouping, name))
                    self.assertLessEqual(item["unresolved"], item["retained"], (grouping, name))
            self.assertEqual(manifest["counts"]["labels_modified"], 0)
            quarantined = pq.read_table(output / "quarantine.parquet").to_pandas()
            original = pd.concat([pd.read_parquet(first), pd.read_parquet(second)], ignore_index=True)
            for _, item in quarantined.iterrows():
                match = original.loc[original["source_dataset"].eq(item["source_dataset"])
                                     & original["label"].eq(item["label"])]
                self.assertFalse(match.empty)

    def test_idempotent_restart_and_partial_run_recovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write(root / "input.parquet", [
                row(0, "HIKARI2021/restart"),
                row(1, "HIKARI2021/restart"),
                row(0, "HIKARI2021/restart", duration=5.0),
                row(1, "HIKARI2021/restart", duration=6.0),
            ])
            manifest, output = build(root, source, batch_size=1)
            signature = manifest["signature"]
            with dq._connect(output / "conflicts.sqlite") as connection:
                before = connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
            again, _ = build(root, source, batch_size=1)
            self.assertEqual(again["signature"], signature)
            with dq._connect(output / "conflicts.sqlite") as connection:
                after = connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
            self.assertEqual(before, after)

            other = Path(temporary) / "partial"
            other.mkdir()
            partial_source = write(other / "input.parquet", [
                row(0, "HIKARI2021/partial"),
                row(1, "HIKARI2021/partial"),
                row(0, "HIKARI2021/partial", duration=5.0),
            ])
            original = dq._insert_observations
            calls = {"count": 0}

            def interrupted(connection, records):
                calls["count"] += 1
                if calls["count"] == 2:
                    raise KeyboardInterrupt("simulated interruption")
                return original(connection, records)

            with patch.object(dq, "_insert_observations", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    dq.build_manifest([partial_source], other / "quality", batch_size=1)
            recovered = dq.build_manifest([partial_source], other / "quality", batch_size=1)
            self.assertEqual(recovered["counts"]["input"], 3)
            with dq._connect(other / "quality" / "conflicts.sqlite") as connection:
                rows = connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
            clean_root = Path(temporary) / "clean"
            clean_root.mkdir()
            clean_source = write(clean_root / "input.parquet", [
                row(0, "HIKARI2021/partial"),
                row(1, "HIKARI2021/partial"),
                row(0, "HIKARI2021/partial", duration=5.0),
            ])
            clean = dq.build_manifest([clean_source], clean_root / "quality", batch_size=1)
            with dq._connect(clean_root / "quality" / "conflicts.sqlite") as connection:
                clean_rows = connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
            self.assertEqual(rows, clean_rows)

    def test_input_or_code_hash_mutation_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write(root / "input.parquet", [
                row(0, "HIKARI2021/mutation"),
                row(1, "HIKARI2021/mutation"),
            ])
            manifest, output = build(root, source)
            dq.verify_manifest(manifest)
            write(source, [
                row(0, "HIKARI2021/mutation"),
                row(1, "HIKARI2021/mutation"),
                row(0, "HIKARI2021/mutation", duration=3.0),
            ])
            with self.assertRaisesRegex(ValueError, "changed|hash"):
                dq.verify_manifest(manifest)
            with self.assertRaisesRegex(ValueError, "changed|hash"):
                dq.QualityReader(output / "quality_manifest.json")

            tampered = json.loads(json.dumps(manifest))
            tampered["code"][next(iter(tampered["code"]))] = "0" * 64
            with self.assertRaisesRegex(ValueError, "code"):
                dq.verify_manifest(tampered)

            tampered = json.loads(json.dumps(manifest))
            tampered["signature"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "signature"):
                dq.verify_manifest(tampered)

    def test_quarantine_preserves_32_columns_and_row_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write(root / "input.parquet", [
                row(0, "HIKARI2021/identity"),
                row(1, "HIKARI2021/identity"),
                row(0, "HIKARI2021/identity", duration=8.0),
            ])
            manifest, output = build(root, source)
            destination = root / "quarantine.parquet"
            result = dq.write_quarantine([source], manifest, destination)
            self.assertEqual(result["rows"], 2)
            frame = pq.read_table(destination).to_pandas()
            self.assertTrue(set(CANONICAL_COLUMNS).issubset(frame.columns))
            for name in ("_input_sha256", "_row_ordinal", "_group_key", "_raw_key",
                         "_reason", "_policy_version", "_manifest_sha256"):
                self.assertIn(name, frame.columns)
            self.assertEqual(frame["_policy_version"].unique().tolist(), ["quality_v1"])
            self.assertEqual(frame["_manifest_sha256"].unique().tolist(), [manifest["signature"]])
            self.assertEqual(sorted(frame["_row_ordinal"].tolist()), [0, 1])
            self.assertEqual(frame["_input_sha256"].unique().tolist(), [manifest["inputs"][0]["sha256"]])
            original = pd.read_parquet(source)
            for _, item in frame.iterrows():
                match = original.loc[original["label"].eq(item["label"])]
                self.assertFalse(match.empty)

    def test_nonbinary_and_unknown_label_census(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write(root / "input.parquet", [
                row(0, "UWF-ZeekData/labels"),
                row(1, "UWF-ZeekData/labels"),
                row(2, "UWF-ZeekData/labels"),
                row(None, "UWF-ZeekData/labels"),
            ])
            report = dq.census([source], batch_size=2)
            unknown = report["unknown_labels"]
            values = {str(item["label"]) for item in unknown}
            self.assertIn("2", values)
            self.assertIn("None", values)
            manifest, output = build(root, source)
            self.assertEqual(manifest["counts"]["quarantined"], 2)
            self.assertEqual(manifest["counts"]["retained"], 2)
            decisions = [item for item in manifest["decisions"] if item["action"] == "quarantine"]
            self.assertTrue(decisions)
            self.assertTrue(all(item["evidence_ref"] for item in decisions))

    def test_measurement_mask_preserves_labels_and_other_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            unreliable = row(
                0, "Processed_Network_dataset/Network_dataset_1.csv",
                fwd_bytes=100, fwd_ip_bytes=10, bwd_bytes=0, bwd_ip_bytes=0,
                flow_bytes_per_sec=100.0,
            )
            reliable = row(
                1, "Processed_Network_dataset/Network_dataset_1.csv",
                fwd_bytes=10, fwd_ip_bytes=10, bwd_bytes=10, bwd_ip_bytes=10,
                flow_bytes_per_sec=20.0, attack_category="ton_iot:scanning",
            )
            source = write(root / "input.parquet", [unreliable, reliable])
            manifest, output = build(root, source)
            self.assertEqual(manifest["counts"]["quarantined"], 0)
            self.assertEqual(manifest["counts"]["masked"], 1)
            self.assertEqual(manifest["counts"]["retained"], 2)
            masks = [item for item in manifest["decisions"] if item["action"] == "mask_measurement"]
            self.assertTrue(masks)
            self.assertTrue(all(item["evidence_ref"] for item in masks))
            with dq.QualityReader(output / "quality_manifest.json") as reader:
                frame = pd.read_parquet(source)
                mask = reader.measurement_mask(frame)
                self.assertEqual(mask["fwd_bytes"].tolist(), [True, False])
                self.assertEqual(mask["bwd_bytes"].tolist(), [True, False])
                self.assertEqual(mask["flow_bytes_per_sec"].tolist(), [True, False])
                self.assertEqual(frame["label"].tolist(), [0, 1])
                self.assertEqual(frame["fwd_bytes"].tolist(), [100, 10])


if __name__ == "__main__":
    unittest.main()
