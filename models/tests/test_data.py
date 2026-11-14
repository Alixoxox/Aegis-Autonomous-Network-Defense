"""Tests for weight budgets, provenance replay and logged-input rebuilds."""

import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import runpy
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.preProcessing.feature_engineering.cli import PASSTHROUGH
from data.preProcessing.feature_engineering.pipeline import (
    BASE_NUMERIC, NUMERIC, FlowFeatures, StreamingPreprocessor)
from data.preProcessing.utils import dataset_pool as pool
from data.preProcessing.utils.cleaning import _clean_source
from data.preProcessing.utils.schema import CANONICAL_COLUMNS
from models.neural import counter_evidence, data, repair_inputs


class DataTests(unittest.TestCase):
    def test_recovery_capture_weights_do_not_amplify_four_row_capture(self):
        counts = {('DAPT2020/a',1,'foothold'):8588, ('DAPT2020/b',1,'foothold'):4,
                  ('DAPT2020/c',1,'foothold'):12, ('DAPT2020/a',0,'benign'):9000}
        grouped = {('DAPT2020',1,'foothold'):8604, ('DAPT2020',0,'benign'):9000}
        weights, _, _ = data.training_weights(grouped, policy='legacy', family_policy='sqrt')
        factors = data.capture_factors(counts, policy='none')
        self.assertTrue(all(value == 1. for value in factors.values()))
        audit = data.weight_concentration_audit(counts, weights, factors)
        old = data.weight_concentration_audit(counts, weights, data.capture_factors(counts, 'equal'))
        self.assertAlmostEqual(audit['mean_weight'],1.)
        self.assertGreater(audit['effective_sample_size'],old['effective_sample_size'])
        self.assertLess(audit['max_weight'],old['max_weight'])
        self.assertAlmostEqual(sum(e['weighted_share'] for e in audit['largest_contributions']),1.)
        with self.assertRaises(ValueError): data.capture_factors(counts, 'invalid')

    def test_combined_supplement_budgets_cap_families_and_sources(self):
        real = {'benign': 80., 'scan': 20.}
        supplements = {'A': {'benign': 10., 'scan': 60.},
                       'S': {'benign': 20., 'scan': 40., 'new': 50.}}
        family, global_scales, audit = data.supplementary_loss_caps(real, supplements)
        self.assertAlmostEqual(family['A']['scan'], .2)
        self.assertAlmostEqual(family['S']['scan'], .2)
        self.assertAlmostEqual(family['S']['new'], .02)
        effective = {k: {fam: mass * family[k][fam] * global_scales[k]
                         for fam, mass in values.items()} for k, values in supplements.items()}
        self.assertLessEqual(effective['A']['scan'] + effective['S']['scan'], 20.)
        self.assertLessEqual(effective['S']['new'], 1.)
        self.assertLessEqual(sum(sum(v.values()) for v in effective.values()), 100. / 9. + 1e-12)
        self.assertLessEqual(sum(effective['A'].values()), 100. / 18. + 1e-12)
        self.assertLessEqual(sum(effective['S'].values()), 100. / 18. + 1e-12)
        self.assertAlmostEqual(audit['total_effective_supplementary_mass'],
                               sum(sum(v.values()) for v in effective.values()))
        for invalid in ({}, {'scan': -1.}, {'scan': float('nan')}, {'scan': None}, {'scan': '1'}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                data.supplementary_loss_caps(invalid, supplements)

    def test_iter_buffers_applies_per_family_and_global_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self._fixture(directory)
            path = Path(directory) / 'scapy.parquet'
            pq.write_table(pa.table({'numeric__duration': [-5., -6.],
                                     'missing__duration': [0., 0.], 'label': [0, 1],
                                     'source_dataset': ['scapy/benign', 'scapy/scan'],
                                     'attack_family': ['benign', 'scan']}), path)
            config['training_files']['S'] = str(path)
            config['supplementary_family_weights'] = {'S': {'benign': .5, 'scan': .25}}
            config['supplementary_loss_scales'] = {'S': .4}
            rows = [(float(x[0]), float(w)) for _, values, _, weights in
                    data.iter_buffers(config, 'raw+scapy', 0)
                    for x, w in zip(values, weights) if x[0] < 0]
            self.assertEqual(len(rows), 2)
            for feature, weight in rows:
                self.assertAlmostEqual(weight, .2 if feature == -5. else .1)
            config['supplementary_family_weights']['S'].pop('scan')
            with self.assertRaisesRegex(ValueError, 'family'):
                list(data.iter_buffers(config, 'raw+scapy', 0))

    def test_new_intake_sources_have_distinct_dataset_groups(self):
        self.assertEqual(data.source_group('HIKARI2022/capture.csv'), 'HIKARI-2022')
        self.assertEqual(data.source_group('PDMFC/capture.csv'), 'PDMFC')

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

    def test_equal_dataset_weights_preserve_class_and_family_budgets(self):
        counts = {('large', 0, 'benign'): 900, ('large', 1, 'common'): 8000,
                  ('large', 1, 'rare'): 100, ('small', 0, 'benign'): 1000}
        weights, benign, audit = data.training_weights(counts, policy='equal_dataset')
        self.assertAlmostEqual(sum(row['weighted_share'] for row in audit if row['dataset'] == 'large'), .5)
        self.assertAlmostEqual(sum(row['weighted_share'] for row in audit
                                   if row['dataset'] == 'large' and row['label'] == 1), .25)
        self.assertAlmostEqual(900 * benign['large'], 950.)
        self.assertAlmostEqual(1000 * benign['small'], 950.)
        self.assertAlmostEqual(sum(n * weights[data._key(*key)] for key, n in counts.items()), 10000.)
        family_shares = {row['attack_family']: row['weighted_share'] for row in audit if row['label'] == 1}
        self.assertAlmostEqual(family_shares['common'] / family_shares['rare'], np.sqrt(80.))
        _, _, skewed = data.training_weights(counts, policy='equal_dataset', attack_share=.7)
        self.assertAlmostEqual(sum(row['weighted_share'] for row in skewed
                                   if row['dataset'] == 'large' and row['label'] == 1), .35)
        self.assertAlmostEqual(sum(row['weighted_share'] for row in skewed
                                   if row['dataset'] == 'large' and row['label'] == 0), .15)
        self.assertAlmostEqual(sum(row['weighted_share'] for row in skewed if row['dataset'] == 'small'), .5)

    def test_equal_dataset_weights_use_only_supplied_training_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self._fixture(directory)
            # Evaluation paths are intentionally unavailable to the training census.
            config['evaluation_files'] = {'test': str(Path(directory) / 'absent.parquet')}
            counts = data._census(config['training_files']['R'])
            weights, _, audit = data.training_weights(counts, policy='equal_dataset')
            self.assertEqual({row['rows'] for row in audit}, {9, 10})
            self.assertAlmostEqual(sum(n * weights[data._key(*key)] for key, n in counts.items()), 19.)

    def test_guarded_family_weights_equalize_supported_families_without_changing_counts(self):
        counts={('dataset',0,'benign'):500,('dataset',1,'small'):1000,
                ('dataset',1,'large'):1000000,('dataset',1,'tiny'):20}
        original=dict(counts)
        weights,benign,audit=data.training_weights(counts,policy='equal_dataset',family_policy='guarded_equal',support_floor=100)
        families={row['attack_family']:row for row in audit if row['label']==1}
        self.assertEqual(families['small']['weighted_share'],families['large']['weighted_share'])
        self.assertAlmostEqual(families['tiny']['weighted_share']/families['large']['weighted_share'],.2)
        self.assertAlmostEqual(sum(row['weighted_share'] for row in families.values()),.5)
        self.assertAlmostEqual(sum(n*weights[data._key(*key)] for key,n in counts.items()),sum(counts.values()))
        self.assertEqual(counts,original)
        self.assertEqual(families['tiny']['real_family_rows'],20)
        self.assertEqual(families['tiny']['family_support_floor'],100)
        self.assertEqual(families['tiny']['family_policy'],'guarded_equal')
        self.assertAlmostEqual(500*benign['dataset'],500.)

    def test_equal_and_guarded_family_policies_preserve_dataset_and_class_budgets(self):
        counts={('a',0,'benign'):500,('a',1,'large'):1000,('a',1,'small'):20,
                ('b',0,'benign'):30,('b',1,'only'):1}
        for family_policy in ('sqrt','equal','guarded_equal'):
            weights,_,audit=data.training_weights(counts,policy='equal_dataset',attack_share=.7,family_policy=family_policy)
            for dataset in ('a','b'):
                rows=[row for row in audit if row['dataset']==dataset]
                self.assertAlmostEqual(sum(row['weighted_share'] for row in rows),.5)
                self.assertAlmostEqual(sum(row['weighted_share'] for row in rows if row['label']==1),.35)
            self.assertAlmostEqual(sum(n*weights[data._key(*key)] for key,n in counts.items())/sum(counts.values()),1.)
        _,_,equal=data.training_weights(counts,family_policy='equal')
        shares=[row['weighted_share'] for row in equal if row['dataset']=='a' and row['label']==1]
        self.assertEqual(shares[0],shares[1])
        for invalid in ('unknown',None):
            with self.assertRaisesRegex(ValueError,'family_policy'):
                data.training_weights(counts,family_policy=invalid)
        for invalid in (0,-1,float('nan'),True):
            with self.assertRaisesRegex(ValueError,'support_floor'):
                data.training_weights(counts,family_policy='guarded_equal',support_floor=invalid)

    def test_invalid_weighting_policies_and_attack_shares_are_rejected(self):
        counts = {('dataset', 0, 'benign'): 10}
        with self.assertRaisesRegex(ValueError, 'policy'):
            data.training_weights(counts, policy='unknown')
        for share in (-.1, 0., 1., float('nan')):
            with self.subTest(share=share), self.assertRaisesRegex(ValueError, 'attack_share'):
                data.training_weights(counts, policy='equal_dataset', attack_share=share)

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
                policies = {"EXTRA_UNSEEN": ["cic-2017/capture.csv"], "K": pool.K + 1,
                            "PAT": pool.PAT[::-1], "UNSEEN": [*pool.UNSEEN, "capture.csv"]}
                for name, value in policies.items():
                    with self.subTest(policy=name), patch.object(pool, name, value):
                        with self.assertRaisesRegex(ValueError, "canonical inputs changed"):
                            data.prepare(root / "credentials", "credentials_holdout")
                exclusions = ["cic-2017/capture.csv", "Processed_Network_dataset/Network_dataset_1.csv"]
                with patch.object(pool, "EXTRA_UNSEEN", exclusions):
                    excluded = data.prepare(root / "extra", "credentials_holdout")
                with patch.object(pool, "EXTRA_UNSEEN", [exclusions[1], exclusions[0], exclusions[1]]):
                    equivalent = data.prepare(root / "extra", "credentials_holdout")
                self.assertEqual(equivalent["signature"], excluded["signature"])
                domain = data.prepare(root / "hikari", "hikari_holdout")
                self.assertEqual(domain["evaluation_rows"]["unseen_test"], len(hikari))
                for split in ("train", "validation", "test"):
                    frames = [pq.read_table(p).to_pandas() for p in (root / "hikari/canonical").glob(f"*-{split}.parquet")]
                    self.assertFalse(pd.concat(frames).source_dataset.str.contains("HIKARI").any())


class ProfileTests(unittest.TestCase):
    def test_invalid_or_holdout_profile_rejected_before_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Unknown feature profile"):
                data.prepare(Path(directory) / "invalid", feature_profile="unknown")
            with self.assertRaisesRegex(ValueError, "main raw-only"):
                data.prepare(Path(directory) / "holdout", "hikari_holdout", "log_bytes")


class CounterEvidenceTests(unittest.TestCase):
    def test_source_name_uses_cleaner_platform_separator(self):
        path = Path("Network_dataset_1.csv")
        self.assertEqual(counter_evidence._source_name(path),
                         str(Path("Processed_Network_dataset") / path.name))
        with patch.object(counter_evidence, "Path", PurePosixPath):
            self.assertEqual(counter_evidence._source_name(PurePosixPath(path.name)),
                             "Processed_Network_dataset/Network_dataset_1.csv")

    def _fixture(self, root, count=12):
        raw_dir = root / "raw/Processed_Network_dataset"
        raw_dir.mkdir(parents=True)
        header = ["ts", "src_ip", "src_port", "dst_ip", "dst_port", "proto", "duration",
                  "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_ip_bytes", "dst_ip_bytes",
                  "label", "type", "service"]
        normalizer = runpy.run_path(str(data.ROOT / "data/preProcessing/2-nomalize.py"), run_name="fixture_normalizer")
        tables = []
        for file_index in (1, 2):
            rows = []
            for i in range(count):
                payload = "1000" if i % 3 == 0 else "0" if i % 3 == 1 else "5"
                rows.append(["1767225600", "10.0.0.1", str(1000 + i + file_index * 1000),
                             "10.0.0.2", "443", "tcp", "1", payload, "20", "1", "1",
                             "60", "50", str(i % 2), "scanning" if i % 2 else "normal", "http"])
            rows.append(rows[0].copy())  # exact raw duplicate: remove it
            other = rows[0].copy()
            other[-1] = "different application annotation"
            rows.append(other)  # identical canonical measurements, distinct raw record: retain it
            path = raw_dir / f"Network_dataset_{file_index}.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows)
            mapping = normalizer["create_column_map"](header, "ton-iot")
            raw = pd.DataFrame({name: [normalizer["normalize_value"](row[header.index(mapping[name])])
                               if name in mapping else "" for row in rows] for name in CANONICAL_COLUMNS})
            raw["_raw_identity"] = [hashlib.blake2b(repr(row).encode("utf8"), digest_size=16).digest() for row in rows]
            cleaned, _ = _clean_source(raw, {name: name for name in CANONICAL_COLUMNS},
                                       counter_evidence._source_name(path), False, family="ton-iot")
            cleaned = cleaned.loc[~cleaned["_identity"].duplicated()].reset_index(drop=True)
            tables.append(pa.Table.from_arrays([pa.array(cleaned[name]) for name in CANONICAL_COLUMNS],
                                               names=CANONICAL_COLUMNS).cast(pool.SCHEMA))
        path = root / "ton.parquet"
        pq.write_table(pa.concat_tables(tables), path, row_group_size=7)
        return raw_dir, path

    def test_full_replay_keeps_canonical_collisions_and_evidence_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, cleaned = self._fixture(root)
            evidence, manifest, _ = counter_evidence.prepare_counter_evidence(root / "proof", cleaned, raw)
            self.assertEqual(pq.ParquetFile(evidence).metadata.num_rows, 26)
            state = json.loads(manifest.read_text())
            self.assertEqual(sum(entry["stats"]["duplicates"] for entry in state["completed"]), 2)
            tables = []
            with pq.ParquetFile(cleaned) as file:
                for batch in file.iter_batches(batch_size=5):
                    tables.append(pa.Table.from_batches([batch]))
            enriched = pa.concat_tables(list(counter_evidence.enrich_counter_batches(tables, evidence)))
            frame = enriched.to_pandas()
            engineered = FlowFeatures(log_byte_features=True, counter_reliability=True).transform(frame)
            self.assertTrue(engineered.loc[frame.fwd_bytes == 1000, "fwd_bytes"].isna().all())
            self.assertTrue((engineered.loc[frame.fwd_bytes == 0, "fwd_bytes"] == 0).all())
            with patch.object(counter_evidence, "_replay_file", side_effect=AssertionError("Repeated raw parsing")):
                counter_evidence.prepare_counter_evidence(root / "proof", cleaned, raw)

    def test_full_field_mismatch_and_changed_raw_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, cleaned = self._fixture(root)
            table = pq.read_table(cleaned)
            ports = table.column("src_port").to_pylist()
            ports[0] += 1
            table = table.set_column(table.schema.get_field_index("src_port"), "src_port", pa.array(ports, type=pa.uint16()))
            pq.write_table(table, cleaned)
            with self.assertRaisesRegex(ValueError, "differs from cleaned"):
                counter_evidence.prepare_counter_evidence(root / "proof", cleaned, raw)
            self.assertFalse((root / "proof/evidence.parquet").exists())
            with (raw / "Network_dataset_1.csv").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "inputs/code changed"):
                counter_evidence.prepare_counter_evidence(root / "proof", cleaned, raw)

    def test_interruption_reuses_completed_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, cleaned = self._fixture(root)
            replay = counter_evidence._replay_file
            def fail_second(path, *args):
                if path.name == "Network_dataset_2.csv":
                    raise RuntimeError("interrupted")
                return replay(path, *args)
            with patch.object(counter_evidence, "_replay_file", side_effect=fail_second):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    counter_evidence.prepare_counter_evidence(root / "proof", cleaned, raw)
            with patch.object(counter_evidence, "_replay_file", wraps=replay) as resumed:
                evidence, _, _ = counter_evidence.prepare_counter_evidence(root / "proof", cleaned, raw)
                self.assertEqual([call.args[0].name for call in resumed.call_args_list], ["Network_dataset_2.csv"])
            self.assertEqual(pq.ParquetFile(evidence).metadata.num_rows, 26)

    def test_combined_profile_preserves_main_splits_and_fits_only_train(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources, legacy, _ = RepairInputTests()._fixture(root)
            raw, ton = self._fixture(root, count=240)
            sources = [sources[0], ton]
            tables = [pq.read_table(path).cast(pool.SCHEMA) for path in sources]
            combined = pa.concat_tables(tables)
            frame = combined.to_pandas()
            with patch.object(pool, "INPUTS", sources), patch.object(data, "FEATURES", legacy):
                total, new_sources = pool.source_totals()
                assigned = pool.split_labels(frame, total, {key: 0 for key in total}, new_sources)
                family = frame.attack_category.map(data._family_mapper())
                family.loc[frame.label == 0] = "benign"
                combined = combined.append_column("attack_family", pa.array(family, type=pa.string()))
                original = StreamingPreprocessor().fit(combined.filter(pa.array(assigned == "train")).to_pandas())
                names = list(original.get_feature_names_out())
                for split in repair_inputs.PARTITIONS:
                    canonical = combined.filter(pa.array(assigned == split))
                    values = original.transform(canonical.to_pandas())
                    meta = [name for name in PASSTHROUGH if name in canonical.column_names]
                    table = pa.table({**{name: values[:, i] for i, name in enumerate(names)},
                                      **{name: canonical.column(name) for name in meta}})
                    pq.write_table(table, legacy / f"{split}.parquet", row_group_size=13)
                (legacy / "preprocessor.json").write_text(json.dumps(dict(model_features=names)), encoding="utf-8")
                train, evaluation, artifact, manifest, _ = repair_inputs.prepare_reliable_logged_inputs(
                    root / "reliable", cleaned_path=ton, raw_dir=raw)
                pipeline = joblib.load(artifact)
                self.assertTrue(pipeline.log_byte_features and pipeline.counter_reliability)
                self.assertEqual(pipeline.training_rows_, int((assigned == "train").sum()))
                self.assertEqual(json.loads(manifest.read_text())["feature_profile"], "reliable_log_bytes")
                mask_name = "missing__missingindicator_fwd_bytes"
                total_masked = 0
                for split, path in {"train": train["R"], **evaluation}.items():
                    new = pq.read_table(path)
                    self.assertTrue(new.select(data.META).equals(pq.read_table(legacy / f"{split}.parquet", columns=data.META)))
                    total_masked += int(new.column(mask_name).to_numpy().sum())
                self.assertGreater(total_masked, 0)


class RepairInputTests(unittest.TestCase):
    def _fixture(self, root):
        def flows(source, n, offset, category):
            frame = pd.DataFrame({name: np.ones(n) for name in BASE_NUMERIC})
            frame["src_port"] = offset + np.arange(n)
            frame["dst_port"] = 443
            frame["fwd_bytes"] = 10. + np.arange(n) ** 3
            frame["bwd_bytes"] = 2.
            frame["protocol"] = (["tcp", "udp", "icmp", "esp", None] * (n // 5 + 1))[:n]
            frame["timestamp"] = "2026-01-01T00:00:00Z"
            frame["src_ip"], frame["dst_ip"] = "10.0.0.1", "10.0.0.2"
            frame["label"] = ([0, 1, 1] * (n // 3 + 1))[:n]
            frame["attack_category"] = np.where(frame.label == 0, "benign", category)
            frame["attack_technique"] = None
            frame["source_dataset"] = source
            return pa.Table.from_pandas(frame, preserve_index=False).select(pool.SCHEMA.names).cast(pool.SCHEMA)

        first = pa.concat_tables([
            flows("cic-2017/capture.csv", 240, 1000, "cic:dos_hulk"),
            flows("cic-2017/Friday-WorkingHours-Morning.csv", 20, 3000, "cic:portscan")])
        second = flows("Processed_Network_dataset/Network_dataset_1.csv", 240, 5000, "ton_iot:scanning")
        sources = [root / "base.parquet", root / "new.parquet"]
        for path, table in zip(sources, [first, second]):
            pq.write_table(table, path, row_group_size=29)
        combined = pa.concat_tables([first, second])
        frame = combined.to_pandas()
        with patch.object(pool, "INPUTS", sources):
            total, new_sources = pool.source_totals()
            assignment = pool.split_labels(frame, total, {key: 0 for key in total}, new_sources)
        family = frame.attack_category.map(data._family_mapper())
        family.loc[frame.label == 0] = "benign"
        combined = combined.append_column("attack_family", pa.array(family, type=pa.string()))
        train = combined.filter(pa.array(assignment == "train"))
        pipeline = StreamingPreprocessor().fit(train.to_pandas())
        names = list(pipeline.get_feature_names_out())
        legacy = root / "legacy"
        legacy.mkdir()
        for split in repair_inputs.PARTITIONS:
            canonical = combined.filter(pa.array(assignment == split))
            self.assertGreater(len(canonical), 0)
            values = pipeline.transform(canonical.to_pandas())
            meta = [name for name in PASSTHROUGH if name in canonical.column_names]
            table = pa.table({**{name: values[:, i] for i, name in enumerate(names)},
                              **{name: canonical.column(name) for name in meta}})
            with pq.ParquetWriter(legacy / f"{split}.parquet", table.schema) as writer:
                for offset in range(0, len(table), 13):
                    writer.write_table(table.slice(offset, 13))
        (legacy / "preprocessor.json").write_text(json.dumps(dict(
            model_features=names, training_rows=len(train))), encoding="utf-8")
        return sources, legacy, train

    def test_complete_rebuild_preserves_groups_order_and_train_only_moments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources, legacy, canonical_train = self._fixture(root)
            with patch.object(pool, "INPUTS", sources), patch.object(data, "FEATURES", legacy):
                train, evaluation, artifact, manifest, extras = repair_inputs.prepare_logged_inputs(root / "run")
                fitted = joblib.load(artifact)
                expected = FlowFeatures(log_byte_features=True).transform(canonical_train.to_pandas())
                np.testing.assert_allclose(fitted.mean_, expected[NUMERIC].mean().fillna(0).to_numpy())
                self.assertEqual(fitted.training_rows_, len(canonical_train))
                self.assertEqual(len(fitted.get_feature_names_out()), 65)
                self.assertEqual(json.loads(manifest.read_text())["feature_profile"], "log_bytes")
                for split, path in {"train": train["R"], **evaluation}.items():
                    with pq.ParquetFile(path) as rebuilt, pq.ParquetFile(legacy / f"{split}.parquet") as old:
                        self.assertEqual([rebuilt.metadata.row_group(i).num_rows for i in range(rebuilt.num_row_groups)],
                                         [old.metadata.row_group(i).num_rows for i in range(old.num_row_groups)])
                        self.assertTrue(rebuilt.read(columns=data.META).equals(old.read(columns=data.META)))
                self.assertFalse((root / "run/canonical").exists())
                with patch.object(pool, "batches", side_effect=AssertionError("Completed inputs rescanned")):
                    reused = repair_inputs.prepare_logged_inputs(root / "run")
                self.assertEqual(train, reused[0])
                self.assertEqual(extras, reused[-1])

    def test_legacy_metadata_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources, legacy, _ = self._fixture(root)
            path = legacy / "train.parquet"
            table = pq.read_table(path)
            index = table.schema.get_field_index("source_dataset")
            table = table.set_column(index, "source_dataset", pa.array(["wrong-source"] * len(table)))
            pq.write_table(table, path, row_group_size=13)
            with patch.object(pool, "INPUTS", sources), patch.object(data, "FEATURES", legacy):
                with self.assertRaisesRegex(ValueError, "metadata/order"):
                    repair_inputs.prepare_logged_inputs(root / "run")
            self.assertFalse((root / "run/inputs/preprocessor.joblib").exists())

    def test_interruption_reuses_published_partition_and_rejects_changed_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources, legacy, _ = self._fixture(root)
            original_publish = repair_inputs._publish_partition
            published = []
            def interrupt_after_first(*args):
                original_publish(*args)
                published.append(args[0])
                raise RuntimeError("simulated power loss")
            with patch.object(pool, "INPUTS", sources), patch.object(data, "FEATURES", legacy):
                with patch.object(repair_inputs, "_publish_partition", side_effect=interrupt_after_first):
                    with self.assertRaisesRegex(RuntimeError, "power loss"):
                        repair_inputs.prepare_logged_inputs(root / "run")
                self.assertEqual(len(published), 1)
                saved = (root / f"run/inputs/{published[0]}.parquet").stat().st_mtime_ns
                repair_inputs.prepare_logged_inputs(root / "run")
                self.assertEqual((root / f"run/inputs/{published[0]}.parquet").stat().st_mtime_ns, saved)
                with (legacy / "preprocessor.json").open("a") as stream:
                    stream.write("\n")
                with self.assertRaisesRegex(ValueError, "inputs/code changed"):
                    repair_inputs.prepare_logged_inputs(root / "run")


if __name__ == "__main__":
    unittest.main()
