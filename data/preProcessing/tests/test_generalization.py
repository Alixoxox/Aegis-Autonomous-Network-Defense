"""Tiny end-to-end v2 preparation contracts; no model training or real data."""
from pathlib import Path
import argparse
import copy
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import psutil

from data.preProcessing.feature_engineering.pipeline import FlowFeatures, NUMERIC
from data.preProcessing.utils import dataset_pool as pool
from data.preProcessing.utils import splits as splits_v2
from data.preProcessing import generalization as workflow_v2


class WorkflowTests(unittest.TestCase):
    def test_quality_decision_writes_quarantine_partition(self):
        from data.preProcessing.utils import hikari_quality

        marker = self.root / 'quality.json'
        marker.write_text('{}')
        source = self.inputs[2].resolve()

        class FixtureReader:
            manifest = {'signature': 'fixture', 'policy': 'raw_hikari_v2'}

            def __init__(self, path, *, canonical_paths):
                self.path = path

            def reasons(self, frame, source_path, start):
                result = pd.Series(pd.NA, index=frame.index, dtype='string')
                if Path(source_path).resolve() == source and start == 0:
                    result.iloc[0] = 'confirmed exact raw measurement conflict'
                return result

            def close(self):
                pass

        with patch.object(hikari_quality, 'QualityReader', FixtureReader):
            config = self.prepare(quality_manifest=marker)
        quarantined = self.canonical('quality_quarantine')
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined.source_dataset.iloc[0], 'HIKARI2021/a')
        self.assertEqual(json.loads((self.output / 'coverage.json').read_text())['quality_quarantine_rows'], 1)
        ledger = json.loads((self.output / 'repair_ledger.json').read_text())
        self.assertEqual(sum(row['rows'] for row in ledger['quarantine']), 1)

    def test_verified_canonical_prefix_reuse_preserves_original_and_rejects_changes(self):
        self.prepare()
        old_manifest=self.output/'preparation.json'
        unchanged=old_manifest.read_bytes()
        previous=json.loads(unchanged)
        provenance=copy.deepcopy(previous['provenance'])
        # A fixed new CSV intake deliberately changes only the tail input.
        provenance['inputs'][-2]['path']='fixed-hikari2022.parquet'
        provenance['weighting']='equal_dataset'
        model_code=next(key for key in provenance['code'] if key.replace('\\','/')=='model/neural/data.py')
        provenance['code'][model_code]='new-training-only-weight-code'
        signature=workflow_v2._signature(provenance)
        destination=self.root/'migrated'
        migrated=workflow_v2.reuse_canonical_prefix(self.output,destination,provenance,signature)
        self.assertEqual(migrated['chunks'],len(self.inputs))
        self.assertEqual(old_manifest.read_bytes(),unchanged)
        self.assertEqual(workflow_v2.reuse_canonical_prefix(self.output,destination,provenance,signature),migrated)
        records=list((destination/'canonical/chunks').glob('*.json'))
        self.assertTrue(all(json.loads(path.read_text())['signature']==signature for path in records))
        bad=copy.deepcopy(provenance);bad['inputs'][0]['size']+=1
        with self.assertRaisesRegex(ValueError,'unchanged input prefix'):
            workflow_v2.reuse_canonical_prefix(self.output,self.root/'bad-input',bad,workflow_v2._signature(bad))
        bad=copy.deepcopy(provenance);bad['role_policy']='selection_calibration_v3'
        with self.assertRaisesRegex(ValueError,'split/features'):
            workflow_v2.reuse_canonical_prefix(self.output,self.root/'bad-settings',bad,workflow_v2._signature(bad))

    def test_v3_selection_calibration_are_disjoint_and_training_only_fit(self):
        rows=pd.read_csv(self.hikari)
        rows=pd.concat([rows]*8,ignore_index=True)
        rows['flow_duration']=[str(pd.Timedelta(seconds=i+1)) for i in range(len(rows))]
        rows.to_csv(self.hikari,index=False)
        config=self.prepare(role_policy='selection_calibration_v3')
        selection=self.canonical('selection'); calibration=self.canonical('calibration')
        self.assertEqual(set(selection.label),{0,1})
        self.assertIn(0,set(calibration.label))
        self.assertEqual(config['selection_policy'],'low_fpr_v3')
        self.assertEqual(config['evaluation_files']['validation'],config['selection_file'])
        self.assertNotEqual(config['selection_file'],config['calibration_file'])
        left=splits_v2.canonical_observation_groups(selection.loc[workflow_v2._hikari_mask(selection)])
        right=splits_v2.canonical_observation_groups(calibration.loc[workflow_v2._hikari_mask(calibration)])
        self.assertFalse(set(left)&set(right))
        coverage=json.loads((self.output/'coverage.json').read_text())
        self.assertIn('missing_training_family_coverage',coverage)

    def test_capture_balancing_preserves_group_mass(self):
        counts = {('cic-2017/a', 1, 'scan'): 90, ('cic-2017/b', 1, 'scan'): 10,
                  ('cic-2017/a', 0, 'benign'): 20}
        factors = workflow_v2.data.capture_factors(counts)
        masses = [n * factors[workflow_v2.data._key(s, y, f)] for (s, y, f), n in counts.items()]
        np.testing.assert_allclose(masses, [50., 50., 20.])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = []
        def row(source, label=0, category='benign', **values):
            result = {field.name: (None if pa.types.is_string(field.type) else 1)
                      for field in pool.SCHEMA}
            result.update(source_dataset=source, label=label, attack_category=category,
                          protocol='tcp', timestamp='2020-01-01T12:00:00Z')
            result.update(values)
            return result
        sources = [
            [row('cic-2017/Monday-WorkingHours.csv'),
             row('cic-2017/Tuesday.csv', 1, 'cic:ftp_patator', duration=3),
             row('cic-2017/Friday-DDos.csv', 1, 'cic:ddos', duration=1000000),
             row('cic-2018/Friday-16-02-2018.csv', duration=2000000)],
            [row('DAPT2020/day8', 1, 'dapt2020:reconnaissance', duration=2)],
            [row('HIKARI2021/a', 1, 'hikari2021:probing', duration=4)],
            [row('Processed_Network_dataset/one.csv', timestamp=f'2020-01-0{day}T12:00:00Z',
                 duration=5 * day) for day in (1, 2, 3)],
            [row('LITNET2020_attackers_only/file', 1, 'litnet_2020:tcp_syn_f')],
        ]
        for index, rows in enumerate(sources):
            path = self.root / f'input{index}.parquet'
            pq.write_table(pa.Table.from_pylist(rows, schema=pool.SCHEMA), path)
            self.inputs.append(path)
        self.evidence = self.root / 'evidence.parquet'
        pq.write_table(pa.table({'fwd_ip_bytes': [100., 100., 100.],
                                 'bwd_ip_bytes': [100., 100., 100.]}), self.evidence)
        self.hikari = self.root / 'hikari.csv'
        pd.DataFrame([{'flow_duration': str(pd.Timedelta(seconds=i)), 'fwd_pkts_tot': '2',
                       'attack_category': 'Bruteforce-XML' if i % 2 else 'Benign',
                       'Label': str(i % 2)} for i in range(1, 31)]).to_csv(self.hikari, index=False)
        self.pdmfc = self.root / 'pdmfc.csv'
        pd.DataFrame([{'label': label, 'Flow Duration': '900000000000', 'Total Fwd Packet': '2'}
                      for label in ('Normal', 'FTP_BruteForce')]).to_csv(self.pdmfc, index=False)
        self.output = self.root / 'run'
        self.pool_patch = patch.object(pool, 'INPUTS', self.inputs)
        self.pool_patch.start()
        self.addCleanup(self.pool_patch.stop)
        self.evidence_patch = patch.object(workflow_v2, '_verified_evidence', return_value=self.evidence)
        self.evidence_patch.start()
        self.addCleanup(self.evidence_patch.stop)

    def prepare(self, **kwargs):
        return workflow_v2.prepare(self.output, self.hikari, self.pdmfc, **kwargs)

    def canonical(self, partition):
        return pq.read_table(self.output / 'canonical' / f'{partition}.parquet').to_pandas()

    def test_optional_context_marks_hikari_unavailable(self):
        config=self.prepare(include_context=True)
        self.assertTrue(config['context_requirements']['enabled'])
        self.assertIn('numeric__ctx_recent_connections',config['model_features'])
        train=pq.read_table(self.output/'features/train.parquet').to_pandas()
        hikari=train.source_dataset.str.startswith('HIKARI')
        self.assertTrue(hikari.any())
        self.assertTrue(train.loc[hikari,'missing__missingindicator_ctx_recent_connections'].eq(1).all())
        availability=json.loads((self.output/'context_availability.json').read_text())
        self.assertGreater(availability['partitions']['train']['unavailable_rows'],0)
        self.assertTrue(json.loads((self.output/'preprocessor.json').read_text())['include_context'])

    def test_main_integrates_families_sources_and_train_only_preprocessing(self):
        config = self.prepare()
        train = self.canonical('train')
        external = self.canonical('external_test')
        self.assertFalse(train.source_dataset.str.startswith('PDMFC/').any())
        self.assertEqual(len(external), 2)
        self.assertTrue(external.source_dataset.str.startswith('PDMFC/').all())
        self.assertEqual(external.attack_family.tolist(), ['benign', 'bruteforce'])
        self.assertFalse(train.source_dataset.str.contains('Friday|LITNET').any())
        self.assertEqual(set(train.loc[train.attack_category.eq('hikari2022:bruteforce_xml'),
                                      'attack_family']), {'hikari2021_bruteforce_xml'})
        self.assertEqual(self.canonical('diagnostic').source_dataset.tolist(), ['cic-2017/Friday-DDos.csv'])
        ton_splits = {name: self.canonical(name).loc[
            lambda f: f.source_dataset.str.startswith('Processed_Network_dataset/'), 'timestamp'].tolist()
            for name in ('train', 'validation', 'test')}
        self.assertEqual(ton_splits, {name: [f'2020-01-0{day}T12:00:00Z']
                                     for name, day in [('train', 1), ('validation', 2), ('test', 3)]})
        pipeline = joblib.load(config['preprocessor_path'])
        expected = FlowFeatures(log_byte_features=True, counter_reliability=True).transform(train)
        np.testing.assert_allclose(pipeline.mean_, expected[NUMERIC].mean().fillna(0).to_numpy())
        self.assertEqual(pipeline.training_rows_, len(train))
        self.assertEqual(config['training_rows']['R'], len(train))
        census = pd.read_csv(self.output / 'split_counts.csv')
        self.assertEqual(census.rows.sum(), sum(len(rows) for rows in [
            pq.read_table(p) for p in self.inputs]) + 32)
        self.assertEqual(self.prepare()['signature'], config['signature'])

    def test_family_protocol_removes_credentials_and_keeps_external_separate(self):
        self.prepare(protocol='credentials_holdout')
        train = self.canonical('train')
        family = self.canonical('family_test')
        self.assertFalse(splits_v2.credentials_mask(train).any())
        self.assertTrue(splits_v2.credentials_mask(family).any())
        self.assertFalse(family.source_dataset.str.startswith('PDMFC/').any())
        self.assertEqual(len(self.canonical('external_test')), 2)

    def test_family_holdout_keeps_hikari_cross_year_opposite_labels_together(self):
        from data.preProcessing.utils.intake import prepare_csv
        converted = pq.read_table(prepare_csv(self.hikari, 'hikari2022', self.root / 'fixture_intake')).to_pandas()
        candidates = converted.loc[converted.label.eq(0)].copy()
        groups = splits_v2.canonical_observation_groups(candidates)
        chosen = next(i for i, key in groups.items()
                      if splits_v2.group_partition(key, seed=142) != 'test')
        benign = candidates.loc[[chosen]].copy()
        key = groups.loc[chosen]
        # Two older records have exactly the same observations as the new benign
        # record. The noncredential attack must not leak into training either.
        added = []
        for category in ('hikari2021:bruteforce', 'hikari2021:probing'):
            row = benign.iloc[0][pool.CANONICAL_COLUMNS].to_dict()
            row = {name: None if pd.isna(value) else value for name, value in row.items()}
            row.update(source_dataset='ALLFLOWMETER_HIKARI2021.csv', label=1,
                       attack_category=category)
            added.append(row)
        existing = pq.read_table(self.inputs[2])
        pq.write_table(pa.concat_tables([existing, pa.Table.from_pylist(added, schema=pool.SCHEMA)]),
                       self.inputs[2])
        self.prepare(protocol='credentials_holdout')
        held = self.canonical('family_test')
        relevant = held.loc[splits_v2.canonical_observation_groups(held).eq(key)]
        self.assertEqual(sorted(relevant.label.tolist()), [0, 1])
        for split in ('train', 'validation', 'test', 'diagnostic'):
            candidate = self.canonical(split)
            self.assertFalse(splits_v2.canonical_observation_groups(candidate).eq(key).any())
        state = json.loads((self.output / 'preparation.json').read_text())
        self.assertGreaterEqual(state['split_counts'].get('quarantine', 0), 1)

    def test_credential_index_resumes_transaction_after_interrupted_hikari_input(self):
        from data.preProcessing.utils.intake import prepare_csv
        converted = prepare_csv(self.hikari, 'hikari2022', self.root / 'fixture_intake')
        destination = self.root / 'credential_index.sqlite'
        original = pq.ParquetFile
        def open_file(path, *args, **kwargs):
            if Path(path) == converted:
                raise RuntimeError('simulated index interruption')
            return original(path, *args, **kwargs)
        with patch.object(workflow_v2.pq, 'ParquetFile', side_effect=open_file):
            with self.assertRaisesRegex(RuntimeError, 'simulated index interruption'):
                workflow_v2._credential_observation_index([self.inputs[2], converted], destination, 'test-signature')
        connection = sqlite3.connect(destination)
        self.addCleanup(connection.close)
        self.assertEqual(dict(connection.execute('SELECT key,value FROM metadata'))['next_batch'], '1')
        connection.close()
        self.assertEqual(workflow_v2._credential_observation_index(
            [self.inputs[2], converted], destination, 'test-signature'), 15)
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            workflow_v2._credential_observation_index([self.inputs[2], converted], destination, 'other-signature')

    def test_family_holdout_rejects_modified_credential_index(self):
        self.prepare(protocol='credentials_holdout')
        destination = self.output / 'canonical' / 'family_observations.sqlite'
        connection = sqlite3.connect(destination)
        with connection:
            connection.execute('INSERT INTO observations VALUES (?)', ('modified',))
        connection.close()
        with self.assertRaisesRegex(ValueError, '(?i)credential observation index fingerprint'):
            self.prepare(protocol='credentials_holdout')

    def test_cache_rejects_changed_settings_and_canonical_artifacts(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'changed|mismatch'):
            self.prepare(include_hikari=False)
        path = self.output / 'canonical' / 'train.parquet'
        frame = pq.read_table(path)
        pq.write_table(frame.slice(1), path)
        with self.assertRaisesRegex(ValueError, 'artifact changed|fingerprint'):
            self.prepare()

    def test_output_cannot_replace_input_or_containing_directory(self):
        original = self.hikari.read_bytes()
        for output in (self.hikari, self.inputs[0], self.root):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, 'overlap'):
                workflow_v2.prepare(output, self.hikari, self.pdmfc)
        self.assertEqual(self.hikari.read_bytes(), original)

    def test_cache_rejects_changed_feature_artifact(self):
        self.prepare()
        path = self.output / 'features' / 'train.parquet'
        frame = pq.read_table(path)
        pq.write_table(frame.slice(1), path)
        with self.assertRaisesRegex(ValueError, 'changed|fingerprint|mismatch'):
            self.prepare()

    def test_cache_rejects_changed_preprocessor(self):
        config = self.prepare()
        path = Path(config['preprocessor_path'])
        pipeline = joblib.load(path)
        pipeline.mean_[0] += 1
        joblib.dump(pipeline, path)
        with self.assertRaisesRegex(ValueError, 'provenance|fingerprint|mismatch'):
            self.prepare()

    def test_interrupted_canonical_batches_resume_without_reprocessing_or_duplicates(self):
        frames = workflow_v2._frames
        assign = splits_v2.assign_splits
        def interrupted(*args):
            for i, frame in enumerate(frames(*args)):
                if i == 2:
                    raise RuntimeError('simulated interruption')
                yield frame
        with patch.object(workflow_v2, '_frames', side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                self.prepare()
        chunk_dir = self.output / 'canonical' / 'chunks'
        self.assertEqual(len(list(chunk_dir.glob('*.json'))), 2)
        with patch.object(splits_v2, 'assign_splits', wraps=assign) as resumed:
            config = self.prepare()
        # Five input batches remain: three existing sources and two CSV intakes.
        self.assertEqual(resumed.call_count, 5)
        census = pd.read_csv(self.output / 'split_counts.csv')
        self.assertEqual(census.rows.sum(), sum(pq.ParquetFile(p).metadata.num_rows
                                                 for p in self.inputs) + 32)
        self.assertEqual(config['training_rows']['R'], len(self.canonical('train')))

    def test_interrupted_canonical_batch_rejects_corrupted_part(self):
        frames = workflow_v2._frames
        def interrupted(*args):
            for i, frame in enumerate(frames(*args)):
                if i == 1:
                    raise RuntimeError('simulated interruption')
                yield frame
        with patch.object(workflow_v2, '_frames', side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                self.prepare()
        path = next((self.output / 'canonical' / 'chunks').glob('*.parquet'))
        table = pq.read_table(path)
        pq.write_table(table.slice(0, 1), path)
        with self.assertRaisesRegex(ValueError, 'chunk|part|fingerprint|changed'):
            self.prepare()

    def test_interrupted_merge_replays_only_merge_not_canonical_batches(self):
        original_replace = Path.replace
        def interrupted_replace(path, target):
            if Path(target).name == 'validation.parquet' and path.name == 'validation.parquet.tmp':
                raise RuntimeError('simulated merge interruption')
            return original_replace(path, target)
        with patch.object(Path, 'replace', interrupted_replace):
            with self.assertRaisesRegex(RuntimeError, 'simulated merge interruption'):
                self.prepare()
        self.assertTrue((self.output / 'canonical' / 'train.parquet').exists())
        self.assertEqual(len(list((self.output / 'canonical' / 'chunks').glob('*.json'))), 7)
        with patch.object(splits_v2, 'assign_splits', wraps=splits_v2.assign_splits) as resumed:
            config = self.prepare()
        self.assertEqual(resumed.call_count, 0)
        self.assertEqual(config['training_rows']['R'], len(self.canonical('train')))

    def test_resume_consumes_skipped_ton_evidence_in_order(self):
        pq.write_table(pa.table({'fwd_ip_bytes': [101., 102., 103.],
                                 'bwd_ip_bytes': [201., 202., 203.]}), self.evidence)
        frames = workflow_v2._frames
        def interrupted(*args):
            for i, frame in enumerate(frames(*args)):
                if i == 4:
                    raise RuntimeError('simulated interruption')
                yield frame
        with patch.object(workflow_v2, '_frames', side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                self.prepare()
        self.prepare()
        for split, expected in [('train', 101.), ('validation', 102.), ('test', 103.)]:
            ton = self.canonical(split).query("source_dataset == 'Processed_Network_dataset/one.csv'")
            self.assertEqual(ton.fwd_ip_bytes.tolist(), [expected])
            self.assertEqual(ton.bwd_ip_bytes.tolist(), [expected + 100.])

    def test_common_features_keep_order_after_joblib_roundtrip(self):
        from data.preProcessing.feature_engineering.pipeline import select_features
        config = self.prepare(feature_set='common')
        pipeline = joblib.load(config['preprocessor_path'])
        train = self.canonical('train')
        expected, names = select_features(pipeline.base.transform(train),
                                         pipeline.base.get_feature_names_out(), 'common')
        self.assertEqual(config['model_features'], names)
        np.testing.assert_allclose(pipeline.transform(train), expected)
        exported = pq.read_table(config['training_files']['R'])
        self.assertEqual(exported.column_names[:len(names)], names)
        np.testing.assert_allclose(exported.select(names).to_pandas().to_numpy(), expected)
        saved = self.root / 'selected.joblib'
        joblib.dump(pipeline, saved)
        np.testing.assert_allclose(joblib.load(saved).transform(train), expected)

    def test_writer_lock_rejects_active_and_reclaims_reused_pid(self):
        folder = self.root / 'locked'
        lock = folder / '.generalization-writer.json'
        with workflow_v2.writer_lock(folder):
            self.assertTrue(lock.exists())
            with self.assertRaisesRegex(RuntimeError, 'active'):
                with workflow_v2.writer_lock(folder):
                    self.fail('Acquired an active writer lock')
        self.assertFalse(lock.exists())
        lock.write_text(json.dumps(dict(pid=os.getpid(),
                                        created=psutil.Process().create_time() - 1)))
        with workflow_v2.writer_lock(folder):
            self.assertEqual(json.loads(lock.read_text())['created'],
                             psutil.Process().create_time())
        self.assertFalse(lock.exists())

    def test_writer_lock_preserves_replacement_identity(self):
        folder = self.root / 'locked'
        lock = folder / '.generalization-writer.json'
        replacement = dict(pid=os.getpid(), created=-1)
        with workflow_v2.writer_lock(folder):
            lock.write_text(json.dumps(replacement))
        self.assertEqual(json.loads(lock.read_text()), replacement)

    def test_scapy_filters_credentials_and_applies_expected_loss_cap(self):
        config = self.prepare(protocol='credentials_holdout')
        train = self.canonical('train')
        supplement = pd.concat([train.iloc[[0]]] * 100, ignore_index=True)
        supplement['source_dataset'] = 'scapy/regression'
        supplement['label'] = 1
        supplement['attack_category'] = 'scapy:recon'
        supplement['attack_family'] = 'recon'
        supplement['training_eligible'] = True
        supplement.loc[0, 'attack_category'] = 'scapy:bruteforce'
        supplement.loc[1, 'attack_family'] = 'mitre_multi'
        supplement.loc[2, 'training_eligible'] = False
        source = self.root / 'data/scapy/output/general_train/synthetic.parquet'
        source.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pandas(supplement, preserve_index=False), source)
        with patch.object(workflow_v2.data, 'ROOT', self.root), \
             patch('data.scapy.utils.adaptive.prepare_training_supplement', return_value=source):
            config = workflow_v2.supplementary_inputs(config, 'raw+scapy')
        result = pq.read_table(config['training_files']['S']).to_pandas()
        self.assertEqual(len(result), 97)
        self.assertFalse(splits_v2.credentials_mask(result).any())
        self.assertFalse(splits_v2.ambiguous_credentials_mask(result).any())
        real_mass = config['training_rows']['R']
        effective = 97 * config['supplementary_loss_scales']['S'] * config['supplementary_family_weights']['S']['recon']
        self.assertLessEqual(effective, real_mass / 9 + 1e-6)
        batches = list(workflow_v2.data.iter_buffers(config, 'raw+scapy', 0))
        effective_mass = sum(float(weights.sum()) for _, _, _, weights in batches)
        self.assertLessEqual(effective_mass, real_mass / .9 + 1e-4)

    def test_augmentation_reuses_identical_prepared_donors(self):
        config = self.prepare()
        first = workflow_v2.supplementary_inputs(copy.deepcopy(config), 'raw+aug')
        second = workflow_v2.supplementary_inputs(copy.deepcopy(config), 'raw+aug')
        self.assertEqual(first['signature'], second['signature'])
        self.assertEqual(first['training_files'], second['training_files'])

    def test_tiny_combined_training_export_reload(self):
        """Actual A/S iterators and optimizer, using only small temporary fixtures."""
        from model.neural import training
        from model.neural.inference import load_detector, predict_features
        original = pq.read_table(self.inputs[0]).to_pandas()
        donors = pd.concat([original.iloc[[1]]] * 40, ignore_index=True)
        donors['duration'] = np.arange(40, dtype=float) + 10
        pd.concat([original, donors], ignore_index=True).to_parquet(self.inputs[0], index=False)
        larger = pq.read_table(self.inputs[1]).to_pandas()
        majority = pd.concat([larger.iloc[[0]]] * 80, ignore_index=True)
        majority['duration'] = np.arange(80, dtype=float) + 50
        pd.concat([larger, majority], ignore_index=True).to_parquet(self.inputs[1], index=False)
        config = self.prepare()
        train = self.canonical('train')
        supplement = train.iloc[:4].copy()
        supplement['source_dataset'] = 'scapy/smoke'
        supplement['attack_family'] = 'benign'
        supplement['target_attack_family'] = 'benign'
        supplement['label'] = 0
        supplement['training_eligible'] = True
        source = self.root / 'scapy.parquet'
        supplement.to_parquet(source, index=False)
        with patch('data.scapy.utils.adaptive.prepare_training_supplement', return_value=source):
            config = workflow_v2.supplementary_inputs(config, 'raw+scapy+aug')
        self.assertEqual(set(config['training_files']), {'R', 'A', 'S'})
        self.assertGreater(config['training_rows']['A'], 0)
        config['output_dir'] = str(self.root / 'model')
        config['training_settings'] = dict(max_epochs=1, novelty_epochs=1, patience=1,
                                            threads=1, minibatch=8)
        training.train_novelty(config)
        training.train_experiment(config, 'raw+scapy+aug')
        reports = training.evaluate_experiment(config, 'raw+scapy+aug')
        self.assertEqual(set(reports), {'validation', 'test', 'unseen_test'})
        calibration = json.loads((training._directory(config, 'raw+scapy+aug') / 'calibration.json').read_text())
        destination = self.root / 'export'
        training._bundle(config, 'raw+scapy+aug', calibration['threshold'], calibration['novelty_threshold'], destination)
        bundle = load_detector(destination)
        features = pq.read_table(config['training_files']['R']).to_pandas()
        scores = predict_features(features, bundle)
        repeated = predict_features(features, load_detector(destination))
        np.testing.assert_array_equal(scores.attack_score, repeated.attack_score)
        self.assertEqual(bundle['contract']['label_policy_version'], 'publisher_labels_v2')
        contract = json.loads((destination / 'contract.json').read_text())
        contract['context_requirements']['enabled'] = True
        (destination / 'contract.json').write_text(json.dumps(contract))
        with self.assertRaisesRegex(ValueError, 'context requirements'):
            load_detector(destination)

    def test_cli_creates_run_directory_and_freezes_selection_before_external(self):
        config = dict(preprocessor_path=str(self.output / 'preprocessor.joblib'),
                      model_features=['numeric__duration'], training_settings={}, signature='tiny')
        args = argparse.Namespace(output=self.output, hikari=self.hikari, pdmfc=self.pdmfc,
                                  old_only=False, protocol='main', weighting='equal_dataset',
                                  feature_set='full', attack_share=None, architecture='residual_mlp',
                                  seed=43, experiment='raw', train=True, evaluate_external=True)
        def train_novelty(saved):
            self.assertTrue((Path(saved['output_dir']) / 'config.json').exists())
        def evaluate(saved, experiment):
            destination = workflow_v2.training._directory(saved, experiment)
            destination.mkdir(parents=True, exist_ok=True)
            (destination / 'calibration.json').write_text(json.dumps(
                dict(threshold=.2, novelty_threshold=.3)))
        def external(saved, experiment):
            selection = json.loads((Path(saved['output_dir']) / 'selection.json').read_text())
            self.assertEqual(selection['experiment'], experiment)
            self.assertFalse(selection['test_used_for_selection'])
        with patch.object(workflow_v2, 'prepare', return_value=config), \
             patch.object(workflow_v2, 'supplementary_inputs', side_effect=lambda c, e: c), \
             patch.object(workflow_v2.data, 'ROOT', self.root), \
             patch.object(workflow_v2.training, 'train_novelty', side_effect=train_novelty), \
             patch.object(workflow_v2.training, 'train_experiment'), \
             patch.object(workflow_v2.training, 'evaluate_experiment', side_effect=evaluate), \
             patch.object(workflow_v2.training, '_bundle'), \
             patch.object(workflow_v2.training, '_signature', return_value='frozen'), \
             patch.object(workflow_v2.training, 'evaluate_external', side_effect=external) as score:
            workflow_v2.run(args)
        score.assert_called_once()

    def test_coverage_v5_role_policy_runs_end_to_end_and_quarantines_corrupt_captures(self):
        def make_row(source, label=0, category='benign', **values):
            result = {field.name: (None if pa.types.is_string(field.type) else 1)
                      for field in pool.SCHEMA}
            result.update(source_dataset=source, label=label, attack_category=category,
                          protocol='tcp', timestamp='2019-04-24T12:00:00Z')
            result.update(values)
            return result

        first = [
            make_row('cic-2017/Monday-WorkingHours.csv'),
            make_row('cic-2017/Thursday-WorkingHours-Morning-WebAttacks.csv', 1, 'cic:brute_force_web'),
            make_row('cic-2017/Friday-DDos.csv', 1, 'cic:ddos'),
            make_row('cic-2018/Friday-16-02-2018.csv', 0),
            make_row('cic-2018/Wednesday-21-02-2018.csv', 1, 'cic:ddos'),
            make_row('cic-2018/Wednesday-28-02-2018.csv', 0),
            make_row('cic-2018/Friday-02-03-2018.csv', 1, 'cic:bot'),
            make_row('UWF-ZeekData/UWF-ZeekData24', 1, 'mitre:reconnaissance'),
            make_row('UWF-ZeekData/UWF-ZeekDataFall24', 0),
            make_row('UWF-ZeekData/UWF-HostData25', 0),
            make_row('UWF-ZeekData/UWF-ZeekDataSum25-1', 0),
        ]
        pq.write_table(pa.Table.from_pylist(first, schema=pool.SCHEMA), self.inputs[0])
        ton_rows = [
            make_row('Processed_Network_dataset/one.csv', label=0, attack_category='benign',
                     timestamp='2019-04-24T12:00:00Z', duration=2),
            make_row('Processed_Network_dataset/one.csv', label=0, attack_category='benign',
                     timestamp='2019-04-25T10:00:00Z', duration=2),
            make_row('Processed_Network_dataset/one.csv', label=1, attack_category='ton_iot:scanning',
                     timestamp='2019-04-25T12:00:00Z', duration=2),
            make_row('Processed_Network_dataset/one.csv', label=0, attack_category='benign',
                     timestamp='2019-04-26T12:00:00Z', duration=2),
            make_row('Processed_Network_dataset/one.csv', label=1, attack_category='ton_iot:scanning',
                     timestamp='2019-04-27T12:00:00Z', duration=2),
        ]
        pq.write_table(pa.Table.from_pylist(ton_rows, schema=pool.SCHEMA), self.inputs[3])
        pq.write_table(pa.table({'fwd_ip_bytes': [100.] * len(ton_rows),
                                 'bwd_ip_bytes': [100.] * len(ton_rows)}), self.evidence)

        config = self.prepare(role_policy='coverage_v5')
        self.assertEqual(config['role_policy'], 'coverage_v5')
        self.assertEqual(config['selection_policy'], 'shared_cutoff_v4')
        self.assertEqual(config['protocol_version'], 5)
        self.assertEqual(config['split_provenance']['version'], 'coverage_v5')
        self.assertEqual(config['split_provenance']['development_policy'], 'coverage_v5')

        quarantined = set(pd.read_csv(self.output / 'quarantine.csv').source_dataset)
        self.assertEqual(quarantined, {
            'cic-2018/Wednesday-21-02-2018.csv',
            'cic-2018/Wednesday-28-02-2018.csv',
            'UWF-ZeekData/UWF-HostData25',
        })
        test_sources = set(self.canonical('test').source_dataset)
        self.assertTrue({
            'cic-2017/Thursday-WorkingHours-Morning-WebAttacks.csv',
            'cic-2018/Friday-02-03-2018.csv',
            'UWF-ZeekData/UWF-ZeekDataSum25-1',
            'Processed_Network_dataset/one.csv',
        }.issubset(test_sources))
        self.assertFalse(quarantined & set(self.canonical('selection').source_dataset))
        self.assertFalse(quarantined & set(self.canonical('calibration').source_dataset))

    def test_input_overrides_apply_to_hikari_credential_index_and_ton_day_map(self):
        override_hikari = self.root / 'override_hikari.parquet'
        hikari_frame = pq.read_table(self.inputs[2]).to_pandas()
        extra_row = hikari_frame.iloc[[0]].copy()
        extra_row['attack_category'] = 'hikari2021:bruteforce'
        extra_row['duration'] = 999.0
        pd.concat([hikari_frame, extra_row], ignore_index=True).to_parquet(override_hikari, index=False)

        override_ton = self.root / 'override_ton.parquet'
        ton_frame = pq.read_table(self.inputs[3]).to_pandas()
        ton_frame['timestamp'] = ['2021-06-01T12:00:00Z', '2021-06-02T12:00:00Z', '2021-06-03T12:00:00Z']
        ton_frame.to_parquet(override_ton, index=False)

        config = self.prepare(
            protocol='credentials_holdout',
            input_overrides={self.inputs[2]: override_hikari, self.inputs[3]: override_ton},
        )
        self.assertEqual(set(config['split_provenance']['ton_day_map']),
                         {'2021-06-01', '2021-06-02', '2021-06-03'})
        family_test = self.canonical('family_test')
        self.assertIn(999.0, set(family_test.duration))

    def test_recovery_flag_is_cleanly_guarded_and_cli_accepts_coverage_v5(self):
        with self.assertRaisesRegex(NotImplementedError, 'coverage_v5'):
            workflow_v2.run(argparse.Namespace(recovery=True))
        with patch.object(workflow_v2, 'run') as run_mock, \
             patch('sys.argv', ['generalization.py', '--output', str(self.output), '--role-policy', 'coverage_v5']):
            workflow_v2.main()
        self.assertEqual(run_mock.call_args.args[0].role_policy, 'coverage_v5')

    def test_rebuild_from_canonical_applies_coverage_v6_and_quarantines_corrupt(self):
        # First prepare under coverage_v5, append corrupt/split test cases into v5 canonical, then rebuild under coverage_v6.
        src_out = self.root / 'v5_exp'
        def make_row(source, label=0, category='benign', **values):
            result = {field.name: (None if pa.types.is_string(field.type) else 1)
                      for field in pool.SCHEMA}
            result.update(source_dataset=source, label=label, attack_category=category,
                          protocol='tcp', timestamp='2019-04-24T12:00:00Z')
            result.update(values)
            return result

        first = [
            make_row('cic-2017/Monday-WorkingHours.csv'),
            make_row('cic-2017/Thursday-WorkingHours-Morning-WebAttacks.csv', 1, 'cic:brute_force_web'),
            make_row('cic-2017/Friday-DDos.csv', 1, 'cic:ddos'),
            make_row('cic-2018/Friday-16-02-2018.csv', 0),
            make_row('cic-2018/Wednesday-21-02-2018.csv', 1, 'cic:ddos'),
            make_row('cic-2018/Wednesday-28-02-2018.csv', 0),
            make_row('cic-2018/Friday-02-03-2018.csv', 1, 'cic:bot'),
            make_row('UWF-ZeekData/UWF-ZeekData24', 1, 'mitre:reconnaissance'),
            make_row('UWF-ZeekData/UWF-ZeekDataFall24', 0),
            make_row('UWF-ZeekData/UWF-HostData25', 0),
            make_row('UWF-ZeekData/UWF-ZeekDataSum25-1', 0),
        ]
        pq.write_table(pa.Table.from_pylist(first, schema=pool.SCHEMA), self.inputs[0])
        ton_rows = [
            make_row('Processed_Network_dataset/one.csv', label=0, attack_category='benign',
                     timestamp='2019-04-24T12:00:00Z', duration=2),
            make_row('Processed_Network_dataset/one.csv', label=0, attack_category='benign',
                     timestamp='2019-04-25T10:00:00Z', duration=2),
            make_row('Processed_Network_dataset/one.csv', label=1, attack_category='ton_iot:scanning',
                     timestamp='2019-04-25T12:00:00Z', duration=2),
            make_row('Processed_Network_dataset/one.csv', label=0, attack_category='benign',
                     timestamp='2019-04-26T12:00:00Z', duration=2),
            make_row('Processed_Network_dataset/one.csv', label=1, attack_category='ton_iot:scanning',
                     timestamp='2019-04-27T12:00:00Z', duration=2),
        ]
        pq.write_table(pa.Table.from_pylist(ton_rows, schema=pool.SCHEMA), self.inputs[3])
        pq.write_table(pa.table({'fwd_ip_bytes': [100.] * len(ton_rows),
                                 'bwd_ip_bytes': [100.] * len(ton_rows)}), self.evidence)
        with patch.object(pool, 'INPUTS', self.inputs):
            workflow_v2.prepare(
                src_out,
                self.hikari,
                self.pdmfc,
                protocol='main',
                weighting='equal_dataset',
                family_policy='guarded_equal',
                support_floor=1,
                role_policy='coverage_v5',
            )
        # Augment v5_exp canonical train with representative v6 edge-case rows before rebuilding.
        train_path = src_out / 'canonical' / 'train.parquet'
        base_train = pq.read_table(train_path)
        template = base_train.slice(0, 1).to_pylist()[0]
        extra_rows = []
        for source, ts, cat, lbl in (
            ('cic-2018/Wednesday-21-02-2018.csv', '2018-02-21T10:00:00Z', 'cic:ddos', 1),
            ('cic-2017/Thursday-WorkingHours-Afternoon-Infilteration.csv', '2017-07-06T15:00:00Z', 'cic:infiltration', 1),
            ('UWF-ZeekData/UWF-ZeekDataSum25-1', '2025-06-01T00:00:00Z', 'mitre_discovery', 1),
            ('Processed_Network_dataset/ton1.csv', '2019-04-23T12:00:00Z', 'ton_iot_scanning', 1),
            ('Processed_Network_dataset/ton2.csv', '2019-04-25T12:00:00Z', 'ton_iot_ddos', 1),
            ('Processed_Network_dataset/ton3.csv', '2019-04-26T12:00:00Z', 'ton_iot_password', 1),
            ('Processed_Network_dataset/ton4.csv', '2019-04-27T12:00:00Z', 'ton_iot_xss', 1),
        ):
            r = dict(template)
            r.update(source_dataset=source, timestamp=ts, attack_category=cat, attack_family=cat, label=lbl)
            extra_rows.append(r)
        pq.write_table(
            pa.concat_tables([base_train, pa.Table.from_pylist(extra_rows, schema=base_train.schema)]),
            train_path,
        )

        dst_out = self.root / 'v6_exp'
        state = workflow_v2.rebuild_from_canonical(src_out, dst_out, policy='coverage_v6')
        self.assertEqual(state['policy'], 'coverage_v6')
        self.assertTrue((dst_out / 'features' / 'train.parquet').exists())
        self.assertTrue((dst_out / 'preprocessor.joblib').exists())
        self.assertTrue((dst_out / 'preparation.json').exists())

        def can(name):
            return pq.read_table(dst_out / 'canonical' / f'{name}.parquet').to_pandas()

        self.assertNotIn('cic-2018/Wednesday-21-02-2018.csv', set(can('train').source_dataset))
        self.assertIn('cic-2018/Wednesday-21-02-2018.csv', set(can('quarantine').source_dataset))
        self.assertIn('cic-2017/Thursday-WorkingHours-Afternoon-Infilteration.csv', set(can('diagnostic').source_dataset))
        self.assertIn('UWF-ZeekData/UWF-ZeekDataSum25-1', set(can('test').source_dataset))
        self.assertIn('ton_iot_xss', set(can('diagnostic').attack_family))
        self.assertIn('ton_iot_password', set(can('quarantine').attack_family))
        self.assertNotIn('ton_iot_xss', set(can('train').attack_family))

        # Verify --extra-canonical ingestion merges cleanly under coverage_v7.
        extra_dir = self.root / 'extra_canonical'
        extra_dir.mkdir(parents=True, exist_ok=True)
        extra_rows = []
        for idx, (source, cat, lbl) in enumerate((
            ('usb-ids-1/USB-IDS-1-TRAIN.parquet', 'usb:hulk', 1),
            ('usb-ids-1/USB-IDS-1-VALIDATION.parquet', 'benign', 0),
            ('usb-ids-1/USB-IDS-1-TEST.parquet', 'usb:tcpflood', 1),
            ('aci-iot-2023/ACI-IoT-2023.csv', 'aci:port_scan', 1),
        )):
            r = dict(template)
            r.update(source_dataset=source, src_port=12000 + idx, attack_category=cat, attack_family=cat, label=lbl)
            extra_rows.append(r)
        pq.write_table(pa.Table.from_pylist(extra_rows, schema=base_train.schema), extra_dir / 'extra.parquet')

        v7_out = self.root / 'v7_exp'
        v7_state = workflow_v2.rebuild_from_canonical(
            src_out, v7_out, policy='coverage_v7', extra_canonical=[extra_dir]
        )
        self.assertEqual(v7_state['policy'], 'coverage_v7')
        self.assertEqual(len(v7_state['extra_canonical']), 1)
        self.assertIn('usb-ids-1/USB-IDS-1-TEST.parquet', set(pq.read_table(v7_out / 'canonical' / 'test.parquet').to_pandas().source_dataset))


if __name__ == '__main__':
    unittest.main()
