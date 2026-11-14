import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from data.preProcessing.utils.dataset_pool import SCHEMA
from data.scapy.utils import adaptive


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        rows = []
        for family in ('hikari2021_probing', 'hikari2021_bruteforce'):
            for n in range(2):
                row = {field.name: None for field in SCHEMA}
                row.update(source_dataset='HIKARI2021/source.csv', label=1,
                           attack_category='hikari2021:' + ('probing' if 'probing' in family else 'bruteforce'),
                           duration=.1, fwd_packets=2, bwd_packets=1, dst_port=443)
                row['attack_family'] = family
                rows.append(row)
        schema = SCHEMA.append(pa.field('attack_family', pa.string()))
        self.train = self.root / 'train.parquet'
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), self.train)

    def test_training_only_and_family_holdout(self):
        out = self.root / 'supplement'
        with self.assertRaisesRegex(ValueError, 'credential'):
            adaptive.prepare_training_supplement(self.train, out, protocol='credentials_holdout',
                                                max_attack_rows_per_family=2, flows_per_capture=2)
        table = pq.read_table(self.train)
        pq.write_table(table.filter(pa.compute.equal(table['attack_family'], 'hikari2021_probing')), self.train)
        result = adaptive.prepare_training_supplement(self.train, out, protocol='credentials_holdout',
                                                     max_attack_rows_per_family=2, flows_per_capture=2)
        table = pq.read_table(result)
        frame = table.to_pandas()
        self.assertTrue(frame.training_eligible.all())
        self.assertEqual(set(frame.label), {0, 1})
        self.assertEqual(set(frame.target_attack_family), {'hikari2021_probing', 'recon'})
        self.assertEqual(set(frame.reference_dataset), {'HIKARI2021/source.csv'})
        for _, group in frame.groupby('target_attack_family'):
            self.assertEqual(int(group.label.eq(0).sum()), int(group.label.eq(1).sum()))
            self.assertLessEqual(int(group.label.eq(1).sum()), 2)
        self.assertTrue(frame.protocol.isna().all())
        self.assertNotIn('credential_attempts', set(frame.scenario))
        manifest = json.loads((out / 'adaptive_manifest.json').read_text())
        self.assertTrue(manifest['training_only'])
        recon = next(row for row in manifest['plan'] if row['family'] == 'recon')
        self.assertTrue(recon['synthetic_only'])
        self.assertEqual(recon['reference_family'], 'hikari2021_probing')
        state = json.loads((out / 'adaptive_state.json').read_text())
        pair = json.loads((out / state['completed'][0]['capture_manifest']).read_text())
        self.assertEqual(len(pair), 2)
        for name in ('seed', 'network_profile', 'load_profile', 'client_subnet', 'server_subnet'):
            self.assertEqual(pair[0][name], pair[1][name], name)
        self.assertGreater(manifest['rows'], 0)
        self.assertEqual(result, adaptive.prepare_training_supplement(
            self.train, out, protocol='credentials_holdout', max_attack_rows_per_family=2, flows_per_capture=2))
        with self.assertRaisesRegex(ValueError, 'changed|fingerprint|signature'):
            adaptive.prepare_training_supplement(self.train, out, protocol='main',
                                                max_attack_rows_per_family=2, flows_per_capture=2)

    def test_resume_completed_part_after_interruption(self):
        out = self.root / 'resume'
        original = adaptive.extract_dataset
        calls = []
        def interrupted(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError('simulated interruption')
            return original(*args, **kwargs)
        with patch.object(adaptive, 'extract_dataset', side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, 'interruption'):
                adaptive.prepare_training_supplement(self.train, out, max_attack_rows_per_family=2,
                                                    flows_per_capture=2)
        state = json.loads((out / 'adaptive_state.json').read_text())
        self.assertEqual(len(state['completed']), 1)
        first = state['completed'][0]['fingerprint']
        result = adaptive.prepare_training_supplement(self.train, out, max_attack_rows_per_family=2,
                                                     flows_per_capture=2)
        state = json.loads((out / 'adaptive_state.json').read_text())
        self.assertEqual(state['completed'][0]['fingerprint'], first)
        self.assertTrue(result.exists())

    def test_resume_if_final_merge_finished_before_manifest(self):
        out = self.root / 'published'
        result = adaptive.prepare_training_supplement(self.train, out, max_attack_rows_per_family=2,
                                                     flows_per_capture=2)
        expected = result.read_bytes()
        (out / 'adaptive_manifest.json').unlink()
        resumed = adaptive.prepare_training_supplement(self.train, out, max_attack_rows_per_family=2,
                                                      flows_per_capture=2)
        self.assertEqual(resumed.read_bytes(), expected)
        self.assertTrue((out / 'adaptive_manifest.json').exists())
        (out / 'adaptive_manifest.json').unlink()
        with result.open('ab') as stream:
            stream.write(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'changed|fingerprint|checksum'):
            adaptive.prepare_training_supplement(self.train, out, max_attack_rows_per_family=2,
                                                flows_per_capture=2)

    def test_reference_availability_uses_reliable_counter_mask(self):
        schema = SCHEMA.append(pa.field('attack_family', pa.string())).append(
            pa.field('fwd_ip_bytes', pa.float64())).append(pa.field('bwd_ip_bytes', pa.float64()))
        row = {field.name: None for field in schema}
        row.update(source_dataset='Processed_Network_dataset/x.csv', label=1,
                   attack_family='recon', protocol='tcp', duration=1., fwd_packets=1,
                   bwd_packets=1, fwd_bytes=100, bwd_bytes=5, flow_bytes_per_sec=105.,
                   fwd_ip_bytes=10., bwd_ip_bytes=10.)
        pq.write_table(pa.Table.from_pylist([row], schema=schema), self.train)
        masks, samples = adaptive._profiles(self.train, {'recon'}, 42)
        (source, missing), = masks['recon'].keys()
        self.assertIn('fwd_bytes', missing)
        self.assertIn('flow_bytes_per_sec', missing)
        self.assertNotIn('bwd_bytes', missing)
        self.assertEqual(samples['recon']['bytes'], [])


if __name__ == '__main__':
    unittest.main()
