import csv
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from data.preProcessing.utils.hikari_quality import QualityReader, build, discover


class HikariQualityTests(unittest.TestCase):
    def test_only_exact_raw_conflicts_are_quarantined_and_bound_to_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'hikari.csv'
            columns = ['originh', 'originp', 'responh', 'responp',
                       'flow_duration', 'fwd_pkts_tot', 'measurement', 'traffic_category', 'Label']
            rows = [
                ['1.2.3.4', '10', '5.6.7.8', '20', '1.5', '10', 'A', 'Benign', '0'],
                ['1.2.3.4', '10', '5.6.7.8', '20', '1.5', '10', 'A', 'Attack', '1'],
                ['1.2.3.4', '10', '5.6.7.8', '20', '1.5', '30', 'B', 'Attack', '1'],
            ]
            with raw.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                writer.writerows(rows)
            canonical = root / 'hikari.parquet'
            frame = pd.DataFrame({
                'label': [0, 1, 1], 'src_ip': ['1.2.3.4'] * 3,
                'src_port': [10] * 3, 'dst_ip': ['5.6.7.8'] * 3,
                'dst_port': [20] * 3, 'duration': [1.5] * 3,
                'fwd_packets': [10, 10, 30],
            })
            frame.to_parquet(canonical, index=False)
            found = discover(raw)
            self.assertEqual(found['row_indices'], [0, 1])
            manifest = build([(raw, canonical)], root / 'quality')
            self.assertEqual((manifest['inputs'][0]['benign'],
                              manifest['inputs'][0]['attacks']), (1, 1))
            reader = QualityReader(root / 'quality/quality_manifest.json',
                                   canonical_paths=[canonical])
            self.assertEqual(reader.reasons(frame, canonical, 0).notna().tolist(),
                             [True, True, False])
            extra = root / 'other-hikari.parquet'
            frame.assign(duration=[2.0] * 3).to_parquet(extra, index=False)
            with self.assertRaisesRegex(ValueError, 'do not match'):
                QualityReader(root / 'quality/quality_manifest.json',
                              canonical_paths=[canonical, extra])
            with self.assertRaisesRegex(ValueError, 'do not match'):
                QualityReader(root / 'quality/quality_manifest.json',
                              canonical_paths=[root / 'quality/hikari-0-quarantine.parquet'])
            manifest_path = root / 'quality/quality_manifest.json'
            saved = json.loads(manifest_path.read_text())
            saved['inputs'][0]['benign'] = 0
            manifest_path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, 'signature changed'):
                QualityReader(manifest_path)

    def _pair(self, root, raw_rows, canonical_rows):
        raw = root / 'hikari.csv'
        columns = ['originh', 'originp', 'responh', 'responp', 'flow_duration',
                   'fwd_pkts_tot', 'unmapped_metric', 'traffic_category', 'Label']
        with raw.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(raw_rows)
        canonical = root / 'hikari.parquet'
        pd.DataFrame(canonical_rows).to_parquet(canonical, index=False)
        return raw, canonical

    def test_same_old_six_fields_reorder_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = ['1.2.3.4', '10', '5.6.7.8', '20', '1.5']
            raw, canonical = self._pair(root, [
                base + ['1', 'A', 'Benign', '0'],
                base + ['2', 'B', 'Benign', '0'],
            ], {
                'label': [0, 0], 'src_ip': ['1.2.3.4'] * 2, 'src_port': [10] * 2,
                'dst_ip': ['5.6.7.8'] * 2, 'dst_port': [20] * 2, 'duration': [1.5] * 2,
                'fwd_packets': [2, 1],
            })
            with self.assertRaisesRegex(ValueError, 'alignment failed'):
                build([(raw, canonical)], root / 'quality')

    def test_ambiguous_canonical_projection_is_unresolved_not_quarantined(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = ['1.2.3.4', '10', '5.6.7.8', '20', '1.5', '10']
            raw, canonical = self._pair(root, [
                base + ['A', 'Benign', '0'],
                base + ['A', 'Attack', '1'],
                base + ['B', 'Benign', '0'],
            ], {
                'label': [0, 1, 0], 'src_ip': ['1.2.3.4'] * 3, 'src_port': [10] * 3,
                'dst_ip': ['5.6.7.8'] * 3, 'dst_port': [20] * 3, 'duration': [1.5] * 3,
                'fwd_packets': [10, 10, 10],
            })
            manifest = build([(raw, canonical)], root / 'quality')
            self.assertEqual((manifest['inputs'][0]['benign'],
                              manifest['inputs'][0]['attacks'],
                              manifest['inputs'][0]['unresolved']), (0, 0, 2))
            reader = QualityReader(root / 'quality/quality_manifest.json',
                                   canonical_paths=[canonical])
            frame = pd.read_parquet(canonical)
            self.assertTrue(reader.reasons(frame, canonical, 0).isna().all())

    def test_provisional_manifest_is_rejected_for_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = ['1.2.3.4', '10', '5.6.7.8', '20', '1.5', '10']
            raw, canonical = self._pair(root, [
                base + ['A', 'Benign', '0'],
                base + ['A', 'Attack', '1'],
            ], {
                'label': [0, 1], 'src_ip': ['1.2.3.4'] * 2, 'src_port': [10] * 2,
                'dst_ip': ['5.6.7.8'] * 2, 'dst_port': [20] * 2, 'duration': [1.5] * 2,
                'fwd_packets': [10, 10],
            })
            build([(raw, canonical)], root / 'quality', status='provisional')
            with self.assertRaisesRegex(ValueError, 'Provisional'):
                QualityReader(root / 'quality/quality_manifest.json',
                              canonical_paths=[canonical], training=True)

    def test_relocated_manifest_falls_back_to_sibling_decision_parquet_and_verifies_hash(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = ['1.2.3.4', '10', '5.6.7.8', '20', '1.5', '10']
            raw, canonical = self._pair(root, [
                base + ['A', 'Benign', '0'],
                base + ['A', 'Attack', '1'],
                ['1.2.3.4', '10', '5.6.7.8', '20', '1.5', '30', 'B', 'Attack', '1'],
            ], {
                'label': [0, 1, 1], 'src_ip': ['1.2.3.4'] * 3, 'src_port': [10] * 3,
                'dst_ip': ['5.6.7.8'] * 3, 'dst_port': [20] * 3, 'duration': [1.5] * 3,
                'fwd_packets': [10, 10, 30],
            })
            old_dir = root / 'old_quality'
            build([(raw, canonical)], old_dir)
            new_dir = root / 'new_quality'
            shutil.copytree(old_dir, new_dir)
            shutil.rmtree(old_dir)

            reader = QualityReader(new_dir / 'quality_manifest.json', canonical_paths=[canonical])
            frame = pd.read_parquet(canonical)
            self.assertEqual(reader.reasons(frame, canonical, 0).notna().tolist(), [True, True, False])

            sibling = new_dir / 'hikari-0-quarantine.parquet'
            sibling.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'decision input changed'):
                QualityReader(new_dir / 'quality_manifest.json', canonical_paths=[canonical])

            sibling.unlink()
            with self.assertRaises(FileNotFoundError):
                QualityReader(new_dir / 'quality_manifest.json', canonical_paths=[canonical])


if __name__ == '__main__':
    unittest.main()
