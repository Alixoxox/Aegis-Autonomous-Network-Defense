"""Bounded upstream-label audit fixtures; source restrictions prevent false positives."""
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from data.preProcessing.utils.cic_audit import artifact_mask, audit, source_info


class CicAuditTests(unittest.TestCase):
    def test_installed_csv_inventory_is_bounded_and_does_not_infer_corrected_labels(self):
        import hashlib
        from data.preProcessing.utils.cic_audit import inventory_originals
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); folder=root/'cic-2017'/'MachineLearningCVE';folder.mkdir(parents=True)
            path=folder/'Tuesday.csv'
            content=b'Flow ID, Label\n1,Attempted\n2,BENIGN\n'+b'3,BENIGN\n'*1000
            path.write_bytes(content)
            result=inventory_originals(root/'report',[root],prefix_bytes=1024,sample_records=2)
            record=result['files'][0]
            self.assertEqual(result['files_found'],1)
            self.assertEqual(record['prefix_bytes_read'],1024)
            self.assertEqual(record['prefix_sha256'],hashlib.sha256(content[:1024]).hexdigest())
            self.assertIsNone(record['full_sha256'])
            self.assertTrue(record['attempted_annotation_observed'])
            self.assertFalse(record['corrected_release_verified'])
            self.assertEqual(record['release_status'],'original_layout_unverified')
            self.assertEqual(path.read_bytes(),content)
            whole=inventory_originals(root/'whole',[root],full_hash=True,prefix_bytes=1024)
            self.assertEqual(whole['files'][0]['full_sha256'],hashlib.sha256(content).hexdigest())

    def test_feature_conflicts_cross_batches_without_relabel(self):
        from data.preProcessing.utils.cic_audit import diagnose_features
        from data.preProcessing.feature_engineering.pipeline import BASE_NUMERIC
        source='cic-2018/Wednesday-28-02-2018.csv'
        row={**dict.fromkeys(BASE_NUMERIC,1.),'protocol':'tcp','source_dataset':source,'label':0}
        frame=pd.DataFrame([row,dict(row,label=1),dict(row,duration=2.,label=1),dict(row,source_dataset='HIKARI2022/a')])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'input.parquet';frame.to_parquet(path,index=False)
            before=path.read_bytes()
            report=diagnose_features(path,Path(temp)/'diagnostic',batch_size=1,sample_rows=3)
            self.assertEqual(report['rows_scanned'],3)
            self.assertEqual(report['sources'][0]['conflicting_groups'],1)
            self.assertEqual(report['sources'][0]['conflicting_rows'],2)
            self.assertEqual(report['labels_modified'],0)
            self.assertEqual(path.read_bytes(),before)

    def test_policy_is_explicit_and_never_claims_corrections(self):
        from data.preProcessing.utils.cic_audit import label_policy
        sources = ['cic-2018/28-02-2018.csv', 'cic-2017/Tuesday.csv', 'HIKARI2022/a']
        policy = label_policy(sources)
        self.assertEqual(policy['labels_modified'], 0)
        self.assertFalse(policy['corrected_release_applied'])
        self.assertEqual(len(policy['sources']), 3)
        records = {row['source_dataset']: row for row in policy['sources']}
        self.assertEqual(records[sources[0]]['role'], 'diagnostic_only')
        self.assertEqual(records[sources[1]]['status'], 'publisher_original_unverified')
        self.assertEqual(records[sources[2]]['status'], 'publisher_labels_retained')

    def test_pair_requires_cic18_capture_and_infiltration_label(self):
        row = dict(source_dataset='cic-2018/Original/Wednesday-28-02-2018.csv',
                   label=1, attack_category='Infilteration', src_ip='8.6.0.1',
                   dst_ip='8.6.0.4', protocol=0)
        rows = [row, dict(row, src_ip='8.6.0.4', dst_ip='8.6.0.1'),
                dict(row, source_dataset='HIKARI2022/Wednesday-28-02-2018.csv'),
                dict(row, source_dataset='cic-2017/Wednesday-28-02-2018.csv'),
                dict(row, source_dataset='cic-2018/Friday-02-03-2018.csv'),
                dict(row, dst_ip='192.0.2.1'), dict(row, src_ip='192.0.2.1'),
                dict(row, attack_category='benign'), dict(row, label=0),
                dict(row, src_ip=None), dict(row, source_dataset=None),
                dict(row, source_dataset='cic-2018\\Thursday-01-03-2018.csv')]
        self.assertEqual(artifact_mask(pd.DataFrame(rows)).tolist(),
                         [True, True] + [False] * 9 + [True])

    def test_stream_report_preserves_labels_and_counts(self):
        original = 'cic-2017/GeneratedLabelledFlows/TrafficLabelling/Monday.pcap_ISCX.csv'
        duplicate = 'cic-2017/TrafficForML/Monday.pcap_ISCX.csv'
        rows = [dict(source_dataset=original, label=0, attack_category='benign',
                     src_ip=None, dst_ip=None, protocol=6),
                dict(source_dataset=duplicate, label=0, attack_category='benign',
                     src_ip=None, dst_ip=None, protocol=6),
                dict(source_dataset='cic-2018/Original/28-02-2018.csv', label=1,
                     attack_category='infiltration', src_ip='8.6.0.1', dst_ip='8.6.0.4', protocol=None),
                dict(source_dataset='other/28-02-2018.csv', label=1,
                     attack_category='infiltration', src_ip='8.6.0.1', dst_ip='8.6.0.4', protocol=0)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'fixture.parquet'
            frame = pd.DataFrame(rows)
            frame['source_dataset'] = frame.source_dataset.astype('category')
            frame['attack_category'] = frame.attack_category.astype('category')
            frame.to_parquet(path, index=False)
            before = path.read_bytes()
            report = audit(path, root / 'audit', batch_size=1)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(report['rows_scanned'], 4)
            self.assertEqual(report['cic_rows'], 3)
            self.assertEqual(report['suspicious_infiltration']['rows'], 1)
            self.assertEqual(report['suspicious_infiltration']['examples'][0]['row_offset'], 2)
            self.assertEqual(len(report['possible_export_overlaps']), 1)
            self.assertEqual(report['label_policy'], 'original_unverified')
            self.assertEqual(report['labels_modified'], 0)
            self.assertEqual(report['source_counts'][0]['endpoint_pair_available_rows'], 0)
            self.assertFalse(report['corrected_release_downloaded'])
            self.assertEqual(json.loads((root / 'audit/audit.json').read_text())['parquet_rows'], 4)
            self.assertIn('not downloaded', (root / 'audit/audit.md').read_text())

    def test_unknown_version_not_invented(self):
        self.assertEqual(source_info('cic-2018/Original/01-03-2018.csv')['export_lineage'], 'unknown_export')
        self.assertIsNone(source_info('UNSW-CIC-version-update-2024/file.csv'))


if __name__ == '__main__':
    unittest.main()
