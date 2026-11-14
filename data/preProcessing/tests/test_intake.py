"""Bounded external CSV intake contracts."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.preProcessing.utils.schema import CANONICAL_COLUMNS
from data.preProcessing.utils import intake


class IntakeTests(unittest.TestCase):
    def test_hikari_mixed_fractional_precision_keeps_seconds(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'hikari.csv'
            pd.DataFrame([
                dict(originh='192.0.2.1', originp='10', responh='192.0.2.2', responp='20',
                     flow_duration='0 days 00:00:01.528595999',
                     attack_category='Benign', Label='0'),
                dict(originh='192.0.2.1', originp='10', responh='192.0.2.2', responp='20',
                     flow_duration='0 days 00:00:01.528645',
                     attack_category='Benign', Label='0'),
            ]).to_csv(source, index=False)
            result = intake.prepare_csv(source, 'hikari2022', root / 'out')
            seconds = pq.read_table(result, columns=['duration']).column(0).to_pylist()
            self.assertEqual(seconds, [1.528595999, 1.528645])

    def test_hikari_units_missingness_duplicates_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'hikari.csv'
            row = dict(originh='192.0.2.1', originp='1234', responh='192.0.2.2', responp='80',
                       flow_duration='0 days 00:00:02.000001', fwd_pkts_tot='4', bwd_pkts_tot='2',
                       **{'flow_iat.avg': '500000', 'flow_iat.std': '100000'},
                       attack_category='Bruteforce-XML', Label='1',
                       **{'fwd_pkts_payload.tot': '300', 'payload_bytes_per_second': '150'})
            pd.DataFrame([row, row, dict(row, Label='0', attack_category='Benign')]).to_csv(source, index=False)
            with patch.object(intake, 'BATCH_SIZE', 2):
                result = intake.prepare_csv(source, 'hikari2022', root / 'out')
            frame = pq.read_table(result).to_pandas()
            self.assertEqual(list(frame), CANONICAL_COLUMNS + ['attack_family'])
            self.assertEqual(len(frame), 3)
            self.assertAlmostEqual(frame.duration.iloc[0], 2.000001)
            self.assertAlmostEqual(frame.flow_iat_mean.iloc[0], .5)
            self.assertAlmostEqual(frame.flow_iat_std.iloc[0], .1)
            self.assertEqual(frame.label.tolist(), [1, 1, 0])
            self.assertEqual(frame.attack_family.tolist(), ['hikari2021_bruteforce_xml'] * 2 + ['benign'])
            self.assertEqual(frame.attack_category.tolist(),['hikari2022:bruteforce_xml']*2+['benign'])
            for name in ['timestamp', 'protocol', 'fwd_bytes', 'flow_bytes_per_sec', 'packet_len_mean', 'psh_flag']:
                self.assertTrue(frame[name].isna().all(), name)
            self.assertEqual(set(frame.source_dataset), {'HIKARI2022/ALLFLOWMETER_HIKARI2022.csv'})
            with patch.object(intake, 'BATCH_SIZE', 2):
                self.assertEqual(intake.prepare_csv(source, 'hikari2022', root / 'out'), result)
            source.write_text(source.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                intake.prepare_csv(source, 'hikari2022', root / 'out')

    def test_pdmfc_lowercase_labels_and_units(self):
        labels = ['Normal', 'Web_Attack', 'Reconnaissance', 'FTP_BruteForce', 'SQL_Injection',
                  'DB2_Enumeration', 'SSH_BruteForce_Enumeration', 'RTSP_Enumeration']
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'pdmfc.csv'
            pd.DataFrame([{'label': label, 'Label': 'NeedManualLabel', 'Flow Duration': '2000000',
                           'Flow IAT Mean': '500000', 'Total Fwd Packet': '2', 'Total Bwd packets': '1',
                           'Protocol': '6', 'Flow Bytes/s': '-1'} for label in labels]).to_csv(source, index=False)
            result = intake.prepare_csv(source, 'pdmfc', root / 'out')
            frame = pq.read_table(result).to_pandas()
            self.assertEqual(frame.label.tolist(), [0] + [1] * 7)
            self.assertEqual(frame.duration.tolist(), [2.] * 8)
            self.assertEqual(frame.flow_iat_mean.tolist(), [.5] * 8)
            self.assertEqual(frame.attack_family.tolist(), ['benign', 'web_attack', 'recon', 'bruteforce',
                                                         'web_attack', 'recon', 'bruteforce', 'recon'])
            self.assertTrue(frame.flow_bytes_per_sec.isna().all())
            self.assertEqual(set(frame.protocol), {'tcp'})
            report = json.loads(result.with_suffix('.provenance.json').read_text())
            self.assertEqual(report['allowed_usage'], 'external_evaluation_only')
            self.assertEqual(report['rows'], 8)
            self.assertTrue({'intake.py', 'cleaning.py', 'schema.py'}.issubset(
                report['signature']['code_sha256']))
            with patch.object(intake, '_code_fingerprints', return_value={'intake.py': 'changed'}):
                with self.assertRaisesRegex(ValueError, 'fingerprint'):
                    intake.prepare_csv(source, 'pdmfc', root / 'out')

    def test_bad_labels_fail_without_publishing(self):
        for dataset, labels in [('pdmfc', {'label': 'NeedManualLabel', 'Label': 'Normal'}),
                                ('hikari2022', {'Label': '2', 'attack_category': 'Bruteforce'})]:
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source = root / 'bad.csv'
                pd.DataFrame([dict(labels, flow_duration='0 days 00:00:01', fwd_pkts_tot='2',
                                   **{'Total Fwd Packet': '2', 'Flow Duration': '1'})]).to_csv(source, index=False)
                with self.assertRaisesRegex(ValueError, 'label'):
                    intake.prepare_csv(source, dataset, root / 'out')
                self.assertFalse(list((root / 'out').glob('*.parquet')))

    def test_multichunk_labels_categories_families_remain_row_aligned(self):
        for dataset in ('hikari2022','pdmfc'):
            with self.subTest(dataset=dataset),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);source=root/'source.csv'
                if dataset=='hikari2022':
                    categories=['Benign','Bruteforce-XML','Benign','Bruteforce','Probing','Benign']
                    rows=[dict(attack_category=c,Label=str(int(c!='Benign')),flow_duration='0 days 00:00:01',fwd_pkts_tot='2') for c in categories]
                else:
                    categories=['Normal','Web_Attack','Normal','Reconnaissance','FTP_BruteForce','Normal']
                    rows=[dict(label=c,**{'Flow Duration':'1000000'}) for c in categories]
                pd.DataFrame(rows).to_csv(source,index=False)
                with patch.object(intake,'BATCH_SIZE',2):
                    result=intake.prepare_csv(source,dataset,root/'out')
                frame=pq.read_table(result).to_pandas()
                expected=[0 if c in ('Benign','Normal') else 1 for c in categories]
                self.assertEqual(frame.label.tolist(),expected)
                self.assertFalse(frame.attack_category.isna().any())
                self.assertEqual(frame.attack_category.eq('benign').astype(int).tolist(),[1-y for y in expected])
                self.assertEqual(frame.attack_family.eq('benign').astype(int).tolist(),[1-y for y in expected])

    def test_resume_after_interruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'pdmfc.csv'
            pd.DataFrame([{'label': 'Normal', 'Flow Duration': '1', 'Total Fwd Packet': '1'}] * 5).to_csv(source, index=False)
            original = intake._canonical_batch
            calls = 0
            def interrupted(*args):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError('interrupted')
                return original(*args)
            with patch.object(intake, 'BATCH_SIZE', 2), patch.object(intake, '_canonical_batch', interrupted):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    intake.prepare_csv(source, 'pdmfc', root / 'out')
            with patch.object(intake, 'BATCH_SIZE', 2):
                result = intake.prepare_csv(source, 'pdmfc', root / 'out')
            self.assertEqual(pq.ParquetFile(result).metadata.num_rows, 5)

    def test_resume_rejects_changed_part_with_same_schema_and_count(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'pdmfc.csv'
            pd.DataFrame([{'label': 'Normal', 'Flow Duration': '1'}] * 3).to_csv(source, index=False)
            original = intake._canonical_batch
            calls = 0
            def interrupted(*args):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError('interrupted')
                return original(*args)
            with patch.object(intake, 'BATCH_SIZE', 2):
                with patch.object(intake, '_canonical_batch', interrupted):
                    with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                        intake.prepare_csv(source, 'pdmfc', root / 'out')
                part = root / 'out/.pdmfc-parts/000000.parquet'
                table = pq.read_table(part)
                changed = table.set_column(table.schema.get_field_index('source_dataset'),
                                           table.schema.field('source_dataset'),
                                           pa.array(['changed'] * len(table)))
                pq.write_table(changed, part)
                with self.assertRaisesRegex(ValueError, 'fingerprint'):
                    intake.prepare_csv(source, 'pdmfc', root / 'out')


if __name__ == '__main__':
    unittest.main()
