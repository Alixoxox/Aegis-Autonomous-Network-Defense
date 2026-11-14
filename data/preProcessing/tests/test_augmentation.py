"""Training-only compatible donor interpolation."""
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import joblib

from data.preProcessing.utils.dataset_pool import SCHEMA

SCRIPT = Path(__file__).resolve().parents[1] / '8-augment-train.py'


class PortOnlyPreprocessor:
    def get_feature_names_out(self): return np.array(['numeric__src_port'])
    def transform(self,frame): return frame[['src_port']].to_numpy(dtype=float)


class AugmentationTests(unittest.TestCase):
    def add_majority(self,path,n=64):
        table=pq.read_table(path); frame=table.to_pandas()
        majority=pd.concat([frame.iloc[[0]]]*n,ignore_index=True)
        majority['attack_family']='majority'; majority['attack_category']='cic:ddos'
        majority['duration']=np.arange(n,dtype=float)+1.
        frame=pd.concat([frame,majority],ignore_index=True)
        pq.write_table(pa.Table.from_pandas(frame,schema=table.schema,preserve_index=False),path)
    def definitions(self):
        with patch.object(pq, 'ParquetFile', side_effect=AssertionError('Import must not open data')):
            return runpy.run_path(str(SCRIPT), run_name='augmentation_definitions')

    def fixture(self, path):
        rows = []
        for i in range(32):
            row = {field.name: None for field in SCHEMA}
            row.update(source_dataset='training/A' if i < 16 else 'training/B',
                       src_ip=f'192.0.2.{i+1}', src_port=i, dst_port=80, protocol='tcp',
                       duration=float(i+1), fwd_packets=i+2, bwd_packets=2,
                       fwd_bytes=(i+1)*10, bwd_bytes=20, flow_bytes_per_sec=1.,
                       flow_packets_per_sec=1., label=1, attack_category='cic:web_attack_xss',
                       attack_technique='training-only', packet_len_mean=10. if i < 16 else None)
            rows.append(row)
        table = pa.Table.from_pylist(rows, schema=SCHEMA)
        table = table.append_column('attack_family', pa.array(['web_attack']*32))
        table = table.append_column('fwd_ip_bytes', table['fwd_bytes'])
        table = table.append_column('bwd_ip_bytes', table['bwd_bytes'])
        table = table.append_column('context_count', pa.array(list(range(32)), type=pa.float64()))
        pq.write_table(table, path)

    def test_import_safe_and_compatible_training_donors(self):
        augment = self.definitions()['augment_train']
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root/'train.parquet', root/'supplement.parquet'
            self.fixture(source)
            self.add_majority(source)
            result = augment(source, output)
            self.assertEqual(result, output)
            frame = pq.read_table(output).to_pandas()
            donors = pq.read_table(source).to_pandas().loc[lambda f:f.attack_family.eq('web_attack')].set_index('src_port')
            self.assertEqual(len(frame), 32)
            self.assertTrue(frame.is_synthetic.all())
            self.assertEqual(set(frame.source_dataset), {'training/A', 'training/B'})
            self.assertEqual(set(frame.attack_technique), {'training-only'})
            for row in frame.itertuples():
                donor = donors.loc[row.src_port]
                self.assertEqual(row.source_dataset, donor.source_dataset)
                self.assertEqual(row.context_count, donor.context_count)
                self.assertEqual(pd.isna(row.packet_len_mean), pd.isna(donor.packet_len_mean))
            self.assertTrue(frame.flow_iat_mean.isna().all())
            np.testing.assert_allclose(frame.flow_bytes_per_sec,
                                       (frame.fwd_bytes+frame.bwd_bytes)/frame.duration)
            np.testing.assert_allclose(frame.flow_packets_per_sec,
                                       (frame.fwd_packets+frame.bwd_packets)/frame.duration)
            np.testing.assert_array_equal(frame.fwd_ip_bytes, frame.fwd_bytes)
            self.assertTrue((~frame.fwd_ip_bytes.isin(donors.fwd_ip_bytes)).any())
            self.assertEqual(pq.ParquetFile(source).metadata.num_rows, 96)
            report = pd.read_csv(root/'augmentation_report.csv', index_col=0)
            self.assertEqual(report.loc['web_attack','synthetic_added'], 32)
            self.assertEqual(report.loc['web_attack','eligible_distinct_donors'],32)
            again = root/'again/supplement.parquet'
            augment(source, again)
            self.assertTrue(pq.read_table(again).equals(pq.read_table(output)))

    def test_refuses_evaluation_and_synthetic_donors(self):
        augment = self.definitions()['augment_train']
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'validation.parquet'
            self.fixture(source)
            with self.assertRaisesRegex(ValueError, 'training'):
                augment(source, root/'out.parquet')
            source = root/'train.parquet'
            self.fixture(source)
            table = pq.read_table(source).append_column('is_synthetic', pa.array([True]*32))
            pq.write_table(table, source)
            with self.assertRaisesRegex(ValueError, 'real training'):
                augment(source, root/'out.parquet')

    def test_too_few_and_incompatible_donors_generate_empty_supplements(self):
        augment = self.definitions()['augment_train']
        for singleton_groups in (False, True):
            with self.subTest(singleton_groups=singleton_groups), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source = root/'train.parquet'
                self.fixture(source)
                table = pq.read_table(source)
                if singleton_groups:
                    table = table.set_column(table.schema.get_field_index('attack_technique'), 'attack_technique',
                                             pa.array([str(i) for i in range(32)]))
                else:
                    table = table.slice(0, 29)
                pq.write_table(table, source)
                if singleton_groups: self.add_majority(source)
                augment(source, root/'out.parquet')
                self.assertEqual(pq.ParquetFile(root/'out.parquet').metadata.num_rows, 0)
                report = pd.read_csv(root/'augmentation_report.csv', index_col=0)
                self.assertEqual(report.loc['web_attack', 'skipped_added'], 32 if singleton_groups else 0)

    def test_duplicate_rows_do_not_satisfy_distinct_donor_minimum(self):
        augment=self.definitions()['augment_train']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'train.parquet'; self.fixture(source)
            table=pq.read_table(source); frame=table.to_pandas()
            duplicate=pd.concat([frame.iloc[:10]]*4,ignore_index=True)
            pq.write_table(pa.Table.from_pandas(duplicate,schema=table.schema,preserve_index=False),source)
            self.add_majority(source)
            augment(source,root/'out.parquet')
            self.assertEqual(pq.ParquetFile(root/'out.parquet').metadata.num_rows,0)
            report=pd.read_csv(root/'augmentation_report.csv',index_col=0)
            self.assertEqual(report.loc['web_attack','distinct_observed_donors'],10)
            self.assertEqual(report.loc['web_attack','duplicate_donor_rows'],30)

    def test_model_representation_duplicates_are_rejected_with_bounded_attempts(self):
        augment=self.definitions()['augment_train']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'train.parquet'; self.fixture(source); self.add_majority(source)
            artifact=root/'frozen.joblib'; joblib.dump(PortOnlyPreprocessor(),artifact)
            augment(source,root/'out.parquet',preprocessor_path=artifact,numeric_clip=None,max_attempts_per_row=2)
            self.assertEqual(pq.ParquetFile(root/'out.parquet').metadata.num_rows,0)
            report=pd.read_csv(root/'augmentation_report.csv',index_col=0)
            self.assertEqual(report.loc['web_attack','eligible_distinct_donors'],32)
            self.assertEqual(report.loc['web_attack','duplicate_candidate_skips'],64)
            self.assertEqual(report.loc['web_attack','attempted_candidates'],64)
            augment(source,root/'clipped.parquet',root/'clipped.csv',preprocessor_path=artifact)
            clipped=pd.read_csv(root/'clipped.csv',index_col=0)
            self.assertEqual(clipped.loc['web_attack','distinct_observed_donors'],11)
            self.assertEqual(pq.ParquetFile(root/'clipped.parquet').metadata.num_rows,0)

    def test_training_ambiguity_excludes_donors_and_evaluation_registry_rejected(self):
        from data.preProcessing.utils.ambiguity import build_registry
        augment=self.definitions()['augment_train']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'train.parquet'; self.fixture(source)
            table=pq.read_table(source); frame=table.to_pandas()
            frame['source_dataset']='HIKARI2022/a'
            conflicts=frame.iloc[:3].copy(); conflicts['label']=0; conflicts['attack_family']='benign'
            frame=pd.concat([frame,conflicts],ignore_index=True)
            pq.write_table(pa.Table.from_pandas(frame,schema=table.schema,preserve_index=False),source)
            self.add_majority(source)
            registry=root/'training.sqlite'; build_registry(source,registry,usage='training')
            augment(source,root/'out.parquet',training_registry=registry)
            report=pd.read_csv(root/'augmentation_report.csv',index_col=0)
            self.assertEqual(report.loc['web_attack','ambiguous_donor_rows'],3)
            self.assertEqual(report.loc['web_attack','eligible_distinct_donors'],29)
            self.assertEqual(report.loc['web_attack','synthetic_added'],0)
            evaluation=root/'evaluation.sqlite'; build_registry(source,evaluation,usage='evaluation_diagnostic')
            with self.assertRaisesRegex(ValueError,'Evaluation registry'):
                augment(source,root/'bad.parquet',root/'bad.csv',training_registry=evaluation)

    def test_single_family_and_configurable_cap_never_create_balance_from_nothing(self):
        augment=self.definitions()['augment_train']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'train.parquet'; self.fixture(source)
            augment(source,root/'single.parquet')
            self.assertEqual(pq.ParquetFile(root/'single.parquet').metadata.num_rows,0)
            self.add_majority(source)
            augment(source,root/'capped.parquet',root/'cap_report.csv',family_cap=40)
            self.assertEqual(pq.ParquetFile(root/'capped.parquet').metadata.num_rows,8)


if __name__ == '__main__':
    unittest.main()
