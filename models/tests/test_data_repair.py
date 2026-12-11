"""Controlled repair gates, ordered cohort preservation and frozen evaluation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import joblib
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.neural import data_repair as repair


class DataRepairTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(dict(label=[0,1,0,1],source_dataset=['cic-2017/tiny.csv']*4,
            attack_family=['benign','attack','benign','attack'],attack_category=['benign','test','benign','test'],
            timestamp=['2017-01-01T00:00:00Z']*4,numeric__x=[0.,2.,0.,2.]))

    def test_cohort_identity_ignores_row_groups_but_rejects_order_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'a.parquet',Path(tmp)/'b.parquet'
            frame=self.frame(); frame.to_parquet(a,row_group_size=1); frame.to_parquet(b,row_group_size=3)
            self.assertEqual(repair.cohort(a),repair.cohort(b)); repair._same_metadata(a,b)
            frame.iloc[::-1].to_parquet(b)
            with self.assertRaisesRegex(ValueError,'ordered labels'): repair._same_metadata(a,b)
            frame.loc[0,'label']=4; frame.to_parquet(b)
            with self.assertRaisesRegex(ValueError,'binary'): repair.cohort(b)

    def test_calibration_takes_max_across_pooled_and_capture_benign(self):
        frame=pd.concat([self.frame().iloc[[0]]]*100,ignore_index=True)
        frame['source_dataset']=['cic-2017/low.csv']*99+['cic-2017/high.csv']
        frame['label']=0
        scores=np.r_[np.zeros(99),10.]
        with patch.object(repair,'_score_batches',return_value=iter([(frame,scores)])):
            result=repair.calibrate({'calibration_file':'only-calibration'},object())
        self.assertGreater(result['threshold'],10.)
        self.assertEqual(result['rows'],100)

    def test_capture_metrics_group_ton_days_instead_of_export_shards(self):
        frame=self.frame()
        frame['source_dataset']=['Processed_Network_dataset/a.csv','Processed_Network_dataset/b.csv']*2
        frame['timestamp']=['2019-04-25T00:00:00Z']*2+['2019-04-26T00:00:00Z']*2
        with patch.object(repair,'_score_batches',return_value=iter([(frame,np.array([0.,2.,0.,2.]))])):
            result=repair.evaluate({},'fixture',object(),1.)
        captures=[r for r in result['groups'] if r['grouping']=='capture']
        self.assertEqual(len(captures),2)
        self.assertTrue(all('day:' in r['value'] for r in captures))
        self.assertEqual(result['macro_recall'],1.)

    def test_gates_require_target_fpr_and_nonregression(self):
        report=dict(overall=dict(recall=.9,f1=.9,false_positive_rate=.005),macro_recall=.88,macro_f1=.88,
            groups=[dict(grouping='capture',value='large',benign_rows=1000,false_positive_rate=.005),
                    dict(grouping='capture',value='small',benign_rows=999,false_positive_rate=.05)])
        self.assertFalse(repair.acceptance(report,report)['passed'])
        baseline=copy.deepcopy(report)
        baseline['overall'].update(recall=.88,f1=.88)
        baseline.update(macro_recall=.86,macro_f1=.86)
        self.assertTrue(repair.acceptance(baseline,report)['passed'])
        changed=copy.deepcopy(report); changed['overall']['recall']=.84
        changed['groups'][0]['false_positive_rate']=.011
        changed['macro_f1']=.87
        result=repair.acceptance(report,changed)
        self.assertFalse(result['passed']); self.assertGreaterEqual(len(result['failed_gates']),4)
        self.assertEqual(result['unsupported_captures'],['small'])

    def test_validate_rejects_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); artifacts=[]
            for arm in ('baseline','candidate'):
                (root/arm).mkdir(); path=root/arm/'config.json'
                path.write_text(json.dumps(dict(**repair.FIXED,selection_policy='shared_cutoff_v4')))
                artifacts.append(repair._identity(path))
            (root/'prepared.json').write_text(json.dumps(dict(artifacts=artifacts)))
            repair.validate(root)
            (root/'candidate/config.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'artifact changed'): repair.validate(root)

    def test_frames_preserve_optional_measurements_and_fill_other_sources(self):
        from data.preProcessing import generalization
        from data.preProcessing.utils import dataset_pool as pool
        with tempfile.TemporaryDirectory() as tmp:
            paths=[]
            for index in range(2):
                table=pa.Table.from_arrays([pa.nulls(2,f.type) for f in pool.SCHEMA],schema=pool.SCHEMA)
                if index==0: table=table.append_column('cic_active_mean',pa.array([1.,2.]))
                path=Path(tmp)/f'{index}.parquet'; pq.write_table(table,path); paths.append(path)
            with patch('model.neural.counter_evidence.enrich_counter_batches',side_effect=lambda tables,_:tables):
                frames=list(generalization._frames(paths,None,('cic_active_mean',)))
            np.testing.assert_array_equal(frames[0].cic_active_mean,[1.,2.])
            self.assertTrue(frames[1].cic_active_mean.isna().all())

    def test_preparation_override_recovers_before_split_and_fits_extra_only_on_train(self):
        from data.preProcessing.tests.test_generalization import WorkflowTests
        fixture=WorkflowTests('test_capture_balancing_preserves_group_mass')
        fixture.setUp(); self.addCleanup(fixture.doCleanups)
        original=pq.read_table(fixture.inputs[0])
        recovered=original.append_column('cic_active_mean',pa.array([10.,30.,1e6,2e6]))
        path=fixture.root/'recovered.parquet'; pq.write_table(recovered,path)
        config=fixture.prepare(input_overrides={fixture.inputs[0]:path},extra_numeric=('cic_active_mean',))
        train=fixture.canonical('train'); diagnostic=fixture.canonical('diagnostic')
        self.assertIn('cic_active_mean',train)
        self.assertEqual(diagnostic.cic_active_mean.iloc[0],1e6)
        pipeline=joblib.load(config['preprocessor_path'])
        self.assertEqual(pipeline.training_rows_,len(train))
        probe=train.iloc[[0]].copy(); probe['cic_active_mean']=20.
        names=list(pipeline.get_feature_names_out())
        self.assertAlmostEqual(pipeline.transform(probe)[0,names.index('numeric__cic_active_mean')],0.)
        self.assertAlmostEqual(pq.read_table(fixture.inputs[0]).num_columns,original.num_columns)

    def test_protected_source_is_rejected_before_preprocessor_fit(self):
        from data.preProcessing.tests.test_generalization import WorkflowTests
        from data.preProcessing import generalization
        fixture=WorkflowTests('test_capture_balancing_preserves_group_mass')
        fixture.setUp(); self.addCleanup(fixture.doCleanups)
        with patch.object(generalization.StreamingPreprocessor,'fit_batches') as fitting:
            with self.assertRaisesRegex(ValueError,'Protected benchmark source'):
                fixture.prepare(forbidden_development_sources=('cic-2017/Monday-WorkingHours.csv',))
            fitting.assert_not_called()

    def test_run_evaluates_fixed_inputs_once_and_reuses_matching_reports(self):
        from models.xgboost_final import tree_baseline
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); events=[]
            for arm in ('baseline','candidate'):
                directory=root/arm/'tree'; directory.mkdir(parents=True)
                for name in ('best.ubj','calibration.parquet','benchmark.parquet','ordinary.parquet'):
                    (directory/name).write_bytes(name.encode())
                config=dict(calibration_file=str(directory/'calibration.parquet'),
                    evaluation_files=dict(fixed_benchmark=str(directory/'benchmark.parquet'),ordinary_test=str(directory/'ordinary.parquet')))
                (root/arm/'config.json').write_text(json.dumps(config))
            def train(config,directory):
                events.append('train'); return directory/'best.ubj'
            def evaluate(*args): events.append('evaluate'); return {'fixture':True}
            manifest=dict(verified_repairs=['fixture'],limitations=['exposed'])
            with patch.object(repair,'validate',return_value=manifest), patch.object(tree_baseline,'train_tree',side_effect=train), \
                    patch.object(tree_baseline,'load_tree',return_value=object()), \
                    patch.object(repair,'calibrate',return_value={'threshold':1.}), \
                    patch.object(repair,'evaluate',side_effect=evaluate) as evaluation, \
                    patch.object(repair,'acceptance',return_value={'passed':False,'failed_gates':['fixture']}):
                repair.run(root); repair.run(root)
                self.assertEqual(evaluation.call_count,4)
                self.assertEqual(events[:2],['train','train'])
                self.assertTrue((root/'comparison.json').exists())
                self.assertTrue((root/'REPAIR_REPORT.md').exists())
                # A changed frozen input never causes an automatic second evaluation.
                (root/'candidate/tree/benchmark.parquet').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'evaluation inputs changed'): repair.run(root)
                self.assertEqual(evaluation.call_count,4)

    def test_interrupted_fixed_evaluation_requires_inspection(self):
        from models.xgboost_final import tree_baseline
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for arm in ('baseline','candidate'):
                directory=root/arm/'tree'; directory.mkdir(parents=True)
                for name in ('best.ubj','cal.parquet','benchmark.parquet','ordinary.parquet'):
                    (directory/name).write_bytes(b'fixture')
                config=dict(calibration_file=str(directory/'cal.parquet'),evaluation_files={
                    'fixed_benchmark':str(directory/'benchmark.parquet'),'ordinary_test':str(directory/'ordinary.parquet')})
                (root/arm/'config.json').write_text(json.dumps(config))
                (directory/'fixed_evaluation.started.json').write_text('{}')
            with patch.object(repair,'validate',return_value={}), \
                    patch.object(tree_baseline,'train_tree',side_effect=lambda c,d:d/'best.ubj'), \
                    patch.object(tree_baseline,'load_tree',return_value=object()), \
                    patch.object(repair,'calibrate',return_value={'threshold':1.}), \
                    patch.object(repair,'evaluate') as evaluation:
                with self.assertRaisesRegex(ValueError,'interrupted'): repair.run(root)
                evaluation.assert_not_called()


if __name__=='__main__': unittest.main()
