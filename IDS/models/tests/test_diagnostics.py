"""Saved-score diagnostic identity checks; no fitting or training."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,Mock

import numpy as np
import pandas as pd

from models.neural import reporting,training,data


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.source=self.root/'test.parquet'; self.scores=self.root/'test_scores.npy'
        self.frame=pd.DataFrame({'label':[0,1,0,1,0,1,0,0],
            'source_dataset':['HIKARI2022/a']*6+['cic-2017/benign']*2,
            'attack_family':['benign','scan']*3+['benign']*2,'attack_category':['test']*8,
            'hikari_training_known_ambiguous':[True,True,False,False,False,False,False,False],
            'hikari_partition_ambiguous':[True,True,True,True,False,False,False,False],
            'numeric__x':[0.]*8})
        self.frame.to_parquet(self.source,index=False)
        self.values=np.rec.fromarrays([self.frame.label.to_numpy(dtype='u1'),[-2.,2.,-1.,1.,-3.,3.,0.,0.],np.zeros(8)],
            dtype=[('label','u1'),('score','f8'),('error','f8')])
        np.save(self.scores,self.values)
        self.signature='diagnostic-fixture'
        self.scores.with_suffix('.manifest.json').write_text(json.dumps(dict(signature=self.signature,
            score_sha256=training._hash(self.scores),input={'sha256':training._hash(self.source)})))
        self.config=dict(model_features=['numeric__x'],evaluation_files={'test':str(self.source)})
        self.metrics={'test':dict(signature=self.signature,rows=8,threshold=0.)}

    def test_exact_source_and_ambiguity_ranking_oneclass_and_diagnostic_cutoffs(self):
        result=reporting.score_diagnostics(self.root,self.config,self.metrics)['test']
        self.assertEqual(result['status'],'available')
        source=next(r for r in result['groups'] if r['value']=='HIKARI2022/a')
        self.assertEqual(source['auroc'],1.)
        self.assertEqual(source['average_precision'],1.)
        self.assertFalse(source['matched_fpr_diagnostic']['operational'])
        benign=next(r for r in result['groups'] if r['value']=='cic-2017/benign')
        self.assertIsNone(benign['auroc']); self.assertIsNone(benign['average_precision'])
        groups=[r for r in result['groups'] if r['grouping']=='hikari_ambiguity']
        self.assertEqual(sum(r['rows'] for r in groups),6)
        self.assertEqual({r['value'] for r in groups},{'training_known_conflict','evaluation_only_conflict','not_flagged_observed_conflict'})

    def test_ranking_rejects_input_reordering_and_reports_memory_guard(self):
        result=reporting.score_diagnostics(self.root,self.config,self.metrics,max_ranking_rows=1)['test']
        self.assertTrue(all(r['auroc'] is None for r in result['groups']))
        self.frame.iloc[::-1].to_parquet(self.source,index=False)
        result=reporting.score_diagnostics(self.root,self.config,self.metrics)['test']
        self.assertIn('identity changed',result['status'])

    def test_ambiguity_metadata_survives_stream_and_subset_counts_reconcile(self):
        batch=list(data.iter_evaluation(self.config,'test'))
        self.assertIn('hikari_training_known_ambiguous',batch[0][2])
        self.assertEqual(batch[0][0].shape,(8,1))
        result=training._breakdown(self.config,'test',self.values,0.,1.)
        groups=result.loc[result.grouping.eq('hikari_ambiguity')]
        overall=result.loc[result.grouping.eq('hikari_overall')].iloc[0]
        self.assertEqual(groups.rows.sum(),overall.rows)
        self.assertEqual(overall.rows,6)

    def test_gain_groups_keep_missingness_separate_from_port_value(self):
        model=Mock(feature_names=['numeric__src_port','numeric__dst_port','missing__missingindicator_dst_port','numeric__duration'])
        model.get_score.return_value={'numeric__src_port':2.,'numeric__dst_port':3.,'missing__missingindicator_dst_port':4.,'numeric__duration':1.}
        file=self.root/'tree.ubj'; file.write_bytes(b'fixture')
        with patch('models.xgboost_final.tree_utils.load_tree',return_value=model):
            gain=reporting.tree_gain_summary(file)
        groups={r['group']:r for r in gain['groups']}
        self.assertAlmostEqual(groups['ports']['share'],.5)
        self.assertAlmostEqual(groups['missingness']['share'],.4)
        self.assertAlmostEqual(groups['other']['share'],.1)


if __name__=='__main__': unittest.main()
