import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

from models.neural import reporting


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def make_run(self, seed, tp, *, signature='data-v1', completed=True):
        run = self.root / 'combined' / 'runs' / f'mlp_seed{seed}_raw_scapy_aug'
        exp = run / 'raw_scapy_aug'
        exp.mkdir(parents=True)
        (run / 'config.json').write_text(json.dumps(dict(seed=seed, protocol='main',
            signature=signature, classifier_architecture='mlp', training_files={})))
        if not completed:
            return run
        (run / 'selection.json').write_text(json.dumps(dict(experiment='raw+scapy+aug',
            signature=f'train-{seed}', test_used_for_selection=False)))
        (exp / 'completed.json').write_text(json.dumps(dict(signature=f'train-{seed}')))
        (exp / 'test_metrics.json').write_text(json.dumps(dict(signature=f'train-{seed}',
            rows=20, benign_rows=10, attack_rows=10, tp=tp, fn=10-tp, fp=1, tn=9,
            recall=tp/10, false_positive_rate=.1, precision=tp/(tp+1), f1=2*tp/(11+tp))))
        with (exp / 'test_breakdown.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['grouping', 'value', 'tp', 'fn', 'fp', 'tn'])
            writer.writeheader()
            writer.writerow(dict(grouping='source_dataset', value='network-a', tp=tp, fn=10-tp, fp=1, tn=9))
            writer.writerow(dict(grouping='attack_family', value='credential', tp=tp, fn=10-tp, fp=0, tn=0))
        return run

    def test_reports_seed_variability_and_missing_runs_without_pooling(self):
        self.make_run(42, 6)
        self.make_run(43, 8)
        report = reporting.collect(self.root)
        self.assertEqual(report['missing_seeds'], [44])
        self.assertEqual(len(report['runs']), 2)
        aggregate = next(x for x in report['seed_summary'] if x['split'] == 'test'
                         and x['grouping'] == 'source_dataset')
        self.assertEqual(aggregate['seeds'], [42, 43])
        self.assertAlmostEqual(aggregate['recall']['mean'], .7)
        self.assertEqual(aggregate['recall']['minimum'], .6)
        self.assertEqual(aggregate['recall']['maximum'], .8)
        self.assertNotIn('tp', aggregate)  # Same test rows must not be counted twice.
        self.assertIn('network-a', reporting.markdown(report))
        row = report['runs'][0]['breakdowns']['test'][0]
        self.assertGreater(row['recall_wilson_95'][1], row['recall_wilson_95'][0])

    def test_incomplete_and_unverified_metrics_are_not_reported_as_results(self):
        run = self.make_run(42, 6)
        (run / 'raw_scapy_aug' / 'test_metrics.json').write_text(json.dumps(dict(signature='wrong', recall=1.)))
        self.make_run(43, 5, completed=False)
        report = reporting.collect(self.root)
        self.assertNotIn('test', report['runs'][0]['metrics'])
        self.assertTrue(any('signature' in x for x in report['runs'][0]['issues']))
        self.assertIn(43, report['incomplete_seeds'])
        self.assertEqual(report['missing_seeds'], [44])

    def test_zero_denominators_and_incompatible_data_are_separate(self):
        self.make_run(42, 6)
        self.make_run(43, 8, signature='different-data')
        report = reporting.collect(self.root)
        self.assertEqual(len([x for x in report['seed_summary'] if x['split'] == 'test'
                              and x['grouping'] == 'source_dataset']), 2)
        family = next(x for x in report['runs'][0]['breakdowns']['test'] if x['grouping']=='attack_family')
        self.assertIsNone(family['fpr_wilson_95'])

    def test_alternate_threshold_is_validation_only_and_checks_alignment(self):
        run = self.make_run(42, 6)
        directory = run / 'raw_scapy_aug'
        labels = np.array([0]*10 + [1]*10, dtype=np.uint8)
        scores = np.array([.8]+[.1]*9+[.9]*6+[.2]*4)
        values = np.rec.fromarrays([labels, scores, np.arange(20)%2],
            dtype=[('label','u1'),('score','f8'),('dataset','u2')])
        for split in ('validation','test'):
            np.save(directory / f'{split}_scores.npy', values)
        metric = json.loads((directory/'test_metrics.json').read_text())
        metric['threshold'] = .5
        (directory/'test_metrics.json').write_text(json.dumps(metric))
        (directory/'validation_metrics.json').write_text(json.dumps(metric))
        path = self.root/'metadata.parquet'
        pd.DataFrame(dict(label=labels,source_dataset=['source']*20,
                          attack_family=['benign']*10+['credential']*10)).to_parquet(path)
        config = json.loads((run/'config.json').read_text())
        config.update(per_source_fpr=True,evaluation_files={'validation':str(path),'test':str(path)})
        (run/'config.json').write_text(json.dumps(config))
        report = reporting.collect(self.root, alternate_fpr=True)
        alternate = report['runs'][0]['alternate_fpr']
        self.assertEqual(alternate['status'],'available')
        self.assertGreater(alternate['threshold'], .8)
        self.assertEqual(alternate['splits']['test']['fp'], 0)
        self.assertEqual(alternate['splits']['test']['macro_family_recall'], .6)
        self.assertIn('0.1% FPR operating point',reporting.markdown(report))
        # Bad saved counts must never yield a silently trusted alternate result.
        metric['tp'] = 7
        (directory/'test_metrics.json').write_text(json.dumps(metric))
        alternate = reporting.collect(self.root, alternate_fpr=True)['runs'][0]['alternate_fpr']
        self.assertIn('confusion counts', alternate['status'])


if __name__ == '__main__':
    unittest.main()
