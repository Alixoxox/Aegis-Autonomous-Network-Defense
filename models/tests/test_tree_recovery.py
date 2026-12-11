"""Selection-only tree recovery, physical captures and frozen checkpoint checks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from models.neural import training
from models.xgboost_final import tree_baseline as trees
from . import test_selection


class TreeRecoveryTests(unittest.TestCase):
    def test_selection_partition_and_raw_training_keep_holdouts_unread(self):
        config = dict(selection_policy='shared_cutoff_v4', selection_file='selection.parquet',
                      experiment='raw+scapy+aug', evaluation_files={'calibration': 'forbidden', 'test': 'forbidden'})
        selected = trees._selection_config(config)
        self.assertEqual(selected['evaluation_files']['validation'], 'selection.parquet')
        self.assertNotIn('validation', config['evaluation_files'])
        with patch.object(trees.data, 'iter_buffers', return_value=iter([])) as stream:
            list(trees._training_batches(selected))
        stream.assert_called_once_with(selected, 'raw', epoch=0)
        with self.assertRaisesRegex(ValueError, 'independent selection'):
            trees._selection_config({**config, 'selection_file': None})

    def test_metadata_uses_physical_captures_and_equal_dataset_ids(self):
        meta = pd.DataFrame({'source_dataset': ['processed_network_dataset/a',
            'processed_network_dataset/b', 'cic-2018/a-01-03-2018', 'cic-2018/b-01-03-2018'],
            'timestamp': ['2019-04-25T00:00:00Z'] * 4})
        with patch.object(trees.data, 'iter_evaluation', return_value=iter([(None, np.array([0, 1, 0, 1]), meta)])):
            labels, captures, datasets = trees._validation_metadata({'selection_policy': 'shared_cutoff_v4'})
        np.testing.assert_array_equal(captures, [0, 0, 1, 1])
        np.testing.assert_array_equal(datasets, [0, 0, 1, 1])
        np.testing.assert_array_equal(labels, [0, 1, 0, 1])

    def test_callback_shared_cutoff_preserves_ties_and_benign_only_capture(self):
        state = dict(best_validation=None, significant_score=-1., stale=0, history=[])
        settings = dict(selection_policy='shared_cutoff_v4', max_fpr=.01, min_delta=.0001,
                        patience=20, max_rounds=300)
        model = Mock()
        model.predict.return_value = np.array([.1, .2, .2], dtype=np.float32)
        model.num_boosted_rounds.return_value = 1
        callback = trees._Selection(Path('.'), None, np.array([0, 1, 0]), np.array([0, 0, 1]),
                                    state, settings, Mock(), np.array([0, 0, 1]))
        with patch.object(trees, '_commit_round'):
            callback.after_iteration(model, 0, {})
        result = state['best_validation']
        self.assertEqual(result['macro_recall'], 0.)
        self.assertEqual(result['worst_capture_fpr'], 0.)
        self.assertGreater(result['threshold'], float(np.float32(.2)))

    def test_callback_orders_recall_then_f1_then_loss_and_keeps_first_tie(self):
        results = [dict(macro_recall=.5, macro_f1=.4, selection_log_loss=.3),
                   dict(macro_recall=.5, macro_f1=.5, selection_log_loss=.8),
                   dict(macro_recall=.5, macro_f1=.5, selection_log_loss=.2),
                   dict(macro_recall=.4, macro_f1=.9, selection_log_loss=.01),
                   dict(macro_recall=.5, macro_f1=.5, selection_log_loss=.2)]
        results = [{**r, 'selection_score': r['macro_recall']} for r in results]
        state = dict(best_validation=None, significant_score=-1., stale=0, history=[])
        model = Mock()
        model.predict.return_value = np.array([0., 1.])
        model.num_boosted_rounds.side_effect = range(1, 6)
        settings = dict(selection_policy='shared_cutoff_v4', min_delta=.0001, patience=20, max_rounds=300)
        callback = trees._Selection(Path('.'), None, [0, 1], [0, 0], state, settings, Mock(), [0, 0])
        with patch.object(training, 'recovery_selection_statistics', side_effect=results), patch.object(trees, '_commit_round'):
            for epoch in range(5):
                callback.after_iteration(model, epoch, {})
        self.assertEqual(state['best_round'], 3)

    def test_tiny_v4_fit_signature_is_independent_of_calibration_and_test(self):
        with tempfile.TemporaryDirectory() as directory:
            config, _ = test_selection.TreeTests()._fixture(directory)
            selection = config['evaluation_files']['validation']
            config.update(selection_policy='shared_cutoff_v4', tree_profile='legacy',
                          selection_file=selection, contract_version=4, experiment='raw+scapy+aug')
            config['evaluation_files'] = {'selection': selection, 'calibration': 'never-open', 'test': 'never-open'}
            output = Path(directory) / 'out'
            model = trees.train_tree(config, output)
            completed = json.loads((output / 'completed.json').read_text())
            self.assertEqual(completed['experiment'], 'raw')
            self.assertEqual(completed['tree_profile'], 'legacy')
            self.assertEqual(completed['best_validation']['selection_policy'], 'shared_cutoff_v4')
            self.assertFalse(completed['calibration_used_for_selection'])
            commit = trees._commit_round
            def interrupt(folder, booster, state):
                commit(folder, booster, state)
                if state['completed_rounds'] == 2:
                    raise KeyboardInterrupt('fixture interrupted after checkpoint')
            with patch.object(trees, '_commit_round', side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    trees.train_tree(config, Path(directory) / 'resumed')
            resumed = trees.train_tree(config, Path(directory) / 'resumed')
            self.assertEqual(trees._hash(resumed), trees._hash(model))
            changed = {**config, 'signature': 'holdouts-changed', 'calibration_file': 'changed',
                       'evaluation_files': {**config['evaluation_files'], 'test': 'changed'}}
            with patch.object(trees, '_training_batches', side_effect=AssertionError('retrained')):
                self.assertEqual(trees.train_tree(changed, output), model)
            with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
                trees.train_tree({**config, 'numeric_clip': 9.}, output)


if __name__ == '__main__':
    unittest.main()
