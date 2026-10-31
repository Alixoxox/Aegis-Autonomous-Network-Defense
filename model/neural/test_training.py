"""Small real-file checks for FPR budgets, replay-safe training and export."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch

from . import training
from .inference import load_detector, predict_features, prepare_values


class TrainingTests(unittest.TestCase):
    def test_threshold_ties_respect_budget(self):
        for scores, labels, budget in [([0., 0., 0., 1.], [0, 0, 0, 1], .01),
                                       ([1., 1., 2., 3., 4.], [0, 0, 0, 1, 1], .34),
                                       ([1., 2., 3., 4.], [0, 0, 1, 1], .5)]:
            scores, labels = np.array(scores), np.array(labels)
            threshold = training.select_threshold(scores, labels, budget)
            self.assertLessEqual(np.mean(scores[labels == 0] >= threshold), budget)
        with self.assertRaises(ValueError):
            training.select_threshold(np.array([1.]), np.array([1]))

    def test_clip_and_input_guards(self):
        np.testing.assert_array_equal(prepare_values([[100, 1]], ['numeric__x', 'protocol__tcp']), [[10, 1]])
        with self.assertRaises(ValueError):
            prepare_values([[float('nan')]], ['numeric__x'])

    def test_unknown_does_not_increase_binary_recall(self):
        report = training._extra_metrics(np.array([0, 1]), np.array([-1., -1.]), np.array([3., 3.]), 0., 2.)
        self.assertEqual(report['recall'], 0.)
        self.assertEqual(report['false_positive_rate'], 0.)
        self.assertEqual(report['attack_unknown_rate'], 1.)
        self.assertEqual(report['combined_benign_flag_rate'], 1.)

    def test_tiny_train_resume_evaluate_export(self):
        from . import data
        x = np.array([[-2., 0], [-1., 0], [1., 0], [2., 0]], dtype=np.float32)
        y = np.array([0, 0, 1, 1], dtype=np.uint8)
        meta = pd.DataFrame({'source_dataset': ['cic-2017/tiny.csv'] * 4,
                             'attack_family': ['benign', 'benign', 'test', 'test'],
                             'attack_category': ['benign', 'benign', 'cic:test', 'cic:test'],
                             'dataset': ['CIC-IDS2017'] * 4})
        names = ['numeric__x', 'missing__x']
        def evaluations(config, split):
            yield x.copy(), y.copy(), meta.copy()
        def buffers(config, experiment, epoch, start_buffer=0, benign_only=False):
            for i in range(start_buffer, 2):
                mask = y == 0 if benign_only else np.ones(len(y), dtype=bool)
                yield i, x[mask].copy(), y[mask].copy(), np.ones(mask.sum(), dtype=np.float32)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            file = root / 'tiny.parquet'
            pd.DataFrame({**{n: x[:, i] for i, n in enumerate(names)}, 'label': y}).to_parquet(file)
            joblib.dump({'test': True}, root / 'preprocessor.joblib')
            (root / 'preprocessor.json').write_text('{}')
            config = dict(output_dir=str(root / 'full'), protocol='credentials_holdout', model_features=names,
                          signature='tiny-input', training_rows={'R': 8}, real_benign_rows=4,
                          evaluation_files={s: str(file) for s in ('validation', 'test', 'unseen_test')},
                          preprocessor_path=str(root / 'preprocessor.joblib'),
                          preprocessor_manifest_path=str(root / 'preprocessor.json'),
                          training_settings=dict(max_epochs=2, novelty_epochs=1, patience=10, threads=1, minibatch=2))
            with patch.object(data, 'iter_buffers', buffers), patch.object(data, 'iter_evaluation', evaluations):
                training.train_novelty(config)
                full = training.train_experiment(config, 'raw')
                full_weights = torch.load(full, weights_only=True)
                resumed = {**config, 'output_dir': str(root / 'resumed')}
                def interrupted(*args, **kwargs):
                    for i, *batch in buffers(*args, **kwargs):
                        if i == 1:
                            raise KeyboardInterrupt('simulated shutdown at buffer boundary')
                        yield i, *batch
                with patch.object(data, 'iter_buffers', interrupted):
                    with self.assertRaises(KeyboardInterrupt):
                        training.train_experiment(resumed, 'raw')
                checkpoint = torch.load(root / 'resumed/raw/last.pt', weights_only=False)
                self.assertEqual(checkpoint['progress']['next_buffer'], 1)
                actual = training.train_experiment(resumed, 'raw')
                for key, expected in full_weights.items():
                    torch.testing.assert_close(torch.load(actual, weights_only=True)[key], expected, rtol=0, atol=0)
                report = training.evaluate_experiment(config, 'raw')
                self.assertEqual(set(report), {'validation', 'test', 'unseen_test'})
                self.assertLessEqual(report['validation']['false_positive_rate'], .01)
                final = training.finalize(config)
                bundle = load_detector(final)
                frame = pd.DataFrame(x, columns=names).assign(label=999, source_dataset='changed metadata')
                predicted = predict_features(frame, bundle)
                self.assertEqual(list(predicted), ['attack_score', 'label', 'novelty_score', 'is_unknown', 'status'])
                np.testing.assert_array_equal(predicted.label, predicted.attack_score >= bundle['contract']['threshold'])
                np.testing.assert_array_equal(predicted.status[predicted.label == 1], 'attack')
                plain = predict_features(frame[names], load_detector(final))
                np.testing.assert_array_equal(predicted.attack_score, plain.attack_score)
                self.assertFalse(json.loads((root / 'full/selection.json').read_text())['test_used_for_selection'])
                self.assertEqual(training.train_experiment(config, 'raw'), full)
                changed = {**config, 'signature': 'changed'}
                with self.assertRaises(ValueError):
                    training.train_experiment(changed, 'raw')
                terminal = {**config, 'output_dir': str(root / 'terminal')}
                shutil.copytree(root / 'full/raw', root / 'terminal/raw')
                terminal_state = torch.load(root / 'terminal/raw/last.pt', weights_only=False)
                terminal_state['progress'].update(epoch=2, stale=10)
                torch.save(terminal_state, root / 'terminal/raw/last.pt')
                (root / 'terminal/raw/completed.json').unlink()
                with patch.object(data, 'iter_buffers', side_effect=AssertionError('terminal resume retrained')):
                    training.train_experiment(terminal, 'raw')
                mismatched = {**config, 'output_dir': str(root / 'wrong_rows'), 'training_rows': {'R': 9}}
                with self.assertRaisesRegex(ValueError, 'expected 9'):
                    training.train_experiment(mismatched, 'raw')


if __name__ == '__main__':
    unittest.main()
