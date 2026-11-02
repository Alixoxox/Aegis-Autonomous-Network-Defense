"""Training, checkpointing and raw-only handoff checks."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd
import torch

from .. import raw_only, training
from ..inference import load_detector, predict_features, prepare_values


class TrainingTests(unittest.TestCase):
    def test_log_profile_refuses_supplement_experiments(self):
        config = dict(feature_profile='log_bytes')
        with self.assertRaisesRegex(ValueError, 'raw experiment only'):
            training.train_experiment(config, 'raw+scapy')
        with self.assertRaisesRegex(ValueError, 'raw experiment only'):
            training.evaluate_experiment(config, 'raw+aug')

    def test_novelty_has_its_own_stopping_tolerance(self):
        from .. import data
        losses = [.0055675409, .0020632457, .0012575516, .0013734142,
                  .0008220800, .0009725087, .0007802936, .0005933009,
                  .0004596163, .0015347778, .0003415472, .0002747171,
                  .0002794660, .0002253637, .0002474880, .0001986784,
                  .0230057420, .0002460425, .0002809252, .0002006614,
                  .0001430965, .0001332355, .0001359366, .0001894497]
        def buffers(config, experiment, epoch, start_buffer=0, benign_only=False):
            if not start_buffer:
                yield 0, np.zeros((2, 1), dtype=np.float32), np.zeros(2), np.ones(2)
        with tempfile.TemporaryDirectory() as temporary:
            config = dict(output_dir=temporary, signature='stopping',
                          model_features=['numeric__x'], real_benign_rows=2,
                          training_settings=dict(novelty_epochs=24, threads=1))
            self.assertEqual(training._settings(config)['novelty_min_delta'], 1e-6)
            self.assertEqual(training._settings(config)['min_delta'], 1e-4)
            with patch.object(data, 'iter_buffers', buffers), \
                    patch.object(training, '_novelty_validation', side_effect=losses):
                training.train_novelty(config)
            done = json.loads((Path(temporary) / 'novelty/completed.json').read_text())
            self.assertEqual(done['best_epoch'], 22)
            self.assertEqual(done['stale'], 2)
            self.assertEqual(done['epoch'], 25)
            legacy = {**config, 'output_dir': str(Path(temporary) / 'legacy'),
                      'training_settings': {**config['training_settings'], 'novelty_min_delta': 1e-4}}
            with patch.object(data, 'iter_buffers', buffers), \
                    patch.object(training, '_novelty_validation', side_effect=losses):
                training.train_novelty(legacy)
            old = json.loads((Path(legacy['output_dir']) / 'novelty/completed.json').read_text())
            self.assertEqual(old['stale'], 10)
            self.assertEqual(old['best_epoch'], 22)

    def test_classifier_patience_keeps_its_original_tolerance(self):
        from .. import data
        def buffers(config, experiment, epoch, start_buffer=0, benign_only=False):
            yield 0, np.zeros((2, 1), dtype=np.float32), np.array([0, 1]), np.ones(2)
        validations = [dict(macro_recall=score, validation_log_loss=1., threshold=0.)
                       for score in (.5, .50005, .50005)]
        with tempfile.TemporaryDirectory() as temporary:
            config = dict(output_dir=temporary, signature='classifier-stopping',
                          model_features=['numeric__x'], training_rows={'R': 2},
                          training_settings=dict(max_epochs=10, patience=2, threads=1))
            with patch.object(data, 'iter_buffers', buffers), \
                    patch.object(training, '_validation', side_effect=validations):
                training.train_experiment(config)
            done = json.loads((Path(temporary) / 'raw/completed.json').read_text())
            self.assertEqual(done['epoch'], 4)
            self.assertEqual(done['stale'], 2)
            self.assertEqual(done['best_epoch'], 2)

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
        from .. import data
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
                full_novelty = torch.load(root / 'full/novelty/best.pt', weights_only=True)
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
                resumed_novelty = {**config, 'output_dir': str(root / 'resumed_novelty')}
                with patch.object(data, 'iter_buffers', interrupted):
                    with self.assertRaises(KeyboardInterrupt):
                        training.train_novelty(resumed_novelty)
                novelty_checkpoint = torch.load(root / 'resumed_novelty/novelty/last.pt', weights_only=False)
                self.assertEqual(novelty_checkpoint['progress']['next_buffer'], 1)
                actual_novelty = training.train_novelty(resumed_novelty)
                for key, expected in full_novelty.items():
                    torch.testing.assert_close(torch.load(actual_novelty, weights_only=True)[key], expected,
                                               rtol=0, atol=0)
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
                self.assertEqual(bundle['contract']['feature_profile'], 'legacy')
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


class HandoffTests(unittest.TestCase):
    def test_log_profile_launcher_uses_a_fresh_raw_only_output(self):
        with tempfile.TemporaryDirectory() as directory:
            config = dict(output_dir=directory, feature_profile='log_bytes')
            with patch('sys.argv', ['raw_only', '--feature-profile', 'log_bytes']), \
                    patch.object(raw_only, 'prepare', return_value=config) as prepare, \
                    patch.object(raw_only.training, '_signature', return_value='repair'), \
                    patch.object(raw_only.training, 'train_novelty') as novelty, \
                    patch.object(raw_only.training, 'train_experiment') as classifier, \
                    patch.object(raw_only, 'finalize_raw', return_value=Path(directory) / 'final_model'):
                raw_only.main()
            prepare.assert_called_once_with(Path(raw_only.__file__).parent / 'output/repair_log_bytes',
                                            'main', feature_profile='log_bytes')
            novelty.assert_called_once_with(config)
            classifier.assert_called_once_with(config, 'raw')

    def test_wait_never_stops_incomplete_training(self):
        with tempfile.TemporaryDirectory() as directory:
            process = Mock()
            process.is_running.side_effect = [True, False]
            with patch.object(raw_only.training, '_signature', return_value='expected'), \
                    patch.object(raw_only.time, 'sleep') as sleep:
                raw_only.wait_for_raw({'output_dir': directory}, process)
            process.terminate.assert_not_called()
            sleep.assert_called_once()

    def test_matching_completion_retires_queue_only_after_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / 'raw'
            raw.mkdir()
            (raw / 'completed.json').write_text(json.dumps(dict(signature='expected', best_sha256='checkpoint')))
            process = Mock()
            with patch.object(raw_only.training, '_signature', return_value='expected'), \
                    patch.object(raw_only.training, '_hash', return_value='checkpoint'):
                raw_only.wait_for_raw({'output_dir': directory}, process)
            process.terminate.assert_called_once()
            process.wait.assert_called_once_with(timeout=30)

    def test_fingerprint_mismatch_never_stops_process(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / 'raw'
            raw.mkdir()
            (raw / 'completed.json').write_text(json.dumps(dict(signature='wrong', best_sha256='checkpoint')))
            process = Mock()
            with patch.object(raw_only.training, '_signature', return_value='expected'):
                with self.assertRaises(ValueError):
                    raw_only.wait_for_raw({'output_dir': directory}, process)
            process.terminate.assert_not_called()

    def test_unrelated_process_rejected(self):
        process = Mock()
        process.cmdline.return_value = ['python', '-m', 'some_other_module']
        with patch.object(raw_only.psutil, 'Process', return_value=process):
            with self.assertRaises(ValueError):
                raw_only._trainer(999)
        process.terminate.assert_not_called()

    def test_raw_export_selects_only_raw_and_never_fits_other_experiments(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / 'raw'
            raw.mkdir()
            (raw / 'calibration.json').write_text(json.dumps(dict(threshold=2., novelty_threshold=3.)))
            config = dict(output_dir=directory, protocol='main')
            reports = {s: dict(experiment='raw', split=s, rows=4)
                       for s in ('validation', 'test', 'unseen_test')}
            with patch.object(raw_only.training, 'evaluate_experiment', return_value=reports) as evaluate, \
                    patch.object(raw_only.training, '_bundle') as bundle, \
                    patch.object(raw_only.training, '_signature', return_value='expected'), \
                    patch('model.neural.inference.load_detector'), \
                    patch('model.neural.baseline.compare_logistic', return_value={}), \
                    patch.object(raw_only.training, 'train_experiment') as fit:
                final = raw_only.finalize_raw(config)
            evaluate.assert_called_once_with(config, 'raw')
            fit.assert_not_called()
            self.assertEqual(bundle.call_args.args[1], 'raw')
            self.assertEqual(final, Path(directory) / 'final_model')
            selection = json.loads((Path(directory) / 'selection.json').read_text())
            self.assertEqual(selection['requested_experiments'], ['raw'])
            self.assertFalse(selection['test_used_for_selection'])
            self.assertFalse(selection['include_holdouts'])


if __name__ == "__main__":
    unittest.main()
