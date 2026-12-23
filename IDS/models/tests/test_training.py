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

from models.neural import raw_only, training
from models.neural.inference import load_detector, predict_features, prepare_values


class TrainingTests(unittest.TestCase):
    def test_per_source_validation_caps_small_sources_without_changing_default(self):
        labels = np.array([0] * 10 + [1, 1, 1])
        scores = np.array([0.] * 9 + [9., 5., 10., 11.])
        sources = np.array([0] * 9 + [1, 0, 1, 2])
        pooled = training.validation_statistics(labels, scores, sources, .1)
        self.assertEqual(pooled['threshold'], np.nextafter(0., np.inf))
        guarded = training.validation_statistics(labels, scores, sources, .1, per_source_fpr=True)
        self.assertEqual(guarded['threshold'], np.nextafter(9., np.inf))
        for source in (0, 1):
            benign = (labels == 0) & (sources == source)
            self.assertLessEqual(np.mean(scores[benign] >= guarded['threshold']), .1)
        self.assertAlmostEqual(guarded['macro_recall'], 2 / 3)

    def test_score_can_group_captures_and_validation_uses_source_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / 'validation.parquet'
            frame = pd.DataFrame({'numeric__x': [0.] * 9 + [9., 5., 10.],
                                  'label': [0] * 10 + [1, 1],
                                  'source_dataset': ['HIKARI2022/a.csv'] * 9 + ['HIKARI2022/b.csv'] * 3,
                                  'attack_family': ['benign'] * 10 + ['test', 'test'],
                                  'attack_category': ['benign'] * 10 + ['test', 'test'],
                                  'dataset': ['HIKARI-2022'] * 12})
            frame.to_parquet(path)
            config = dict(model_features=['numeric__x'], evaluation_files={'validation': str(path)},
                          evaluation_group='source', per_source_fpr=True,
                          training_settings={'max_fpr': .1})
            classifier = torch.nn.Identity()
            values, groups = training._score(config, classifier, None, 'validation', root / 'scores.npy')
            ids = np.unique(values['dataset'])
            del values
            self.assertEqual(set(groups), {'HIKARI2022/a.csv', 'HIKARI2022/b.csv'})
            self.assertEqual(len(ids), 2)
            result = training._validation(config, classifier, root)
            self.assertEqual(result['threshold'], np.nextafter(9., np.inf))
            self.assertAlmostEqual(result['macro_recall'], .5)
            self.assertAlmostEqual(result['macro_family_recall'], .5)
            config.pop('evaluation_group')
            config.pop('per_source_fpr')
            legacy, groups = training._score(config, classifier, None, 'validation', root / 'legacy.npy')
            del legacy
            self.assertEqual(groups, {'HIKARI-2022': 0})

    def test_log_profile_refuses_supplement_experiments(self):
        config = dict(feature_profile='log_bytes')
        with self.assertRaisesRegex(ValueError, 'raw experiment only'):
            training.train_experiment(config, 'raw+scapy')
        with self.assertRaisesRegex(ValueError, 'raw experiment only'):
            training.evaluate_experiment(config, 'raw+aug')

    def test_novelty_has_its_own_stopping_tolerance(self):
        from models.neural import data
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
        from models.neural import data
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
        from models.neural import data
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


class ExternalEvaluationTests(unittest.TestCase):
    def _fixture(self, root):
        external = root / 'pdmfc.parquet'
        pd.DataFrame({'numeric__x': [0., 1.], 'label': [0, 1],
                      'source_dataset': ['PDMFC/benign.csv', 'PDMFC/attack.csv'],
                      'attack_family': ['benign', 'dos'],
                      'attack_category': ['benign', 'pdmfc:dos']}).to_parquet(external)
        config = dict(output_dir=str(root), signature='external-fixture',
                      model_features=['numeric__x'], external_test_file=str(external),
                      training_files={'R': str(root / 'train.parquet')}, evaluation_files={})
        signature = training._signature(config)
        for name, model in [('raw', training.build_classifier(1)), ('novelty', training.build_autoencoder(1))]:
            for parameter in model.parameters():
                parameter.data.zero_()
            training._save(root / name / 'best.pt', model.state_dict())
            training._json(root / name / 'completed.json', dict(signature=signature,
                           best_sha256=training._hash(root / name / 'best.pt'),
                           best_validation={'threshold': .5}))
        training._json(root / 'raw/calibration.json', dict(signature=signature, threshold=.5, novelty_threshold=.25))
        training._json(root / 'selection.json', dict(signature=signature, experiment='raw', test_used_for_selection=False))
        return config

    def test_export_contract_preserves_label_split_and_validation_policies(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = self._fixture(root)
            config.update(label_policy_version='original_unverified',
                          split_provenance={'method': 'whole_capture', 'manifest_sha256': 'fixture'},
                          per_source_fpr=True, evaluation_group='source')
            joblib.dump({'fixture': True}, root / 'preprocessor.joblib')
            training._json(root / 'preprocessor.json', {'model_features': ['numeric__x']})
            config.update(preprocessor_path=str(root / 'preprocessor.joblib'),
                          preprocessor_manifest_path=str(root / 'preprocessor.json'))
            training._bundle(config, 'raw', .5, .25, root / 'final_model')
            contract = json.loads((root / 'final_model/contract.json').read_text())
            self.assertEqual(contract['label_policy_version'], 'original_unverified')
            self.assertEqual(contract['split_provenance'], {'method': 'whole_capture', 'manifest_sha256': 'fixture'})
            self.assertTrue(contract['per_source_fpr'])
            self.assertEqual(contract['evaluation_group'], 'source')

    def test_external_evaluation_uses_frozen_thresholds_and_reuses_matching_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = self._fixture(root)
            selection_hash = training._hash(root / 'selection.json')
            with patch.object(training, 'select_threshold', side_effect=AssertionError('external calibration')):
                result = training.evaluate_external(config)
                repeated = training.evaluate_external(config)
            self.assertEqual(result, repeated)
            self.assertEqual(result['rows'], 2)
            self.assertEqual(result['threshold'], .5)
            self.assertEqual(result['novelty_threshold'], .25)
            self.assertEqual(result['recall'], 0.)
            self.assertEqual(result['attack_unknown_rate'], 1.)
            self.assertFalse(result['test_used_for_selection'])
            self.assertIn('controlled', result['interpretation'].lower())
            self.assertEqual(training._hash(root / 'selection.json'), selection_hash)
            self.assertEqual(config['evaluation_files'], {})
            breakdown = pd.read_csv(root / 'raw/external_test_breakdown.csv')
            self.assertIn('PDMFC/attack.csv', set(breakdown['value']))
            frame = pd.read_parquet(config['external_test_file'])
            frame.loc[1, 'numeric__x'] = 2.
            frame.to_parquet(config['external_test_file'])
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                training.evaluate_external(config)

    def test_external_evaluation_requires_final_selection_and_frozen_artifacts(self):
        for broken in ('selection', 'classifier', 'novelty', 'calibration', 'threshold'):
            with self.subTest(broken=broken), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = self._fixture(root)
                if broken == 'selection':
                    (root / 'selection.json').unlink()
                elif broken in ('classifier', 'novelty'):
                    path = root / ('raw' if broken == 'classifier' else 'novelty') / 'best.pt'
                    with path.open('ab') as stream:
                        stream.write(b'changed')
                else:
                    path = root / 'raw/calibration.json'
                    saved = json.loads(path.read_text())
                    saved['signature' if broken == 'calibration' else 'threshold'] = 'changed'
                    training._json(path, saved)
                with self.assertRaises(ValueError):
                    training.evaluate_external(config)
                self.assertFalse((root / 'raw/external_test_metrics.json').exists())

    def test_external_evaluation_rejects_training_overlap_non_pdmfc_and_invalid_labels(self):
        for broken in ('training_overlap', 'source', 'label'):
            with self.subTest(broken=broken), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = self._fixture(root)
                if broken == 'training_overlap':
                    config['training_files']['R'] = config['external_test_file']
                else:
                    frame = pd.read_parquet(config['external_test_file'])
                    frame.loc[1, 'source_dataset' if broken == 'source' else 'label'] = (
                        'HIKARI2022/attack.csv' if broken == 'source' else 2)
                    frame.to_parquet(config['external_test_file'])
                with self.assertRaisesRegex(ValueError, 'training|PDMFC|binary'):
                    training.evaluate_external(config)
                self.assertFalse((root / 'raw/external_test_metrics.json').exists())


class HandoffTests(unittest.TestCase):
    def test_saved_pid_reuse_is_stale_but_active_and_explicit_pids_are_guarded(self):
        cases = [(False, 'some_other_module', None),
                 (False, 'model.neural.training', RuntimeError),
                 (True, 'some_other_module', ValueError)]
        for explicit, module, error in cases:
            with self.subTest(explicit=explicit, module=module), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                (output / 'run_status.json').write_text(json.dumps({'pid': 999}))
                process = Mock(pid=999)
                process.cmdline.return_value = ['python', '-m', module]
                argv = ['raw_only', '--output', directory]
                if explicit:
                    argv += ['--follow-pid', '999']
                with patch('sys.argv', argv), \
                        patch.object(raw_only, 'prepare', return_value={'output_dir': directory}), \
                        patch.object(raw_only.psutil, 'Process', return_value=process), \
                        patch.object(raw_only.training, '_signature', return_value='pid-test'), \
                        patch.object(raw_only.training, 'train_novelty'), \
                        patch.object(raw_only.training, 'train_experiment'), \
                        patch.object(raw_only, 'finalize_raw', return_value=output / 'final_model'):
                    if error:
                        with self.assertRaises(error):
                            raw_only.main()
                        self.assertFalse((output / 'execution_control.json').exists())
                    else:
                        raw_only.main()
                        self.assertEqual(json.loads((output / 'execution_control.json').read_text())['phase'],
                                         'raw_only')
                process.terminate.assert_not_called()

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
