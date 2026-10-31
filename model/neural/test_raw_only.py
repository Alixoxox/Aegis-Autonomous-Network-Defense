"""Handoff safety: raw training must finish before the old queue is stopped."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from . import raw_only


class HandoffTests(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
