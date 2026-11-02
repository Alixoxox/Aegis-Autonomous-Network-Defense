"""Selection, frozen-baseline and external-memory comparator checks."""

from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd
import torch

from .. import baseline, combined, data
try:
    from .. import tree_baseline as trees
except ModuleNotFoundError:
    trees = None
from ..inference import build_autoencoder, build_classifier, load_detector, predict_features, predict_flows


class CombinedTests(unittest.TestCase):
    def test_reliable_flow_inference_requires_ton_counter_evidence(self):
        from data.preProcessing.feature_engineering.pipeline import BASE_NUMERIC, StreamingPreprocessor
        row = {name: 1. for name in BASE_NUMERIC}
        row.update(protocol="tcp", fwd_bytes=1000., bwd_bytes=20.,
                   flow_bytes_per_sec=1020., fwd_ip_bytes=60., bwd_ip_bytes=50.,
                   source_dataset=r"Processed_Network_dataset\Network_dataset_1.csv")
        ton = pd.DataFrame([row])
        pipeline = StreamingPreprocessor(log_byte_features=True, counter_reliability=True).fit(ton)
        names = list(pipeline.get_feature_names_out())
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            joblib.dump(pipeline, folder / "preprocessor.joblib")
            detector = {"folder": folder, "contract": dict(feature_profile="reliable_log_bytes",
                                                        model_features=names)}
            with patch("model.neural.inference.predict_features", side_effect=lambda features, _: features):
                measured = predict_flows(ton, detector)
                self.assertEqual(measured.loc[0, "missing__missingindicator_fwd_bytes"], 1.)
                ordinary = ton.drop(columns=["fwd_ip_bytes", "bwd_ip_bytes"])
                with self.assertRaisesRegex(ValueError, "counter evidence"):
                    predict_flows(ordinary, detector)
                incomplete = ton.assign(fwd_ip_bytes=np.nan)
                with self.assertRaisesRegex(ValueError, "counter evidence"):
                    predict_flows(incomplete, detector)
                nullable = ton.assign(fwd_ip_bytes=pd.Series([pd.NA], dtype="Int64"))
                with self.assertRaisesRegex(ValueError, "counter evidence"):
                    predict_flows(nullable, detector)
                with self.assertRaisesRegex(ValueError, "source_dataset"):
                    predict_flows(ordinary.drop(columns=["source_dataset"]), detector)
                other = ordinary.assign(source_dataset="cic-2017/tiny.csv")
                self.assertEqual(len(predict_flows(other, detector)), 1)
                self.assertEqual(len(predict_flows(ton.drop(columns=["source_dataset"]), detector)), 1)
                mixed = pd.concat([ton, other.assign(fwd_ip_bytes=np.nan, bwd_ip_bytes=np.nan)],
                                  ignore_index=True)
                self.assertEqual(len(predict_flows(mixed, detector)), 2)

    def test_selection_prioritizes_macro_f1_with_budget(self):
        metrics = dict(macro_f1=.6, macro_recall=.7, validation_log_loss=.3,
                       validation_fpr=.01, threshold=1.)
        self.assertEqual(combined.choose_backend({"mlp": metrics, "xgboost": {**metrics, "macro_f1": .61,
                                                             "macro_recall": .2}}), "xgboost")
        self.assertEqual(combined.choose_backend({"mlp": metrics, "xgboost": {**metrics, "macro_recall": .71}}),
                         "xgboost")
        self.assertEqual(combined.choose_backend({"mlp": metrics, "xgboost": metrics}), "mlp")
        with self.assertRaisesRegex(ValueError, "FPR budget"):
            combined.choose_backend({"mlp": metrics, "xgboost": {**metrics, "validation_fpr": .02}})

    def test_run_selects_before_any_selected_evaluation(self):
        metrics = dict(macro_f1=.6, macro_recall=.7, validation_log_loss=.3,
                       validation_fpr=.01, threshold=1.)
        with tempfile.TemporaryDirectory() as temporary:
            config = dict(protocol="main", feature_profile="reliable_log_bytes",
                          training_files={"R": "unused"}, output_dir=temporary, signature="tiny")
            calls = []
            fake = types.ModuleType("model.neural.tree_baseline")
            def train_tree(*_args):
                calls.append("tree")
                return Path(temporary) / "tree/best.ubj"
            fake.train_tree = train_tree
            def candidate(_config, backend, *_args):
                calls.append("validation:" + backend)
                return metrics if backend == "mlp" else {**metrics, "macro_f1": .61}
            def selected(_config, *_args):
                calls.append("selected")
                return Path(temporary) / "final_model"
            with patch.dict(sys.modules, {"model.neural.tree_baseline": fake}), \
                    patch.object(combined.training, "train_novelty", side_effect=lambda _: calls.append("novelty")), \
                    patch.object(combined.training, "train_experiment", side_effect=lambda *a: calls.append("mlp")), \
                    patch.object(combined, "_validation", side_effect=candidate), \
                    patch.object(combined, "_evaluate_selected", side_effect=selected):
                combined.run(config)
            self.assertEqual(calls, ["tree", "novelty", "mlp", "validation:mlp",
                                     "validation:xgboost", "selected"])

    def test_bad_validation_candidate_cannot_open_holdouts(self):
        metrics = dict(macro_f1=.6, macro_recall=.7, validation_log_loss=.3,
                       validation_fpr=.01, threshold=1.)
        with tempfile.TemporaryDirectory() as temporary:
            config = dict(output_dir=temporary)
            with patch.object(combined, "_score_split", side_effect=AssertionError("holdout opened")) as score:
                with self.assertRaisesRegex(ValueError, "FPR budget"):
                    combined._evaluate_selected(config, None,
                        {"mlp": metrics, "xgboost": {**metrics, "validation_fpr": .02}}, "tiny")
            score.assert_not_called()

    def test_validation_scores_are_row_aligned_and_reuse_verified_marker(self):
        from .. import data
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parquet = root / "validation.parquet"
            pd.DataFrame({"label": [0, 1]}).to_parquet(parquet)
            names = ["numeric__x", "missing__x"]
            config = dict(model_features=names, evaluation_files={"validation": str(parquet)})
            classifier, novelty = build_classifier(2), build_autoencoder(2)
            x = np.array([[-1., 0.], [1., 0.]], dtype=np.float32)
            y = np.array([0, 1], dtype=np.uint8)
            metadata = pd.DataFrame({"dataset": ["source-a", "source-b"]})
            def evaluation(_config, _split):
                yield x, y, metadata
            destination = root / "validation.npy"
            with patch.object(data, "iter_evaluation", side_effect=evaluation):
                values = combined._score_split(config, classifier, novelty, "validation", destination, "stamp")
            np.testing.assert_array_equal(values["label"], y)
            np.testing.assert_array_equal(values["dataset"], [0, 1])
            del values
            with patch.object(data, "iter_evaluation", side_effect=AssertionError("recomputed")):
                cached = combined._score_split(config, classifier, novelty, "validation", destination, "stamp")
            self.assertEqual(len(cached), 2)
            del cached
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                combined._score_split(config, classifier, novelty, "validation", destination, "other")

    def test_selected_mlp_bundle_reloads_with_five_prediction_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "raw").mkdir()
            (root / "novelty").mkdir()
            names = ["numeric__x", "missing__x"]
            torch.save(build_classifier(2).state_dict(), root / "raw/best.pt")
            torch.save(build_autoencoder(2).state_dict(), root / "novelty/best.pt")
            joblib.dump({"tiny": True}, root / "preprocessor.joblib")
            (root / "preprocessor.json").write_text(json.dumps(dict(
                model_features=names, feature_profile="reliable_log_bytes")), encoding="utf-8")
            config = dict(output_dir=str(root), model_features=names,
                          preprocessor_path=str(root / "preprocessor.joblib"),
                          preprocessor_manifest_path=str(root / "preprocessor.json"))
            exported = combined._export(config, "mlp", None, 0., 1., "tiny-signature", root / "final_model")
            detector = load_detector(exported)
            self.assertEqual(detector["contract"]["classifier_backend"], "mlp")
            features = pd.DataFrame([[0., 0.], [1., 0.]], columns=names)
            result = predict_features(features, detector)
            self.assertEqual(list(result), ["attack_score", "label", "novelty_score", "is_unknown", "status"])
            self.assertTrue(np.isfinite(result.attack_score).all())

    @unittest.skipUnless(importlib.util.find_spec("xgboost"), "xgboost is not installed")
    def test_selected_tree_bundle_reloads_with_five_prediction_fields(self):
        import xgboost as xgb
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "novelty").mkdir()
            names = ["numeric__x", "missing__x"]
            x = np.array([[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]], dtype=np.float32)
            y = np.array([0., 0., 1., 1.], dtype=np.float32)
            booster = xgb.train({"objective": "binary:logistic", "tree_method": "hist",
                                 "nthread": 1, "seed": 42},
                                xgb.DMatrix(x, label=y, feature_names=names), num_boost_round=2)
            tree = root / "best.ubj"
            booster.save_model(tree)
            torch.save(build_autoencoder(2).state_dict(), root / "novelty/best.pt")
            joblib.dump({"tiny": True}, root / "preprocessor.joblib")
            (root / "preprocessor.json").write_text(json.dumps(dict(
                model_features=names, feature_profile="reliable_log_bytes")), encoding="utf-8")
            config = dict(output_dir=str(root), model_features=names,
                          preprocessor_path=str(root / "preprocessor.joblib"),
                          preprocessor_manifest_path=str(root / "preprocessor.json"))
            exported = combined._export(config, "xgboost", tree, 0., 1., "tiny-signature", root / "final_model")
            detector = load_detector(exported)
            self.assertEqual(detector["contract"]["classifier_backend"], "xgboost")
            result = predict_features(pd.DataFrame(x, columns=names), detector)
            self.assertEqual(list(result), ["attack_score", "label", "novelty_score", "is_unknown", "status"])
            np.testing.assert_allclose(result.attack_score.to_numpy(),
                booster.inplace_predict(x, predict_type="margin"), rtol=0, atol=0)

    def test_tiny_selected_evaluation_exports_without_scoring_loser_on_holdouts(self):
        from .. import data
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "raw").mkdir()
            (root / "novelty").mkdir()
            names = ["numeric__x", "missing__x"]
            x = np.array([[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]], dtype=np.float32)
            y = np.array([0, 0, 1, 1], dtype=np.uint8)
            parquet = root / "tiny.parquet"
            pd.DataFrame({"label": y}).to_parquet(parquet)
            torch.save(build_classifier(2).state_dict(), root / "raw/best.pt")
            torch.save(build_autoencoder(2).state_dict(), root / "novelty/best.pt")
            joblib.dump({"tiny": True}, root / "preprocessor.joblib")
            (root / "preprocessor.json").write_text(json.dumps(dict(
                model_features=names, feature_profile="reliable_log_bytes")), encoding="utf-8")
            metadata = pd.DataFrame({"source_dataset": ["cic-2017/tiny.csv"] * 4,
                                     "attack_family": ["benign", "benign", "test", "test"],
                                     "attack_category": ["benign", "benign", "test", "test"],
                                     "dataset": ["CIC-IDS2017"] * 4})
            def evaluate(_config, _split):
                yield x, y, metadata
            config = dict(output_dir=str(root), model_features=names,
                          evaluation_files={split: str(parquet) for split in combined.SPLITS},
                          preprocessor_path=str(root / "preprocessor.joblib"),
                          preprocessor_manifest_path=str(root / "preprocessor.json"))
            with patch.object(data, "iter_evaluation", side_effect=evaluate):
                mlp = combined._validation(config, "mlp", None, "tiny")
                tree_loser = dict(macro_f1=0., macro_recall=0., validation_log_loss=100.,
                                  validation_fpr=0., threshold=100.)
                final = combined._evaluate_selected(config, None,
                                                    {"mlp": mlp, "xgboost": tree_loser}, "tiny")
            selection = json.loads((root / "selection.json").read_text())
            self.assertEqual(selection["classifier_backend"], "mlp")
            self.assertFalse(selection["test_used_for_selection"])
            self.assertTrue((root / "selected/test_metrics.json").exists())
            self.assertTrue((root / "selected/unseen_test_breakdown.csv").exists())
            self.assertEqual(load_detector(final)["contract"]["classifier_backend"], "mlp")

    def test_score_candidate_refuses_the_selected_backend(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "selection.json").write_text(json.dumps({"classifier_backend": "mlp"}),
                                                encoding="utf-8")
            config = dict(protocol="main", feature_profile="reliable_log_bytes",
                          output_dir=str(root))
            with self.assertRaisesRegex(ValueError, "selected backend"):
                combined.score_candidate(config, "mlp")

    def test_score_candidate_requires_validated_scores(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "selection.json").write_text(json.dumps({"classifier_backend": "xgboost"}),
                                                encoding="utf-8")
            config = dict(protocol="main", feature_profile="reliable_log_bytes",
                          output_dir=str(root))
            with self.assertRaisesRegex(ValueError, "no validated scores"):
                combined.score_candidate(config, "mlp")

    def test_score_candidate_reports_holdouts_without_changing_selection(self):
        from .. import data
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "raw").mkdir()
            (root / "novelty").mkdir()
            names = ["numeric__x", "missing__x"]
            torch.save(build_classifier(2).state_dict(), root / "raw/best.pt")
            torch.save(build_autoencoder(2).state_dict(), root / "novelty/best.pt")
            candidate = root / "candidates/mlp"
            candidate.mkdir(parents=True)
            x = np.array([[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]], dtype=np.float32)
            y = np.array([0, 0, 1, 1], dtype=np.uint8)
            validation = np.zeros(4, dtype=[("label", "u1"), ("score", "<f8"),
                                            ("error", "<f8"), ("dataset", "<u2")])
            validation["label"] = y
            validation["score"] = [-2., -1., 1., 2.]
            validation["error"] = [3., 2., 1., 0.]
            np.save(candidate / "validation.npy", validation)
            model_hash = combined.training._hash(root / "raw/best.pt")
            ae_hash = combined.training._hash(root / "novelty/best.pt")
            signature = f"tiny:mlp:{model_hash}:{ae_hash}"
            metrics = combined.training.validation_statistics(
                validation["label"], validation["score"], validation["dataset"])
            (candidate / "validation.json").write_text(json.dumps(dict(
                signature=signature, sha256=combined.training._hash(candidate / "validation.npy"),
                rows=4, split="validation")), encoding="utf-8")
            (candidate / "validation_metrics.json").write_text(
                json.dumps(dict(signature=signature, **metrics)), encoding="utf-8")
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps({"classifier_backend": "xgboost",
                                                  "signature": "tiny"}), encoding="utf-8")
            parquet = root / "tiny.parquet"
            pd.DataFrame({"label": y}).to_parquet(parquet)
            metadata = pd.DataFrame({"source_dataset": ["cic-2017/tiny.csv"] * 4,
                                     "attack_family": ["benign", "benign", "test", "test"],
                                     "attack_category": ["benign", "benign", "test", "test"],
                                     "dataset": ["CIC-IDS2017"] * 4})
            def evaluate(_config, _split):
                yield x, y, metadata
            config = dict(protocol="main", feature_profile="reliable_log_bytes",
                          output_dir=str(root), signature="tiny", model_features=names,
                          evaluation_files={split: str(parquet) for split in combined.SPLITS})
            with patch.object(data, "iter_evaluation", side_effect=evaluate):
                folder = combined.score_candidate(config, "mlp")
            self.assertEqual(json.loads(selection_path.read_text())["classifier_backend"], "xgboost")
            self.assertFalse((root / "selected").exists())
            self.assertTrue((folder / "test_metrics.json").exists())
            self.assertTrue((folder / "unseen_test_metrics.json").exists())
            self.assertTrue((folder / "unseen_test_breakdown.csv").exists())
            self.assertTrue((folder / "COMPARISON.md").exists())


class BaselineTests(unittest.TestCase):
    def _fixture(self, root):
        features = root / 'legacy_features'
        features.mkdir()
        artifact = features / 'preprocessor.joblib'
        artifact.write_bytes(b'legacy preprocessing')
        manifest = features / 'preprocessor.json'
        manifest.write_text(json.dumps({'model_features': ['numeric__x']}))
        for split in ('validation', 'test', 'unseen_test'):
            pd.DataFrame({'numeric__x': [-1., 1.], 'label': [0, 1]}).to_parquet(features / f'{split}.parquet')
        model = root / 'frozen.joblib'
        model.write_bytes(b'frozen model')
        detector = dict(classifier='frozen classifier', model_features=['numeric__x'],
                        preprocessor_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                        preprocessor_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
        config = dict(protocol='main', output_dir=str(root / 'candidate'), signature='candidate',
                      model_features=['numeric__new_profile'],
                      evaluation_files={s: str(root / 'logged' / f'{s}.parquet')
                                        for s in ('validation', 'test', 'unseen_test')})
        return features, model, detector, config

    def test_logged_candidate_uses_only_original_inputs_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            features, model, detector, config = self._fixture(Path(directory))
            with patch.object(baseline, 'FEATURES', features), \
                    patch.object(baseline, 'BASE_MODEL', model), \
                    patch.object(baseline, 'load_detector', return_value=detector), \
                    patch.object(baseline, 'collect_scores', return_value=(np.array([0, 1]), np.array([-1., 1.]))) as collect, \
                    patch.object(baseline, 'evaluate_file', return_value=({'rows': 2}, pd.DataFrame())) as evaluate:
                expected = baseline.compare_logistic(config)
                self.assertEqual(collect.call_args.args[1], features / 'validation.parquet')
                for call, split in zip(evaluate.call_args_list, ('validation', 'test', 'unseen_test')):
                    self.assertEqual(call.args[1], features / f'{split}.parquet')
                    self.assertEqual(call.args[2], ['numeric__x'])
                self.assertEqual(baseline.compare_logistic({**config, 'signature': 'other candidate'}), expected)
                self.assertEqual(evaluate.call_count, 3)
                pd.DataFrame({'numeric__x': [-2., 2.], 'label': [0, 1]}).to_parquet(features / 'test.parquet')
                with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
                    baseline.compare_logistic(config)
                self.assertEqual(evaluate.call_count, 3)

    def test_mismatched_original_preprocessor_is_rejected_before_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            features, model, detector, config = self._fixture(Path(directory))
            (features / 'preprocessor.joblib').write_bytes(b'changed preprocessing')
            with patch.object(baseline, 'FEATURES', features), \
                    patch.object(baseline, 'BASE_MODEL', model), \
                    patch.object(baseline, 'load_detector', return_value=detector), \
                    patch.object(baseline, 'collect_scores') as collect:
                with self.assertRaisesRegex(ValueError, 'preprocessor'):
                    baseline.compare_logistic(config)
                collect.assert_not_called()

    def test_mismatched_original_manifest_is_rejected_before_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            features, model, detector, config = self._fixture(Path(directory))
            (features / 'preprocessor.json').write_text(json.dumps({'model_features': ['numeric__logged_x']}))
            with patch.object(baseline, 'FEATURES', features), \
                    patch.object(baseline, 'BASE_MODEL', model), \
                    patch.object(baseline, 'load_detector', return_value=detector), \
                    patch.object(baseline, 'collect_scores') as collect:
                with self.assertRaisesRegex(ValueError, 'preprocessor'):
                    baseline.compare_logistic(config)
                collect.assert_not_called()


@unittest.skipIf(trees is None, "xgboost is not installed")
class TreeTests(unittest.TestCase):
    def _fixture(self, directory):
        root = Path(directory)
        names = ['numeric__x', 'missing__x']
        x = np.column_stack([np.r_[np.linspace(-2., -.2, 32), np.linspace(.2, 2., 32)], np.zeros(64)])
        labels = np.r_[np.zeros(32, dtype=np.uint8), np.ones(32, dtype=np.uint8)]
        frame = pd.DataFrame(x, columns=names).assign(label=labels, source_dataset='cic-2017/tiny.csv',
                    attack_family=np.where(labels == 0, 'benign', 'test'),
                    attack_category=np.where(labels == 0, 'benign', 'cic:test'))
        file = root / 'real.parquet'
        frame.to_parquet(file, row_group_size=16)
        (root / 'preprocessor.joblib').write_bytes(b'fixture artifact')
        (root / 'preprocessor.json').write_text(json.dumps({'model_features': names}))
        counts = Counter({('CIC-IDS2017', 0, 'benign'): 32, ('CIC-IDS2017', 1, 'test'): 32})
        weights, benign, _ = data.training_weights(counts)
        config = dict(protocol='main', signature='tiny-tree', feature_profile='log_bytes', model_features=names,
                      training_files={'R': str(file)}, evaluation_files={'validation': str(file)},
                      training_rows={'R': 64}, real_group_weights=weights, benign_source_weights=benign,
                      preprocessor_path=str(root / 'preprocessor.joblib'),
                      preprocessor_manifest_path=str(root / 'preprocessor.json'),
                      tree_settings=dict(max_rounds=3, threads=1, start_available_gib=0, start_disk_gib=0,
                                         min_available_gib=0, min_disk_gib=0))
        return config, x

    def test_margin_dtype_preserves_strict_threshold_ties(self):
        model = Mock(feature_names=['numeric__x'])
        model.inplace_predict.return_value = np.array([.1, .1, .1, .2], dtype=np.float32)
        scores = trees.score_tree(model, np.zeros((4, 1)), ['numeric__x'])
        result = trees.summarize_validation(scores, np.array([0, 0, 0, 1]), np.zeros(4, dtype=np.uint8))
        self.assertEqual(scores.dtype, np.float64)
        self.assertEqual(result['validation_fpr'], 0.)
        self.assertEqual(result['macro_recall'], 1.)
        self.assertTrue((scores[:3] < result['threshold']).all())

    def test_iterator_resets_weights_and_rejects_missing_rows(self):
        resources = Mock()
        def batches():
            yield np.array([[1.], [2.]]), np.array([0, 1]), np.array([.5, 2.])
        with tempfile.TemporaryDirectory() as directory:
            iterator = trees._Iterator(batches, ['numeric__x'], 2, Path(directory) / 'cache', resources)
            for _ in range(2):
                iterator.reset()
                delivered = []
                self.assertTrue(iterator.next(lambda **values: delivered.append(values)))
                self.assertFalse(iterator.next(lambda **values: None))
                np.testing.assert_array_equal(delivered[0]['weight'], [.5, 2.])
                self.assertEqual(iterator.rows, 2)
            broken = trees._Iterator(batches, ['numeric__x'], 3, Path(directory) / 'broken', resources)
            broken.reset()
            broken.next(lambda **values: None)
            with self.assertRaisesRegex(ValueError, 'expected 3'):
                broken.next(lambda **values: None)

    def test_real_external_memory_fit_round_resume_and_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            config, x = self._fixture(directory)
            root = Path(directory)
            full = trees.train_tree(config, root / 'full')
            expected = trees.score_tree(trees.load_tree(full), x, config['model_features'])
            checkpoint = trees._commit_round
            def interrupted(output, model, state):
                checkpoint(output, model, state)
                if state['completed_rounds'] == 2:
                    raise KeyboardInterrupt('simulated power loss after a committed tree round')
            with patch.object(trees, '_commit_round', interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    trees.train_tree(config, root / 'resumed')
            state = json.loads((root / 'resumed/resume.json').read_text())
            self.assertEqual(state['completed_rounds'], 2)
            resumed = trees.train_tree(config, root / 'resumed')
            np.testing.assert_array_equal(expected, trees.score_tree(trees.load_tree(resumed), x, config['model_features']))
            completed = json.loads((root / 'resumed/completed.json').read_text())
            self.assertEqual(completed['training_rows'], 64)
            self.assertEqual(completed['completed_rounds'], 3)
            self.assertFalse(completed['test_used_for_selection'])
            self.assertLessEqual(completed['best_validation']['validation_fpr'], .01)
            pilot = json.loads((root / 'resumed/pilot.json').read_text())
            self.assertEqual((pilot['training_rows'], pilot['validation_rows'], pilot['rounds']), (64, 64, 2))
            with patch.object(trees, '_training_batches', side_effect=AssertionError('completed run retrained')):
                self.assertEqual(trees.train_tree(config, root / 'resumed'), resumed)
            with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
                trees.train_tree({**config, 'signature': 'changed-input'}, root / 'resumed')

    def test_resource_failure_never_silently_caps_the_data(self):
        with tempfile.TemporaryDirectory() as directory:
            config, _ = self._fixture(directory)
            with patch.object(trees._Resources, 'check', side_effect=MemoryError('resource gate')), \
                    patch.object(trees, '_training_batches') as stream:
                with self.assertRaisesRegex(MemoryError, 'resource gate'):
                    trees.train_tree(config, Path(directory) / 'out')
                stream.assert_not_called()


if __name__ == "__main__":
    unittest.main()
