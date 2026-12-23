"""Optional neural architecture training and exported detector reloads."""
import unittest
import json
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
import torch

from models.neural.inference import build_classifier, build_autoencoder, load_detector, predict_features
from models.neural.architectures import build_neural_classifier, TabularTransformerClassifier
from models.neural import training


class ArchitectureTests(unittest.TestCase):
    def test_residual_model_learns_and_roundtrips_without_changing_default(self):
        torch.manual_seed(42)
        old, default = build_classifier(3, 'mlp'), build_classifier(3)
        self.assertEqual(list(old.state_dict()), list(default.state_dict()))
        model = build_classifier(3, 'residual_mlp').eval()
        x = torch.tensor([[1., 2., 3.], [-1., 0., 1.]])
        before = model(x).detach().clone()
        self.assertEqual(tuple(before.shape), (2, 1))
        model(x).sum().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        optimizer.step()
        self.assertFalse(torch.equal(before, model(x)))
        restored = build_classifier(3, 'residual_mlp').eval()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored(x), model(x))


    def test_residual_training_models_and_export_reload_preserve_logits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'raw').mkdir()
            (root / 'novelty').mkdir()
            names = ['numeric__duration', 'missing__missingindicator_duration']
            model = build_classifier(2, 'residual_mlp').eval()
            torch.save(model.state_dict(), root / 'raw/best.pt')
            torch.save(build_autoencoder(2).state_dict(), root / 'novelty/best.pt')
            joblib.dump({'tiny': True}, root / 'preprocessor.joblib')
            (root / 'preprocessor.json').write_text(json.dumps({'model_features': names}))
            config = dict(output_dir=str(root), model_features=names, signature='tiny',
                          classifier_architecture='residual_mlp',
                          preprocessor_path=str(root / 'preprocessor.joblib'),
                          preprocessor_manifest_path=str(root / 'preprocessor.json'))
            self.assertNotEqual(training._signature(config),
                                training._signature({**config, 'classifier_architecture': 'mlp'}))
            reloaded, _ = training._models(config, 'raw')
            x = torch.tensor([[1., 0.], [2., 1.]])
            torch.testing.assert_close(reloaded(x), model(x))
            training._bundle(config, 'raw', 0., 1., root / 'export')
            detector = load_detector(root / 'export')
            self.assertEqual(detector['contract']['classifier_architecture'], 'residual_mlp')
            result = predict_features(pd.DataFrame(x.numpy(), columns=names), detector)
            np.testing.assert_allclose(result.attack_score, model(x).detach().numpy().ravel())

    def test_tabular_transformer_learns_and_roundtrips(self):
        torch.manual_seed(42)
        model = build_classifier(4, 'transformer').eval()
        x = torch.tensor([[1., 2., float('nan'), 4.], [-1., 0., 1., 2.]])
        before = model(x).detach().clone()
        self.assertEqual(tuple(before.shape), (2, 1))
        self.assertTrue(torch.isfinite(before).all())

        # Train step
        model.train()
        loss = model(x).sum()
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        optimizer.step()

        # State dict reload
        model.eval()
        restored = build_classifier(4, 'transformer').eval()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored(x), model(x))

    def test_new_architectures_export_and_reload(self):
        for arch in ('transformer', 'snn'):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / 'raw').mkdir()
                (root / 'novelty').mkdir()
                names = ['numeric__duration', 'numeric__rate', 'numeric__bytes', 'numeric__packets']
                model = build_classifier(4, arch).eval()
                torch.save(model.state_dict(), root / 'raw/best.pt')
                torch.save(build_autoencoder(4).state_dict(), root / 'novelty/best.pt')
                joblib.dump({'tiny': True}, root / 'preprocessor.joblib')
                (root / 'preprocessor.json').write_text(json.dumps({'model_features': names}))
                config = dict(
                    output_dir=str(root), model_features=names, signature=f'tiny_{arch}',
                    classifier_architecture=arch,
                    preprocessor_path=str(root / 'preprocessor.joblib'),
                    preprocessor_manifest_path=str(root / 'preprocessor.json'),
                )
                reloaded, _ = training._models(config, 'raw')
                x = torch.tensor([[1., 0., 5., 2.], [2., 1., 4., 3.]])
                torch.testing.assert_close(reloaded(x), model(x))

                training._bundle(config, 'raw', 0., 1., root / 'export')
                detector = load_detector(root / 'export')
                self.assertEqual(detector['contract']['classifier_architecture'], arch)
                result = predict_features(pd.DataFrame(x.numpy(), columns=names), detector)
                np.testing.assert_allclose(result.attack_score, model(x).detach().numpy().ravel(), rtol=1e-5, atol=1e-5)

    def test_build_neural_classifier_factory(self):
        for arch in ('residual_mlp', 'transformer', 'snn'):
            net = build_neural_classifier(21, arch)
            self.assertIsInstance(net, torch.nn.Module)
            x = torch.randn(2, 21)
            out = net(x)
            self.assertEqual(out.shape[0], 2)
        with self.assertRaises(ValueError):
            build_neural_classifier(21, 'unsupported_arch')


if __name__ == '__main__':
    unittest.main()
