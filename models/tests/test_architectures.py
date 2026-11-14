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


if __name__ == '__main__':
    unittest.main()
