"""Unit tests for decoupled PyTorch MLP classifier and Benign Autoencoder."""

import unittest
import numpy as np
import torch

from models.neural.architectures.feedforward import (
    MLPClassifier,
    ResidualMLPClassifier,
    build_mlp,
    score_mlp,
    load_mlp_model,
)
from models.neural.architectures.anomaly import (
    BenignAutoencoder,
    build_autoencoder,
    compute_reconstruction_error,
    load_autoencoder_model,
)


class TestDecoupledNeuralModules(unittest.TestCase):
    def test_mlp_classifier_forward(self):
        n_features = 21
        batch_size = 16
        model = MLPClassifier(n_features)
        x = torch.randn(batch_size, n_features)
        out = model(x)
        self.assertEqual(out.shape, (batch_size, 1))
        self.assertTrue(torch.isfinite(out).all())

    def test_residual_mlp_forward(self):
        n_features = 21
        batch_size = 16
        model = ResidualMLPClassifier(n_features)
        x = torch.randn(batch_size, n_features)
        out = model(x)
        self.assertEqual(out.shape, (batch_size, 1))
        self.assertTrue(torch.isfinite(out).all())

    def test_build_mlp_factory(self):
        m1 = build_mlp(15, 'mlp')
        self.assertIsInstance(m1, MLPClassifier)
        m2 = build_mlp(15, 'residual_mlp')
        self.assertIsInstance(m2, ResidualMLPClassifier)
        with self.assertRaises(ValueError):
            build_mlp(15, 'unsupported_arch')

    def test_score_mlp_numpy(self):
        n_features = 21
        model = build_mlp(n_features, 'mlp')
        features = np.random.randn(50, n_features).astype(np.float32)
        # Test with NaNs to verify nan_to_num handling
        features[0, 0] = np.nan
        scores = score_mlp(model, features, batch_size=16)
        self.assertEqual(len(scores), 50)
        self.assertTrue(np.isfinite(scores).all())

    def test_autoencoder_forward(self):
        n_features = 21
        batch_size = 16
        ae = BenignAutoencoder(n_features, bottleneck_dim=16, hidden_dim=64)
        x = torch.randn(batch_size, n_features)
        reconstructed = ae(x)
        self.assertEqual(reconstructed.shape, (batch_size, n_features))
        self.assertTrue(torch.isfinite(reconstructed).all())

    def test_compute_reconstruction_error(self):
        n_features = 21
        ae = build_autoencoder(n_features)
        features = np.random.randn(30, n_features).astype(np.float32)
        errors = compute_reconstruction_error(ae, features, batch_size=10)
        self.assertEqual(len(errors), 30)
        self.assertTrue((errors >= 0.0).all())
        self.assertTrue(np.isfinite(errors).all())

    def test_cross_loading_flat_sequential_mlp(self):
        import tempfile
        from pathlib import Path
        from models.neural.pipeline.core.inference import build_classifier as build_core_classifier

        n_features = 15
        core_model = build_core_classifier(n_features, architecture='residual_mlp').eval()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "model.pt"
            torch.save(core_model.state_dict(), ckpt_path)
            loaded_mlp = load_mlp_model(ckpt_path, n_features=n_features)
            self.assertIsNotNone(loaded_mlp)
            x = torch.randn(5, n_features)
            y_core = core_model(x).squeeze(-1)
            y_mlp = loaded_mlp(x).squeeze(-1)
            torch.testing.assert_close(y_core, y_mlp)

    def test_cross_loading_flat_sequential_autoencoder(self):
        import tempfile
        from pathlib import Path
        from models.neural.pipeline.core.inference import build_autoencoder as build_core_autoencoder

        n_features = 15
        core_ae = build_core_autoencoder(n_features)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "novelty.pt"
            torch.save(core_ae.state_dict(), ckpt_path)
            loaded_ae = load_autoencoder_model(ckpt_path, n_features=n_features)
            self.assertIsNotNone(loaded_ae)
            x = torch.randn(5, n_features)
            y_core = core_ae(x)
            y_loaded = loaded_ae(x)
            torch.testing.assert_close(y_core, y_loaded)

    def test_legacy_namespace_shims(self):
        import models.neural
        from models.neural.mlp import MLPClassifier as ShimMLP
        from models.neural.autoencoder import BenignAutoencoder as ShimAE
        self.assertIs(ShimMLP, MLPClassifier)
        self.assertIs(ShimAE, BenignAutoencoder)


if __name__ == '__main__':
    unittest.main()
