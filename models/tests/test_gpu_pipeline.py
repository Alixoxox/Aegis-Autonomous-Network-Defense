"""Unit and integration tests for GPU acceleration, AMP, fine-tuning, and loss functions."""

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.neural.architectures import (
    ARCHITECTURE_DEFAULTS,
    build_neural_classifier,
    freeze_backbone,
    SNNClassifier,
)
from models.neural.train_gpu import FocalLoss, parse_args, run_training


class GPUPipelineTests(unittest.TestCase):
    def test_architecture_presets_cover_all_models(self):
        expected_models = {'residual_mlp', 'transformer', 'snn'}
        self.assertEqual(set(ARCHITECTURE_DEFAULTS.keys()), expected_models)
        for name, preset in ARCHITECTURE_DEFAULTS.items():
            self.assertIn('learning_rate', preset)
            self.assertIn('weight_decay', preset)
            self.assertIn('minibatch', preset)
            self.assertIn('finetune_lr', preset)
            self.assertGreater(preset['learning_rate'], 0)
            self.assertGreater(preset['minibatch'], 0)

    def test_snn_classifier_learns_and_handles_nans(self):
        torch.manual_seed(42)
        model = SNNClassifier(21)
        x = torch.randn(8, 21)
        x[0, 3] = float('nan')
        out = model(x)
        self.assertEqual(out.shape, (8, 1))
        self.assertTrue(torch.isfinite(out).all())

        loss = out.sum()
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_focal_loss_forward_backward(self):
        torch.manual_seed(42)
        loss_fn = FocalLoss(gamma=2.0, alpha=0.25)
        logits = torch.randn(10, 1, requires_grad=True)
        targets = torch.randint(0, 2, (10, 1)).float()

        loss = loss_fn(logits, targets).mean()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0)

        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_freeze_backbone_for_all_architectures(self):
        for arch in ('residual_mlp', 'transformer', 'snn'):
            model = build_neural_classifier(21, arch)
            trainable = freeze_backbone(model)
            self.assertGreater(len(trainable), 0)
            trainable_params = set(trainable)
            # Ensure some parameters were actually frozen
            all_params = list(model.parameters())
            if len(all_params) > 2:
                frozen = [p for p in all_params if not p.requires_grad]
                self.assertGreater(len(frozen), 0, f"No parameters frozen for {arch}")

    def test_train_gpu_cli_help(self):
        cmd = [sys.executable, "models/neural/train_gpu.py", "--help"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0)
        self.assertIn("--architecture", res.stdout)
        self.assertIn("--finetune-from", res.stdout)
        self.assertIn("--freeze-backbone", res.stdout)

    def test_evaluate_cli_help(self):
        cmd = [sys.executable, "models/neural/evaluate.py", "--help"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0)
        self.assertIn("--detector-dir", res.stdout)

    def test_compute_binary_metrics_accuracy(self):
        from models.neural.evaluate import compute_binary_metrics
        y_true = np.array([1, 1, 0, 0, 1, 0])
        y_pred = np.array([True, True, False, False, False, True])
        scores = np.array([0.9, 0.8, 0.1, 0.2, 0.4, 0.6])
        metrics = compute_binary_metrics(y_true, y_pred, scores)
        self.assertEqual(metrics['tp'], 2)
        self.assertEqual(metrics['fp'], 1)
        self.assertEqual(metrics['fn'], 1)
        self.assertEqual(metrics['tn'], 2)
        self.assertAlmostEqual(metrics['precision'], 2 / 3)
        self.assertAlmostEqual(metrics['recall'], 2 / 3)
        self.assertGreater(metrics['auroc'], 0.5)

    def test_train_gpu_dry_run(self):
        cmd = [sys.executable, "models/neural/train_gpu.py", "--architecture", "snn", "--device", "cpu", "--dry-run"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0)
        self.assertIn("Dry run succeeded", res.stdout)

    def test_dedicated_architecture_builders(self):
        from models.neural.architectures import (
            build_mlp,
            build_residual_mlp,
            build_transformer,
            build_snn,
            build_autoencoder,
        )
        self.assertIsNotNone(build_mlp(21))
        self.assertIsNotNone(build_residual_mlp(21))
        self.assertIsNotNone(build_transformer(21))
        self.assertIsNotNone(build_snn(21))
        self.assertIsNotNone(build_autoencoder(21))

    def test_subpackage_model_shims(self):
        import models.neural.architectures.feedforward.model as ff_m
        import models.neural.architectures.attention.model as att_m
        import models.neural.architectures.anomaly.model as an_m
        self.assertTrue(hasattr(ff_m, "MLPClassifier"))
        self.assertTrue(hasattr(att_m, "TabularTransformerClassifier"))
        self.assertTrue(hasattr(an_m, "BenignAutoencoder"))


if __name__ == '__main__':
    unittest.main()
