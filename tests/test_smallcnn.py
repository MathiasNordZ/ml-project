"""CPU regression checks for the flatten-head CNN and its training checkpoint."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from portfolio import train
from portfolio.check_training import check_model
from portfolio.attacks import pgd, spiking_pgd
from portfolio.common import SMALLCNN_ARCH, load_checkpoint_model, make_model
from spiking import SpikingModel
from spiking.spiking_layer import SpikingModule


EPSILON, STEP = 8 / 255, 2 / 255


class SmallCNNTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.x = torch.rand(2, 3, 32, 32)
        self.y = torch.tensor([1, 4])
        self.model = make_model(SMALLCNN_ARCH, 10)
        self.spike = SpikingModel(copy.deepcopy(self.model), fold_bn=False)
        self.layers = [layer for layer in self.spike.modules() if isinstance(layer, SpikingModule)]

    def assert_valid_attack(self, adversarial, original):
        self.assertTrue(adversarial.isfinite().all())
        self.assertTrue(adversarial.ge(0).all() and adversarial.le(1).all())
        self.assertLessEqual((adversarial - original).abs().max().item(), EPSILON + 1e-7)

    def test_training_check_rejects_majority_class_collapse(self):
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
        with torch.no_grad():
            model[1].weight.zero_()
            model[1].bias.zero_()
            model[1].bias[1] = 1
        with self.assertRaisesRegex(ValueError, "collapsed"):
            check_model(model, self.x, self.y)

    def test_training_check_accepts_multiple_classes_and_gradients(self):
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
        with torch.no_grad():
            model[1].weight.zero_()
            model[1].bias.fill_(-10)
            model[1].weight[0, 0] = 1
            model[1].weight[1, 0] = -1
            model[1].bias[0] = -.5
            model[1].bias[1] = .5
        x = torch.zeros(2, 3, 32, 32)
        x[1, 0, 0, 0] = 1
        result = check_model(model, x, self.y)
        self.assertEqual(result["predicted_classes"], 2)
        self.assertGreater(result["input_gradient_abs_sum"], 0)

    def test_shape_parameters_and_gradients(self):
        self.model.eval()
        x = self.x.clone().requires_grad_()
        logits = self.model(x)
        self.assertEqual(logits.shape, (2, 10))
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 113_962)
        (gradient,) = torch.autograd.grad(F.cross_entropy(logits, self.y), x)
        self.assertTrue(gradient.isfinite().all())
        self.assertTrue(gradient.abs().sum() > 0)

    def test_perturbation_bounds_zero_threshold_and_batch_norm(self):
        models = (self.model, self.spike)
        stats = [[(layer, layer.running_mean.clone(), layer.running_var.clone(),
                   layer.num_batches_tracked.clone())
                  for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
                 for model in models]
        torch.manual_seed(50)
        full = pgd(self.model, self.x, self.y, EPSILON, STEP, 20)
        torch.manual_seed(50)
        spiking, fraction = spiking_pgd(self.spike, self.x, self.y, EPSILON, STEP, 20, 0)
        early = pgd(self.model, self.x, self.y, EPSILON, STEP, 5)
        self.assertEqual(fraction, 1.0)
        torch.testing.assert_close(full, spiking, atol=1e-6, rtol=0)
        for adv in (full, spiking, early):
            self.assert_valid_attack(adv, self.x)
        for block in stats:
            for layer, mean, variance, tracked in block:
                torch.testing.assert_close(layer.running_mean, mean, atol=0, rtol=0)
                torch.testing.assert_close(layer.running_var, variance, atol=0, rtol=0)
                self.assertTrue(torch.equal(layer.num_batches_tracked, tracked))

    def test_reuse_skips_forward_and_resets_caches(self):
        originals = [layer.fwd_func for layer in self.layers]
        mocks = []
        surrogate_mocks = []
        for layer, original in zip(self.layers, originals):
            mock = Mock(wraps=original)
            surrogate = Mock(wraps=layer.virtual_surrogate_grad)
            mocks.append(mock)
            surrogate_mocks.append(surrogate)
            layer.fwd_func = mock
            layer.virtual_surrogate_grad = surrogate
        first, fraction = spiking_pgd(self.spike, self.x, self.y, EPSILON, STEP, 4, 1e6,
                                      random_start=False)
        self.assertEqual(fraction, 0.25)
        self.assertEqual(sum(layer.last_macs for layer in self.layers), 20_684_800)
        for forward, surrogate in zip(mocks, surrogate_mocks):
            self.assertEqual(forward.call_count, 1)
            self.assertEqual(surrogate.call_count, 3)
        self.assert_valid_attack(first, self.x)
        spiking_pgd(self.spike, self.x[:1], self.y[:1], EPSILON, STEP, 4, 1e6,
                    random_start=False)
        repeated, _ = spiking_pgd(self.spike, self.x, self.y, EPSILON, STEP, 4, 1e6,
                                  random_start=False)
        torch.testing.assert_close(first, repeated, atol=0, rtol=0)
        for layer in self.layers:
            self.assertIsNone(layer.pre_activation)
            self.assertIsNone(layer.pre_output)
            self.assertFalse(layer.use_spiking)

    def test_resumed_training_matches_uninterrupted_training(self):
        data = TensorDataset(self.x, self.y)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            base = ["train", "--arch", SMALLCNN_ARCH, "--dataset", "cifar10", "--method", "pgd",
                    "--epochs", "2", "--batch-size", "2", "--workers", "0", "--device", "cpu",
                    "--attack-steps", "2", "--resume"]
            full = directory / "full.pt"
            resumed = directory / "resumed.pt"
            save = train.save_checkpoint

            def interrupt_after_save(path, checkpoint):
                save(path, checkpoint)
                raise KeyboardInterrupt

            with patch.object(train, "make_dataset", return_value=data):
                with patch.object(sys, "argv", [*base, "--output", str(full)]):
                    train.main()
                with patch.object(sys, "argv", [*base, "--output", str(resumed)]):
                    with patch.object(train, "save_checkpoint", side_effect=interrupt_after_save):
                        with self.assertRaises(KeyboardInterrupt):
                            train.main()
                    train.main()
                    with patch.object(train, "make_dataset", side_effect=AssertionError):
                        train.main()

            model, checkpoint = load_checkpoint_model(resumed, torch.device("cpu"))
            expected, _ = load_checkpoint_model(full, torch.device("cpu"))
            self.assertEqual(checkpoint["trainable_parameters"], 113_962)
            self.assertEqual(checkpoint["train_gpu_hours"], 0)
            self.assertFalse(resumed.with_suffix(".pt.resume").exists())
            for actual, original in zip(model.state_dict().values(), expected.state_dict().values()):
                torch.testing.assert_close(actual, original, atol=0, rtol=0)
            reused = directory / "reused.pt"
            original_bytes = resumed.read_bytes()
            with patch.object(sys, "argv", [
                *base, "--output", str(reused), "--reuse-from", str(resumed),
            ]), patch.object(train, "make_dataset", side_effect=AssertionError):
                train.main()
            self.assertEqual(resumed.read_bytes(), original_bytes)
            reused_model, reused_checkpoint = load_checkpoint_model(reused, torch.device("cpu"))
            self.assertEqual(reused_checkpoint["reused_from"], str(resumed.resolve()))
            for actual, original in zip(reused_model.state_dict().values(), model.state_dict().values()):
                torch.testing.assert_close(actual, original, atol=0, rtol=0)
            changed = directory / "changed.pt"
            with patch.object(sys, "argv", [
                *base, "--output", str(changed), "--reuse-from", str(resumed), "--lr", "0.01",
            ]), patch.object(train, "make_dataset", return_value=data) as datasets:
                train.main()
            self.assertEqual(datasets.call_count, 2)
            self.assertNotIn("reused_from", torch.load(changed, map_location="cpu"))


if __name__ == "__main__":
    unittest.main()
