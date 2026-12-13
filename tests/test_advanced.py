"""CPU regressions for advanced metrics, controlled diagnoses, and robust training."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import TensorDataset

from portfolio.common import SMALLCNN_ARCH, load_checkpoint_model, make_model
from portfolio.advanced import confidence, diagnosis, train
from portfolio.advanced.common import forward_counter, save_tensor
from portfolio.advanced.plot_training import report as training_report
from portfolio.attacks import spiking_pgd
from spiking import SpikingModel


class LabelledData(TensorDataset):
    def __init__(self):
        generator = torch.Generator().manual_seed(7)
        labels = torch.arange(10).repeat_interleave(3)
        super().__init__(torch.rand(30, 3, 32, 32, generator=generator), labels)
        self.targets = labels.tolist()


class AdvancedTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_auroc_ties_direction_empty_and_success_conditioning(self):
        self.assertEqual(confidence.auroc([0, 0], [1, 1]), 1)
        self.assertEqual(confidence.auroc([1, 1], [0, 0]), 0)
        self.assertEqual(confidence.auroc([.5, .5], [.5, .5]), .5)
        self.assertTrue(np.isnan(confidence.auroc([1], [])))
        clean = torch.zeros(2, 10)
        clean[:, 0] = 4
        adv = torch.zeros_like(clean)
        adv[:, 1] = 5
        rows = confidence.analyse_archive({
            "labels": torch.tensor([0, 1]), "clean_logits": clean,
            "sample_indices": torch.tensor([0, 1]), "cohort": {},
            "attacks": [dict(attack="pgd", target_budget=1, rho=0, steps=20,
                             compute_fraction=1, logits=adv)],
        })
        self.assertTrue(rows[0]["successful"])
        self.assertFalse(rows[1]["successful"])
        self.assertGreater(rows[0]["adv_msp"], rows[0]["clean_msp"])

    def test_storage_preserves_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.pt"
            save_tensor(path, {"value": 1})
            with self.assertRaises(FileExistsError):
                save_tensor(path, {"value": 2})
            self.assertEqual(torch.load(path)["value"], 1)

    def test_split_is_disjoint_fixed_and_stratified(self):
        labels = torch.arange(10).repeat_interleave(20)
        first, second = train.split_indices(labels, .1, 2026)
        self.assertFalse(set(first) & set(second))
        self.assertEqual(sorted(first + second), list(range(len(labels))))
        self.assertEqual(torch.bincount(labels[second]).tolist(), [2] * 10)
        self.assertEqual((first, second), train.split_indices(labels, .1, 2026))

    def test_three_training_attacks_and_exponential_schedule(self):
        args = type("Args", (), dict(method="fgsm_rs", epsilon=8/255, step_size=2/255,
                    fgsm_step_size=8/255, attack_steps=20, epochs=5, rho=.02,
                    rho_schedule="exponential", rho_decay=5.))()
        rhos = [train.epoch_rho(args, epoch) for epoch in range(5)]
        self.assertAlmostEqual(rhos[0], .02)
        self.assertEqual(rhos[-1], 0)
        self.assertEqual(rhos, sorted(rhos, reverse=True))
        args.rho_schedule = "constant"
        self.assertEqual(train.epoch_rho(args, 4), .02)
        model = SpikingModel(make_model(SMALLCNN_ARCH, 10), fold_bn=False)
        x = torch.rand(2, 3, 32, 32)
        y = torch.tensor([0, 1])
        before = [p.detach().clone() for p in model.parameters()]
        args.method = "clean"
        with forward_counter(model) as counter:
            clean = train.training_attack(model, x, y, args, .02)
        torch.testing.assert_close(clean, x)
        self.assertEqual(counter["forward_macs"], 0)
        for method in ("fgsm_rs", "pgd", "spiking"):
            args.method = method
            with forward_counter(model) as counter:
                adv = train.training_attack(model, x, y, args, .02)
            self.assertGreater(counter["forward_macs"], 0)
            if method in {"fgsm_rs", "pgd"}:
                steps = 1 if method == "fgsm_rs" else 20
                self.assertEqual(counter["forward_macs"], steps * 20_684_800)
            self.assertLessEqual(float((adv-x).abs().max()), args.epsilon + 1e-7)
            self.assertTrue(adv.ge(0).all() and adv.le(1).all())
            self.assertFalse(adv.requires_grad)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, model.parameters())))

    def test_refresh_control_reduces_cache_age_and_counts_real_forwards(self):
        x, y = torch.rand(1, 3, 32, 32), torch.tensor([0])
        spike = SpikingModel(make_model(SMALLCNN_ARCH, 10), fold_bn=False).eval()
        with diagnosis.refresh_and_trace(spike, 2, trace=True) as trace:
            spiking_pgd(spike, x, y, 8/255, 2/255, 6, 1e6, random_start=False)
        self.assertEqual(max(row["cache_age"] for row in trace), 1)
        self.assertTrue(any(row["local_relative_output_error"] > 0 for row in trace))
        with diagnosis.refresh_and_trace(spike, 2), forward_counter(spike) as count:
            spiking_pgd(spike, x, y, 8/255, 2/255, 6, 1e6, random_start=False)
        self.assertEqual(count["forward_macs"], 3 * 10_342_400)

    def test_training_resume_validation_metrics_and_plot(self):
        data = LabelledData()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = ["advanced.train", "--dataset", "cifar10", "--arch", SMALLCNN_ARCH,
                    "--method", "spiking", "--device", "cpu", "--epochs", "2",
                    "--rho-schedule", "exponential", "--batch-size", "2", "--workers", "0",
                    "--record-diagnostics",
                    "--max-train-batches", "1", "--max-val-batches", "1",
                    "--attack-steps", "2", "--validation-steps", "2"]
            def dataset(*args, **kwargs):
                self.assertTrue(kwargs.get("train"))
                return data
            real_save = train.save_tensor
            def stop_after_epoch(path, state):
                real_save(path, state)
                raise KeyboardInterrupt
            with patch.object(train, "make_dataset", side_effect=dataset):
                with patch.object(sys, "argv", [*base, "--output", str(root/"full")]):
                    train.main()
                with patch.object(sys, "argv", [*base, "--output", str(root/"resumed")]):
                    with patch.object(train, "save_tensor", side_effect=stop_after_epoch):
                        with self.assertRaises(KeyboardInterrupt):
                            train.main()
                    train.main()
                    with patch.object(train, "make_dataset", side_effect=AssertionError):
                        train.main()
            name = "cifar10_smallcnn_flat_spiking_exponential_seed0"
            directory = root/"resumed"/name
            final = torch.load(directory/"epoch0002.pt")
            full = torch.load(root/"full"/name/"epoch0002.pt")
            for key in final["state_dict"]:
                torch.testing.assert_close(final["state_dict"][key], full["state_dict"][key],
                                           atol=0, rtol=0)
            for row in final["history"]:
                self.assertLessEqual(row["robust_accuracy"], row["clean_accuracy"])
                self.assertGreater(row["train_forward_macs"], 0)
                self.assertGreater(row["validation_forward_macs"], 0)
                self.assertTrue(row["batchnorm_modes_correct"])
                self.assertTrue(row["attack_parameter_gradients_unchanged"])
                self.assertTrue(row["finite_gradients"])
                self.assertGreater(row["parameter_update_norm_mean"], 0)
            self.assertEqual(final["history"][-1]["rho"], 0)
            model, checkpoint = load_checkpoint_model(directory/"epoch0002.pt", torch.device("cpu"))
            self.assertEqual(model(torch.rand(2,3,32,32)).shape, (2,10))
            selected, _ = load_checkpoint_model(directory/"selected.pt", torch.device("cpu"))
            self.assertFalse(isinstance(selected, SpikingModel))
            best, _ = load_checkpoint_model(
                directory / f"epoch{final['best_epoch']:04d}.pt", torch.device("cpu"))
            x = torch.rand(2, 3, 32, 32)
            torch.testing.assert_close(selected(x), best(x), atol=0, rtol=0)
            training_report([directory], root/"report")
            self.assertTrue((root/"report"/"robust_overfitting.pdf").exists())

    def test_early_stopping_selects_robust_validation_best(self):
        data = LabelledData()
        with tempfile.TemporaryDirectory() as directory:
            metrics = dict(validation_examples=2, clean_accuracy=1.,
                           validation_forward_macs=1, validation_seconds=.01)
            values = [dict(metrics, robust_accuracy=.5), dict(metrics, robust_accuracy=0.)]
            with patch.object(train, "make_dataset", return_value=data):
                with patch.object(train, "validate", side_effect=values):
                    with patch.object(sys, "argv", [
                        "advanced.train", "--dataset", "cifar10", "--method", "fgsm_rs",
                        "--device", "cpu", "--epochs", "5", "--patience", "1",
                        "--batch-size", "2", "--workers", "0", "--max-train-batches", "1",
                        "--output", directory,
                    ]):
                        train.main()
            path = Path(directory)/"cifar10_smallcnn_flat_fgsm_rs_constant_seed0"
            self.assertTrue((path/"epoch0002.pt").exists())
            self.assertFalse((path/"epoch0003.pt").exists())
            state = torch.load(path/"epoch0002.pt")
            self.assertEqual(state["best_epoch"], 1)

    def test_confidence_and_diagnosis_cpu_entry_points(self):
        data = LabelledData()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root/"model.pt"
            torch.save(dict(dataset="cifar10", arch=SMALLCNN_ARCH, method="clean", seed=0,
                            state_dict=make_model(SMALLCNN_ARCH,10).state_dict()), checkpoint)
            collect = ["confidence", "collect", "--checkpoint", str(checkpoint),
                       "--output", str(root/"logits"), "--device", "cpu", "--batch-size", "2",
                       "--workers", "0", "--max-batches", "1", "--calibration-batches", "1",
                       "--steps", "2", "--rho-candidates", "0,1"]
            with patch.object(confidence, "make_dataset", return_value=data):
                with patch.object(sys, "argv", collect):
                    confidence.main()
                    original = (root/"logits"/"batch00000.pt").read_bytes()
                    confidence.main()
                    self.assertEqual(original, (root/"logits"/"batch00000.pt").read_bytes())
            with patch.object(sys, "argv", ["confidence", "report", "--archives",
                    str(root/"logits"/"batch00000.pt"), "--output", str(root/"analysis")]):
                confidence.main()
            self.assertTrue((root/"analysis"/"aggregate.csv").exists())
            with patch.object(diagnosis, "make_dataset", return_value=data):
                with patch.object(sys, "argv", ["diagnosis", "--checkpoint", str(checkpoint),
                        "--output", str(root/"diagnosis"), "--device", "cpu", "--batch-size", "2",
                        "--workers", "0", "--max-batches", "1", "--steps", "2"]):
                    diagnosis.main()
            self.assertTrue((root/"diagnosis"/"batch00000_layers.csv").exists())
            with patch.object(sys, "argv", ["diagnosis", "--report-directories",
                    str(root/"diagnosis"), "--output", str(root/"diagnosis_summary")]):
                diagnosis.main()
            self.assertTrue((root/"diagnosis_summary"/"aggregate.csv").exists())


if __name__ == "__main__":
    unittest.main()
