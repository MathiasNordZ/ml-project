"""CPU regression tests with synthetic images and temporary outputs."""
# OpenAI Codex added the command alias regression to check that both sets
# of option names pass the same thresholds and destination to the trainer.

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_adversarial_training
import run_project

from portfolio.adversarial_training import run, training
from portfolio.adversarial_training.config import plan
from portfolio.adversarial_training.evaluate import attack, check_inputs, evaluate, score
from portfolio.adversarial_training.report import summarize
from portfolio.common import SMALLCNN_ARCH, make_model
from spiking import SpikingModel


class AdversarialTrainingTests(unittest.TestCase):
    def setUp(self):
        self.previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.previous)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"

    def test_dispatch_and_plan(self):
        self.assertEqual(len(set(j["id"] for j in plan())), 30)
        with patch("full_reproduction.main") as legacy:
            with patch.object(sys, "argv", ["runner", "full", "--plan-only"]):
                run_project.main()
            legacy.assert_called_once_with(["--plan-only"])
            legacy.reset_mock()
            with patch.object(
                sys,
                "argv",
                ["runner", "adversarial-training", "--device", "cpu", "--plan-only", "--output", str(self.root)],
            ):
                run_project.main()
            legacy.assert_not_called()
            self.assertEqual(run.read(self.root / "plan.json"), plan())
            with self.assertRaises(ValueError):
                run_adversarial_training.main(
                    ["--smoke", "--plan-only", "--device", "cpu", "--output", str(self.root)]
                )

    def test_combined_command_aliases(self):
        """Both spellings must forward the same device, output and fixed thresholds."""
        for flags in [
            ("--include-training", "--training-output", "--training-rho", "--evaluation-rho"),
            ("--include-b", "--b-output", "--b-rho", "--b-eval-rho"),
        ]:
            include, output, rho, eval_rho = flags
            args = ["runner", "full", include, "--plan-only", "--device", "cpu",
                    output, str(self.root), rho, "0.012", eval_rho, "0.012"]
            with self.subTest(include=include), patch.object(sys, "argv", args), \
                    patch("full_reproduction.main") as study, \
                    patch("run_adversarial_training.main") as training:
                run_project.main()
                study.assert_called_once_with(["--plan-only", "--device", "cpu"])
                training.assert_called_once_with([
                    "--device", "cpu", "--output", str(self.root), "--rho", "0.012",
                    "--eval-rho", "0.012", "--plan-only",
                ])

    def test_paired_intervals(self):
        rows = []
        for j in plan([0, 1]):
            row = {k: j[k] for k in ("dataset", "method", "seed")}
            for role in ("best", "final"):
                for metric in ("clean", "pgd", "spiking"):
                    row[role + "_" + metric] = j["seed"] * 0.2
            cost = (1 + j["seed"]) * (2 if j["method"] == "pgd" else 1)
            rows.append(dict(row, train_seconds=cost, train_forward_macs=cost))
        frame = pd.DataFrame(rows[::-1])
        _, summary = summarize(frame)
        first = summary.iloc[0]
        self.assertAlmostEqual(first.relative_train_seconds_mean, 0.5)
        self.assertAlmostEqual(first.best_pgd_std, 0.2 / 2**0.5)
        self.assertAlmostEqual(first.best_pgd_ci95_high, 0.1 + 1.27062047, places=6)
        _, single = summarize(frame[frame.seed == 0])
        self.assertTrue(single.best_pgd_ci95_high.isna().all())
        self.assertTrue(single.best_pgd_std.isna().all())

    def test_starts_bounds_and_reset(self):
        from argparse import Namespace

        args = Namespace(epsilon=8 / 255, step_size=2 / 255)
        x, y = torch.rand(3, 3, 32, 32), torch.arange(3)
        model = SpikingModel(make_model(SMALLCNN_ARCH, 10), fold_bn=False)
        clean = score(model, x)

        def generate(rho, steps=3):
            return attack(model, x, y, args, steps, rho, 71, 1)[0]

        self.assertTrue(torch.equal(generate(None, 0), generate(0.02, 0)))
        a = generate(0.02)
        generate(None)
        self.assertTrue(torch.equal(a, generate(0.02)))
        self.assertTrue(torch.equal(clean, score(model, x)))
        for bad in (x + 1, torch.full_like(x, float("nan"))):
            with self.assertRaises(ValueError):
                check_inputs(x, bad, args.epsilon)

    def test_partial_test_batch(self):
        from argparse import Namespace

        visits = []

        class Indexed(TensorDataset):
            def __getitem__(self, i):
                visits.append(i)
                return super().__getitem__(i)

        data = Indexed(torch.rand(5, 3, 32, 32), torch.arange(5))
        model = SpikingModel(make_model(SMALLCNN_ARCH, 10), fold_bn=False)
        args = Namespace(epsilon=8 / 255, step_size=2 / 255, batch_size=3, workers=0)
        result = evaluate(model, data, args, torch.device("cpu"), 0.0, 10342400, 0)
        self.assertEqual(visits, list(range(5)))
        self.assertEqual(result["examples"], 5)
        self.assertEqual(result["pgd"], result["spiking"])
        self.assertLessEqual(result["pgd"], result["clean"])
        self.assertEqual(result["fraction"], 1.0)

    def test_probe_never_requests_test_data(self):
        labels = torch.arange(10).repeat(2)
        data = TensorDataset(torch.rand(20, 3, 32, 32), labels)
        data.targets = data.labels = labels
        data.data = data.tensors[0].numpy()
        with (
            patch.object(training, "make_dataset", return_value=data) as load,
            patch.object(run, "make_dataset", side_effect=AssertionError),
        ):
            run_adversarial_training.main(["--calibrate", "--device", "cpu", "--output", str(self.root)])
        self.assertEqual(load.call_count, 2)
        self.assertTrue(all(c.kwargs["train"] for c in load.call_args_list))
        for name in ("cifar10", "svhn"):
            probe = run.result(self.root, "probe_" + name)
            self.assertEqual(probe["examples"], 10)
            self.assertTrue(0 < probe["fraction"] <= 1)

    def test_interruption_resume_and_report(self):
        labels = torch.arange(10).repeat(2)
        data = TensorDataset(torch.rand(20, 3, 32, 32), labels)
        data.targets = data.labels = labels
        data.data = data.tensors[0].numpy()
        argv = ["--smoke", "--workers", "0", "--device", "cpu", "--output", str(self.root)]
        real = training.save_tensor

        def interrupt(path, state):
            real(path, state)
            raise KeyboardInterrupt

        with (
            patch.object(training, "make_dataset", return_value=data),
            patch.object(run, "make_dataset", return_value=data),
            patch.dict(run.TEST_SIZE, {"svhn": 20, "cifar10": 20}),
        ):
            with patch.object(training, "save_tensor", side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    run_adversarial_training.main(argv)
            first = next(self.root.rglob("epoch0001.pt"))
            stamp = first.stat().st_mtime_ns
            run_adversarial_training.main(argv)
            self.assertEqual(stamp, first.stat().st_mtime_ns)
            self.assertTrue(first.with_suffix(".csv").exists())
            self.assertEqual(len(list((self.root / "raw").glob("train*"))), 6)
            self.assertEqual(len(list((self.root / "figures").glob("*.pdf"))), 4)
            self.assertIn("failed", (self.root / "timings.csv").read_text())
            with patch.object(run, "runtime", side_effect=AssertionError):
                run_adversarial_training.main(argv, report=True)
            first.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "Corrupt checkpoint"):
                run_adversarial_training.main(argv)

    def test_unowned_directory(self):
        self.root.mkdir()
        file = self.root / "configuration.json"
        file.write_text(json.dumps({"protocol_version": 2}))
        with self.assertRaises(ValueError), run.locked(self.root):
            self.fail()
        self.assertEqual(list(self.root.iterdir()), [file])
