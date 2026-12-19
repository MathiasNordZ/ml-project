"""Check restart accounting with a two-image batch and predictable predictions."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from portfolio.sensitivity import evaluate_batch


class RestartTests(unittest.TestCase):
    def test_shared_threshold_and_cumulative_failures(self):
        # Treat each input as two logits. Both labels are zero, and each
        # attack below flips either the first prediction or the second.
        clean = torch.tensor([[1., 0.], [1., 0.]])
        labels = torch.zeros(2, dtype=torch.long)
        first_wrong = torch.tensor([[0., 1.], [1., 0.]])
        second_wrong = first_wrong.flip(0)
        starts = [first_wrong, clean, second_wrong, clean, clean]
        params = SimpleNamespace(experiment="restarts", seed=0, epsilon=8/255, step_size=2/255)
        points = [(0.01, 0.25, 0.35), (0.01, 0.5, 0.35)]
        model = torch.nn.Identity()
        wrapper = SimpleNamespace(model=model)

        with (
            patch("portfolio.sensitivity.pgd", return_value=clean),
            patch("portfolio.sensitivity.spiking_pgd",
                  side_effect=[(images, 0.31) for images in starts]) as spiking,
        ):
            rows = evaluate_batch(model, wrapper, points, clean, labels, 0, params, torch.device("cpu"))

        self.assertEqual(spiking.call_count, 5)
        for _, budget, _ in points:
            paired = [row for row in rows if row["target_budget"] == budget]
            spike = [row for row in paired if row["attack"] == "spiking_pgd"]
            early = [row for row in paired if row["attack"] == "early_stopped_pgd"]
            self.assertEqual([r["restarts"] for r in spike], [1, 3, 5])
            self.assertEqual([r["robust_correct"] for r in spike], [1, 0, 0])
            # 31% of 20 rounds to six dense steps per start.
            self.assertEqual([r["steps"] for r in early], [6, 18, 30])
            self.assertAlmostEqual(spike[-1]["compute_fraction"], 1.55)
            self.assertAlmostEqual(early[-1]["compute_gap"], 0.05)
