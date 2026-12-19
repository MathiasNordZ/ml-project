"""CPU checks for seed-matched achieved-cost uncertainty plots."""
import unittest

import numpy as np
import pandas as pd

from portfolio.attack_analysis.report import CONFIDENCE_METRICS, confidence_points


class UncertaintyPlotTests(unittest.TestCase):
    def frame(self):
        rows = []
        for seed, full_macs in enumerate([1000., 2000.]):
            for attack, budget, fraction in [('full_pgd', 1., 1.),
                    ('spiking_pgd', .25, .4 + seed*.2),
                    ('spiking_pgd', .5, .4 + seed*.2)]:
                rows.append(dict(dataset='cifar10', arch='resnet18', method='clean',
                    seed=seed, attack=attack, target_budget=budget, steps=20, examples=100,
                    forward_macs=full_macs*fraction, compute_fraction=fraction,
                    **{metric: .2 + seed*.4 for metric in CONFIDENCE_METRICS}))
        return pd.DataFrame(rows)

    def test_normalize_each_seed_and_preserve_overlaps(self):
        summary, issues = confidence_points(self.frame())
        points = summary[summary.attack == 'spiking_pgd']
        np.testing.assert_allclose(points.achieved_percent_mean, 50.)
        np.testing.assert_allclose(points.achieved_percent_std, np.sqrt(200.))
        np.testing.assert_allclose(points.value_mean, .4)
        self.assertEqual(len(points), 6)  # Separate budget configs, never ten-seed pooling.
        self.assertTrue(any('Overlapping' in issue for issue in issues))
        self.assertTrue(summary[summary.attack == 'full_pgd'].achieved_percent_mean.eq(100).all())

    def test_missing_achieved_never_uses_requested_or_unpaired_seeds(self):
        frame = self.frame()
        frame.loc[(frame.attack == 'spiking_pgd') & (frame.seed == 1), 'forward_macs'] = np.nan
        summary, issues = confidence_points(frame)
        points = summary[summary.attack == 'spiking_pgd']
        np.testing.assert_allclose(points.achieved_percent_mean, 40.)
        np.testing.assert_allclose(points.value_mean, .2)
        self.assertTrue(points.seeds.eq(1).all())
        self.assertTrue(points.value_std.isna().all())
        self.assertTrue(any('Missing/invalid' in issue for issue in issues))

    def test_missing_metric_uses_same_seeds_for_x_and_y(self):
        frame = self.frame()
        frame.loc[(frame.attack == 'spiking_pgd') & (frame.seed == 1),
                  'successful_confidence_mean'] = np.nan
        summary, _ = confidence_points(frame)
        point = summary[(summary.attack == 'spiking_pgd')
                        & (summary.metric == 'successful_confidence_mean')].iloc[0]
        self.assertEqual(point.achieved_percent_mean, 40.)
        self.assertEqual(point.value_mean, .2)

    def test_invalid_aggregation_fails(self):
        frame = self.frame()
        with self.assertRaisesRegex(ValueError, 'Duplicate seeds'):
            confidence_points(pd.concat([frame, frame.iloc[[0]]]))
        frame.loc[1, 'compute_fraction'] = .25
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            confidence_points(frame)
        frame = self.frame()
        frame.loc[frame.attack == 'full_pgd', 'steps'] = 10
        with self.assertRaisesRegex(ValueError, 'PGD-20'):
            confidence_points(frame)


if __name__ == '__main__':
    unittest.main()
