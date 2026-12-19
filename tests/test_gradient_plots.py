"""CPU checks for trace-specific costs and preserved gradient aggregation."""
import unittest

import numpy as np
import pandas as pd

from portfolio import plot_style
from portfolio.attack_analysis.report import aggregate_seeds
from portfolio.attack_analysis.plot_gradients import KEYS, METRICS, verify_summary, make_figure


class GradientPlotTests(unittest.TestCase):
    def tables(self):
        rows = []
        for seed in range(5):
            for rho, cosine, trace in [(0., 1., 1.), (.02, -.3+seed*.01, .2+seed*.01)]:
                rows.append(dict(dataset='cifar10', arch='resnet18', method='clean',
                    attack='spiking_pgd', seed=seed, rho=rho, cosine=cosine,
                    trace_compute_fraction=trace, compute_fraction=.9, steps=20))
        data = pd.DataFrame(rows)
        return data, aggregate_seeds(data, KEYS, METRICS)

    def test_trace_x_negative_values_and_shared_axes(self):
        data, summary = self.tables()
        fig = make_figure(summary, annotate=False)
        try:
            ax = fig.axes[0]
            np.testing.assert_allclose(np.asarray(ax.lines[0].get_xdata(), dtype=float), [22., 100.])
            self.assertLess(ax.get_ylim()[0], -.3)
            self.assertTrue(all(a.get_xlim() == ax.get_xlim() for a in fig.axes))
            self.assertTrue(all(a.get_ylim() == ax.get_ylim() for a in fig.axes))
            self.assertTrue(any(np.allclose(np.asarray(line.get_ydata(), dtype=float), [1, 1])
                                for line in ax.lines if len(line.get_ydata()) == 2))
        finally:
            plot_style.plt.close(fig)

    def test_metric_specific_counts_retained(self):
        data, _ = self.tables()
        data.loc[(data.seed == 0) & (data.rho > 0), 'cosine'] = np.nan
        summary = aggregate_seeds(data, KEYS, METRICS)
        messages = verify_summary(data, summary)
        point = summary[summary.rho.gt(0)].iloc[0]
        self.assertEqual(point.cosine_n, 4)
        self.assertEqual(point.trace_compute_fraction_n, 5)
        self.assertTrue(any('Undefined cosine' in message for message in messages))

    def test_inconsistent_published_aggregation_rejected(self):
        data, summary = self.tables()
        summary.loc[0, 'cosine_mean'] = .5
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            verify_summary(data, summary)
        data = pd.concat([data, data.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, 'Duplicate seeds'):
            verify_summary(data, summary)

    def test_full_recomputation_discrepancy_reported(self):
        data, _ = self.tables()
        data.loc[data.rho.eq(0), 'cosine'] = .8
        summary = aggregate_seeds(data, KEYS, METRICS)
        messages = verify_summary(data, summary)
        self.assertTrue(any('not consistently approximately 1' in message for message in messages))


if __name__ == '__main__':
    unittest.main()
