"""Combined gradient diagnosis figures from existing report tables (CPU only)."""
import argparse
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from portfolio import plot_style
from portfolio.advanced.common import publish, save_csv
from portfolio.attack_analysis.report import aggregate_seeds, save_figure

KEYS = ['dataset', 'arch', 'method', 'attack', 'rho']
METRICS = ['cosine', 'trace_compute_fraction']


def verify_summary(per_seed, summary):
    """Validate the published metric-specific aggregation without changing it."""
    if per_seed.duplicated([*KEYS, 'seed']).any():
        raise ValueError('Duplicate seeds within a gradient operating point')
    if per_seed.arch.nunique() != 1 or not per_seed.attack.eq('spiking_pgd').all():
        raise ValueError('Expected one architecture and Spiking-PGD gradient traces')
    if not per_seed.steps.eq(20).all():
        raise ValueError('Expected 20-step gradient traces')
    recalculated = aggregate_seeds(per_seed, KEYS, METRICS).set_index(KEYS).sort_index()
    saved = summary.set_index(KEYS).sort_index()
    if not recalculated.index.equals(saved.index):
        raise ValueError('Saved aggregate and per-seed configurations differ')
    for metric in METRICS:
        for suffix in ['mean', 'std', 'n']:
            column = f'{metric}_{suffix}'
            if not np.allclose(saved[column], recalculated[column],
                               rtol=1e-8, atol=1e-10, equal_nan=True):
                raise ValueError(f'Saved aggregate disagrees with seed statistics: {column}')
    messages = []
    for key, group in per_seed.groupby(KEYS):
        if set(group.seed) != set(range(5)):
            messages.append(f'Missing seeds at {key}: present {sorted(group.seed.tolist())}.')
        for metric in METRICS:
            missing = group.loc[~np.isfinite(group[metric]), 'seed'].tolist()
            if missing:
                messages.append(f'Undefined {metric} at {key}: seeds {missing}. Metric-specific counts retained.')
    for dataset, method, _ in plot_style.PANELS:
        if not ((per_seed.dataset == dataset) & (per_seed.method == method)).any():
            messages.append(f'Missing panel: {dataset}/{method}.')
    zero = per_seed[per_seed.rho.eq(0)]
    expected = per_seed[['dataset', 'arch', 'method', 'seed']].drop_duplicates()
    if len(zero) != len(expected):
        messages.append('Some cohort/seeds lack a rho=0 full-recomputation reference.')
    if len(zero):
        deviation = (zero.cosine - 1).abs().max()
        messages.append(f'Full recomputation (rho=0): cosine {zero.cosine.min():.9g}–'
                        f'{zero.cosine.max():.9g}; maximum |cosine−1|={deviation:.6g}.')
        if deviation > 1e-4 or zero.cosine.isna().any():
            messages.append('WARNING: rho=0 cosine is not consistently approximately 1.')
        if not np.allclose(zero.trace_compute_fraction, 1., atol=1e-8):
            messages.append('WARNING: rho=0 trace computation differs from 100%.')
    # The report already normalizes trace MACs against the measured full-forward
    # PGD-20 cost. Audit its denominator using the rho=0 trace for the same seed.
    if 'trace_forward_macs' in per_seed and len(zero):
        cohort = ['dataset', 'arch', 'method', 'seed']
        reference = zero[cohort + ['trace_forward_macs']].rename(
            columns={'trace_forward_macs': 'full_trace_macs'})
        matched = per_seed.merge(reference, on=cohort, how='left', validate='many_to_one')
        ratio = matched.trace_forward_macs / matched.full_trace_macs
        if not np.allclose(ratio, matched.trace_compute_fraction, rtol=1e-8, equal_nan=True):
            messages.append('WARNING: trace MAC ratio disagrees with rho=0-normalized MACs.')
    for column in ['deterministic_cudnn_batches', 'legacy_backend_batches',
                   'trajectory_mismatch_batches', 'replay_audited_batches']:
        if column in per_seed:
            messages.append(f'{column}: {int(per_seed[column].sum())} recorded attack-batch conditions.')
    if 'trajectory_mismatch_batches' in per_seed:
        for _, row in per_seed[per_seed.trajectory_mismatch_batches.gt(0)].iterrows():
            messages.append(f'Replay mismatch: {row.dataset}/{row.method}/seed{row.seed}, '
                f'rho={row.rho:g}, batches={int(row.trajectory_mismatch_batches)}, '
                f'max pixel difference={row.trajectory_max_abs_difference:.6g}, '
                f'ordinary repeat difference={row.ordinary_repeat_max_abs_difference:.6g}.')
    return messages


def cosine_limits(summary):
    """Include all mean ± SD bars, including negative values and the 1 reference."""
    lower = (summary.cosine_mean - summary.cosine_std.fillna(0)).min()
    upper = (summary.cosine_mean + summary.cosine_std.fillna(0)).max()
    return min(0., lower - .04), max(1.04, upper + .04)


def make_figure(summary, *, versus_rho=False, annotate=True):
    fig, axes = plot_style.create_panels()
    fig.set_size_inches(7.2, 4.9)
    style = plot_style.ATTACKS['spiking_pgd']
    fraction = summary.trace_compute_fraction_mean * 100
    fraction_sd = summary.trace_compute_fraction_std.fillna(0) * 100
    xmax = max(100., (fraction + fraction_sd).max()) * 1.05
    ylim = cosine_limits(summary)
    for index, (ax, (dataset, method, title)) in enumerate(zip(axes.flat, plot_style.PANELS)):
        plot_style.format_panel(ax, index, title)
        points = summary[(summary.dataset == dataset) & (summary.method == method)].copy()
        # Preserve independent per-metric seed counts from the original report.
        xcolumn = 'rho' if versus_rho else 'trace_compute_fraction_mean'
        valid = np.isfinite(points[xcolumn]) & np.isfinite(points.cosine_mean)
        points = points[valid].sort_values(xcolumn, kind='stable')
        xx = points.rho if versus_rho else points.trace_compute_fraction_mean * 100
        ax.errorbar(xx, points.cosine_mean, yerr=points.cosine_std.fillna(0),
                    xerr=None if versus_rho else points.trace_compute_fraction_std.fillna(0)*100,
                    color=style['color'], marker=style['marker'], linestyle=style['linestyle'],
                    **plot_style.ERRORBAR_STYLE)
        ax.axhline(1, color='#777777', linestyle='--', linewidth=.9, zorder=1)
        ax.set(ylim=ylim, xlim=((0, summary.rho.max()*1.05) if versus_rho else (0, xmax)))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.label_outer()
        if annotate and not versus_rho:
            # Label only informative interior points. Several thresholds coincide
            # at full/minimum computation; the appendix displays all thresholds.
            interior = points[(points.trace_compute_fraction_mean > .06)
                              & (points.trace_compute_fraction_mean < .98)]
            for _, row in interior.iterrows():
                ax.annotate(rf'$\rho={row.rho:g}$',
                    (row.trace_compute_fraction_mean*100, row.cosine_mean),
                    xytext=(0, -17), textcoords='offset points', ha='center',
                    fontsize=9, color='#555555')
    counts = summary.cosine_n
    trace_counts = summary.trace_compute_fraction_n
    count_note = ('five seeds' if counts.eq(5).all() and trace_counts.eq(5).all()
                  else 'metric-specific seeds; see plot_audit.txt')
    handle = Line2D([], [], color=style['color'], marker=style['marker'],
                    linestyle=style['linestyle'], label='Cached vs exact gradient (same input)',
                    markeredgecolor='white', markeredgewidth=.5)
    plot_style.finish(fig,
        title='Gradient fidelity versus recomputation threshold' if versus_rho else 'Gradient fidelity versus achieved computation',
        xlabel=r'Recomputation threshold $\rho$' if versus_rho else 'Achieved trace forward MACs (% of Full PGD-20)',
        ylabel='Gradient cosine similarity',
        note=f'Mean ± SD across {count_note}.' + ('' if versus_rho else ' Horizontal bars show trace MAC SD.'),
        handles=[handle], tight=False)
    fig.subplots_adjust(left=.10, right=.985, bottom=.19, top=.79, hspace=.30, wspace=.10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    legacy = __package__ == 'portfolio.c_level'
    source = 'results/c_level/gradient_report_v3' if legacy else 'results/attack_analysis/gradient_report'
    figures = 'figures/gradient_diagnosis_v3' if legacy else 'figures/gradient_diagnosis'
    parser.add_argument('--input', type=Path, default=Path(source))
    parser.add_argument('--output', type=Path, default=Path(figures))
    parser.add_argument('--no-rho-labels', action='store_true')
    args = parser.parse_args()
    per_seed = pd.read_csv(args.input/'per_seed.csv')
    aggregate = pd.read_csv(args.input/'aggregate.csv')
    messages = verify_summary(per_seed, aggregate)
    columns = [*KEYS, 'training_seeds', *[f'{metric}_{suffix}' for metric in METRICS
                                        for suffix in ['mean', 'std', 'n']]]
    points = aggregate[columns].copy()
    names = ['gradient_cosine_combined', 'gradient_cosine_vs_rho_combined']
    destinations = [args.output/f'{name}.{ext}' for name in names for ext in ['pdf', 'png']]
    destinations += [args.output/'plotted_points.csv', args.output/'plot_audit.txt']
    if any(path.exists() for path in destinations):
        raise FileExistsError('Output exists; choose a new directory to preserve figures')
    for name, versus_rho in zip(names, [False, True]):
        save_figure(make_figure(points, versus_rho=versus_rho, annotate=not args.no_rho_labels),
                    args.output, name)
    save_csv(args.output/'plotted_points.csv', points)
    audit = [f'Source: {args.input.resolve()}',
        'Saved aggregate means, sample SD (ddof=1) and metric-specific seed counts are preserved.',
        'Aggregation checked against per_seed.csv; no pooling of image/step observations across seeds.',
        'X uses trace_compute_fraction only, already normalized by full PGD-20 MACs.',
        'No ordinary MAC or requested-budget fallback; coincident operating points are not shifted.',
        'Undefined per-image cosines (zero gradients) are excluded by the existing within-seed nanmean.',
        'Exact and cached gradients are compared at the same traced input, not along separate trajectories.',
        'Trace MACs estimate executed Conv2d/Linear forwards; backward/diagnostic/cache overhead is excluded.',
        'Legacy and deterministic kernels coexist; ordinary/trace runtime equivalence is not claimed.',
        f'Samples per seed/threshold: {sorted(per_seed.examples.unique().tolist())}.', *messages]
    publish(args.output/'plot_audit.txt', lambda path: path.write_text('\n'.join(audit)+'\n'))
    print('\n'.join(audit))
    print(f'Saved combined gradient figures to {args.output}')


if __name__ == '__main__':
    main()
