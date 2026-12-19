"""Per-seed confidence/gradient metrics, t intervals, tables and report-style plots."""
# OpenAI Codex documented the portfolio's paired detection scores and seed
# aggregation. The CSVs include t intervals, while the confidence and gradient
# plots use sample standard deviations to show variation between seeds.
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import roc_auc_score
import torch

from portfolio.advanced.common import configure, publish, save_csv
from portfolio import plot_style
from portfolio.plot_style import ATTACKS, apply_style, plt

KEYS = ['dataset', 'arch', 'method', 'seed', 'attack', 'target_budget', 'rho']


def detection_auc(clean, adversarial):
    """Score adversarial inputs as positive using 1 − maximum softmax probability.

    Return NaN if either population is empty, as no ranking is then possible.
    """
    if not len(clean) or not len(adversarial):
        return np.nan
    # With this score, AUROC below 0.5 means attacked inputs tend to
    # receive higher confidence than clean inputs in the two samples.
    return roc_auc_score(np.r_[np.zeros(len(clean)), np.ones(len(adversarial))],
                         np.r_[1-np.asarray(clean), 1-np.asarray(adversarial)])


def confidence_metrics(clean_logits, adv_logits, labels):
    """Return summary metrics and aligned clean/attacked confidences and success mask.

    A success changes a correct prediction to an incorrect one. Use the same
    image indices on both sides of the successful-pair AUROC comparison.
    """
    clean = clean_logits.softmax(1).max(1).values.numpy()
    adv = adv_logits.softmax(1).max(1).values.numpy()
    correct = clean_logits.argmax(1).eq(labels).numpy()
    robust = adv_logits.argmax(1).eq(labels).numpy()
    # An existing classification error cannot be attributed to the attack.
    success = correct & ~robust
    selected = adv[success]
    return dict(examples=len(labels), successful_examples=int(success.sum()),
                clean_confidence_mean=float(clean.mean()),
                clean_confidence_std=float(clean.std(ddof=1)) if len(clean)>1 else np.nan,
                adversarial_confidence_mean=float(adv.mean()),
                adversarial_confidence_std=float(adv.std(ddof=1)) if len(adv)>1 else np.nan,
                successful_confidence_mean=float(selected.mean()) if len(selected) else np.nan,
                successful_confidence_median=float(np.median(selected)) if len(selected) else np.nan,
                successful_confidence_std=float(selected.std(ddof=1)) if len(selected)>1 else np.nan,
                attack_success_rate=float(success.sum()/correct.sum()) if correct.sum() else np.nan,
                robust_accuracy=float(robust.mean()),
                detection_auroc_all=detection_auc(clean, adv),
                detection_auroc_successful_paired=detection_auc(clean[success], adv[success])), (clean, adv, success)


def aggregate_seeds(frame, keys, metrics):
    """Group per-seed rows by keys and return means, sample SDs and 95% t intervals.

    Each metric uses its own non-missing seeds with equal weight. With fewer
    than two observations the standard error and interval are undefined.
    """
    rows = []
    for key, group in frame.groupby(keys, dropna=False):
        if group.seed.duplicated().any():
            raise ValueError('Duplicate training seeds within an operating point')
        row = dict(zip(keys, key))
        row['training_seeds'] = len(group)
        for metric in metrics:
            values = group[metric].dropna()
            n = len(values)
            mean, std = values.mean(), values.std(ddof=1)
            half = t.ppf(.975, n-1) * std / np.sqrt(n) if n > 1 else np.nan
            row.update({f'{metric}_mean': mean, f'{metric}_std': std,
                        f'{metric}_n': n, f'{metric}_ci95_low': mean-half,
                        f'{metric}_ci95_high': mean+half})
        rows.append(row)
    return pd.DataFrame(rows)


def load_run(directory):
    spec = json.loads((directory/'config.json').read_text())
    clean_paths = sorted(directory.glob('batch*_clean.pt'))
    expected_total = {'cifar10': 10000, 'svhn': 26032}[spec['dataset']]
    expected_total = min(spec['sample_limit'] or expected_total, expected_total)
    expected_batches = (expected_total + spec['batch_size']-1)//spec['batch_size']
    if len(clean_paths) != expected_batches:
        raise ValueError(f'Incomplete run: {directory}')
    conditions = {}
    seen = []
    for batch, clean_path in enumerate(clean_paths):
        clean = torch.load(clean_path, map_location='cpu', weights_only=False)
        seen.extend(clean['indices'].tolist())
        paths = []
        if spec['mode'] == 'gradients':
            paths = [(f'rho{rho:g}', None, rho) for rho in sorted(set([0., *spec['rhos']]))]
        else:
            if 'full_pgd' in spec['attacks']:
                paths.append(('full', 1., None))
            for budget in spec['budgets']:
                if 'spiking_pgd' in spec['attacks']:
                    rho = spec['choices'][str(budget)]
                    paths.append((f'rho{rho:g}', budget, rho))
                if 'early_stopped_pgd' in spec['attacks']:
                    paths.append((f'early{budget:g}', budget, spec['choices'][str(budget)]))
        for suffix, budget, rho in paths:
            path = directory/f'batch{batch:05d}_{suffix}.pt'
            if not path.exists():
                raise ValueError(f'Incomplete operating point: {path}')
            attack = torch.load(path, map_location='cpu', weights_only=False)
            key = (attack['attack'], budget, rho)
            conditions.setdefault(key, []).append((clean, attack))
    expected_indices = torch.randperm({'cifar10':10000, 'svhn':26032}[spec['dataset']],
                                     generator=torch.Generator().manual_seed(spec['subset_seed']))[:expected_total]
    if seen != expected_indices.tolist():
        raise ValueError(f'Unexpected or duplicate image indices in {directory}')
    return spec, conditions


def save_figure(fig, output, name):
    for extension in ['pdf', 'png']:
        publish(output/f'{name}.{extension}',
                lambda path: fig.savefig(path, format=extension, dpi=300, bbox_inches='tight'))
    plt.close(fig)


CONFIDENCE_METRICS = {
    'successful_confidence_mean': ('Successful adversarial confidence', 'Mean maximum softmax probability'),
    'detection_auroc_all': ('MSP detection: all adversarial examples', 'Detection AUROC'),
    'detection_auroc_successful_paired': ('MSP detection: successful adversarial examples', 'Detection AUROC'),
}


def confidence_points(per_seed):
    """Pair cost and confidence within seeds before computing equal-seed means.

    Requested budget identifies a configuration, but is never an x coordinate.
    The denominator is the same cohort/seed's measured Full PGD-20 cost.
    """
    frame = per_seed.copy()
    cohort = ['dataset', 'arch', 'method', 'seed']
    keys = ['dataset', 'arch', 'method', 'attack', 'target_budget']
    if frame.arch.nunique() != 1:
        raise ValueError('Select one architecture for the uncertainty panels')
    if frame.duplicated([*keys, 'seed']).any():
        raise ValueError('Duplicate seeds within an uncertainty operating point')
    if not frame.attack.isin(ATTACKS).all():
        raise ValueError('Unknown attack in uncertainty results')
    issues = []
    for column in ['forward_macs', 'compute_fraction']:
        if column not in frame:
            frame[column] = np.nan
    full = frame[frame.attack == 'full_pgd'].copy()
    if full.duplicated(cohort).any():
        raise ValueError('Multiple full-PGD references for a cohort/seed')
    if not full.steps.eq(20).all():
        raise ValueError('Uncertainty x-axis requires a Full PGD-20 reference')
    references = full[cohort + ['forward_macs', 'examples']].rename(
        columns={'forward_macs': 'reference_macs', 'examples': 'reference_examples'})
    frame = frame.merge(references, on=cohort, how='left', validate='many_to_one')
    valid = (np.isfinite(frame.forward_macs) & (frame.forward_macs > 0)
             & np.isfinite(frame.reference_macs) & (frame.reference_macs > 0)
             & frame.examples.eq(frame.reference_examples))
    frame['achieved_percent'] = (100 * frame.forward_macs / frame.reference_macs).where(valid)
    for _, row in frame[~valid].iterrows():
        issues.append(f'Missing/invalid achieved MACs, reference or matching sample count: '
                      f'{row.dataset}/{row.method}/seed{row.seed}/{row.attack}/{row.target_budget:g}; omitted.')
    # The stored fraction is an independent consistency check, never a budget fallback.
    recorded = np.isfinite(frame.compute_fraction) & valid
    mismatched = recorded & ~np.isclose(frame.compute_fraction * 100,
                                       frame.achieved_percent, rtol=1e-7, atol=1e-7)
    if mismatched.any():
        raise ValueError('Saved compute_fraction disagrees with cohort-matched forward MAC ratio')
    points = []
    for key, group in frame.groupby(keys, dropna=False):
        identity = dict(zip(keys, key))
        expected = set(frame.loc[(frame.dataset == identity['dataset'])
                                 & (frame.method == identity['method']), 'seed'])
        if set(group.seed) != expected:
            issues.append(f'Unequal seed coverage: {identity}; seeds={sorted(group.seed.tolist())}.')
        if set(group.seed) != set(range(5)):
            issues.append(f'Expected seeds 0–4: {identity}; seeds={sorted(group.seed.tolist())}.')
        for metric in CONFIDENCE_METRICS:
            paired = group[np.isfinite(group.achieved_percent) & np.isfinite(group[metric])]
            if len(paired) != len(group):
                issues.append(f'{identity}, {metric}: paired valid seeds {len(paired)}/{len(group)}.')
            if paired.empty:
                continue
            points.append(dict(**identity, metric=metric, seeds=len(paired),
                seed_ids=','.join(map(str, sorted(paired.seed.tolist()))),
                achieved_percent_mean=paired.achieved_percent.mean(),
                achieved_percent_std=paired.achieved_percent.std(ddof=1),
                value_mean=paired[metric].mean(), value_std=paired[metric].std(ddof=1)))
    summary = pd.DataFrame(points)
    if summary.empty:
        raise ValueError('No paired confidence/achieved-computation measurements available')
    for key, group in summary.groupby(['dataset', 'method', 'attack', 'metric']):
        if group.achieved_percent_mean.duplicated().any():
            issues.append(f'Overlapping achieved operating points retained without offsets: {key}.')
    return summary, issues


def confidence_plots(per_seed, output):
    """Compact report panels from saved statistics; no attacks or model loading."""
    output = Path(output)
    summary, issues = confidence_points(per_seed)
    # Preflight all destinations to preserve original figures and derived tables.
    destinations = [output/'plotted_points.csv', output/'plot_audit.txt']
    destinations += [output/f'{metric}_combined.{ext}'
                     for metric in CONFIDENCE_METRICS for ext in ['pdf', 'png']]
    if any(path.exists() for path in destinations):
        raise FileExistsError('Plot destination exists; choose a new --output directory')
    from matplotlib.ticker import MaxNLocator
    xmax = max(100., (summary.achieved_percent_mean
                      + summary.achieved_percent_std.fillna(0)).max())
    counts = sorted(summary.seeds.unique())
    note = ('Mean ± SD across five seeds; horizontal bars show achieved MAC SD.'
            if counts == [5] else
            f'Mean ± SD across {min(counts)}–{max(counts)} paired seeds; see plot_audit.txt.')
    for metric, (title, ylabel) in CONFIDENCE_METRICS.items():
        fig, axes = plot_style.create_panels()
        fig.set_size_inches(7.2, 4.9)
        for index, (ax, (dataset, method, panel_title)) in enumerate(zip(axes.flat, plot_style.PANELS)):
            plot_style.format_panel(ax, index, panel_title)
            panel = summary[(summary.dataset == dataset) & (summary.method == method)
                            & (summary.metric == metric)]
            if panel.empty:
                ax.text(.5, .5, 'No valid paired measurements', ha='center', transform=ax.transAxes)
            for attack, style in ATTACKS.items():
                values = panel[panel.attack == attack].sort_values('achieved_percent_mean')
                if values.empty:
                    continue
                ax.errorbar(values.achieved_percent_mean, values.value_mean,
                            xerr=values.achieved_percent_std.fillna(0),
                            yerr=values.value_std.fillna(0),
                            color=style['color'], marker=style['marker'],
                            linestyle=style['linestyle'], **plot_style.ERRORBAR_STYLE)
            if 'auroc' in metric:
                ax.axhline(.5, color='#777777', linestyle='--', linewidth=.9, zorder=1)
            ax.set(xlim=(0, xmax * 1.05), ylim=(0, 1), yticks=[0, .25, .5, .75, 1])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.label_outer()
        plot_style.finish(fig, title=title,
            xlabel='Achieved forward MACs (% of Full PGD-20)', ylabel=ylabel,
            note=note, handles=plot_style.attack_handles(), tight=False)
        # Shared labels/legend keep the panels compact at ICLR full text width.
        fig.subplots_adjust(left=.10, right=.985, bottom=.19, top=.79, hspace=.30, wspace=.10)
        save_figure(fig, output, f'{metric}_combined')
    save_csv(output/'plotted_points.csv', summary)
    audit = ('Source: saved per-seed confidence report; no attacks were run.\n'
             'Cost: executed Conv2d/Linear forward MAC estimate / matching Full PGD-20 MACs.\n'
             'Backward, threshold/cache overhead and scoring forwards are excluded.\n'
             'Equal-weight means and sample SD (ddof=1); x and y use identical valid seeds.\n'
             'Requested budget labels identify configurations only; overlaps are not shifted or pooled.\n'
             'AUROC positive class: adversarial; score: 1 − maximum softmax probability.\n'
             'All-example AUROC uses all clean/adversarial inputs; successful AUROC uses paired successes.\n'
             + ('\n'.join(issues) if issues else 'No missing achieved values or aggregation inconsistencies.'))
    publish(output/'plot_audit.txt', lambda path: path.write_text(audit+'\n'))
    for issue in issues:
        print(issue)
    print(f'Saved combined uncertainty figures and plot audit to {output}')


def plots(per_seed, distribution, output, mode):
    apply_style()
    if mode == 'confidence':
        confidence_plots(per_seed, output)
    for (dataset, regime), group in per_seed.groupby(['dataset', 'method']):
        prefix = f'{dataset}_{regime}'
        title = f'{dataset.upper()} / {"standard" if regime == "clean" else "adversarial training"}'
        if mode == 'confidence':
            density = distribution[(distribution.dataset==dataset) & (distribution.method==regime)]
            for budget in sorted(group.target_budget.unique()):
                fig, ax = plt.subplots(figsize=(6,4))
                selected = density[density.target_budget==budget]
                clean_drawn = False
                for attack, rows in selected.groupby('attack'):
                    for kind in ['clean', 'adversarial']:
                        if kind == 'clean' and clean_drawn:
                            continue
                        bins = rows[rows.kind==kind].groupby('bin')[['density']].agg(['mean','std'])
                        mean = bins[('density','mean')]; std = bins[('density','std')].fillna(0)
                        color = '#222222' if kind=='clean' else ATTACKS[attack]['color']
                        ax.plot(bins.index, mean, color=color,
                                label='Clean' if kind=='clean' else ATTACKS[attack]['label'])
                        ax.fill_between(bins.index, mean-std, mean+std, color=color, alpha=.15)
                        clean_drawn |= kind=='clean'
                ax.set(xlabel='Maximum softmax probability', ylabel='Probability density',
                       title=f'{title}; requested budget {budget:.0%}')
                ax.legend(fontsize=8)
                save_figure(fig, output, f'{prefix}_distributions_{budget:g}')
        else:
            for x, label in [('rho','Recomputation threshold (rho)'),
                             ('trace_compute_fraction','Achieved forward MAC fraction (gradient trace)')]:
                summary = group.groupby('rho')[['cosine',x] if x!='rho' else ['cosine']].agg(['mean','std'])
                xx = summary.index if x=='rho' else summary[(x,'mean')]
                fig, ax = plt.subplots(figsize=(6,4))
                ax.errorbar(xx, summary[('cosine','mean')], yerr=summary[('cosine','std')].fillna(0),
                            xerr=None if x=='rho' else summary[(x,'std')].fillna(0),
                            color=ATTACKS['spiking_pgd']['color'], marker='o', capsize=3)
                ax.set(xlabel=label, ylabel='Input gradient cosine similarity', title=title)
                save_figure(fig, output, f'{prefix}_cosine_vs_{x}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='confidence or gradients directory')
    parser.add_argument('--output', required=True, type=Path, help='new report directory')
    parser.add_argument('--plot-only', action='store_true',
                        help='read an existing confidence report/per_seed.csv; output new figures only')
    args = parser.parse_args()
    if args.plot_only:
        confidence_plots(pd.read_csv(args.input/'per_seed.csv'), args.output)
        return
    directories = sorted(p.parent for p in args.input.glob('*/config.json'))
    if not directories:
        parser.error('No cohort configurations found')
    specs = [json.loads((p/'config.json').read_text()) for p in directories]
    protocol_keys = ['mode','sample_limit','subset_seed','batch_size','epsilon','step_size','steps',
                     'budgets','attacks','rhos','smoke_test']
    if any(any(s[k] != specs[0][k] for k in protocol_keys) for s in specs):
        raise ValueError('Cannot aggregate different protocols or smoke/full runs')
    # Check every cohort before publishing config, CSVs or figures.
    for directory in directories:
        load_run(directory)
    configure(args.output, dict(sources=[str(p.resolve()) for p in directories], specs=specs))
    summaries, distribution, layer_summaries, backend_rows = [], [], [], []
    for directory in directories:
        spec, conditions = load_run(directory)
        cohort = {k:spec[k] for k in ['dataset','arch','method','seed']}
        for (attack, budget, rho), batches in conditions.items():
            examples, gradients, layers = [], [], []
            raw_name = f"{spec['dataset']}_{spec['method']}_seed{spec['seed']}_{attack}_{budget}_{rho}"
            meta = dict(**cohort, attack=attack, target_budget=budget, rho=rho,
                        epsilon=spec['epsilon'], step_size=spec['step_size'], steps=spec['steps'])
            clean_logits = torch.cat([c['logits'] for c,a in batches])
            adv_logits = torch.cat([a['logits'] for c,a in batches])
            labels = torch.cat([c['labels'] for c,a in batches])
            metrics, (clean, adv, success) = confidence_metrics(clean_logits, adv_logits, labels)
            macs = sum(a['forward_macs'] for c,a in batches)
            row = dict(**meta, **metrics, forward_macs=macs,
                       compute_fraction=macs/sum(c['full_macs'] for c,a in batches),
                       seconds=sum(a['seconds'] for c,a in batches))
            if spec['mode']=='gradients':
                for batch_index, (c,a) in enumerate(batches):
                    for step, measurements in enumerate(a['gradients']):
                        for i, index in enumerate(c['indices']):
                            gradients.append(dict(**meta, sample_index=int(index), step=step,
                                **{name:float(value[i]) for name,value in measurements.items()}))
                    layers.extend(dict(**meta, batch=batch_index, examples=len(c['indices']), **entry) for entry in a['layers'])
                for name in batches[0][1]['gradients'][0]:
                    values = torch.cat([g[name] for c,a in batches for g in a['gradients']])
                    row[name] = float(values.nanmean())
                row['trace_seconds'] = sum(a['trace_seconds'] for c,a in batches)
                row['deterministic_cudnn_batches'] = sum(
                    a.get('gradient_protocol')=='deterministic_cudnn_v1' for c,a in batches)
                row['legacy_backend_batches'] = sum('gradient_protocol' not in a for c,a in batches)
                backend_rows.extend(dict(**meta, batch=batch_index, examples=len(c['labels']),
                    protocol=a.get('gradient_protocol', 'legacy_unrecorded'),
                    seconds=a['seconds'], trace_seconds=a['trace_seconds'],
                    forward_macs=a['forward_macs'])
                    for batch_index,(c,a) in enumerate(batches))
                # Older archives passed the replay equality check, so their timed
                # logits/MACs also describe the traced pass within that tolerance.
                trace_macs = sum(a.get('trace_forward_macs', a['forward_macs']) for c,a in batches)
                row['trace_forward_macs'] = trace_macs
                row['trace_compute_fraction'] = trace_macs/sum(c['full_macs'] for c,a in batches)
                trace_logits = torch.cat([a.get('trace_logits', a['logits']) for c,a in batches])
                row['trace_robust_accuracy'] = float(trace_logits.argmax(1).eq(labels).float().mean())
                row['trajectory_mismatch_batches'] = sum(a.get('trajectory_mismatch', False) for c,a in batches)
                row['replay_audited_batches'] = sum('trajectory_max_abs_difference' in a for c,a in batches)
                row['trajectory_max_abs_difference'] = max(
                    (a['trajectory_max_abs_difference'] for c,a in batches if 'trajectory_max_abs_difference' in a), default=np.nan)
                row['ordinary_repeat_max_abs_difference'] = max(
                    (a['ordinary_repeat_max_abs_difference'] for c,a in batches if a.get('trajectory_mismatch', False)), default=np.nan)
            else:
                indices = torch.cat([c['indices'] for c,a in batches])
                for i, index in enumerate(indices):
                    examples.append(dict(**meta, sample_index=int(index), clean_confidence=clean[i],
                                         adversarial_confidence=adv[i], successful=bool(success[i])))
                for kind, values in [('clean',clean),('adversarial',adv)]:
                    counts, edges = np.histogram(values, bins=np.linspace(0,1,31), density=True)
                    distribution.extend(dict(**meta, kind=kind, bin=float((edges[i]+edges[i+1])/2),
                                             density=value) for i,value in enumerate(counts))
            # Write sample-level shards immediately to keep report memory bounded.
            if examples:
                save_csv(args.output/'raw'/f'{raw_name}_examples.csv', examples)
            if gradients:
                save_csv(args.output/'raw'/f'{raw_name}_gradients.csv', gradients)
                save_csv(args.output/'raw'/f'{raw_name}_layers.csv', layers)
                layer_frame = pd.DataFrame(layers)
                for name, entries in layer_frame.groupby('layer'):
                    layer_summaries.append(dict(**meta, layer=name,
                        recomputation_frequency=float(
                            (entries.recomputed*entries.examples).sum()/entries.examples.sum())))
            summaries.append(row)
    per_seed = pd.DataFrame(summaries)
    mode = specs[0]['mode']
    # Rho varies between seeds under calibrated budgets; only group by it in the sweep.
    keys = ['dataset','arch','method','attack', 'rho' if mode=='gradients' else 'target_budget']
    metrics = [c for c in per_seed.select_dtypes(include='number').columns
               if c not in [*KEYS,'epsilon','step_size','steps']]
    aggregate = aggregate_seeds(per_seed, keys, metrics)
    save_csv(args.output/'per_seed.csv', per_seed)
    save_csv(args.output/'aggregate.csv', aggregate)
    if backend_rows:
        save_csv(args.output/'backend_batches.csv', backend_rows)
        if per_seed.deterministic_cudnn_batches.sum() and per_seed.legacy_backend_batches.sum():
            print('WARNING: preserved legacy batches and deterministic cuDNN batches are mixed. '
                  'Kernel selection differs; consult backend_batches.csv for timing interpretation.')
    if distribution:
        save_csv(args.output/'distributions.csv', distribution)
    if layer_summaries:
        layer_summary = pd.DataFrame(layer_summaries)
        save_csv(args.output/'layer_recompute_per_seed.csv', layer_summary)
        save_csv(args.output/'layer_recompute_aggregate.csv', aggregate_seeds(
            layer_summary, ['dataset','arch','method','attack','rho','layer'], ['recomputation_frequency']))
    selected = ['robust_accuracy','compute_fraction','seconds'] + (
        ['successful_confidence_mean','detection_auroc_all','detection_auroc_successful_paired']
        if mode=='confidence' else ['cosine','sign_agreement','cached_l2','exact_l2','trace_compute_fraction','trace_robust_accuracy'])
    table_keys = [key for key in keys if key not in ['arch']]
    table = aggregate[table_keys].copy()
    table['attack'] = table['attack'].map({'full_pgd':'PGD-20', 'early_stopped_pgd':'Early PGD', 'spiking_pgd':'Spiking-PGD'})
    for metric in selected:
        table[metric] = [f'{m:.3f} $\\pm$ {s:.3f}' if pd.notna(s) else f'{m:.3f} $\\pm$ --'
                         for m,s in zip(aggregate[f'{metric}_mean'],aggregate[f'{metric}_std'])]
    table = table.rename(columns={'dataset':'Dataset','method':'Training','attack':'Attack',
        'target_budget':'Budget','rho':r'$\rho$', 'robust_accuracy':'Robust acc.',
        'compute_fraction':'MAC fraction','seconds':'Time (s)',
        'successful_confidence_mean':'Successful MSP','detection_auroc_all':'AUROC (all)',
        'detection_auroc_successful_paired':'AUROC (paired success)',
        'trace_compute_fraction':'Trace MAC fraction','trace_robust_accuracy':'Trace robust acc.',
        'cosine':'Cosine','sign_agreement':'Sign agreement','cached_l2':'Cached L2','exact_l2':'Exact L2'})
    table.columns = [c.replace('_', r'\_') for c in table.columns]
    table = table.map(lambda v: v.replace('_', r'\_') if isinstance(v, str) else v)
    publish(args.output/'summary.tex', lambda p: p.write_text(table.to_latex(index=False, escape=False)))
    if mode=='gradients' and per_seed.trajectory_mismatch_batches.sum():
        print('WARNING: GPU replays differed. Consult trajectory_* and ordinary_repeat_* columns; '
              'gradient plots use measured trace MACs. Ordinary timings and robust accuracies are separate.')
    plots(per_seed, pd.DataFrame(distribution), args.output/'figures', mode)
    print(f'Saved {args.output}; seed counts and metric-specific counts are in aggregate.csv')


if __name__=='__main__':
    main()
