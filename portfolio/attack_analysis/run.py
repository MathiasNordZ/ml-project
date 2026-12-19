"""Resumable confidence and gradient experiments; existing attacks and results are read-only."""
# OpenAI Codex updated the analysis package paths and reviewed how cached
# batch records let confidence and gradient jobs resume without duplicate attacks.
import argparse
import copy
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from portfolio.attacks import pgd, spiking_pgd
from portfolio.common import get_device, load_checkpoint_model, make_dataset, set_seed
from portfolio.evaluate_attacks import matched_pgd_steps, seed_attack, timed_attack
from portfolio.advanced.common import (checkpoint_identity, configure, forward_counter,
    full_forward_macs, hardware, save_tensor)
from portfolio.attack_analysis.gradients import observe_gradients, check_replay, deterministic_gradients
from spiking import SpikingModel

ATTACKS = ['full_pgd', 'early_stopped_pgd', 'spiking_pgd']


def calibration(args, cohort, checkpoint_path):
    """Reuse the saved training-set calibration, never select rho on test accuracy."""
    matches = []
    for path in sorted(args.calibration_dir.glob('*.json')):
        spec = json.loads(path.read_text())
        if (all(spec.get(k) == v for k, v in cohort.items())
            and spec.get('epsilon_255') == 8 and spec.get('step_size_255') == 2
            and spec.get('steps_per_full_attack') == 20
            and spec.get('batch_size') == args.batch_size):
            stat = checkpoint_path.stat()
            if (spec.get('checkpoint_bytes') != stat.st_size
                or spec.get('checkpoint_mtime_ns') != stat.st_mtime_ns):
                raise ValueError(f'Stale checkpoint identity in {path}')
            frame = pd.read_csv(path.with_suffix('.csv'))
            points = frame.loc[frame.attack == 'spiking_pgd', ['target_budget', 'rho']].dropna()
            choices = {}
            for budget in args.budgets:
                values = points.loc[np.isclose(points.target_budget.astype(float), budget), 'rho'].unique()
                if len(values) != 1:
                    break
                choices[str(budget)] = float(values[0])
            if len(choices) == len(args.budgets):
                matches.append((path, choices))
    if not matches:
        raise ValueError('No compatible saved calibration. Use its original batch size (64), '
                         'or supply --budget-rhos in budget order after training-set calibration.')
    if any(choice != matches[0][1] for _, choice in matches):
        raise ValueError('Conflicting saved calibrations; select a narrower --calibration-dir')
    return matches[0][1], str(matches[0][0].resolve())


def run_cohort(args, dataset, regime, seed):
    device = get_device(args.device)
    suffix = args.svhn_pgd_suffix if (dataset, regime) == ('svhn', 'pgd') else ''
    path = args.checkpoint_dir / f'{dataset}_resnet18_{regime}_seed{seed}{suffix}.pt'
    base, checkpoint = load_checkpoint_model(str(path), device)
    cohort = dict(dataset=dataset, arch='resnet18', method=regime, seed=seed)
    if any(checkpoint[k] != v for k, v in cohort.items()) or isinstance(base, SpikingModel):
        raise ValueError(f'Unexpected checkpoint: {path}')
    choices, source = {}, None
    if args.mode == 'confidence' and set(args.attacks) != {'full_pgd'}:
        if args.budget_rhos is not None:
            choices = dict(zip(map(str, args.budgets), args.budget_rhos))
            source = 'explicit training-calibrated thresholds supplied by user'
        else:
            choices, source = calibration(args, cohort, path)
    directory = args.output / args.mode / f'{dataset}_resnet18_{regime}_seed{seed}'
    size = (4 if args.smoke_test else args.samples)
    steps = 3 if args.smoke_test else 20
    spec = dict(**cohort, **checkpoint_identity(path), **hardware(device), mode=args.mode,
                sample_limit=size, subset_seed=args.subset_seed, batch_size=args.batch_size,
                epsilon=8/255, step_size=2/255, steps=steps, budgets=args.budgets,
                attacks=args.attacks, rhos=args.rhos, choices=choices, calibration_source=source,
                smoke_test=args.smoke_test, data_dir=str(args.data_dir.resolve()),
                format_version=1)
    configure(directory, spec)
    set_seed(seed)
    data = make_dataset(dataset, str(args.data_dir), train=False)
    # A fixed permutation is shared across training seeds, regimes and thresholds.
    indices = torch.randperm(len(data), generator=torch.Generator().manual_seed(args.subset_seed))
    indices = indices[:size or len(data)]
    loader = DataLoader(Subset(data, indices.tolist()), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers)
    spike = SpikingModel(copy.deepcopy(base), fold_bn=False).to(device).eval()
    # Warm-up is separate from all recorded attack timings.
    warm_x, warm_y = next(iter(loader))
    warm_x, warm_y = warm_x.to(device), warm_y.to(device)
    with deterministic_gradients(device) if args.mode == 'gradients' else nullcontext():
        for _ in range(args.warmup):
            pgd(base, warm_x, warm_y, 8/255, 2/255, steps)
            spiking_pgd(spike, warm_x, warm_y, 8/255, 2/255, steps, .02)
    for batch, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        ids = indices[batch * args.batch_size:batch * args.batch_size + len(y)]
        common_path = directory / f'batch{batch:05d}_clean.pt'
        if common_path.exists():
            clean = torch.load(common_path, map_location='cpu', weights_only=False)
        else:
            with torch.no_grad():
                logits = base(x).cpu()
            clean = dict(indices=ids, labels=y.cpu(), logits=logits,
                         full_macs=full_forward_macs(spike, x) * steps)
            save_tensor(common_path, clean)
        full_macs = clean['full_macs']

        def execute_inner(name, budget, rho, attack_steps, destination):
            if destination.exists():
                return torch.load(destination, map_location='cpu', weights_only=False)
            if name == 'early_stopped_pgd':
                # Identical PGD starts and iteration counts need only one execution.
                candidates = [directory / f'batch{batch:05d}_full.pt']
                candidates += sorted(directory.glob(f'batch{batch:05d}_early*.pt'))
                for candidate in candidates:
                    if candidate.exists():
                        previous = torch.load(candidate, map_location='cpu', weights_only=False)
                        if previous['steps'] == attack_steps:
                            result = dict(previous, attack=name, target_budget=budget, rho=rho)
                            save_tensor(destination, result)
                            return result
            seed_attack(seed * 1_000_000, batch)
            if name == 'spiking_pgd':
                with forward_counter(spike) as count:
                    (adv, _), seconds = timed_attack(
                        lambda: spiking_pgd(spike, x, y, 8/255, 2/255, steps, rho), device)
                macs = count['forward_macs']
            else:
                adv, seconds = timed_attack(
                    lambda: pgd(base, x, y, 8/255, 2/255, attack_steps), device)
                macs = full_macs * attack_steps / steps
            with torch.no_grad():
                logits = base(adv).cpu()
            result = dict(attack=name, target_budget=budget, rho=rho, steps=attack_steps,
                          forward_macs=macs, compute_fraction=macs/full_macs,
                          seconds=seconds, logits=logits)
            if args.mode == 'gradients':
                seed_attack(seed * 1_000_000, batch)
                with observe_gradients(spike, base) as (rows, layers, observer):
                    observer.labels = y
                    with forward_counter(spike) as trace_count:
                        (traced, _), trace_seconds = timed_attack(
                            lambda: spiking_pgd(spike, x, y, 8/255, 2/255, steps, rho), device)

                def ordinary_replay():
                    seed_attack(seed * 1_000_000, batch)
                    return spiking_pgd(spike, x, y, 8/255, 2/255, steps, rho)[0]

                audit = check_replay(adv, traced, ordinary_replay)
                if device.type == 'cuda' and audit['trajectory_mismatch']:
                    raise RuntimeError('Deterministic cuDNN replay differs; investigate before continuing.')
                if audit['trajectory_mismatch']:
                    print(f"GPU replay disagreement at batch={batch}, rho={rho:g}: "
                          f"traced={audit['trajectory_max_abs_difference']:.6g}, "
                          f"ordinary repeat={audit['ordinary_repeat_max_abs_difference']:.6g}. "
                          "Saving separate traced logits/MACs for paired gradient analysis.", flush=True)
                with torch.no_grad():
                    trace_logits = base(traced).cpu()
                result['execution_backend'] = dict(
                    cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
                    cudnn_benchmark=bool(torch.backends.cudnn.benchmark))
                result['gradient_protocol'] = 'deterministic_cudnn_v1' if device.type=='cuda' else 'cpu_v1'
                result.update(gradients=rows, layers=layers, trace_seconds=trace_seconds,
                              trace_logits=trace_logits,
                              trace_forward_macs=trace_count['forward_macs'], **audit)
                if rho == 0:
                    # Sign agreement may differ at numerically tiny coordinates.
                    error = max(float(row['relative_l2_error'].max()) for row in rows)
                    if error > 1e-4 or not np.isfinite(error):
                        raise RuntimeError(f'Full recomputation gradient sanity check failed: {error}. '
                                           'Stopping before reuse thresholds.')
            save_tensor(destination, result)
            print(f'{destination}: {seconds:.3f}s, MAC fraction={macs/full_macs:.3f}', flush=True)
            return result

        def execute(name, budget, rho, attack_steps, destination):
            with deterministic_gradients(device) if args.mode == 'gradients' else nullcontext():
                return execute_inner(name, budget, rho, attack_steps, destination)

        if args.mode == 'gradients':
            for rho in sorted(set([0., *args.rhos])):
                execute('spiking_pgd', None, rho, steps,
                        directory / f'batch{batch:05d}_rho{rho:g}.pt')
        else:
            if 'full_pgd' in args.attacks:
                execute('full_pgd', 1., None, steps, directory / f'batch{batch:05d}_full.pt')
            for budget in args.budgets if choices else []:
                rho = choices[str(budget)]
                # A shared threshold is only executed once per batch.
                spike_result = execute('spiking_pgd', None, rho, steps,
                                       directory / f'batch{batch:05d}_rho{rho:g}.pt')
                if 'early_stopped_pgd' in args.attacks:
                    early = matched_pgd_steps(steps, spike_result['compute_fraction'])
                    execute('early_stopped_pgd', budget, rho, early,
                            directory / f'batch{batch:05d}_early{budget:g}.pt')
    print(f'Complete: {directory}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['confidence', 'gradients'])
    p.add_argument('--datasets', nargs='+', choices=['cifar10', 'svhn'], default=['cifar10', 'svhn'])
    p.add_argument('--regimes', nargs='+', choices=['clean', 'pgd'], default=['clean', 'pgd'])
    p.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    p.add_argument('--attacks', nargs='+', choices=ATTACKS, default=ATTACKS)
    p.add_argument('--budgets', nargs='+', type=float, default=[.25, .5, .75])
    p.add_argument('--budget-rhos', nargs='+', type=float)
    p.add_argument('--rhos', nargs='+', type=float, default=[0., .001, .005, .01, .02, .03])
    p.add_argument('--samples', type=int, default=1000, help='0 uses the full test set')
    p.add_argument('--subset-seed', type=int, default=2208)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--device', default='auto')
    p.add_argument('--svhn-pgd-suffix', default='_lr003',
                   help='matches report_data.py; use an empty string for original SVHN PGD models')
    p.add_argument('--checkpoint-dir', type=Path, default=Path('checkpoints'))
    p.add_argument('--calibration-dir', type=Path, default=Path('results/sensitivity/epsilon/batches'))
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    output = 'results/c_level' if __package__ == 'portfolio.c_level' else 'results/attack_analysis'
    p.add_argument('--output', type=Path, default=Path(output))
    p.add_argument('--smoke-test', action='store_true', help='4 real images, 3 steps; use a separate output')
    args = p.parse_args()
    numbers = [*args.rhos, *(args.budget_rhos or [])]
    if (args.samples < 0 or args.batch_size < 1 or min(args.workers, args.warmup) < 0
        or any(not np.isfinite(v) or v < 0 for v in numbers)
        or any(not 0 < b <= 1 for b in args.budgets)
        or (args.budget_rhos is not None and len(args.budget_rhos) != len(args.budgets))):
        p.error('Invalid sample/batch size, threshold, or budget configuration')
    for dataset in args.datasets:
        for regime in args.regimes:
            for seed in args.seeds:
                run_cohort(args, dataset, regime, seed)


if __name__ == '__main__':
    main()
