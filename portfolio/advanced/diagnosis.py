"""Controlled cache-refresh and recomputation diagnostics with separate timed and traced passes."""

import argparse
import copy
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from portfolio.attacks import pgd, spiking_pgd
from portfolio.common import load_checkpoint_model, make_dataset
from portfolio.evaluate_attacks import seed_attack, timed_attack
from portfolio.advanced.common import (
    checkpoint_identity, configure, forward_counter, full_forward_macs, hardware,
    save_csv, validate_device,
)
from spiking import SpikingModel
from spiking.spiking_layer import SpikingModule


@contextmanager
def refresh_and_trace(model, period, trace=False):
    """Override only this model instance, restoring it after the experiment."""
    originals, records = [], []

    def forward(layer, original, name):
        def call(x):
            iteration = len(layer.precision_list)
            previous = layer.pre_activation
            delta = (float((x.detach() - previous).norm() / x.detach().norm().clamp_min(1e-10))
                     if previous is not None else float("nan"))
            output = original(x)
            recomputed = layer.precision_list[-1]
            age = 0 if recomputed else ages[name] + 1
            ages[name] = age
            error = 0.
            if not recomputed:
                # Counterfactual forward is confined to the separate trace pass.
                with torch.no_grad():
                    exact = layer.fwd_func(x.detach(), layer.weight, layer.bias, **layer.fwd_kwargs)
                    error = float((output.detach() - exact).norm() / exact.norm().clamp_min(1e-10))
            records.append(dict(layer=name, iteration=iteration, recomputed=recomputed,
                                cache_age=age, relative_input_change=delta,
                                local_relative_output_error=error,
                                full_layer_macs=layer.last_macs))
            return output
        return call

    def decision(layer, original):
        def call(x):
            step = len(layer.precision_list)
            return True if period and step % period == 0 else original(x)
        return call

    ages = {}
    try:
        for name, layer in model.model.named_modules():
            if not isinstance(layer, SpikingModule):
                continue
            ages[name] = 0
            originals.append((layer, layer.should_recompute, layer.forward))
            layer.should_recompute = decision(layer, layer.should_recompute)
            if trace:
                layer.forward = forward(layer, layer.forward, name)
        yield records
    finally:
        for layer, original_decision, original_forward in originals:
            layer.should_recompute = original_decision
            layer.forward = original_forward
        model.set_spiking_state(False)
        model.reset_state()


def run(args):
    device = validate_device(args.device)
    base, checkpoint = load_checkpoint_model(args.checkpoint, device)
    if isinstance(base, SpikingModel):
        raise ValueError("Use a plain checkpoint")
    spec = {
        **checkpoint_identity(args.checkpoint), **hardware(device),
        **{k: v for k, v in vars(args).items() if k not in {"output", "checkpoint"}},
    }
    configure(args.output, spec)
    spike = SpikingModel(copy.deepcopy(base), fold_bn=False).to(device).eval()
    test = make_dataset(checkpoint["dataset"], args.data_dir, train=False)
    loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    warm_x, warm_y = next(iter(loader))
    warm_x, warm_y = warm_x.to(device), warm_y.to(device)
    for _ in range(args.warmup):
        pgd(base, warm_x, warm_y, args.epsilon, args.step_size, args.steps)
        spiking_pgd(spike, warm_x, warm_y, args.epsilon, args.step_size, args.steps, args.rho)
    conditions = [("spiking_zero", 0., 0), ("spiking_nominal", args.rho, 0)]
    conditions += [(f"refresh_{period}", args.rho, period) for period in args.refresh_periods]
    for batch, (x, y) in enumerate(islice(loader, args.max_batches)):
        path = args.output / f"batch{batch:05d}.csv"
        if path.exists():
            print(f"Reusing {path}")
            continue
        x, y = x.to(device), y.to(device)
        full_macs = full_forward_macs(spike, x) * args.steps
        seed_attack(args.seed * 1_000_000, batch)
        adv_full, full_seconds = timed_attack(
            lambda: pgd(base, x, y, args.epsilon, args.step_size, args.steps), device)
        with torch.no_grad():
            full_correct = int(base(adv_full).argmax(1).eq(y).sum())
        cohort = {k: checkpoint[k] for k in ("dataset", "arch", "method", "seed")}
        common = {**cohort, "attack_seed": args.seed, "batch": batch, "examples": len(y)}
        rows = [dict(
            **common, condition="full_pgd", rho=0., refresh_period=0, robust_correct=full_correct,
            forward_macs=full_macs, compute_fraction=1., seconds=full_seconds,
            seconds_over_full=1., trace_seconds=float("nan"), max_adv_difference_from_full=0.,
        )]
        traces = []
        for condition, rho, period in conditions:
            # No reference forwards, trace hooks, or trace tensor reductions in this timing.
            seed_attack(args.seed * 1_000_000, batch)
            with refresh_and_trace(spike, period), forward_counter(spike) as counts:
                (adv, _), seconds = timed_attack(
                    lambda: spiking_pgd(spike, x, y, args.epsilon, args.step_size, args.steps, rho),
                    device)
            with torch.no_grad():
                correct = int(base(adv).argmax(1).eq(y).sum())
            seed_attack(args.seed * 1_000_000, batch)
            with refresh_and_trace(spike, period, trace=True) as trace:
                (traced, _), trace_seconds = timed_attack(
                    lambda: spiking_pgd(spike, x, y, args.epsilon, args.step_size, args.steps, rho),
                    device)
            if not torch.allclose(adv, traced, atol=1e-6, rtol=0):
                raise ValueError("Trace pass changed the adversarial trajectory")
            traces.extend(dict(**common, condition=condition, **item) for item in trace)
            rows.append(dict(
                **common, condition=condition, rho=rho, refresh_period=period,
                robust_correct=correct, forward_macs=counts["forward_macs"],
                compute_fraction=counts["forward_macs"] / full_macs, seconds=seconds,
                seconds_over_full=seconds / full_seconds, trace_seconds=trace_seconds,
                max_adv_difference_from_full=float((adv - adv_full).abs().max()),
            ))
        trace_path = path.with_name(path.stem + "_layers.csv")
        if not trace_path.exists():
            save_csv(trace_path, traces)
        save_csv(path, rows)
        print(f"Saved {path}")


def summarize(args):
    keys = ["dataset", "arch", "method", "seed", "attack_seed", "condition"]
    records = []
    for directory in args.report_directories:
        rows = pd.concat([pd.read_csv(path) for path in sorted(directory.glob("batch[0-9]*.csv"))
                          if not path.name.endswith("_layers.csv")], ignore_index=True)
        if rows.duplicated([*keys, "batch"]).any():
            raise ValueError("Duplicate batch measurements")
        for key, group in rows.groupby(keys):
            examples = group["examples"].sum()
            records.append({
                **dict(zip(keys, key)), "robust_accuracy": group["robust_correct"].sum() / examples,
                "compute_fraction": (group["compute_fraction"] * group["examples"]).sum() / examples,
                "seconds": group["seconds"].sum(), "forward_macs": group["forward_macs"].sum(),
                "seconds_over_full": group["seconds_over_full"].mean(),
                "trace_seconds": group["trace_seconds"].sum(),
            })
    data = pd.DataFrame(records)
    config = {"runs": [str(path.resolve()) for path in args.report_directories]}
    configure(args.output, config)
    if data.duplicated(keys).any():
        raise ValueError("Duplicate training seed, attack seed, and condition")
    group_keys = ["dataset", "arch", "method", "condition"]
    if data.duplicated([*group_keys, "seed"]).any():
        raise ValueError("Use one attack seed per training seed when aggregating")
    metrics = ["robust_accuracy", "compute_fraction", "seconds", "forward_macs", "seconds_over_full"]
    aggregate = data.groupby(group_keys)[metrics].agg(["mean", "std", "count"])
    aggregate.columns = ["_".join(column) for column in aggregate.columns]
    save_csv(args.output / "per_seed.csv", data)
    save_csv(args.output / "aggregate.csv", aggregate.reset_index())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint")
    mode.add_argument("--report-directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-batches", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--epsilon", type=float, default=8/255)
    parser.add_argument("--step-size", type=float, default=2/255)
    parser.add_argument("--rho", type=float, default=.02)
    parser.add_argument("--refresh-periods", nargs="+", type=int, default=[2, 5])
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    if (min(args.batch_size, args.max_batches, args.steps, *args.refresh_periods) < 1
        or min(args.warmup, args.workers, args.rho, args.epsilon, args.step_size) < 0):
        parser.error("Use positive batch sizes, attack steps, and refresh periods")
    if args.report_directories:
        summarize(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
