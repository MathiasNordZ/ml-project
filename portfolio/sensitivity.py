"""Run resumable, one-factor-at-a-time Spiking-PGD sensitivity experiments."""
# OpenAI Codex reviewed the portfolio's sweep and documented how reusing
# paired starts separates changes in attack settings from random variation.

import argparse
import copy
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from itertools import islice, product
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from typing import NamedTuple

import torch
from torch.utils.data import DataLoader

from portfolio.attacks import pgd, spiking_pgd
from portfolio.common import get_device, load_checkpoint_model, make_dataset
from portfolio.evaluate_attacks import (
    DEFAULT_RHO_CANDIDATES, matched_pgd_steps, measure_rho_candidates,
    parse_csv_floats, seed_attack, timed_attack,
)
from spiking import SpikingModel
from spiking.spiking_layer import SpikingModule


EXPERIMENTS = ("epsilon", "step_size", "rho", "restarts", "architecture")
STEPS = 20
BASE_EPSILON = 8
BASE_STEP = 2
RAW_FIELDS = [
    "attack", "target_budget", "rho", "calibration_fraction", "restarts", "batch",
    "examples", "clean_correct", "robust_correct", "steps", "forward_macs",
    "compute_fraction", "compute_gap", "seconds", "layer_recompute",
]


def settings(experiment):
    if experiment == "epsilon":
        return [(value, BASE_STEP) for value in (4, 8, 16)]
    if experiment == "step_size":
        return [(BASE_EPSILON, value) for value in (1, 2, 4)]
    return [(BASE_EPSILON, BASE_STEP)]


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, newline="", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            write(handle)
            handle.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_csv(path, fields, rows):
    def write(handle):
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, write)


def loader(dataset, train, args, device):
    return DataLoader(
        make_dataset(dataset, args.data_dir, train=train), batch_size=args.batch_size,
        shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda",
    )


def operating_points(experiment, spike, args, params, device):
    """Return (rho, requested budget, calibration fraction) triples for a checkpoint.

    Use the nearest training-batch MAC fraction for each target. The threshold
    sweep instead evaluates every candidate without assigning a target.
    """
    candidates = [float(value) for value in args.rho_candidates.split(",")]
    if experiment == "rho":
        return [(rho, "", "") for rho in candidates]

    # Estimate reuse for this checkpoint on training images so the test
    # images play no part in selecting the threshold.
    calibration = list(islice(loader(params.dataset, True, args, device),
                              args.calibration_batches))
    fractions = measure_rho_candidates(spike, calibration, params, device)
    budgets = [0.25] if experiment == "restarts" else args.budgets
    points = []
    for budget in budgets:
        rho = min(fractions, key=lambda candidate: abs(fractions[candidate] - budget))
        points.append((rho, budget, fractions[rho]))
    return points


class AttackRun(NamedTuple):
    """One random start. Each entry in correct refers to one image in the batch."""

    correct: torch.Tensor
    seconds: float
    compute_fraction: float
    steps: int


def evaluate_batch(base, spike, points, x, y, batch, params, device):
    """Return attack rows for one batch, pairing random starts across methods.

    Count an image if it is classified correctly after every start so far.
    Clean correctness is recorded separately. The main study divides this
    post-attack count by all examples, including initial mistakes.
    """
    experiment = params.experiment
    restart_counts = (1, 3, 5) if experiment == "restarts" else (1,)
    with torch.no_grad():
        clean_correct = base(x).argmax(1).eq(y).sum().item()
    rows = []
    dense_attack_macs = None
    layers = {name: layer for name, layer in spike.model.named_modules()
              if isinstance(layer, SpikingModule)}

    def run_attack(steps, restart, rho=None):
        # Pair random starts across methods and configurations. Each restart
        # has a distinct stream for this batch and seed.
        seed_attack(params.seed * 1_000_000 + restart * 100_000, batch)
        if rho is None:
            adv, elapsed = timed_attack(
                lambda: pgd(base, x, y, params.epsilon, params.step_size, steps), device
            )
            fraction = steps / STEPS
        else:
            (adv, fraction), elapsed = timed_attack(
                lambda: spiking_pgd(spike, x, y, params.epsilon, params.step_size,
                                    steps, rho), device
            )
        # Score every attack with the same dense model. Reusing activations
        # here would mix approximation error into the accuracy comparison.
        with torch.no_grad():
            correct = base(adv).argmax(1).eq(y)
        return AttackRun(correct, elapsed, fraction, steps)

    def record_restarts(name, runs, rho="", budget="", calibration="", matched=None, layer_runs=()):
        still_correct = torch.ones_like(y, dtype=torch.bool)
        compute = elapsed = gap = 0.0
        steps = 0
        for index, run in enumerate(runs):
            # A single failure persists at later restart counts. Costs accumulate
            # over every start, relative to one dense PGD-20 attack.
            still_correct &= run.correct
            elapsed += run.seconds
            compute += run.compute_fraction
            steps += run.steps
            if matched is not None:
                gap += abs(run.compute_fraction - matched[index].compute_fraction)
            count = index + 1
            if count not in restart_counts:
                continue
            layer_stats = ({
                layer: statistics.mean(run[layer] for run in layer_runs[:count])
                for layer in layers
            } if layer_runs else {})
            rows.append(dict(
                attack=name, target_budget=budget, rho=rho, calibration_fraction=calibration,
                restarts=count, batch=batch, examples=y.numel(), clean_correct=clean_correct,
                robust_correct=still_correct.sum().item(), steps=steps,
                compute_fraction=compute, compute_gap=gap, seconds=elapsed,
                layer_recompute=json.dumps(layer_stats, sort_keys=True),
            ))

    restarts = range(restart_counts[-1])
    full_runs = [run_attack(STEPS, restart) for restart in restarts]
    record_restarts("full_pgd", full_runs, budget=1.0)

    # Two budgets can select the same rho. Run that attack once, then write
    # a row for each requested budget so the summary can group across seeds.
    budgets_by_rho = defaultdict(list)
    for rho, budget, calibration in points:
        budgets_by_rho[rho].append((budget, calibration))

    for rho, budgets in budgets_by_rho.items():
        spike_runs, early_runs, layer_runs = [], [], []
        for restart in restarts:
            spike_run = run_attack(STEPS, restart, rho)
            spike_runs.append(spike_run)
            dense_attack_macs = STEPS * sum(layer.last_macs for layer in layers.values())
            layer_runs.append({name: layer.get_precision() for name, layer in layers.items()})

            # Match the work observed on this batch. The training batches used
            # for calibration can have a different rate of activation reuse.
            early_steps = matched_pgd_steps(STEPS, spike_run.compute_fraction)
            if early_steps == STEPS:
                early_runs.append(full_runs[restart])
            else:
                early_runs.append(run_attack(early_steps, restart))

        for budget, calibration in budgets:
            record_restarts("spiking_pgd", spike_runs, rho, budget, calibration,
                            matched=early_runs, layer_runs=layer_runs)
            record_restarts("early_stopped_pgd", early_runs, rho, budget, calibration,
                            matched=spike_runs)
    for row in rows:
        row["forward_macs"] = round(row["compute_fraction"] * dense_attack_macs)
    return rows


def run_configuration(spec, path, args, device):
    if path.is_file():
        print(f"Skipping completed configuration {path}", flush=True)
        return
    model, checkpoint = load_checkpoint_model(spec["checkpoint"], device)
    for key in ("dataset", "arch", "method", "seed"):
        if checkpoint[key] != spec[key]:
            raise ValueError(f"{spec['checkpoint']} has unexpected {key}: {checkpoint[key]}")
    if isinstance(model, SpikingModel):
        raise ValueError("Use clean or ordinary PGD-trained checkpoints")
    spike = SpikingModel(copy.deepcopy(model), fold_bn=False).eval()
    params = SimpleNamespace(**spec, epsilon=spec["epsilon_255"] / 255,
                             step_size=spec["step_size_255"] / 255, steps=STEPS)
    points = operating_points(spec["experiment"], spike, args, params, device)
    rows = []
    count = args.max_batches or None
    for batch, (x, y) in enumerate(islice(loader(spec["dataset"], False, args, device), count)):
        rows.extend(evaluate_batch(model, spike, points, x.to(device), y.to(device),
                                   batch, params, device))
    atomic_write(path.with_suffix(".json"), lambda handle: json.dump(spec, handle, indent=2))
    write_csv(path, RAW_FIELDS, rows)
    print(f"Finished {path} ({batch + 1} batches)", flush=True)


GROUP_FIELDS = [
    "experiment", "dataset", "arch", "method", "epsilon_255", "step_size_255",
    "attack", "target_budget", "rho", "restarts",
]
SEED_METRICS = [
    "robust_accuracy", "clean_accuracy", "compute_fraction", "compute_gap",
    "forward_macs", "seconds",
]


def summarize(configurations, folder):
    """Weight batches by example count within a seed, then give each seed equal weight."""
    seeds = []
    for spec, path in configurations:
        groups = defaultdict(list)
        fields = GROUP_FIELDS[6:]
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                # With calibrated budgets, seeds can select different rhos.
                rho = row["rho"] if spec["experiment"] == "rho" else ""
                key = (row["attack"], row["target_budget"], rho, row["restarts"])
                groups[key].append(row)
        for key, rows in groups.items():
            examples = sum(int(row["examples"]) for row in rows)
            records = [json.loads(row["layer_recompute"]) for row in rows]
            layer_stats = {
                layer: sum(item[layer] * int(row["examples"])
                           for item, row in zip(records, rows)) / examples
                for layer in records[0]
            }
            seeds.append({
                **{field: spec[field] for field in GROUP_FIELDS[:6]},
                **dict(zip(fields, key)),
                "seed": spec["seed"],
                "selected_rho": rows[0]["rho"],
                "calibration_fraction": rows[0]["calibration_fraction"],
                "examples": examples,
                "robust_accuracy": sum(int(row["robust_correct"]) for row in rows) / examples,
                "clean_accuracy": sum(int(row["clean_correct"]) for row in rows) / examples,
                "compute_fraction": sum(float(row["compute_fraction"]) * int(row["examples"])
                                        for row in rows) / examples,
                "compute_gap": sum(float(row["compute_gap"]) * int(row["examples"])
                                   for row in rows) / examples,
                "forward_macs": sum(int(row["forward_macs"]) for row in rows),
                "seconds": sum(float(row["seconds"]) for row in rows),
                "layer_recompute": json.dumps(layer_stats, sort_keys=True),
            })
    groups = defaultdict(list)
    for row in seeds:
        groups[tuple(row[field] for field in GROUP_FIELDS)].append(row)

    def stats(values):
        return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else ""

    aggregates = []
    for key, rows in groups.items():
        result = {**dict(zip(GROUP_FIELDS, key)), "seed_count": len(rows)}
        for field in SEED_METRICS:
            result[f"{field}_mean"], result[f"{field}_sd"] = stats([row[field] for row in rows])
        layers = [json.loads(row["layer_recompute"]) for row in rows]
        result["layer_recompute_mean_sd"] = json.dumps(
            {layer: stats([item[layer] for item in layers]) for layer in layers[0]}, sort_keys=True
        )
        aggregates.append(result)
    write_csv(folder / "per_seed.csv", list(seeds[0]), seeds)
    write_csv(folder / "aggregate.csv", list(aggregates[0]), aggregates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--datasets", nargs="+", choices=("cifar10", "svhn"),
                        default=["cifar10", "svhn"])
    parser.add_argument("--methods", nargs="+", choices=("clean", "pgd"), default=["clean", "pgd"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/sensitivity"))
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--calibration-batches", type=int, default=4)
    parser.add_argument("--rho-candidates", default=DEFAULT_RHO_CANDIDATES)
    parser.add_argument("--budgets", type=parse_csv_floats, default=[0.25, 0.50, 0.75])
    args = parser.parse_args()
    if args.batch_size < 1 or args.calibration_batches < 1 or args.max_batches < 0:
        parser.error("use positive batch and calibration sizes and a nonnegative batch limit")
    try:
        candidates = sorted(set(float(value) for value in args.rho_candidates.split(",")))
    except ValueError:
        parser.error("--rho-candidates must be comma-separated numbers")
    if 0 not in candidates or any(not math.isfinite(rho) or rho < 0 for rho in candidates):
        parser.error("--rho-candidates must include zero and contain finite nonnegative numbers")
    args.rho_candidates = ",".join(map(str, candidates))
    device = get_device(args.device)
    if device.type not in {"cpu", "cuda"}:
        parser.error("choose CPU or CUDA so timings use a supported device")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu for a smoke test")
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    architectures = ("resnet18", "smallcnn3") if args.experiment == "architecture" else ("resnet18",)
    profile = {
        "device": str(device), "hardware": hardware, "torch": str(torch.__version__),
        "data_dir": str(Path(args.data_dir).resolve()), "batch_size": args.batch_size,
        "workers": args.workers, "max_batches": args.max_batches,
        "calibration_batches": args.calibration_batches,
        "rho_candidates": args.rho_candidates, "budgets": args.budgets,
        "steps_per_full_attack": STEPS, "format_version": 1,
    }
    output = args.output_dir / args.experiment
    configurations = []
    for dataset, arch, method, seed, (epsilon, step) in product(
        sorted(set(args.datasets)), architectures, sorted(set(args.methods)),
        sorted(set(args.seeds)), settings(args.experiment),
    ):
        name = f"{dataset}_{arch}_{method}_seed{seed}"
        suffix = "_lr003" if (dataset, arch, method) == ("svhn", "resnet18", "pgd") else ""
        checkpoint = (args.checkpoint_dir / f"{name}{suffix}.pt").resolve()
        if not checkpoint.is_file():
            parser.error(f"missing checkpoint: {checkpoint}")
        stat = checkpoint.stat()
        spec = {
            **profile, "experiment": args.experiment, "dataset": dataset, "arch": arch,
            "method": method, "seed": seed, "epsilon_255": epsilon, "step_size_255": step,
            "checkpoint": str(checkpoint), "checkpoint_bytes": stat.st_size,
            "checkpoint_mtime_ns": stat.st_mtime_ns,
        }
        path = output / "batches" / f"{name}_eps{epsilon}_step{step}_{fingerprint(spec)}.csv"
        configurations.append((spec, path))
    for spec, path in configurations:
        run_configuration(spec, path, args, device)
    folder = output / f"summary_{fingerprint([spec for spec, _ in configurations])}"
    summarize(configurations, folder)
    print(f"Summaries written to {folder}")


if __name__ == "__main__":
    main()
