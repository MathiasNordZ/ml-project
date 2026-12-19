"""Adapters for new results; original report and evaluation code remains unchanged."""
# OpenAI Codex fixed input paths for the plotting subprocess and verified
# that the portfolio figures can be redrawn from saved tables without training.

import argparse
import json
import math
import re
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def configurations(folder):
    return [(json.loads(p.with_suffix(".json").read_text()), p.resolve())
            for p in sorted(folder.glob("*.csv"))]


def validate_cohorts(runs, smoke, settings):
    from itertools import product
    expected = set(product(("cifar10", "svhn"), ("clean", "pgd"),
                           [0] if smoke else range(5), settings))
    actual = [(spec["dataset"], spec["method"], spec["seed"],
               (spec["epsilon_255"], spec["step_size_255"])) for spec, _ in runs]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Missing or duplicate experimental configurations")


def sensitivity(folder, output, smoke):
    from portfolio.sensitivity import settings, summarize
    from portfolio.report_data import load_summary
    runs = configurations(folder)
    experiment = folder.parent.name
    validate_cohorts(runs, smoke, settings(experiment))
    summarize(runs, output)
    if not smoke:
        import pandas as pd
        table = load_summary(output, experiment)
        expected = {"epsilon": 84, "step_size": 84, "rho": 180, "restarts": 36}[experiment]
        if len(table) != expected or not pd.read_csv(output / "aggregate.csv").seed_count.eq(5).all():
            raise ValueError("Incomplete five-seed summary")


def main_tables(folder, output, smoke):
    from portfolio.sensitivity import summarize
    from portfolio.report_data import load_main
    import pandas as pd
    runs = [(spec, path) for spec, path in configurations(folder)
            if (spec["epsilon_255"], spec["step_size_255"]) == (8, 2)]
    validate_cohorts(runs, smoke, [(8, 2)])
    output.mkdir(parents=True)
    for spec, path in runs:
        # Reuse the exact nominal operating points; record their source, no rerun.
        shutil.copyfile(path, output / (Path(spec["checkpoint"]).stem + ".csv"))
    summarize(runs, output)
    (output / "sources.json").write_text(json.dumps(
        {Path(spec["checkpoint"]).stem: str(path) for spec, path in runs}, indent=2))
    if not smoke:
        aggregate = load_main(output)
        if len(aggregate) != 28:
            raise ValueError("Expected all 28 five-seed main operating points")
        aggregate.to_csv(output / "main_aggregate.csv", index=False)
    else:
        pd.read_csv(output / "aggregate.csv").to_csv(output / "smoke_aggregate.csv", index=False)


def architecture(folder, output):
    from portfolio.architecture import report
    output.mkdir(parents=True)
    shutil.copyfile(folder / "configurations.json", output / "configurations.json")
    report(SimpleNamespace(run_dir=output))


def pilots(folder, output, smoke):
    from portfolio.advanced.lr_diagnosis import summarize
    from portfolio.advanced.plot_diagnosis import plot_run
    from portfolio.advanced.plot_training import report
    for dataset in ("cifar10", "svhn"):
        directory = output / "diagnostics" / dataset
        directory.mkdir(parents=True)
        for lr in (.1, .03, .01, .003):
            name = f"lr_{str(lr).replace('.', 'p')}"
            (directory / name).symlink_to((folder / "diagnostics" / dataset / name).resolve(),
                                        target_is_directory=True)
        summarize(directory, dataset)
        plot_run(directory, output / "learning_rates")
    runs = sorted((folder / "training_history").glob("svhn_*_seed*"))
    runs += [folder / "diagnostics/svhn/lr_0p01/svhn_smallcnn_flat_pgd_constant_seed0"]
    if len(runs) != (2 if smoke else 6):
        raise ValueError("Missing held-out training pilots")
    report(runs, output / "training_history")


def figures(folder, output):
    folder = folder.resolve()
    from portfolio.plot_report import main_figures, sensitivity_figures
    from portfolio.report_data import load_main, load_summary
    from portfolio.plot_sensitivity import plot_epsilon
    output.mkdir(parents=True)
    main_figures(load_main(folder / "main"), output / "main")
    for experiment in ("epsilon", "step_size", "rho", "restarts"):
        directory = folder / "sensitivity" / experiment / "summary_full"
        sensitivity_figures(load_summary(directory, experiment), output / experiment, experiment)
        budgets = (.25, .5, .75) if experiment in {"epsilon", "step_size"} else (.25,)
        for budget in budgets:
            subprocess.run([sys.executable, "-B", str(ROOT / "scripts/plot_sensitivity.py"),
                experiment, "--csv", str(directory / "per_seed.csv"), "--budget", str(budget)],
                cwd=output, check=True)
    # Keep the standalone plotter compatible with historical figure inventories.
    (output / "figures/sensitivity_v2").rename(output / "figures/sensitivity")
    plot_epsilon(folder / "sensitivity/epsilon/summary_full", output / "sensitivity_details")


def audit(dataset, output, data_dir, device):
    import torch
    from portfolio.advanced.lr_diagnosis import audit_attack
    from portfolio.advanced.train import split_indices
    from portfolio.common import make_dataset, make_model, set_seed
    data = make_dataset(dataset, data_dir, train=True)
    labels = data.labels if dataset == "svhn" else data.targets
    training, validation = split_indices(labels, .1, 2026)
    images, targets = zip(*(data[index] for index in training[:128]))
    x, y = torch.stack(images).to(device), torch.tensor(targets, device=device)
    set_seed(0)
    model = make_model("smallcnn_flat", 10).to(device)
    result = audit_attack(model, x, y)
    result.update(dataset=dataset, training_examples=len(training), validation_examples=len(validation),
                  training_validation_overlap=len(set(training) & set(validation)))
    output.mkdir(parents=True)
    (output / "audit.json").write_text(json.dumps(result, indent=2))


def benchmark(args):
    from full_reproduction import module, write_json
    command = module("portfolio.train", "--dataset", str(args.input), "--arch", args.arch,
        "--method", args.method, "--data-dir", args.data_dir, "--device", args.device,
        "--workers", args.workers, "--seed", 0, "--epochs", 20, "--batch-size", 128,
        "--lr", args.lr, "--attack-steps", 10, "--epsilon", 8/255, "--step-size", 2/255,
        "--rho", .02, "--max-train-batches", 128, "--benchmark",
        "--output", args.output / "unused_checkpoint.pt")
    args.output.mkdir(parents=True)
    with (args.output / "training.log").open("x") as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    text = (args.output / "training.log").read_text()
    match = re.search(r"examples=(\d+) epoch_seconds=([\d.]+)", text)
    if not match or int(match[1]) != 128 * 128:
        raise ValueError("Training benchmark did not process 128 complete batches")
    write_json(args.output / "benchmark.json", dict(dataset=str(args.input), arch=args.arch,
        method=args.method, examples=int(match[1]), seconds=float(match[2]),
        batch_size=128, batches=128, seed=0, command=command))


def compute_report(output, config):
    import pandas as pd
    import torch
    records = []
    for path in sorted((output / "experiment/checkpoints").glob("*.pt")):
        state = torch.load(path, map_location="cpu", weights_only=False)
        records.append({**{k: state[k] for k in ("dataset", "arch", "method", "seed", "train_seconds", "train_gpu_hours")},
                        "gpu_type": config["runtime"]["gpu_type"], "checkpoint": str(path)})
    table = pd.DataFrame(records)
    if len(table) != 40:
        raise ValueError("Compute report requires all 40 trained checkpoints")
    table.to_csv(output / "training_compute_per_seed.csv", index=False)
    groups = table.groupby(["dataset", "arch", "method"])
    stats = groups[["train_seconds", "train_gpu_hours"]].agg(["mean", "std"])
    stats.columns = [f"{metric}_{'sd' if stat == 'std' else stat}" for metric, stat in stats.columns]
    stats.assign(seed_count=groups.size()).reset_index().to_csv(output / "training_compute_aggregate.csv", index=False)
    totals = json.loads((output / "compute_totals.json").read_text())
    (output / "compute_report.md").write_text(
        f"# Measured reproduction compute\n\nGPU: {config['runtime']['gpu_type']}.\n\n"
        f"Recorded allocated GPU hours (smoke, pilots, calibration, training, evaluation and retries): "
        f"{totals['total_recorded_gpu_hours']:.4f}. Unknown-duration attempts: {totals['unknown_duration_attempts']}.\n\n"
        f"Training/pilot process wall time: {totals['training_wall_seconds'] / 3600:.4f} hours. "
        f"Evaluation process wall time: {totals['evaluation_wall_seconds'] / 3600:.4f} hours.\n\n"
        "Per-checkpoint optimizer training times and five-seed mean/sample SD are in training_compute_*.csv. "
        "Task wall times in timings.csv include data loading and serialization. Recorded total GPU hours "
        "measure allocation to one GPU, not kernel occupancy. Unknown interruption intervals make it a lower bound. "
        "Attack forward MACs and timed attacks remain in the experiment CSVs; budget labels must not be summed "
        "when they share an execution. No historical compute is included.\n")


def unique_attack_seconds(frame):
    """Exclude repeated budget labels and cumulative restart-prefix records."""
    full = frame.loc[frame.attack == "full_pgd"].sort_values("restarts").drop_duplicates("batch", keep="last")
    spike = frame.loc[frame.attack == "spiking_pgd"].sort_values("restarts").drop_duplicates(["batch", "rho"], keep="last")
    early = frame.loc[frame.attack == "early_stopped_pgd"].sort_values("restarts").drop_duplicates(
        ["batch", "rho"], keep="last")
    return full.seconds.sum() + spike.seconds.sum() + early.seconds.sum()


def estimate(output, config):
    """Pilot-based projection of exactly the planned work, with explicit limits."""
    import pandas as pd
    import torch
    from full_reproduction import TRAIN_SIZE, TEST_SIZE, write_json
    smoke = output / "smoke"
    rows = []

    def add(stage, dataset, seconds, basis):
        rows.append(dict(stage=stage, dataset=dataset, projected_seconds=float(seconds), basis=basis))

    benchmarks = sorted((smoke / "benchmarks").glob("*/benchmark.json"))
    if len(benchmarks) != 8:
        raise ValueError("All eight training benchmarks are required before estimating compute")
    for checkpoint in benchmarks:
        state = json.loads(checkpoint.read_text())
        dataset = state["dataset"]
        per_epoch = state["seconds"] * math.ceil(TRAIN_SIZE[dataset] / 128) / state["batches"]
        # Clean per-epoch test validation is excluded from the checkpoint's train_seconds.
        # Include a conservative 10% allowance; startup/serialization covered by the range.
        add(f"training/{state['arch']}/{state['method']}", dataset,
            per_epoch * 20 * 5 * 1.1, "128 training batches of 128; scale to 20 full epochs × 5 seeds; +10% validation")

    # One real test batch of 64, all 20 attack steps and all rho candidates.
    for experiment in ("epsilon", "step_size", "rho", "restarts"):
        for spec, path in configurations(smoke / "raw/sensitivity" / experiment / "batches"):
            table = pd.read_csv(path)
            seconds = unique_attack_seconds(table)
            batches = math.ceil(TEST_SIZE[spec["dataset"]] / 64)
            # Estimate calibration from task wall minus all timed attacks, and scale
            # calibration from one training batch to four. Startup is overestimated.
            state_path = output / "state" / f"smoke__{experiment}__{spec['dataset']}_{spec['method']}_0.json"
            state = json.loads(state_path.read_text())
            wall = state["attempts"][-1]["elapsed_seconds"]
            setting_count = 3 if experiment in {"epsilon", "step_size"} else 1
            overhead = max(0., wall / setting_count - seconds)
            add(f"sweep/{experiment}/{spec['method']}", spec["dataset"],
                (seconds * batches + overhead * (1 if experiment == "rho" else 4)) * 5,
                "unique timed attacks per 64 images × full test batches × 5 seeds; separately scaled calibration/startup")

    manifest = json.loads((smoke / "raw/architecture/configurations.json").read_text())
    for run in manifest:
        spec = run["spec"]
        if spec["arch"] != "smallcnn_flat":
            continue  # full mode reuses the new nominal ResNet result
        seconds = unique_attack_seconds(pd.read_csv(run["batches"]))
        add(f"architecture/{spec['method']}", spec["dataset"],
            seconds * (math.ceil(TEST_SIZE[spec["dataset"]] / 64) + 4 * 29) * 5,
            "measured 64-image attack cost; full test and conservative 4 × 29 candidate calibration allowance; 5 seeds")

    for mode in ("confidence", "gradients"):
        for directory in sorted((smoke / "raw/attack_analysis" / mode).iterdir()):
            spec = json.loads((directory / "config.json").read_text())
            seconds = 0.
            for path in directory.glob("batch*_*.pt"):
                if "_clean.pt" in path.name or "_early" in path.name:
                    continue  # early timing accounted below, shared full-step runs excluded
                state = torch.load(path, map_location="cpu", weights_only=False)
                seconds += state.get("seconds", 0.) + state.get("trace_seconds", 0.)
            steps_seen = set()
            for path in directory.glob("batch*_early*.pt"):
                state = torch.load(path, map_location="cpu", weights_only=False)
                if state["steps"] not in steps_seen and state["steps"] != 20:
                    seconds += state["seconds"]
                    steps_seen.add(state["steps"])
            examples = TEST_SIZE[spec["dataset"]] if mode == "confidence" else 1000
            add(f"{mode}/{spec['method']}", spec["dataset"], seconds * math.ceil(examples / 64) * 5,
                "64 real images, PGD-20; unique attacks plus gradient trace seconds × test batches × 5 seeds")

    for path in sorted((smoke / "raw").glob("**/epoch0005.pt")):
        state = torch.load(path, map_location="cpu", weights_only=False)
        dataset = state["dataset"]
        history = pd.DataFrame(state["history"])
        train_batches = math.ceil(TRAIN_SIZE[dataset] * .9 / 128)
        val_batches = math.ceil(TRAIN_SIZE[dataset] * .1 / 128)
        multiplier = 5 if "/training_history/" in str(path) else 1
        add("pilots/" + str(path.parent.relative_to(smoke / "raw")), dataset,
            (history.train_seconds.sum() * train_batches + history.validation_seconds.sum() * val_batches) * multiplier,
            "5 capped epochs at one train/validation batch each × full held-out split sizes; clean histories × 5 seeds")

    table = pd.DataFrame(rows)
    table["projected_hours"] = table.projected_seconds / 3600
    table.to_csv(output / "estimate.csv", index=False)
    hours = float(table.projected_hours.sum())
    text = (f"# Pilot-based compute estimate\n\nDevice: {config['runtime']['gpu_type'] or config['device']}.\n\n"
        f"Full pipeline projection: **{hours:.2f} allocated device hours**, planning range "
        f"**{hours * .5:.2f}–{hours * 2:.2f} hours** (0.5–2×, a heuristic range, not a confidence interval).\n\n"
        "The estimate uses fresh, minimally trained smoke models and the actual attack grid. "
        "Learned activation reuse, batching, cold-start overhead, storage and GPU contention change runtime. "
        "Checkpoint training times exclude epoch validation; a 10% allowance is added. "
        "Calibration/startup is estimated separately, with conservative overcounting of shared early attacks. "
        "CPU report rendering and downloads are excluded. See estimate.csv for each scaling formula.\n\n"
        "The smoke result is a plumbing/gradient sanity check, never a five-seed scientific conclusion. "
        "Full mode trains 40 fresh models (20 epochs), evaluates both full test splits, four sweeps, "
        "20 full-test uncertainty cohorts and 20 × 1,000-image gradient cohorts, plus report pilots.\n\n"
        f"Resume full execution: `{sys.executable} scripts/run_project.py full --resume --output {output} "
        f"--device {config['device']} --workers {config['workers']} --data-dir {config['data_dir']}`\n")
    (output / "estimate.md").write_text(text)
    write_json(output / "smoke_passed.json", dict(projected_device_hours=hours,
        gpu_type=config["runtime"]["gpu_type"], smoke_is_scientific_result=False))
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sensitivity", "main", "architecture", "pilots", "figures", "audit", "benchmark"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--arch", default="resnet18")
    parser.add_argument("--method", default="clean")
    parser.add_argument("--lr", type=float, default=.1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.action == "benchmark":
        benchmark(args)
        return
    if args.action == "audit":
        audit(str(args.input), args.output, args.data_dir, args.device)
        return
    actions = {"sensitivity": sensitivity, "main": main_tables, "architecture": architecture,
               "pilots": pilots, "figures": figures}
    if args.action in {"sensitivity", "main", "pilots"}:
        actions[args.action](args.input, args.output, args.smoke)
    else:
        actions[args.action](args.input, args.output)


if __name__ == "__main__":
    main()
