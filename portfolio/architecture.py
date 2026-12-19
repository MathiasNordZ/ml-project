"""Evaluate the flatten-head SmallCNN and compare it with saved ResNet-18 runs."""
# OpenAI Codex reviewed how this architecture comparison extends the attack
# study and helped remove an unused import. Both architectures use the same
# post-attack accuracy definition so their results can be compared directly.

import argparse
import json
import math
from itertools import product
from pathlib import Path

import pandas as pd
import torch

from portfolio.common import SMALLCNN_ARCH, get_device, load_checkpoint_model
from portfolio.report_data import BUDGETS, DATASETS, EARLY, FULL, SPIKING, TEST_EXAMPLES, TRAINING
from portfolio.sensitivity import (
    BASE_EPSILON, BASE_STEP, DEFAULT_RHO_CANDIDATES, STEPS, atomic_write, run_configuration,
)

RESNET = "resnet18"
COHORT = ["dataset", "method", "seed"]
OPERATING_POINT = ["attack", "target_budget"]
EVALUATION_SETTINGS = {
    "batch_size": 64, "calibration_batches": 4, "steps_per_full_attack": STEPS, "max_batches": 0,
    "budgets": list(BUDGETS), "epsilon_255": BASE_EPSILON, "step_size_255": BASE_STEP,
}
SMALLCNN_RHO_CANDIDATES = DEFAULT_RHO_CANDIDATES + ",0.04,0.06,0.08,0.12,0.2,0.5,1"
BATCH_METRICS = ["steps", "compute_fraction", "compute_gap"]
METRICS = [
    "steps", "compute_fraction", "compute_gap", "selected_rho", "calibration_fraction",
    "clean_accuracy", "robust_accuracy", "attack_success_rate", "forward_macs", "seconds",
    "train_seconds", "train_gpu_hours", "trainable_parameters",
]


def checkpoint_info(directory, dataset, arch, method, seed):
    suffix = "_lr003" if (dataset, arch, method) == ("svhn", RESNET, "pgd") else ""
    path = (directory / f"{dataset}_{arch}_{method}_seed{seed}{suffix}.pt").resolve()
    stat = path.stat()
    return {
        "checkpoint": str(path), "checkpoint_bytes": stat.st_size,
        "checkpoint_mtime_ns": stat.st_mtime_ns,
    }


def reference_runs(folder, cohorts):
    """Find the nominal, full-test settings in the saved epsilon sweep."""
    runs = {}
    for metadata in sorted(folder.glob("*eps8_step2_*.json")):
        spec = json.loads(metadata.read_text())
        key = tuple(spec[field] for field in COHORT)
        path = metadata.with_suffix(".csv")
        if (
            key not in cohorts or spec["experiment"] != "epsilon" or spec["arch"] != RESNET
            or spec["format_version"] != 1 or not path.is_file()
            or any(spec[field] != value for field, value in EVALUATION_SETTINGS.items())
        ):
            continue
        if key in runs:
            raise ValueError(f"Multiple matching ResNet-18 runs for {key} in {folder}")
        runs[key] = (spec, path.resolve())
    if missing := sorted(cohorts - runs.keys()):
        raise ValueError(f"Missing nominal ResNet-18 results in {folder}: {missing}")
    return runs


def evaluate(args):
    if args.workers < 0 or args.max_batches < 0 or min(args.batch_size, args.calibration_batches) < 1:
        raise ValueError("Use positive batch and calibration sizes and nonnegative workers and batch cap")
    candidates = sorted(set(float(value) for value in args.rho_candidates.split(",")))
    if 0 not in candidates or any(not math.isfinite(rho) or rho < 0 for rho in candidates):
        raise ValueError("Rho candidates must be finite and nonnegative and include zero")
    args.rho_candidates = ",".join(map(str, candidates))
    args.budgets = list(BUDGETS)
    if not args.max_batches and (
        args.batch_size != EVALUATION_SETTINGS["batch_size"]
        or args.calibration_batches != EVALUATION_SETTINGS["calibration_batches"]
    ):
        raise ValueError("Full comparisons use the reference batch size and calibration subset")

    device = get_device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Choose CPU or CUDA for comparable attack timing")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use --device cpu for a capped smoke test.")
    profile = {
        **EVALUATION_SETTINGS,
        "experiment": "architecture", "data_dir": str(Path(args.data_dir).resolve()),
        "device": str(device), "torch": str(torch.__version__),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "workers": args.workers, "max_batches": args.max_batches, "batch_size": args.batch_size,
        "calibration_batches": args.calibration_batches, "rho_candidates": args.rho_candidates,
        "format_version": 1,
    }
    cohorts = set(product(args.datasets, args.methods, args.seeds))
    references = {} if args.max_batches else reference_runs(args.reference_batches, cohorts)
    configurations = []
    for dataset, method, seed in sorted(cohorts):
        for arch, directory in [(RESNET, args.reference_checkpoints), (SMALLCNN_ARCH, args.checkpoints)]:
            checkpoint = checkpoint_info(directory, dataset, arch, method, seed)
            name = Path(checkpoint["checkpoint"]).stem
            path = (args.run_dir / "batches" / f"{name}.csv").resolve()
            spec = dict(profile, dataset=dataset, method=method, seed=seed, arch=arch, **checkpoint)
            reuse = arch == RESNET and not args.max_batches
            if arch == SMALLCNN_ARCH and not args.max_batches:
                metadata = torch.load(checkpoint["checkpoint"], map_location="cpu")
                if metadata.get("training_config", {}).get("max_train_batches"):
                    raise ValueError(f"{name}: capped training is only suitable for a smoke test")
            if reuse:
                spec, path = references[dataset, method, seed]
                if (
                    Path(spec["checkpoint"]).name != Path(checkpoint["checkpoint"]).name
                    or spec["checkpoint_bytes"] != checkpoint["checkpoint_bytes"]
                    or spec["checkpoint_mtime_ns"] != checkpoint["checkpoint_mtime_ns"]
                    or spec["data_dir"] != profile["data_dir"]
                ):
                    raise ValueError(f"{path}: checkpoint or dataset provenance differs from the reference")
                spec = {**spec, **checkpoint}
            configurations.append({"spec": spec, "batches": str(path), "reuse": reuse})

    manifest = args.run_dir / "configurations.json"
    if manifest.exists() and json.loads(manifest.read_text()) != configurations:
        raise ValueError(f"{manifest} describes a different run. Choose another --run-dir.")
    atomic_write(manifest, lambda handle: json.dump(configurations, handle, indent=2))
    for run in configurations:
        spec, path = run["spec"], Path(run["batches"])
        if run["reuse"]:
            print(f"Reusing {path.name}")
            continue
        if path.exists() and json.loads(path.with_suffix(".json").read_text()) != spec:
            raise ValueError(f"{path} has mismatched evaluation metadata")
        run_configuration(spec, path, args, device)


def seed_results(run):
    spec, path = run["spec"], Path(run["batches"])
    checkpoint_path = Path(spec["checkpoint"])
    stat = checkpoint_path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (spec["checkpoint_bytes"], spec["checkpoint_mtime_ns"]):
        raise ValueError(f"{checkpoint_path} changed after this comparison was configured")
    model, checkpoint = load_checkpoint_model(checkpoint_path, torch.device("cpu"))
    identity = [*COHORT, "arch"]
    if any(checkpoint[key] != spec[key] for key in identity):
        raise ValueError(f"{checkpoint_path}: checkpoint identity differs from result metadata")
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    batches = pd.read_csv(path)
    if not batches["restarts"].eq(1).all():
        raise ValueError(f"{path}: expected single-restart results")
    reference = batches.loc[batches["attack"] == FULL].set_index("batch").sort_index()
    samples = reference["examples"]
    expected = TEST_EXAMPLES[spec["dataset"]]
    if spec["max_batches"]:
        expected = min(expected, spec["max_batches"] * spec["batch_size"])
    if (
        samples.sum() != expected or samples.index.tolist() != list(range(len(samples)))
        or not reference["compute_fraction"].eq(1).all() or not reference["steps"].eq(STEPS).all()
    ):
        raise ValueError(f"{path}: incomplete test sample or PGD-20 reference")
    counts = ["clean_correct", "robust_correct"]
    if (batches[counts].lt(0).any().any()
        or batches[counts].gt(batches["examples"], axis="index").any().any()):
        raise ValueError(f"{path}: invalid correct-prediction counts")
    points = {(FULL, 1.0)} | {
        (attack, budget) for attack, budget in product((EARLY, SPIKING), BUDGETS)
    }
    if set(batches[OPERATING_POINT].itertuples(index=False, name=None)) != points:
        raise ValueError(f"{path}: incomplete attack and budget grid")

    for (attack, budget), rows in batches.groupby(OPERATING_POINT):
        rows = rows.set_index("batch").sort_index()
        if (
            not rows["examples"].equals(samples)
            or not rows["clean_correct"].equals(reference["clean_correct"])
            or rows["rho"].nunique(dropna=False) != 1
            or rows["calibration_fraction"].nunique(dropna=False) != 1
        ):
            raise ValueError(f"{path}: inconsistent samples or calibration at {attack}, {budget}")
        robust_accuracy = rows["robust_correct"].sum() / expected
        yield {
            **{key: spec[key] for key in identity},
            "attack": attack, "target_budget": budget, "examples": expected,
            **{key: (rows[key] * samples).sum() / expected for key in BATCH_METRICS},
            "selected_rho": rows["rho"].iloc[0],
            "calibration_fraction": rows["calibration_fraction"].iloc[0],
            "clean_accuracy": rows["clean_correct"].sum() / expected,
            "robust_accuracy": robust_accuracy, "attack_success_rate": 1 - robust_accuracy,
            "forward_macs": rows["forward_macs"].sum(), "seconds": rows["seconds"].sum(),
            "train_seconds": checkpoint.get("train_seconds", math.nan),
            "train_gpu_hours": checkpoint.get("train_gpu_hours", math.nan),
            "trainable_parameters": parameters,
            "evaluation_device": spec["device"], "evaluation_hardware": spec["hardware"],
            "evaluation_torch": spec["torch"], "evaluation_workers": spec["workers"],
        }


def aggregate(rows, keys, metrics):
    groups = rows.groupby(keys)
    stats = groups[metrics].agg(["mean", "std"])
    stats.columns = [f"{metric}_{stat}" for metric in metrics for stat in ("mean", "sd")]
    return stats.assign(seed_count=groups.size()).reset_index()


def report(args):
    from portfolio.plot_architecture import plot

    runs = json.loads((args.run_dir / "configurations.json").read_text())
    seeds = pd.DataFrame(record for run in runs for record in seed_results(run))
    groups = ["dataset", "method", "arch"]
    summary = aggregate(seeds, [*groups, *OPERATING_POINT], METRICS)

    keys = [*groups, "seed", "target_budget"]
    columns = [*keys, "robust_accuracy", "compute_fraction"]
    paired = seeds.loc[seeds["attack"] == EARLY, columns].merge(
        seeds.loc[seeds["attack"] == SPIKING, columns], on=keys, validate="one_to_one",
        suffixes=("_early_pgd", "_spiking_pgd"),
    )
    paired["delta_ra"] = paired["robust_accuracy_early_pgd"] - paired["robust_accuracy_spiking_pgd"]
    paired["compute_difference"] = paired["compute_fraction_early_pgd"] - paired["compute_fraction_spiking_pgd"]
    delta = aggregate(paired, [*groups, "target_budget"], ["delta_ra", "compute_difference"])

    timing = seeds.loc[seeds["attack"] == FULL]
    timings = timing.assign(device_type=timing["evaluation_device"].str.split(":").str[0])
    runtime_fields = ["device_type", "evaluation_hardware", "evaluation_torch", "evaluation_workers"]
    comparable_runtime = len(timings[runtime_fields].drop_duplicates()) == 1
    for name, table in [("per_seed", seeds), ("aggregate", summary),
                        ("delta_per_seed", paired), ("delta_aggregate", delta)]:
        atomic_write(args.run_dir / f"{name}.csv", lambda handle: table.to_csv(handle, index=False))
    note = ("Capped smoke test. " if any(run["spec"]["max_batches"] for run in runs) else "")
    count = seeds["seed"].nunique()
    note += "One seed." if count == 1 else f"Mean ± sample SD across {count} seeds."
    plot(summary, delta, args.run_dir / "figures", note, comparable_runtime)
    print(f"Architecture report: {args.run_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("results/architecture_smallcnn"))
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--checkpoints", type=Path, default=Path("checkpoints/smallcnn_flat"))
    evaluation.add_argument("--reference-checkpoints", type=Path, default=Path("checkpoints"))
    evaluation.add_argument("--reference-batches", type=Path,
                            default=Path("results/sensitivity/epsilon/batches"))
    evaluation.add_argument("--data-dir", default="data")
    evaluation.add_argument("--device", default="cuda:0")
    evaluation.add_argument("--datasets", nargs="+", choices=tuple(DATASETS), default=list(DATASETS))
    evaluation.add_argument("--methods", nargs="+", choices=tuple(TRAINING), default=list(TRAINING))
    evaluation.add_argument("--seeds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    evaluation.add_argument("--batch-size", type=int, default=EVALUATION_SETTINGS["batch_size"])
    evaluation.add_argument("--workers", type=int, default=2)
    evaluation.add_argument("--calibration-batches", type=int,
                            default=EVALUATION_SETTINGS["calibration_batches"])
    evaluation.add_argument("--rho-candidates", default=SMALLCNN_RHO_CANDIDATES)
    evaluation.add_argument("--max-batches", type=int, default=0,
                            help="cap test batches and evaluate both models locally for a smoke test")
    commands.add_parser("report")
    args = parser.parse_args()
    try:
        if args.command == "evaluate":
            evaluate(args)
        else:
            report(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
