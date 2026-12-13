"""Read completed report data without importing the training or evaluation code."""

import json
from itertools import product
from math import isclose, isfinite
from pathlib import Path

import pandas as pd


DATASETS = {"cifar10": "CIFAR-10", "svhn": "SVHN"}
TRAINING = {"clean": "Standard training", "pgd": "Adversarial training"}
TEST_EXAMPLES = {"cifar10": 10_000, "svhn": 26_032}
SEEDS = set(range(5))
BUDGETS = (0.25, 0.50, 0.75)
FULL, EARLY, SPIKING = "full_pgd", "early_stopped_pgd", "spiking_pgd"
ATTACKS = (FULL, EARLY, SPIKING)
COHORT = ["dataset", "method"]
SUMMARY_KEYS = [
    "experiment", "dataset", "arch", "method", "epsilon_255", "step_size_255",
    "attack", "target_budget", "rho", "restarts",
]
METRICS = ["robust_accuracy", "compute_fraction", "seconds"]
BATCH_COLUMNS = ["batch", "examples", "robust_correct", "compute_fraction", "seconds", "steps"]


def cohort_name(dataset, method):
    return f"{DATASETS[dataset]} · {TRAINING[method]}"


def seed_statistics(rows, keys, metrics):
    """Keep distinct seeds 0–4 and compute sample SD after within-seed averaging."""
    if rows.duplicated(keys + ["seed"]).any():
        raise ValueError("Duplicate result for the same configuration and seed")
    groups = rows.groupby(keys, dropna=False)
    stats = groups[metrics].agg(["mean", "std"])
    stats.columns = [f"{metric}_{stat}" for metric in metrics for stat in ("mean", "sd")]
    complete = groups["seed"].agg(lambda seeds: set(seeds) == SEEDS)
    return stats.loc[complete].reset_index()


def read_batches(path, keys, dataset):
    """Reduce each recorded operating point only if it covers the full test split."""
    rows = pd.read_csv(path, usecols=[*keys, *BATCH_COLUMNS])
    if not rows["attack"].isin(ATTACKS).all():
        raise ValueError(f"{path}: unexpected attack name")
    if rows.duplicated([*keys, "batch"]).any():
        raise ValueError(f"{path}: duplicate attack/batch rows")
    measures = rows[BATCH_COLUMNS]
    if (
        not measures.map(isfinite).all().all()
        or (measures < 0).any().any()
        or (rows["examples"] == 0).any()
        or (rows["robust_correct"] > rows["examples"]).any()
        or (rows["compute_fraction"] > 1 + 1e-9).any()
    ):
        raise ValueError(f"{path}: invalid batch measurements")
    full = rows.loc[rows["attack"] == FULL].set_index("batch").sort_index()
    reference = full["examples"]
    if reference.sum() != TEST_EXAMPLES[dataset] or list(reference.index) != list(range(len(reference))):
        print(f"Skipped {path}: incomplete Full PGD test split")
        return
    if not full["compute_fraction"].eq(1).all() or not full["steps"].eq(20).all():
        raise ValueError(f"{path}: expected a 100% PGD-20 reference")

    for config, group in rows.groupby(keys, dropna=False):
        examples = group.set_index("batch")["examples"].sort_index()
        if not examples.equals(reference):
            continue
        total = examples.sum()
        yield {
            **dict(zip(keys, config)),
            "robust_accuracy": group["robust_correct"].sum() / total,
            "compute_fraction": (group["compute_fraction"] * group["examples"]).sum() / total,
            "seconds": group["seconds"].sum(),
        }


def load_main(results_dir):
    records = []
    # run_five_seeds.sh identifies the historical CIFAR-10 seed-0 files.
    cifar_seed_zero = {
        "clean": "clean_resnet18_equal_compute.csv",
        "pgd": "adv_resnet18_equal_compute.csv",
    }
    for dataset, method, seed in product(DATASETS, TRAINING, sorted(SEEDS)):
        # Match the revised SVHN PGD cohort used by the sensitivity experiments.
        suffix = "_lr003" if (dataset, method) == ("svhn", "pgd") else ""
        path = results_dir / f"{dataset}_resnet18_{method}_seed{seed}{suffix}.csv"
        if (dataset, seed) == ("cifar10", 0) and not path.is_file():
            path = results_dir / cifar_seed_zero[method]
        if not path.is_file():
            print(f"Main results: missing {path}")
            continue
        for row in read_batches(path, ["attack", "target_budget"], dataset):
            # A comma-separated label means these budgets used the very same run.
            for budget in str(row["target_budget"]).split(","):
                budget = float(budget)
                if budget not in (*BUDGETS, 1) or (row["attack"] == FULL and budget != 1):
                    raise ValueError(f"{path}: unexpected budget {budget}")
                records.append({
                    **row, "dataset": dataset, "method": method, "seed": seed,
                    "target_budget": budget,
                })

    if not records:
        return pd.DataFrame()

    rows = pd.DataFrame(records)
    keys = [*COHORT, "attack", "target_budget"]
    for dataset, method, attack, budget in product(DATASETS, TRAINING, ATTACKS, (*BUDGETS, 1)):
        if (attack == FULL) != (budget == 1):
            continue  # At 100%, the reference is Full PGD.
        group = rows.loc[
            (rows["dataset"] == dataset) & (rows["method"] == method)
            & (rows["attack"] == attack) & (rows["target_budget"] == budget)
        ]
        if set(group["seed"]) != SEEDS:
            print(f"Main results: skipped {cohort_name(dataset, method)}, "
                  f"{attack}, {budget:.0%} ({group['seed'].nunique()}/5 full-test seeds)")
    return seed_statistics(rows, keys, METRICS)


def load_summary(folder, experiment):
    """Check the two saved sensitivity tables against each other before plotting."""
    metrics = METRICS + (["forward_macs"] if experiment == "architecture" else [])
    stat_columns = [f"{metric}_{stat}" for metric in metrics for stat in ("mean", "sd")]
    per_seed = pd.read_csv(
        folder / "per_seed.csv", usecols=[*SUMMARY_KEYS, "seed", "examples", *metrics],
    )
    aggregate = pd.read_csv(
        folder / "aggregate.csv", usecols=[*SUMMARY_KEYS, "seed_count", *stat_columns],
    )
    allowed = {
        "experiment": [experiment], "dataset": DATASETS, "method": TRAINING,
        "arch": ["resnet18", "smallcnn3"] if experiment == "architecture" else ["resnet18"],
        "attack": ATTACKS, "seed": SEEDS,
        "epsilon_255": [4, 8, 16] if experiment == "epsilon" else [8],
        "step_size_255": [1, 2, 4] if experiment == "step_size" else [2],
        "restarts": [1, 3, 5] if experiment == "restarts" else [1],
    }
    for column, choices in allowed.items():
        if not per_seed[column].isin(choices).all():
            raise ValueError(f"{folder}: unexpected {column} in per_seed.csv")

    full = per_seed["attack"] == FULL
    budget = per_seed["target_budget"]
    rho = per_seed["rho"]
    if experiment == "rho":
        valid = budget[~full].isna().all() and rho[~full].map(isfinite).all() and rho[~full].ge(0).all()
    else:
        targets = [0.25] if experiment == "restarts" else BUDGETS
        valid = budget[~full].isin(targets).all() and rho[~full].isna().all()
    if not valid or not budget[full].eq(1).all() or not rho[full].isna().all():
        raise ValueError(f"{folder}: unexpected requested budget or threshold")

    values = per_seed[metrics]
    if (
        not values.map(isfinite).all().all() or (values < 0).any().any()
        or not per_seed["robust_accuracy"].le(1).all()
        or not per_seed.loc[full, "compute_fraction"].eq(per_seed.loc[full, "restarts"]).all()
        or not per_seed["compute_fraction"].le(per_seed["restarts"] + 1e-9).all()
    ):
        raise ValueError(f"{folder}: invalid seed measurements")

    full_test = per_seed["examples"].eq(per_seed["dataset"].map(TEST_EXAMPLES))
    counts = per_seed.groupby(SUMMARY_KEYS, dropna=False).size().rename("count").reset_index()
    checked = aggregate.merge(counts, on=SUMMARY_KEYS, how="outer", validate="one_to_one")
    if not checked["seed_count"].eq(checked["count"]).all():
        raise ValueError(f"{folder}: aggregate.csv and per_seed.csv disagree on seed counts")
    stats = seed_statistics(per_seed.loc[full_test], SUMMARY_KEYS, metrics)
    checked = stats.merge(aggregate, on=SUMMARY_KEYS, suffixes=("", "_saved"))
    for column in stat_columns:
        if not all(isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
                   for a, b in zip(checked[column], checked[f"{column}_saved"])):
            raise ValueError(f"{folder}: aggregate.csv and per_seed.csv disagree on {column}")
    skipped = len(aggregate) - len(stats)
    if skipped:
        print(f"{experiment}: skipped {skipped} configurations without five full-test seeds")
    return stats


def load_threshold_batches(folder):
    """Use atomically published runs while the overall threshold summary is pending."""
    records = []
    profiles = set()
    for path in sorted(folder.glob("batches/*.csv")):
        metadata = path.with_suffix(".json")
        if not metadata.is_file():
            continue
        spec = json.loads(metadata.read_text())
        dataset, method, seed = (spec[field] for field in (*COHORT, "seed"))
        if (
            (spec["experiment"], spec["arch"], spec["epsilon_255"], spec["step_size_255"])
            != ("rho", "resnet18", 8, 2)
            or spec["max_batches"] != 0 or spec["steps_per_full_attack"] != 20
            or dataset not in DATASETS or method not in TRAINING or seed not in SEEDS
        ):
            continue
        suffix = "_lr003" if (dataset, method) == ("svhn", "pgd") else ""
        if Path(spec["checkpoint"]).name != f"{dataset}_resnet18_{method}_seed{seed}{suffix}.pt":
            continue
        thresholds = tuple(sorted(float(value) for value in spec["rho_candidates"].split(",")))
        profiles.add((spec["hardware"], spec["device"], spec["batch_size"], thresholds))
        points = [row for row in read_batches(path, ["attack", "rho", "restarts"], dataset)
                  if row["attack"] == SPIKING and row["restarts"] == 1]
        if {row["rho"] for row in points} != set(thresholds):
            print(f"rho: skipped incomplete threshold sweep {path.name}")
            continue
        records.extend({**row, "dataset": dataset, "method": method, "seed": seed}
                       for row in points)

    if not records:
        return pd.DataFrame()
    if len(profiles) != 1:
        raise ValueError(f"{folder}: multiple threshold run profiles; use a matching summary")
    rows = pd.DataFrame(records)
    for dataset, method in product(DATASETS, TRAINING):
        count = rows.loc[(rows["dataset"] == dataset) & (rows["method"] == method), "seed"].nunique()
        if count < len(SEEDS):
            print(f"rho: skipped {cohort_name(dataset, method)} ({count}/5 completed sweeps)")
    return seed_statistics(rows, [*COHORT, "attack", "rho"], METRICS)
