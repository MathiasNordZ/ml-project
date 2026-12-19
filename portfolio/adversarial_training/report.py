"""CPU-only paired seed summaries, compact table fragments and projections."""
# OpenAI Codex documented the paired cost and overfitting calculations and
# checked the CPU rebuild against archived tables. The summary uses 95% Student
# t intervals for seed means, with half-widths printed after the ± sign.

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from portfolio.attack_analysis.report import aggregate_seeds

from .config import plan
from .plot import figures

KEYS = ["dataset", "method"]
COSTS = [
    "train_seconds",
    "train_forward_macs",
    "validation_seconds",
    "validation_forward_macs",
    "attack_macs",
]


def summarize(frame):
    """Pair each method with PGD training on the same dataset and seed.

    Return the augmented seed rows and their aggregate. Pair before averaging
    so each cost ratio has the corresponding seed's PGD cost as denominator.
    """
    baseline = frame[frame.method == "pgd"].set_index(["dataset", "seed"])
    peers = baseline.loc[frame.set_index(["dataset", "seed"]).index].reset_index(drop=True)
    frame = frame.reset_index(drop=True).copy()
    for metric in ("train_seconds", "train_forward_macs"):
        frame["relative_" + metric] = frame[metric] / peers[metric]
    for metric in (
        "best_pgd",
        "best_clean",
        "best_spiking",
        "final_pgd",
        "final_spiking",
        "final_clean",
    ):
        frame[metric + "_minus_pgd_training"] = frame[metric] - peers[metric]
    metrics = [k for k in frame if k not in KEYS + ["seed"]]
    return frame, aggregate_seeds(frame, KEYS, metrics)


def table(summary):
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\hline",
        r"Dataset & Metric & FGSM-RS & PGD-20 & Spiking-PGD \\",
        r"\hline",
    ]
    for name, group in summary.groupby("dataset"):
        for label, metric, scale in [
            ("Best clean (\\%)", "best_clean", 100),
            ("Best PGD (\\%)", "best_pgd", 100),
            ("Best spike (\\%)", "best_spiking", 100),
            ("Final clean (\\%)", "final_clean", 100),
            ("Final PGD (\\%)", "final_pgd", 100),
            ("Final spike (\\%)", "final_spiking", 100),
            ("Best val. (\\%)", "best_validation", 100),
            ("Final val. (\\%)", "final_validation", 100),
            ("Gap (pp)", "gap", 100),
            ("Best epoch", "best_epoch", 1),
            ("Train (h)", "train_seconds", 1 / 3600),
            ("Train (PMAC)", "train_forward_macs", 1e-15),
            ("Val. (h)", "validation_seconds", 1 / 3600),
            ("Val. (PMAC)", "validation_forward_macs", 1e-15),
            ("Time ratio", "relative_train_seconds", 1),
            ("MAC ratio", "relative_train_forward_macs", 1),
            ("Attack fraction", "attack_fraction", 1),
            ("Best test fraction", "best_fraction", 1),
            ("Final test fraction", "final_fraction", 1),
        ]:
            cells = []
            for method in ("fgsm_rs", "pgd", "spiking"):
                r = group[group.method == method].iloc[0]
                mean = r[metric + "_mean"]
                value = f"{mean * scale:.2f}"
                if r[metric + "_n"] > 1:
                    value += r" $\pm$ " + f"{(r[metric + '_ci95_high'] - mean) * scale:.2f}"
                cells.append(value)
            lines.append(
                " & ".join([name + " ($n=" + str(group.training_seeds.iloc[0]) + "$)", label, *cells])
                + r" \\"
            )
        lines.append(r"\hline")
    return "\n".join(lines + [r"\end{tabular}", ""])


def projection(row, probe, size):
    estimates = {}
    for phase in ("train", "validation"):
        examples = row["training_examples" if phase == "train" else "validation_examples"]
        batches = math.ceil(probe["training_size" if phase == "train" else "validation_size"] / 128)
        estimates[phase] = row[phase + "_seconds"] * batches / (examples / 128) * 20 * 5 / 3600
    estimates["evaluation"] = row["test_seconds_per_batch"] * math.ceil(size / 128) * 2 * 5 / 3600
    return estimates


def rebuild(root, cfg, jobs):
    """Rebuild tables and figures from completed jobs without loading model weights.

    For a full run, cfg and jobs come from configuration.json and plan.json.
    Each training and evaluation record in raw/ needs a matching hash receipt
    in state/. The role files link best and final epochs to those evaluations.
    """
    from .run import TEST_SIZE, atomic_text, read, result

    if not jobs or jobs != plan(cfg["seeds"]):
        raise ValueError("Missing or invalid plan")
    rows, epochs, estimates = [], [], []
    for job in jobs:
        key = job["id"]
        trained = result(root, "train_" + key, False)
        roles = read(root / "state" / ("roles_" + key + ".json"))
        history = trained["history"]
        epochs.extend(history)
        if (
            roles["best"] != trained["best"]
            or roles["final"] not in (trained["final"], trained["best"])
            or len(history) != trained["final"]
            or any(h[k] != job[k] for h in history for k in KEYS + ["seed"])
        ):
            raise ValueError(f"Inconsistent history for {key}")
        # Measure the validation decline within each run. Selecting a maximum
        # can produce a positive gap even when the curve merely fluctuates.
        best = history[trained["best"] - 1]["robust_accuracy"]
        final = history[-1]["robust_accuracy"]
        row = {k: job[k] for k in KEYS + ["seed"]}
        row.update(
            best_epoch=trained["best"],
            final_epoch=len(history),
            best_validation=best,
            final_validation=final,
            gap=best - final,
        )
        for metric in COSTS + ["training_examples", "validation_examples"]:
            row[metric] = sum(h[metric] for h in history)
        row["attack_fraction"] = row["attack_macs"] / sum(
            h["attack_macs"] / h["attack_fraction"] for h in history
        )
        evaluations = {}
        for role in ("best", "final"):
            epoch = roles[role]
            data = result(root, f"eval_{key}_{epoch}", False)
            if (
                not 0
                <= min(data["pgd"], data["spiking"])
                <= max(data["pgd"], data["spiking"])
                <= data["clean"]
                <= 1
                or not 0 < data["fraction"] <= 1
                or data["rho"] != cfg["eval_rho"]
                or (cfg["mode"] == "full" and data["examples"] != TEST_SIZE[job["dataset"]])
            ):
                raise ValueError(f"Invalid evaluation for {key}")
            evaluations[epoch] = data
            for metric in ("clean", "pgd", "spiking", "fraction", "rho"):
                row[role + "_" + metric] = data[metric]
        row["test_seconds"] = sum(e["seconds"] for e in evaluations.values())
        row["test_seconds_per_batch"] = row["test_seconds"] / sum(
            math.ceil(e["examples"] / 128) for e in evaluations.values()
        )
        if cfg["mode"] == "benchmark":
            name = job["dataset"]
            estimates.append(
                dict(
                    dataset=name,
                    method=job["method"],
                    **projection(row, result(root, "probe_" + name), TEST_SIZE[name]),
                )
            )
        rows.append(row)
    seeds, summary = summarize(pd.DataFrame(rows))
    history = pd.DataFrame(epochs)
    curves = aggregate_seeds(history, KEYS + ["epoch"], ["clean_accuracy", "robust_accuracy"])
    output = root / "reports"
    output.mkdir(exist_ok=True)
    for name, frame in [
        ("per_seed", seeds),
        ("aggregate", summary),
        ("epochs", history),
        ("curves", curves),
    ]:
        atomic_text(output / (name + ".csv"), frame.to_csv(index=False))
    atomic_text(output / "summary.tex", table(summary))
    if estimates:
        frame = pd.DataFrame(estimates).groupby(KEYS)[["train", "validation", "evaluation"]].mean()
        totals = frame.sum()
        atomic_text(root / "estimate.csv", frame.to_csv())
        message = (
            f"Projected hours for 30 runs, 20 epochs and two test checkpoints each\n\n"
            f"{totals.to_string()}\n\nTotal {totals.sum():.2f} h. Linear batch scaling "
            "includes loader startup and excludes checkpoint I/O and retries.\n"
        )
        atomic_text(root / "estimate.md", message)
        print(message)
    out = root / "figures"
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        figures(summary, curves, Path(tmp), cfg["mode"])
        for file in Path(tmp).iterdir():
            file.replace(out / file.name)
    print(f"Reports ready at {output}")
