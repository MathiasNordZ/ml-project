"""Plot clean and robust held-out validation curves and aggregate seed outcomes."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import pandas as pd
import torch

from portfolio.advanced.common import configure, save_csv
from portfolio import plot_style
from portfolio.report_data import DATASETS


TRAINING_STYLES = {
    "clean": ("Standard training", "#009E73", "s", "-"),
    "fgsm_rs": ("FGSM-RS training", "#0072B2", "o", "-"),
    "pgd": ("PGD training", "#777777", "s", "--"),
    "spiking": ("Spiking-PGD training", "#D55E00", "D", "-"),
}


def report(directories, output):
    configure(output, {"runs": [str(p.resolve()) for p in directories]})
    histories = []
    outcomes = []
    protocols = {}
    pilot = False
    for directory in directories:
        checkpoints = sorted(directory.glob("epoch*.pt"))
        if not checkpoints:
            raise ValueError(f"No epoch checkpoints in {directory}")
        state = torch.load(checkpoints[-1], map_location="cpu")
        config = state["training_config"]
        pilot |= bool(config.get("stop_after_epochs"))
        protocol = {key: config[key] for key in (
            "epochs", "epsilon", "step_size", "validation_steps", "validation_restarts",
            "batch_size", "lr", "split_seed", "max_train_batches", "max_val_batches",
        )}
        protocol["split_sha256"] = state["split_sha256"]
        if state["dataset"] in protocols and protocols[state["dataset"]] != protocol:
            raise ValueError("Training runs have different data splits or comparison settings")
        protocols[state["dataset"]] = protocol
        history = pd.DataFrame(state["history"])
        history["run"] = directory.name
        history["rho_schedule"] = state["training_config"]["rho_schedule"]
        histories.append(history)
        best = history.loc[history["epoch"].eq(state["best_epoch"])].iloc[0]
        last = history.iloc[-1]
        outcomes.append({
            **{key: state[key] for key in ("dataset", "arch", "method", "seed")},
            "rho_schedule": state["training_config"]["rho_schedule"],
            "best_epoch": state["best_epoch"],
            "best_robust_accuracy": best["robust_accuracy"],
            "last_robust_accuracy": last["robust_accuracy"],
            "robust_overfitting_gap": best["robust_accuracy"] - last["robust_accuracy"],
            "train_seconds": history["train_seconds"].sum(),
            "validation_seconds": history["validation_seconds"].sum(),
            "train_forward_macs": history["train_forward_macs"].sum(),
            "validation_forward_macs": history["validation_forward_macs"].sum(),
        })
    data = pd.concat(histories, ignore_index=True)
    seeds = pd.DataFrame(outcomes)
    keys = ["dataset", "arch", "method", "rho_schedule"]
    if seeds.duplicated([*keys, "seed"]).any():
        raise ValueError("Duplicate configuration and seed")
    metrics = ["best_robust_accuracy", "last_robust_accuracy", "robust_overfitting_gap",
               "train_seconds", "validation_seconds", "train_forward_macs", "validation_forward_macs"]
    aggregate = seeds.groupby(keys)[metrics].agg(["mean", "std", "count"])
    aggregate.columns = ["_".join(col) for col in aggregate.columns]
    save_csv(output / "history.csv", data)
    save_csv(output / "per_seed.csv", seeds)
    save_csv(output / "aggregate.csv", aggregate.reset_index())
    cohorts = list(data.groupby(["dataset", "arch"]))
    fig, axes = plot_style.create_panels(rows=len(cohorts))
    for row, ((dataset, arch), history) in enumerate(cohorts):
        for (method, schedule), group in history.groupby(["method", "rho_schedule"]):
            stats = group.groupby("epoch")[["clean_accuracy", "robust_accuracy"]].agg(["mean", "std"])
            label, color, marker, line = TRAINING_STYLES[method]
            if method == "spiking":
                label += f" · {schedule}"
                line = "--" if schedule == "exponential" else "-"
            for column, (ax, metric) in enumerate(zip(axes[row], ("clean_accuracy", "robust_accuracy"))):
                mean = stats[metric]["mean"] * 100
                sd = stats[metric]["std"].fillna(0) * 100
                ax.errorbar(stats.index, mean, yerr=sd, label=label, color=color,
                            marker=marker, linestyle=line, **plot_style.ERRORBAR_STYLE)
                model_name = "SmallCNN" if arch == "smallcnn_flat" else "ResNet-18"
                plot_style.format_panel(ax, row * 2 + column,
                    f"{DATASETS[dataset]} · {model_name} · {metric.split('_')[0].capitalize()}")
                ax.set_ylim(0, 100)
                ax.set_yticks([0, 20, 40, 60, 80, 100])
                ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    entries = {}
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        entries.update(zip(labels, handles))
    seed_counts = data.groupby(["dataset", "arch", "method", "rho_schedule"])["seed"].nunique()
    if seed_counts.min() == seed_counts.max():
        count = seed_counts.iloc[0]
        note = f"Mean ± SD across {count} seeds." if count > 1 else "One seed."
    else:
        note = f"Mean ± SD across {seed_counts.min()}–{seed_counts.max()} seeds per method."
    if pilot:
        note = "Pilot histories. " + note
    plot_style.finish(fig, title="Clean and robust validation during training", xlabel="Epoch",
                      ylabel="Validation accuracy", note=note, handles=list(entries.values()))
    for extension in ("pdf", "png"):
        path = output / f"robust_overfitting.{extension}"
        if path.exists():
            raise FileExistsError(path)
        fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.runs, args.output)


if __name__ == "__main__":
    main()
