"""Render learning-rate diagnosis tables with the shared sensitivity visuals."""

import argparse
from pathlib import Path

import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

from portfolio import plot_style
from portfolio.report_data import DATASETS


def plot_run(directory, output):
    data = pd.read_csv(directory / "epochs.csv")
    datasets = data["dataset"].unique()
    if len(datasets) != 1:
        raise ValueError("Use one dataset per diagnostic figure")
    dataset = datasets[0]
    fig, axes = plot_style.create_panels(share_y=False)
    metrics = [
        ("clean_accuracy", "Clean validation accuracy", 100, "Accuracy"),
        ("robust_accuracy", "PGD-20 robust validation accuracy", 100, "Accuracy"),
        ("train_loss", "Adversarial training loss", 1, "Cross-entropy"),
        ("feature_gradient_norm_mean", "Feature parameter gradient norm", 1, "Mean minibatch L2 norm"),
    ]
    colors = ["#777777", "#0072B2", "#D55E00", "#009E73"]
    markers = ["s", "o", "D", "^"]
    for (lr, rows), color, marker in zip(data.groupby("lr_initial", sort=False), colors, markers):
        rows = rows.sort_values("epoch")
        for ax, (metric, title, scale, ylabel) in zip(axes.flat, metrics):
            ax.errorbar(rows["epoch"], rows[metric] * scale, color=color, marker=marker,
                        label=f"Learning rate {lr:g}", **plot_style.ERRORBAR_STYLE)
    for index, (ax, (metric, title, scale, ylabel)) in enumerate(zip(axes.flat, metrics)):
        plot_style.format_panel(ax, index, title)
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if scale == 100:
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axes[1, 1].set_yscale("symlog", linthresh=.001)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    plot_style.finish(fig, title=f"{DATASETS[dataset]} · SmallCNN learning-rate diagnosis",
                      xlabel="Epoch", ylabel="",
                      note="Seed 0. Five-epoch pilots with a held-out validation split.", handles=handles)
    plot_style.save(fig, output, f"{dataset}_learning_rate_diagnosis")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, default=[
        Path("results/diagnostics/cifar10_smallcnn_pgd10_lr_seed0"),
        Path("results/diagnostics/svhn_smallcnn_pgd10_lr_seed0"),
    ])
    parser.add_argument("--output-dir", type=Path, default=Path("figures/diagnostics_v2"))
    args = parser.parse_args()
    for directory in args.runs:
        plot_run(directory, args.output_dir)


if __name__ == "__main__":
    main()
