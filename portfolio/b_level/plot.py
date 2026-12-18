"""Compact paired panels with seed-level t intervals."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from portfolio import plot_style as style
from portfolio.advanced.plot_training import TRAINING_STYLES

from .config import DATASETS, METHODS

TITLES = {"svhn": "SVHN", "cifar10": "CIFAR-10"}


def figures(summary, curves, output, mode):
    style.apply_style()
    style.plt.rcParams.update(
        {"font.size": 9, "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8}
    )
    handles = [
        Line2D([], [], color=c, marker=m, label=name.replace(" training", "").replace("PGD", "PGD-20"))
        for name, c, m, _ in (TRAINING_STYLES[k] for k in METHODS)
    ]
    note = "95% t intervals across seeds where n ≥ 2"
    if mode != "full":
        note = mode.upper() + " subset  ·  " + note

    def finish(fig, name):
        fig.legend(handles=handles, ncol=3, loc="upper center", fontsize=9)
        fig.text(0.5, 0.01, note, ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.045, 1, 0.91), pad=0.8)
        style.save(fig, output, name)

    for name, panels in [
        (
            "accuracy",
            [
                (
                    "Best validation checkpoint",
                    ["best_clean", "best_pgd", "best_spiking"],
                    ["Clean", "PGD-20", "Spiking-PGD"],
                    100,
                    "Test accuracy (%)",
                )
            ],
        ),
        (
            "cost",
            [
                ("Training", ["train_forward_macs"], ["MACs"], 1e-15, "PMAC"),
                ("Wall time", ["train_seconds"], ["Hours"], 1 / 3600, "Hours"),
                (
                    "Paired ratio",
                    ["relative_train_forward_macs", "relative_train_seconds"],
                    ["MACs", "Time"],
                    1,
                    "Relative to PGD",
                ),
            ],
        ),
        (
            "checkpoints",
            [
                (
                    "Validation",
                    ["best_validation", "final_validation"],
                    ["Best", "Final"],
                    100,
                    "PGD-20 (%)",
                ),
                ("Test", ["best_pgd", "final_pgd"], ["Best", "Final"], 100, "PGD-20 (%)"),
                ("Validation gap", ["gap"], ["Best − final"], 100, "Percentage points"),
            ],
        ),
    ]:
        single = len(panels) == 1
        fig, axes = style.plt.subplots(
            1 if single else 2,
            2 if single else len(panels),
            figsize=(7.2, 3.2 if single else 4.6),
            squeeze=False,
            sharey="all" if single else "col",
        )
        for i, d in enumerate(DATASETS):
            for j, (title, metrics, labels, scale, unit) in enumerate(panels):
                ax = axes[0, i] if single else axes[i, j]
                for k, method in enumerate(METHODS):
                    _, color, marker, _ = TRAINING_STYLES[method]
                    row = summary[(summary.dataset == d) & (summary.method == method)].iloc[0]
                    values = np.array([row[m + "_mean"] for m in metrics])
                    err = np.array([row[m + "_ci95_high"] for m in metrics]) - values
                    ax.errorbar(
                        np.arange(len(values)) + 0.21 * (k - 1),
                        values * scale,
                        yerr=err * scale if row.training_seeds > 1 else None,
                        fmt=marker,
                        color=color,
                        capsize=3,
                        markersize=5,
                    )
                ax.set(
                    xticks=range(len(labels)),
                    xticklabels=labels,
                    xlim=(-0.5, len(labels) - 0.5),
                    ylabel=unit,
                    title=TITLES[d] + (" · " + title if not single else ""),
                )
                if title == "Paired ratio":
                    ax.axhline(1, color="gray", lw=0.8, ls="--")
                ax.grid(axis="y", alpha=0.25)
        finish(fig, name)

    fig, axes = style.plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True, sharey="col")
    for i, d in enumerate(DATASETS):
        for j, metric in enumerate(("clean_accuracy", "robust_accuracy")):
            ax = axes[i, j]
            for method in METHODS:
                _, color, marker, line = TRAINING_STYLES[method]
                data = curves[(curves.dataset == d) & (curves.method == method)]
                ax.plot(
                    data.epoch,
                    data[metric + "_mean"] * 100,
                    color=color,
                    ls=line,
                    marker=marker,
                    ms=3,
                    lw=1.3,
                )
                ax.fill_between(
                    data.epoch,
                    data[metric + "_ci95_low"] * 100,
                    data[metric + "_ci95_high"] * 100,
                    color=color,
                    alpha=0.15,
                )
            ax.set_title(TITLES[d] + " · " + ("PGD-20" if j else "Clean"))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            ax.set_ylabel("Validation (%)")
            if i:
                ax.set_xlabel("Epoch")
            ax.grid(alpha=0.25)
    finish(fig, "trajectories")
