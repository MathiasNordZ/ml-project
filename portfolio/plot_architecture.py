"""Plot architecture results using the existing sensitivity figure style."""
# OpenAI Codex aligned the five-seed caption with the architecture report so
# regenerated figures identify the error bars as sample standard deviations.

import argparse
import json
from itertools import product
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import pandas as pd

from scripts import plot_sensitivity as sensitivity_style
from portfolio import plot_style
from portfolio.report_data import BUDGETS, DATASETS, FULL, TRAINING


ATTACKS = plot_style.ATTACKS
ARCHITECTURES = {
    "resnet18": ("ResNet-18", "-", True),
    "smallcnn_flat": ("SmallCNN", "--", False),
}
COHORTS = tuple(product(DATASETS, TRAINING))
BUDGET_LABELS = [f"{budget:.0%}" for budget in (*BUDGETS, 1)]


def panels():
    fig, axes = plot_style.create_panels()
    for index, (ax, (_, _, title)) in enumerate(zip(axes.flat, plot_style.PANELS)):
        plot_style.format_panel(ax, index, title)
    return fig, axes


def architecture_handles():
    return [
        Line2D([], [], label=label, color="#555555", marker="o", linestyle=line,
               markerfacecolor="#555555" if filled else "white", markersize=5)
        for label, line, filled in ARCHITECTURES.values()
    ]


def attack_handles():
    return plot_style.attack_handles()


def save(fig, output, name, title, xlabel, ylabel, note, handles):
    plot_style.finish(fig, title=title, xlabel=xlabel, ylabel=ylabel, note=note, handles=handles)
    plot_style.save(fig, output, name)


def errorbar(ax, x, y, sd, attack, arch, *, xerr=None, offset=0., connect=True):
    style = ATTACKS[attack]
    _, line, filled = ARCHITECTURES[arch]
    ax.errorbar(
        x + offset, y, yerr=sd.fillna(0), xerr=xerr,
        color=style["color"], marker=style["marker"],
        linestyle=line if connect else "none",
        **{**plot_style.ERRORBAR_STYLE,
           "markerfacecolor": style["color"] if filled else "white",
           "markeredgecolor": "white" if filled else style["color"]},
    )


def plot(summary, delta, output, note, comparable_runtime):
    fig, axes = panels()
    for ax, (dataset, method) in zip(axes.flat, COHORTS):
        rows = sensitivity_style.panel_data(summary, dataset, method)
        for arch, attack in product(ARCHITECTURES, ATTACKS):
            points = rows.loc[(rows["arch"] == arch) & (rows["attack"] == attack)]
            points = points.sort_values("compute_fraction_mean")
            if not points.empty:
                errorbar(ax, points["compute_fraction_mean"] * 100,
                         points["robust_accuracy_mean"] * 100,
                         points["robust_accuracy_sd"] * 100, attack, arch,
                         xerr=points["compute_fraction_sd"].fillna(0) * 100)
        ax.set_xlim(0, 110)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    sensitivity_style.set_y_limits(axes, "robust_pct")
    save(fig, output, "robust_accuracy_vs_compute", "Attack effectiveness across architectures",
         "Achieved forward MACs (% of each model’s Full PGD-20)", "Robust accuracy", note,
         [*attack_handles(), *architecture_handles()])

    fig, axes = panels()
    for ax, (dataset, method) in zip(axes.flat, COHORTS):
        rows = sensitivity_style.panel_data(delta, dataset, method)
        ax.axhline(0, color="#777777", linestyle=":", linewidth=1.)
        for arch, (_, line, filled) in ARCHITECTURES.items():
            points = rows.loc[rows["arch"] == arch].sort_values("target_budget")
            if points.empty:
                continue
            ax.errorbar(
                points["target_budget"] * 100, points["delta_ra_mean"] * 100,
                yerr=points["delta_ra_sd"].fillna(0) * 100,
                color="#555555", marker="o", linestyle=line,
                **{**plot_style.ERRORBAR_STYLE,
                   "markerfacecolor": "#555555" if filled else "white",
                   "markeredgecolor": "white" if filled else "#555555"},
            )
        ax.set_xticks([25, 50, 75])
        ax.set_xlim(20, 80)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    save(fig, output, "delta_robust_accuracy", "Paired attack effectiveness across architectures",
         "Requested forward MAC budget", "Early-stopped PGD − Spiking-PGD (pp)", note,
         architecture_handles())

    if not comparable_runtime:
        print("Runtime comparison omitted because evaluation settings differ.")
        return
    fig, axes = panels()
    for ax, (dataset, method) in zip(axes.flat, COHORTS):
        rows = sensitivity_style.panel_data(summary, dataset, method)
        for arch, arch_offset in zip(ARCHITECTURES, (-.7, .7)):
            for attack, attack_offset in zip(ATTACKS, (0., -2., 2.)):
                points = rows.loc[(rows["arch"] == arch) & (rows["attack"] == attack)]
                if not points.empty:
                    errorbar(ax, points["target_budget"] * 100, points["seconds_mean"],
                             points["seconds_sd"], attack, arch,
                             offset=arch_offset + attack_offset, connect=False)
        ax.set_xticks([25, 50, 75, 100])
        ax.set_xlim(20, 105)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    sensitivity_style.set_y_limits(axes, "attack_time")
    save(fig, output, "attack_runtime", "Attack generation time across architectures",
         "Requested forward MAC budget", "Runtime per test split (seconds)", note,
         [*attack_handles(), *architecture_handles()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        default=Path("results/architecture_smallcnn_corrected_v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures/architecture_v2"))
    args = parser.parse_args()
    summary = pd.read_csv(args.run_dir / "aggregate.csv")
    delta = pd.read_csv(args.run_dir / "delta_aggregate.csv")
    seeds = pd.read_csv(args.run_dir / "per_seed.csv")
    count = seeds["seed"].nunique()
    note = "Mean ± sample SD across 5 seeds." if count == 5 else f"{count} seed(s)."
    manifest = args.run_dir / "configurations.json"
    if manifest.exists():
        if any(run["spec"]["max_batches"] for run in json.loads(manifest.read_text())):
            note = "Capped smoke test. " + note
    timing = seeds.loc[seeds["attack"] == FULL].copy()
    timing["device_type"] = timing["evaluation_device"].str.split(":").str[0]
    fields = ["device_type", "evaluation_hardware", "evaluation_torch", "evaluation_workers"]
    comparable = not timing.empty and len(timing[fields].drop_duplicates()) == 1
    plot(summary, delta, args.output_dir, note, comparable)


if __name__ == "__main__":
    main()
