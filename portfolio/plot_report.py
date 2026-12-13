"""Export report figures from saved results using CPU-only Pandas and Matplotlib."""

import argparse
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import pandas as pd
from portfolio import plot_style

from portfolio.report_data import (
    ATTACKS, BUDGETS, DATASETS, EARLY, FULL, SPIKING, TEST_EXAMPLES, TRAINING,
    cohort_name, load_main, load_summary, load_threshold_batches,
)


STYLES = {attack: (style["label"], style["color"], style["marker"], style["linestyle"])
          for attack, style in plot_style.ATTACKS.items()}
ARCHITECTURES = {"resnet18": ("ResNet-18", ""), "smallcnn3": ("Small CNN", "//")}
ACCURACY = "Robust accuracy (%)"
COMPUTE = "Measured forward MACs (% of one Full PGD-20 run)"


def panels(title, xlabel, ylabel, *, percent=True, share_y=True):
    fig, axes = plot_style.create_panels(share_y=share_y)
    fig.suptitle(title)
    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)
    for index, (ax, (_, _, panel_title)) in enumerate(zip(axes.flat, plot_style.PANELS)):
        plot_style.format_panel(ax, index, panel_title)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            if ylabel == ACCURACY:
                ax.set_ylim(0, 100)
                ax.set_yticks([0, 20, 40, 60, 80, 100])
    return fig, axes.flat


def save(fig, output, name, attacks, note, extra_handles=()):
    handles = [
        Line2D([], [], color=STYLES[attack][1], marker=STYLES[attack][2],
               linestyle=STYLES[attack][3], label=STYLES[attack][0])
        for attack in attacks
    ]
    plot_style.finish(fig, title=fig._suptitle.get_text(), xlabel=fig._supxlabel.get_text(),
                      ylabel=fig._supylabel.get_text(), note=note,
                      handles=[*handles, *extra_handles])
    plot_style.save(fig, output, name)


def cohort_rows(data, dataset, method):
    return data.loc[(data["dataset"] == dataset) & (data["method"] == method)]


def unavailable(ax, message="Five-seed results unavailable"):
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center",
            color="#526071", fontsize=9)


def draw_line(ax, points, attack, x, metric, x_error=None):
    _, color, marker, line = STYLES[attack]
    ax.errorbar(
        x, points[f"{metric}_mean"] * 100, yerr=points[f"{metric}_sd"] * 100,
        xerr=x_error, color=color, marker=marker, linestyle=line,
        **plot_style.ERRORBAR_STYLE,
    )


def main_figures(data, output):
    fig, axes = panels(
        "Robust accuracy and measured attack compute · ResNet-18",
        COMPUTE, ACCURACY,
    )
    for ax, (dataset, method) in zip(axes, product(DATASETS, TRAINING)):
        rows = cohort_rows(data, dataset, method)
        if rows.empty:
            unavailable(ax)
        for attack in ATTACKS:
            budgets = [1.0] if attack == FULL else BUDGETS
            points = rows.loc[rows["attack"] == attack].set_index("target_budget").reindex(budgets)
            if points["compute_fraction_mean"].notna().any():
                draw_line(ax, points, attack, points["compute_fraction_mean"] * 100,
                          "robust_accuracy", x_error=points["compute_fraction_sd"] * 100)
        ax.set_xlim(0, 105)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    save(fig, output, "accuracy_vs_compute", ATTACKS,
         "Mean ± SD across five seeds. Points follow the 25%, 50%, 75% requested budget order.")

    fig, axes = panels(
        "Attack generation time · ResNet-18",
        "Requested forward MAC budget (% of Full PGD-20)", "Wall-clock time per test split (s)",
        percent=False, share_y="row",
    )
    for ax, (dataset, method) in zip(axes, product(DATASETS, TRAINING)):
        rows = cohort_rows(data, dataset, method)
        if rows.empty:
            unavailable(ax)
        for attack, offset in [(FULL, 0), (EARLY, -0.16), (SPIKING, 0.16)]:
            points = rows.loc[rows["attack"] == attack]
            if points.empty:
                continue
            positions = points["target_budget"] * 4 - 1 + offset
            ax.bar(positions, points["seconds_mean"], width=0.30, color=STYLES[attack][1],
                   yerr=points["seconds_sd"], capsize=3)
        ax.set_xticks(range(4), ["25%", "50%", "75%", "100%"])
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(bottom=0)
    handles = [Patch(facecolor=STYLES[attack][1], label=STYLES[attack][0]) for attack in ATTACKS]
    save(fig, output, "wall_clock_time", (),
         "Mean ± SD across five seeds. Blank positions lack five full-test runs.", handles)


def budget_rows(data, budget):
    return data.loc[
        ((data["attack"] == FULL) & (data["target_budget"] == 1))
        | ((data["attack"] != FULL) & (data["target_budget"] == budget))
    ]


def sweep_figure(data, output, name, title, field, ticks, labels, xlabel, metric,
                 attacks=ATTACKS, target=None):
    ylabel = ACCURACY if metric == "robust_accuracy" else COMPUTE
    fig, axes = panels(title, xlabel, ylabel)
    plotted = False
    for ax, (dataset, method) in zip(axes, product(DATASETS, TRAINING)):
        rows = cohort_rows(data, dataset, method)
        panel_has_points = False
        for attack in attacks:
            # Reindex to leave line gaps for missing settings.
            points = rows.loc[rows["attack"] == attack].set_index(field).reindex(ticks)
            if points[f"{metric}_mean"].notna().any():
                draw_line(ax, points, attack, ticks, metric)
                panel_has_points = True
        if target is not None and panel_has_points:
            ax.axhline(target * 100, color="0.55", linestyle=":", linewidth=1.4)
        if not panel_has_points:
            unavailable(ax)
        plotted |= panel_has_points
        if len(ticks) > 1:
            margin = (ticks[-1] - ticks[0]) * 0.05
            ax.set_xlim(ticks[0] - margin, ticks[-1] + margin)
        if labels is None:
            ax.xaxis.set_major_locator(MaxNLocator(5))
        else:
            ax.set_xticks(ticks, labels)
    if not plotted:
        plt.close(fig)
        print(f"{name}: no five-seed results to plot")
        return

    extra = [] if target is None else [
        Line2D([], [], color="0.55", linestyle=":", label="Requested budget")
    ]
    save(fig, output, name, attacks, "Mean ± SD across five seeds.", extra)


def budget_sweeps(data, output, experiment):
    if experiment == "epsilon":
        field, ticks, xlabel = "epsilon_255", [4, 8, 16], "Perturbation limit ε"
        fixed = "step size 2/255"
    else:
        field, ticks, xlabel = "step_size_255", [1, 2, 4], "Attack step size"
        fixed = "ε = 8/255"
    labels = [f"{tick}/255" for tick in ticks]
    for budget in BUDGETS:
        subset = budget_rows(data, budget)
        title = f"ResNet-18 · {budget:.0%} requested budget · {fixed}"
        suffix = f"{budget:.0%}".rstrip("%")
        sweep_figure(subset, output, f"accuracy_{suffix}", f"Robust accuracy · {title}",
                     field, ticks, labels, xlabel, "robust_accuracy")
        if experiment == "epsilon":
            sweep_figure(subset, output, f"compute_{suffix}", f"Measured compute · {title}",
                         field, ticks, labels, xlabel, "compute_fraction", target=budget)


def architecture_figures(data, output):
    # Both architectures must have five seeds for an attack to enter a comparison.
    keys = ["dataset", "method", "attack", "target_budget"]
    paired = data.groupby(keys)["arch"].transform("nunique").eq(len(ARCHITECTURES))
    if not paired.all():
        print("architecture: skipped attack configurations missing one architecture")
    data = data.loc[paired]
    if data.empty:
        return

    for budget, (metric, ylabel, scale) in product(BUDGETS, [
        ("robust_accuracy", ACCURACY, 100), ("forward_macs", "Measured forward GMACs per image", 1e-9),
    ]):
        subset = budget_rows(data, budget)
        if subset.empty:
            continue
        fig, axes = panels(
            f"Architecture comparison · {budget:.0%} requested budget · ε = 8/255",
            "Attack", ylabel, percent=(metric == "robust_accuracy"),
        )
        for ax, (dataset, method) in zip(axes, product(DATASETS, TRAINING)):
            rows = cohort_rows(subset, dataset, method)
            if rows.empty:
                unavailable(ax)
            # Divide absolute MACs by the test-set size before comparing models.
            scale_per_image = scale
            if metric == "forward_macs":
                scale_per_image /= TEST_EXAMPLES[dataset]
            for (arch, (_, hatch)), offset in zip(ARCHITECTURES.items(), [-0.17, 0.17]):
                points = rows.loc[rows["arch"] == arch].set_index("attack")
                for index, attack in enumerate(ATTACKS):
                    if attack in points.index:
                        point = points.loc[attack]
                        ax.bar(index + offset, point[f"{metric}_mean"] * scale_per_image,
                               width=0.32, color=STYLES[attack][1], hatch=hatch,
                               edgecolor="black", linewidth=0.5, capsize=3,
                               yerr=point[f"{metric}_sd"] * scale_per_image)
            ax.set_xticks(range(3), ["Full PGD-20", "Early-stopped\nPGD", "Spiking-PGD"])
            ax.set_ylim(bottom=0)
        handles = [Patch(facecolor="white", edgecolor="black", hatch=hatch, label=label)
                   for label, hatch in ARCHITECTURES.values()]
        save(fig, output, f"{metric}_{int(budget * 100)}", (),
             "Mean ± SD across five seeds. Full PGD-20 is the 100% reference.", handles)


def sensitivity_figures(data, output, experiment):
    if experiment in ("epsilon", "step_size"):
        budget_sweeps(data, output, experiment)
    elif experiment == "architecture":
        architecture_figures(data, output)
    else:
        if experiment == "rho":
            field, xlabel, labels = "rho", "Recomputation threshold ρ", None
            attacks = (SPIKING,)
            details = "ResNet-18 · ε = 8/255 · step size 2/255"
        else:
            field, xlabel, labels = "restarts", "Number of random starts", ["1", "3", "5"]
            attacks = (EARLY, SPIKING)
            details = "ResNet-18 · 25% requested per start · ε = 8/255"
        if not data["attack"].isin(attacks).any():
            print(f"{experiment}: no five-seed results for the requested attacks")
            return
        ticks = sorted(data.loc[data["attack"].isin(attacks), field].dropna().unique())
        if experiment == "restarts":
            ticks = [1, 3, 5]
        sweep_figure(data, output, "accuracy", f"Robust accuracy · {details}",
                     field, ticks, labels, xlabel, "robust_accuracy", attacks)
        cost = "Cumulative compute" if experiment == "restarts" else "Measured compute"
        sweep_figure(data, output, "compute", f"{cost} · {details}",
                     field, ticks, labels, xlabel, "compute_fraction", attacks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, help="Defaults to RESULTS_DIR/figures")
    args = parser.parse_args()
    if not args.results_dir.is_dir():
        parser.error(f"results directory does not exist: {args.results_dir}")
    output = args.output_dir or args.results_dir / "figures"

    data = load_main(args.results_dir)
    if not data.empty:
        main_figures(data, output / "main")
    for experiment in ("epsilon", "step_size", "rho", "restarts", "architecture"):
        root = args.results_dir / "sensitivity" / experiment
        summaries = sorted(path for path in root.glob("summary_*")
                           if (path / "aggregate.csv").is_file() and (path / "per_seed.csv").is_file())
        if len(summaries) > 1:
            print(f"{experiment}: skipped because multiple summary pairs exist under {root}")
            continue
        if summaries:
            print(f"{experiment}: reading {summaries[0]}")
            data = load_summary(summaries[0], experiment)
        elif experiment == "rho":
            data = load_threshold_batches(root)
        else:
            data = pd.DataFrame()
        if data.empty:
            print(f"{experiment}: no completed five-seed data to plot")
        else:
            sensitivity_figures(data, output / experiment, experiment)
    print(f"Report figure directory: {output}")


if __name__ == "__main__":
    main()
