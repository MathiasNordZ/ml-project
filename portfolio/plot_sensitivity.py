"""Plot saved sensitivity summaries without importing or running the evaluator.

Install plotting dependencies with `uv pip install --python .venv/bin/python seaborn pandas`. Run
`python -m portfolio.plot_sensitivity --summary-dir PATH` from the project root.
"""
# OpenAI Codex checked the uncertainty labels. The paired scatter uses a 95%
# t interval for within-seed differences. The accuracy and cost bars show sample SD.

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from scipy.stats import t
import seaborn as sns
from portfolio import plot_style


ROOT = Path("results/sensitivity/epsilon")
DATASETS = {"cifar10": "CIFAR-10", "svhn": "SVHN"}
TRAINING = {"clean": "Standard training", "pgd": "Adversarial training"}
# Retain all of the evaluator's grouping fields even when they are fixed or
# blank in an epsilon sweep. Threshold and restart sweeps use rho and restarts.
CONFIG = [
    "experiment", "dataset", "arch", "method", "epsilon_255", "step_size_255",
    "attack", "target_budget", "rho", "restarts",
]
PAIR = [field for field in CONFIG if field != "attack"]
FULL = "full_pgd"
EARLY = "early_stopped_pgd"
SPIKING = "spiking_pgd"
ATTACKS = {attack: (style["label"], style["color"], style["marker"], style["linestyle"])
           for attack, style in plot_style.ATTACKS.items()}
METRICS = {
    "robust_accuracy": ("accuracy_pct", 100),
    "compute_fraction": ("compute_pct", 100),
    "seconds": ("seconds", 1),
}
BUDGETS = (0.25, 0.50, 0.75)
SEEDS = tuple(range(5))
INK = "#222222"
MUTED = "#555555"
GRID = "#D5D5D5"


@dataclass(frozen=True)
class SweepAxis:
    field: str
    label: str
    values: tuple
    suffix: str = ""

    def tick(self, value):
        return f"{value:g}{self.suffix}"


EPSILON = SweepAxis("epsilon_255", "Perturbation limit ε", (4, 8, 16), "/255")


def read_summary(path, fields):
    frame = pd.read_csv(path)
    missing = set(fields) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns {sorted(missing)}")
    return frame[fields]


def check_grid(actual, expected, keys, filename):
    duplicates = actual.loc[actual.duplicated(keys, keep=False), keys]
    if not duplicates.empty:
        raise ValueError(f"{filename} contains a duplicate row for {duplicates.iloc[0].to_dict()}")
    joined = expected[keys].merge(actual[keys], on=keys, how="outer", indicator=True)
    for status, description in (("left_only", "missing"), ("right_only", "unexpected")):
        bad = joined.loc[joined["_merge"] == status, keys]
        if not bad.empty:
            raise ValueError(
                f"{filename} has {len(bad)} {description} configurations. "
                f"First example {bad.iloc[0].to_dict()}"
            )


def epsilon_grid():
    conditions = [(FULL, 1.0), *product((EARLY, SPIKING), BUDGETS)]
    return pd.DataFrame.from_records(
        (
            ("epsilon", dataset, "resnet18", method, epsilon, 2, attack, budget, np.nan, 1)
            for dataset, method, epsilon, (attack, budget) in product(
                DATASETS, TRAINING, EPSILON.values, conditions
            )
        ),
        columns=CONFIG,
    )


def load_summaries(summary_dir, grid, seeds):
    """Validate the requested design and reconcile aggregate and per-seed data."""
    stats = [f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "sd")]
    aggregate = read_summary(summary_dir / "aggregate.csv", CONFIG + ["seed_count", *stats])
    per_seed = read_summary(summary_dir / "per_seed.csv", CONFIG + ["seed", *METRICS])
    check_grid(aggregate, grid, CONFIG, "aggregate.csv")
    check_grid(
        per_seed, grid.merge(pd.DataFrame({"seed": seeds}), how="cross"),
        CONFIG + ["seed"], "per_seed.csv",
    )

    values = per_seed[list(METRICS)].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values.to_numpy()).all() or (values < 0).any().any():
        raise ValueError("per_seed.csv must contain finite, nonnegative measurements")
    if (values["robust_accuracy"] > 1).any():
        raise ValueError("per_seed.csv robust_accuracy must be a fraction in [0, 1]")
    per_seed = per_seed.assign(**values)
    grouped = per_seed.groupby(CONFIG, dropna=False)
    recomputed = grouped[list(METRICS)].agg(["mean", "std"])
    recomputed.columns = stats  # pandas uses sample SD by default.
    recomputed["seed_count"] = grouped.size()
    summary = aggregate.merge(
        recomputed.reset_index(), how="left", on=CONFIG, suffixes=("", "_recomputed"),
        validate="one_to_one",
    )
    for column in ["seed_count", *stats]:
        matches = np.isclose(
            pd.to_numeric(summary[column], errors="raise"), summary[f"{column}_recomputed"],
            rtol=1e-10, atol=1e-12, equal_nan=True,
        )
        if not matches.all():
            key = summary.loc[~matches, CONFIG].iloc[0].to_dict()
            raise ValueError(f"aggregate.csv {column} disagrees with per_seed.csv for {key}")

    for metric, (name, scale) in METRICS.items():
        for stat in ("mean", "sd"):
            aggregate[f"{name}_{stat}"] = pd.to_numeric(aggregate.pop(f"{metric}_{stat}")) * scale
        per_seed[name] = per_seed.pop(metric) * scale
    return aggregate, per_seed


def paired_accuracy(per_seed):
    keys = PAIR + ["seed"]
    early = per_seed.loc[per_seed["attack"] == EARLY, keys + ["accuracy_pct"]]
    spiking = per_seed.loc[per_seed["attack"] == SPIKING, keys + ["accuracy_pct"]]
    paired = early.merge(
        spiking, on=keys, how="outer", suffixes=("_early", "_spiking"),
        validate="one_to_one", indicator=True,
    )
    if not paired["_merge"].eq("both").all():
        raise ValueError("Early-stopped PGD and Spiking-PGD do not have matching seed rows")
    return paired.assign(difference=paired["accuracy_pct_early"] - paired["accuracy_pct_spiking"])


def panel_data(frame, dataset, training):
    return frame.loc[(frame["dataset"] == dataset) & (frame["method"] == training)]


def make_panels(title, subtitle, xlabel, ylabel, *, share=True, wide=False, heatmap=False):
    fig, axes = plot_style.create_panels(share_x=share, share_y=share)
    fig.suptitle(f"{title} · {subtitle}")
    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)
    if heatmap:
        fig.subplots_adjust(left=.12, right=.85, top=.80, bottom=.24,
                            hspace=.43, wspace=.16)
    for index, (ax, (_, _, panel_title)) in enumerate(zip(axes.flat, plot_style.PANELS)):
        plot_style.format_panel(ax, index, panel_title)
        if heatmap:
            ax.grid(False)
    return fig, axes


def figure_key(fig, note, handles=()):
    plot_style.finish(fig, title=fig._suptitle.get_text(), xlabel=fig._supxlabel.get_text(),
                      ylabel=fig._supylabel.get_text(), note=note, handles=handles,
                      tight=len(fig.axes) == 4)


def attack_key(*, points_only=False):
    return [
        Line2D(
            [], [], label=label, color=color, marker=marker, markeredgecolor="white",
            markeredgewidth=.5, markersize=5, linewidth=1.8,
            linestyle="none" if points_only else line,
        )
        for label, color, marker, line in ATTACKS.values()
    ]


def errorbar(ax, attack, x, y, *, yerr, xerr=None, connect=False):
    _, color, marker, line = ATTACKS[attack]
    ax.errorbar(
        x, y, yerr=yerr, xerr=xerr, color=color, marker=marker,
        linestyle=line if connect else "none", **plot_style.ERRORBAR_STYLE,
    )


def shared_accuracy_scale(ax):
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_formatter(plot_style.reference.PercentFormatter(100, decimals=0))


def accuracy_by_budget(aggregate, sweep, budget):
    fig, axes = make_panels(
        "Robust accuracy across perturbation limits", f"ResNet-18  ·  {budget:.0%} requested compute",
        sweep.label, "Robust accuracy (%)",
    )
    for ax, (dataset, training) in zip(axes.flat, product(DATASETS, TRAINING), strict=True):
        rows = panel_data(aggregate, dataset, training)
        for attack in ATTACKS:
            target = 1.0 if attack == FULL else budget
            points = rows.loc[(rows["attack"] == attack) & (rows["target_budget"] == target)]
            points = points.sort_values(sweep.field)
            errorbar(
                ax, attack, points[sweep.field], points["accuracy_pct_mean"],
                yerr=points["accuracy_pct_sd"], connect=True,
            )
        ax.set_xticks(sweep.values, [sweep.tick(value) for value in sweep.values])
        shared_accuracy_scale(ax)
    figure_key(fig, "Mean ± sample SD across seeds. Full PGD-20 uses 100% compute.", attack_key())
    return fig


def difference_heatmap(paired, sweep, budgets):
    means = paired.groupby(["dataset", "method", sweep.field, "target_budget"])["difference"].mean()
    limit = max(5, 5 * np.ceil(means.abs().max() / 5))
    norm = mpl.colors.TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = sns.diverging_palette(25, 240, s=82, l=48, center="light", as_cmap=True)
    fig, axes = make_panels(
        "Robust accuracy difference between attacks", "ResNet-18  ·  Early-stopped PGD minus Spiking-PGD",
        sweep.label, "Requested forward compute", share=False, heatmap=True,
    )
    cax = fig.add_axes((0.88, 0.27, 0.018, 0.48))
    for index, (ax, (dataset, training)) in enumerate(
        zip(axes.flat, product(DATASETS, TRAINING), strict=True)
    ):
        matrix = means.loc[dataset, training].unstack(sweep.field).reindex(
            index=budgets, columns=sweep.values,
        )
        sns.heatmap(
            matrix, ax=ax, cmap=cmap, norm=norm, annot=True, fmt="+.2f",
            annot_kws={"size": 10}, linewidths=1.5, linecolor="white",
            xticklabels=[sweep.tick(value) for value in sweep.values],
            yticklabels=[f"{budget:.0%}" for budget in budgets],
            cbar=index == 0, cbar_ax=cax, cbar_kws={"ticks": np.linspace(-limit, limit, 5)},
        )
        ax.set(xlabel="", ylabel="")
        ax.tick_params(axis="y", labelrotation=0)
        ax.tick_params(labelbottom=index >= 2, labelleft=index % 2 == 0)
    cax.set_ylabel("Accuracy difference (pp)", size=11, color=INK)
    cax.tick_params(labelsize=10, colors=MUTED)
    figure_key(fig, "Positive values indicate lower robust accuracy under Spiking-PGD.")
    return fig


def accuracy_by_compute(aggregate, sweep, value):
    fig, axes = make_panels(
        "Robust accuracy versus measured compute",
        f"ResNet-18  ·  {sweep.label} = {sweep.tick(value)}",
        "Measured forward compute (% of one full PGD-20 run)", "Robust accuracy (%)",
    )
    subset = aggregate.loc[aggregate[sweep.field] == value]
    cost_upper = (aggregate["compute_pct_mean"] + aggregate["compute_pct_sd"].fillna(0)).max()
    coordinates = ["compute_pct_mean", "accuracy_pct_mean", "compute_pct_sd", "accuracy_pct_sd"]
    for ax, (dataset, training) in zip(axes.flat, product(DATASETS, TRAINING), strict=True):
        points = panel_data(subset, dataset, training)
        # Full PGD takes precedence when another attack has the same point and bars.
        points = points.assign(order=points["attack"].map({attack: i for i, attack in enumerate(ATTACKS)}))
        points = points.sort_values("order", kind="stable").drop_duplicates(coordinates)
        ax.axvline(100, color=ATTACKS[FULL][1], linestyle="--", linewidth=1, alpha=0.65)
        for attack in ATTACKS:
            rows = points.loc[points["attack"] == attack]
            if not rows.empty:
                errorbar(
                    ax, attack, rows["compute_pct_mean"], rows["accuracy_pct_mean"],
                    xerr=rows["compute_pct_sd"], yerr=rows["accuracy_pct_sd"],
                )
        ax.set_xlim(0, max(105, 5 * np.ceil((cost_upper + 2) / 5)))
        ax.xaxis.set_major_locator(MultipleLocator(20))
        shared_accuracy_scale(ax)
    figure_key(fig, "Bars show ± sample SD. Identical points and error bars are drawn once.",
               attack_key(points_only=True))
    return fig


def grouped_positions(sweep, budgets):
    return {
        (value, budget): group * (len(budgets) + 0.6) + slot
        for group, value in enumerate(sweep.values)
        for slot, budget in enumerate(budgets)
    }


def label_budget_groups(ax, positions, sweep, budgets):
    middle = budgets[len(budgets) // 2]
    labels = [
        f"{budget:.0%}\n{sweep.tick(value)}" if budget == middle else f"{budget:.0%}"
        for value, budget in positions
    ]
    ax.set_xticks(list(positions.values()), labels, fontsize=8)
    ax.set_xlim(-0.55, max(positions.values()) + 0.55)
    for left, right in zip(sweep.values[:-1], sweep.values[1:], strict=True):
        boundary = (positions[left, budgets[-1]] + positions[right, budgets[0]]) / 2
        ax.axvline(boundary, color=GRID, linewidth=0.8)


def paired_scatter(paired, sweep, budgets):
    fig, axes = make_panels(
        "Paired robust accuracy differences", "ResNet-18  ·  Early-stopped PGD minus Spiking-PGD",
        "Requested forward compute at each ε", "Accuracy difference (pp)", wide=True,
    )
    positions = grouped_positions(sweep, budgets)
    color = ATTACKS[SPIKING][1]
    seeds = sorted(paired["seed"].unique())
    seed_offsets = dict(zip(seeds, np.linspace(-0.30, -0.08, len(seeds)), strict=True))
    limit = 0.0
    for ax, (dataset, training) in zip(axes.flat, product(DATASETS, TRAINING), strict=True):
        rows = panel_data(paired, dataset, training)
        ax.axhline(0, color=MUTED, linewidth=0.9)
        for key, group in rows.groupby([sweep.field, "target_budget"]):
            x = positions[key]
            differences = group["difference"]
            count = len(differences)
            mean = differences.mean()
            half_width = t.ppf(0.975, df=count - 1) * differences.std(ddof=1) / np.sqrt(count)
            limit = max(limit, abs(mean) + half_width, differences.abs().max())
            ax.scatter(x + group["seed"].map(seed_offsets), differences, s=25,
                       color=color, alpha=.7, edgecolors="white", linewidths=.5, zorder=3)
            ax.errorbar(x + 0.15, mean, yerr=half_width, fmt="D", color=INK,
                        **{**plot_style.ERRORBAR_STYLE, "zorder": 4})
        label_budget_groups(ax, positions, sweep, budgets)
    limit = max(10, 10 * np.ceil(limit / 10))
    axes[0, 0].set_ylim(-limit, limit)
    axes[0, 0].yaxis.set_major_locator(MultipleLocator(limit / 2))
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=color, label="Individual seed pair"),
        Line2D([], [], marker="D", linestyle="none", color=INK, label="Paired mean and 95% CI"),
    ]
    figure_key(fig, "Two-sided Student t intervals across paired seeds. Positive values favour Spiking-PGD.",
               handles)
    return fig


def wall_clock(aggregate, sweep, budgets):
    fig, axes = make_panels(
        "Wall-clock attack generation time", "ResNet-18  ·  Total elapsed attack time per test set",
        "Requested forward compute at each ε", "Elapsed time (s)", wide=True,
    )
    positions = grouped_positions(sweep, budgets)
    time_upper = (aggregate["seconds_mean"] + aggregate["seconds_sd"].fillna(0)).max()
    for ax, (dataset, training) in zip(axes.flat, product(DATASETS, TRAINING), strict=True):
        rows = panel_data(aggregate, dataset, training)
        for value, group in rows.groupby(sweep.field):
            full = group.loc[group["attack"] == FULL].iloc[0]
            left, right = positions[value, budgets[0]] - 0.37, positions[value, budgets[-1]] + 0.37
            mu, sd = full["seconds_mean"], full["seconds_sd"]
            ax.fill_between([left, right], mu - sd, mu + sd, color=ATTACKS[FULL][1], alpha=0.15)
            ax.hlines(mu, left, right, color=ATTACKS[FULL][1], linestyle="--", linewidth=1.8)
            for attack, offset in ((EARLY, -0.16), (SPIKING, 0.16)):
                points = group.loc[group["attack"] == attack]
                errorbar(
                    ax, attack, [positions[value, budget] + offset for budget in points["target_budget"]],
                    points["seconds_mean"], yerr=points["seconds_sd"],
                )
        label_budget_groups(ax, positions, sweep, budgets)
        ax.set_ylim(0, 20 * np.ceil(time_upper / 20))
        ax.yaxis.set_major_locator(MultipleLocator(20))
    handles = attack_key(points_only=True)
    handles[0] = Line2D([], [], color=ATTACKS[FULL][1], linestyle="--", label=ATTACKS[FULL][0])
    figure_key(fig, "Bars and reference bands show ± sample SD. Calibration and final scoring are excluded.",
               handles)
    return fig


def save_figure(fig, output_dir, name):
    plot_style.save(fig, output_dir, name)


def plot_epsilon(summary_dir, output_dir):
    aggregate, per_seed = load_summaries(summary_dir, epsilon_grid(), SEEDS)
    full_cost = per_seed.loc[per_seed["attack"] == FULL, "compute_pct"]
    if not np.allclose(full_cost, 100, rtol=0, atol=1e-9):
        raise ValueError("Full PGD-20 is expected to measure 100% compute in the epsilon sweep")
    paired = paired_accuracy(per_seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(plot_style.reference.PLOT_STYLE):
        for budget in BUDGETS:
            save_figure(accuracy_by_budget(aggregate, EPSILON, budget), output_dir,
                        f"accuracy_vs_epsilon_budget_{100 * budget:.0f}pct")
        save_figure(difference_heatmap(paired, EPSILON, BUDGETS), output_dir, "accuracy_difference_heatmap")
        for epsilon in EPSILON.values:
            save_figure(accuracy_by_compute(aggregate, EPSILON, epsilon), output_dir,
                        f"accuracy_vs_compute_eps_{epsilon:02d}")
        save_figure(paired_scatter(paired, EPSILON, BUDGETS), output_dir, "paired_seed_differences")
        save_figure(wall_clock(aggregate, EPSILON, BUDGETS), output_dir, "wall_clock_attack_time")

    print(f"Validated {len(aggregate)} configurations, {len(per_seed)} seed rows and {len(paired)} seed pairs.")
    print("Range of mean measured forward compute across cohorts and epsilon values:")
    measured = aggregate.loc[aggregate["attack"] != FULL]
    for (budget, attack), values in measured.groupby(["target_budget", "attack"])["compute_pct_mean"]:
        print(f"  {budget:.0%} requested, {ATTACKS[attack][0]}: {values.min():.1f}% to {values.max():.1f}%")
    print(f"Saved 9 figures (PDF and 300 dpi PNG) to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-dir", type=Path, help="Directory containing aggregate.csv and per_seed.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures", help="Figure output directory")
    args = parser.parse_args()
    summary_dir = args.summary_dir
    if summary_dir is None:
        candidates = sorted(path for path in ROOT.glob("summary_*") if (path / "aggregate.csv").is_file())
        if len(candidates) != 1:
            parser.error(f"found {len(candidates)} epsilon summaries under {ROOT}; specify --summary-dir")
        summary_dir = candidates[0]
    try:
        plot_epsilon(summary_dir, args.output_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
