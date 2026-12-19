"""Plot one saved sweep and budget under the current working directory."""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np
import pandas as pd


# ==========================================================
# Configuration
# ==========================================================

RESULTS_DIR = Path("results/sensitivity")
FIGURES_DIR = Path("figures/sensitivity_v2")

BUDGETS = [0.25, 0.50, 0.75]

ATTACKS = {
    "full_pgd": {
        "label": "Full PGD-20",
        "color": "#777777",
        "marker": "s",
        "linestyle": "--",
    },
    "early_stopped_pgd": {
        "label": "Early-stopped PGD",
        "color": "#0072B2",
        "marker": "o",
        "linestyle": "-",
    },
    "spiking_pgd": {
        "label": "Spiking-PGD",
        "color": "#D55E00",
        "marker": "D",
        "linestyle": "-",
    },
}

PANELS = [
    ("cifar10", "clean", "CIFAR-10: Standard"),
    ("cifar10", "pgd", "CIFAR-10: Adversarial"),
    ("svhn", "clean", "SVHN: Standard"),
    ("svhn", "pgd", "SVHN: Adversarial"),
]

EXPERIMENTS = {
    "epsilon": (
        "epsilon_255",
        r"Perturbation radius $\epsilon$",
    ),
    "step_size": (
        "step_size_255",
        r"Attack step size $\alpha$",
    ),
    "rho": (
        "sweep_rho",
        r"Recomputation threshold $\rho$",
    ),
    "restarts": (
        "restarts",
        "Number of random restarts",
    ),
}


# ==========================================================
# Figure styling
# ==========================================================

PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",

    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,

    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.axisbelow": True,

    "grid.color": "#D5D5D5",
    "grid.alpha": 0.6,
    "grid.linewidth": 0.6,

    "lines.linewidth": 1.8,
    "lines.markersize": 5,

    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",

    "savefig.dpi": 300,
    "pdf.fonttype": 42,
}
plt.rcParams.update(PLOT_STYLE)

ERRORBAR_STYLE = {
    "linewidth": 1.8,
    "markersize": 5,
    "capsize": 3,
    "elinewidth": 0.9,
    "markeredgecolor": "white",
    "markeredgewidth": 0.5,
    "zorder": 3,
}


# ==========================================================
# Load experimental data
# ==========================================================

def load_data(experiment, csv_path=None):

    if csv_path is None:
        files = sorted(
            (RESULTS_DIR / experiment).rglob("per_seed.csv")
        )

        if not files:
            raise FileNotFoundError(
                f"No completed results found for {experiment}."
            )

        if len(files) > 1:
            print("Multiple result files found:")

            for file in files:
                print(f"  {file}")

            raise ValueError(
                "Select the correct result file using --csv."
            )

        csv_path = files[0]

    print(f"\nLoading: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # Support alternative column names without guessing
    # column positions.
    aliases = {
        "arch": "architecture",
        "training": "method",
        "budget": "target_budget",
        "epsilon": "epsilon_255",
        "step_size": "step_size_255",
        "attack_seconds": "attack_time",
        "elapsed_seconds": "attack_time",
        "total_attack_time": "attack_time",
        "time_seconds": "attack_time",
        "time_s": "attack_time",
        "runtime": "attack_time",
        "wall_time": "attack_time",
        "total_time": "attack_time",
    }

    for old, new in aliases.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})

    required = [
        "dataset",
        "architecture",
        "method",
        "attack",
        "seed",
        "target_budget",
        "robust_accuracy",
        "compute_fraction",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    # Prevent mixing results from different experiments.
    if "experiment" in df.columns:
        df = df[df["experiment"] == experiment].copy()

    if df.empty:
        raise ValueError("No matching experimental results.")

    for col in [
        "dataset", "architecture", "method", "attack"
    ]:
        df[col] = (
            df[col].astype(str).str.strip().str.lower()
        )

    numeric_columns = [
        "seed",
        "target_budget",
        "robust_accuracy",
        "compute_fraction",
        "epsilon_255",
        "step_size_255",
        "sweep_rho",
        "selected_rho",
        "restarts",
        "attack_time",
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col], errors="raise"
            )

    if not df["robust_accuracy"].between(0, 1).all():
        raise ValueError(
            "Expected robust_accuracy values between 0 and 1."
        )

    if (
        not np.isfinite(df["compute_fraction"]).all()
        or (df["compute_fraction"] < 0).any()
    ):
        raise ValueError("Invalid computational cost values.")

    unknown = set(df["attack"]) - set(ATTACKS)

    if unknown:
        raise ValueError(
            f"Unknown attack identifiers: {unknown}. "
            "Update the ATTACKS dictionary."
        )

    df["robust_pct"] = df["robust_accuracy"] * 100
    df["compute_pct"] = df["compute_fraction"] * 100

    print(f"Rows: {len(df)}")
    print(f"Datasets: {df['dataset'].unique()}")
    print(f"Architectures: {df['architecture'].unique()}")
    print(f"Attacks: {df['attack'].unique()}")
    print(f"Seeds: {sorted(df['seed'].unique())}")

    return df


# ==========================================================
# Calculate mean and standard deviation
# ==========================================================

def summarize(data, xcol, ycol):

    if data.empty:
        return pd.DataFrame(
            columns=["mean", "std", "count"]
        )

    if data[[xcol, ycol, "seed"]].isna().any().any():
        raise ValueError(
            f"Missing values in {xcol}, {ycol} or seed."
        )

    if data.duplicated([xcol, "seed"]).any():
        raise ValueError(
            f"Duplicate seed records for {xcol}. "
            "Check the experimental filters."
        )

    for setting, group in data.groupby(xcol):

        seeds = set(group["seed"])

        if seeds != {0, 1, 2, 3, 4}:
            raise ValueError(
                f"Incomplete seed group: {xcol}={setting}. "
                f"Found seeds {sorted(seeds)}."
            )

    return (
        data.groupby(xcol)[ycol]
        .agg(["mean", "std", "count"])
        .sort_index()
    )


def select_budget(df, budget):

    return df[
        (df["attack"] == "full_pgd")
        | np.isclose(df["target_budget"], budget)
    ].copy()


def panel_data(df, dataset, method):

    return df[
        (df["dataset"] == dataset)
        & (df["method"] == method)
    ]


# ==========================================================
# Shared figure functions
# ==========================================================

def create_figure(independent_y=False):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(9, 6.2),
        sharex=True,
        sharey=not independent_y,
    )

    return fig, axes


def format_panel(ax, index, title):

    ax.set_title(
        f"({chr(97 + index)}) {title}",
        loc="left",
        pad=10,
    )

    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)


def set_y_limits(
    axes, ycol, independent_y=False
):
    """
    Set limits only AFTER all panels have been plotted.

    This prevents the clipping issue caused by setting
    limits on a shared axis before plotting other panels.
    """

    for ax in axes.flat:

        if ycol == "robust_pct":

            if independent_y:
                # Keep Matplotlib's calculated upper limit,
                # including the error bars.
                upper = ax.get_ylim()[1]
                upper = min(100, max(upper, 1))

                ax.set_ylim(0, upper)

            else:
                ax.set_ylim(0, 100)
                ax.set_yticks([0, 20, 40, 60, 80, 100])

            ax.yaxis.set_major_formatter(
                PercentFormatter(xmax=100, decimals=0)
            )

        elif ycol == "compute_pct":

            # Do not cap at 100%. Cumulative restart
            # computation can exceed one full PGD run.
            upper = ax.get_ylim()[1]
            ax.set_ylim(0, max(upper, 1))

            ax.yaxis.set_major_formatter(
                PercentFormatter(xmax=100, decimals=0)
            )

        else:
            upper = ax.get_ylim()[1]
            ax.set_ylim(0, max(upper, 1))

        if independent_y or ycol != "robust_pct":
            ax.yaxis.set_major_locator(
                MaxNLocator(nbins=5)
            )


def save_figure(
    fig, filename, title, xlabel, ylabel,
    independent_y=False
):

    fig.suptitle(
        title,
        fontsize=14,
        y=0.99,
    )

    fig.supxlabel(xlabel, fontsize=11, y=0.065)
    fig.supylabel(ylabel, fontsize=11, x=0.015)

    entries = {}

    for ax in fig.axes:
        handles, labels = ax.get_legend_handles_labels()

        for handle, label in zip(handles, labels):
            if label not in entries:
                entries[label] = handle

    if entries:
        fig.legend(
            list(entries.values()),
            list(entries.keys()),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=min(len(entries), 3),
        )

    note = "Mean ± SD across five seeds."

    if independent_y:
        note += " Y-axis scales differ between panels."

    fig.text(
        0.5, 0.015,
        note,
        ha="center",
        fontsize=9,
        color="#555555",
    )

    fig.tight_layout(
        rect=[0.035, 0.09, 1, 0.86],
        h_pad=2.0,
        w_pad=2.0,
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for extension in ["pdf", "png"]:

        path = FIGURES_DIR / f"{filename}.{extension}"

        fig.savefig(
            path,
            bbox_inches="tight",
            dpi=300,
        )

        print(f"Saved: {path}")

    plt.close(fig)


def draw_line(ax, stats, attack):

    if stats.empty:
        return

    style = ATTACKS[attack]

    ax.errorbar(
        stats.index.to_numpy(),
        stats["mean"].to_numpy(),
        yerr=stats["std"].to_numpy(),
        label=style["label"],
        color=style["color"],
        marker=style["marker"],
        linestyle=style["linestyle"],
        **ERRORBAR_STYLE,
    )


# ==========================================================
# 1. Sensitivity plots
# ==========================================================

def plot_sensitivity(
    df, experiment, ycol, ylabel,
    filename, title, independent_y=False
):

    xcol, xlabel = EXPERIMENTS[experiment]

    if experiment == "rho" and xcol not in df.columns:
        xcol = "selected_rho"

    if xcol not in df.columns:
        raise ValueError(f"Missing column: {xcol}")

    if df.empty:
        raise ValueError("No data available for this plot.")

    fig, axes = create_figure(independent_y)

    for i, (ax, panel) in enumerate(
        zip(axes.flat, PANELS)
    ):

        dataset, method, panel_title = panel
        subset = panel_data(df, dataset, method)

        if subset.empty:
            raise ValueError(
                f"No data for {dataset}, {method}."
            )

        for attack in ATTACKS:

            data = subset[subset["attack"] == attack]

            if data.empty:
                continue

            stats = summarize(data, xcol, ycol)
            draw_line(ax, stats, attack)

        if experiment in ["epsilon", "step_size"]:

            ticks = sorted(df[xcol].dropna().unique())

            ax.set_xticks(ticks)
            ax.set_xticklabels(
                [f"{int(x)}/255" for x in ticks]
            )

        elif experiment == "restarts":

            ax.set_xticks(
                sorted(df[xcol].dropna().unique())
            )

        elif experiment == "rho":

            # A linear scale includes rho=0 and is
            # straightforward to interpret.
            ax.xaxis.set_major_locator(
                MaxNLocator(nbins=5)
            )

        format_panel(ax, i, panel_title)

    # IMPORTANT: Apply axis limits after plotting
    # all four panels.
    set_y_limits(
        axes, ycol, independent_y
    )

    save_figure(
        fig, filename, title,
        xlabel, ylabel, independent_y
    )


# ==========================================================
# 2. Requested versus achieved computation
# ==========================================================

def plot_compute_calibration(df, experiment):

    xcol, xlabel = EXPERIMENTS[experiment]

    df = df[df["attack"] == "spiking_pgd"]

    fig, axes = create_figure()

    colors = ["#0072B2", "#009E73", "#D55E00"]

    for i, (ax, panel) in enumerate(
        zip(axes.flat, PANELS)
    ):

        dataset, method, title = panel
        subset = panel_data(df, dataset, method)

        for budget, color in zip(BUDGETS, colors):

            data = subset[
                np.isclose(subset["target_budget"], budget)
            ]

            if data.empty:
                continue

            stats = summarize(
                data, xcol, "compute_pct"
            )

            ax.errorbar(
                stats.index,
                stats["mean"],
                yerr=stats["std"],
                color=color,
                marker="o",
                capsize=3,
                label=f"{int(budget * 100)}% target",
            )

            ax.axhline(
                budget * 100,
                color=color,
                linestyle=":",
                linewidth=1,
                alpha=0.5,
            )

        ticks = sorted(df[xcol].dropna().unique())

        ax.set_xticks(ticks)
        ax.set_xticklabels(
            [f"{int(x)}/255" for x in ticks]
        )

        format_panel(ax, i, title)

    for ax in axes.flat:
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 25, 50, 75, 100])

        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=100)
        )

    save_figure(
        fig,
        f"{experiment}_compute_calibration",
        "Spiking-PGD computational budget calibration",
        xlabel,
        "Achieved forward MACs",
    )


# ==========================================================
# 3. Accuracy and runtime versus computation
# ==========================================================

def plot_tradeoff(
    df, ycol, ylabel, filename, title,
    independent_y=False
):

    fig, axes = create_figure(independent_y)

    for i, (ax, panel) in enumerate(
        zip(axes.flat, PANELS)
    ):

        dataset, method, panel_title = panel
        subset = panel_data(df, dataset, method)

        for attack, style in ATTACKS.items():

            data = subset[
                subset["attack"] == attack
            ]

            if data.empty:
                continue

            ystats = summarize(
                data, "target_budget", ycol
            )

            xstats = summarize(
                data, "target_budget", "compute_pct"
            )

            stats = pd.DataFrame({
                "x": xstats["mean"],
                "x_sd": xstats["std"],
                "y": ystats["mean"],
                "y_sd": ystats["std"],
            }).sort_values("x")

            ax.errorbar(
                stats["x"],
                stats["y"],
                xerr=stats["x_sd"],
                yerr=stats["y_sd"],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                label=style["label"],
                capsize=3,
            )

        ax.set_xlim(0, 110)
        ax.set_xticks([0, 25, 50, 75, 100])

        ax.xaxis.set_major_formatter(
            PercentFormatter(xmax=100)
        )

        format_panel(ax, i, panel_title)

    set_y_limits(
        axes, ycol, independent_y
    )

    save_figure(
        fig, filename, title,
        "Achieved forward MACs",
        ylabel,
        independent_y,
    )


# ==========================================================
# 4. Architecture comparison
# ==========================================================

def plot_architecture(
    df, budget, ycol, ylabel,
    independent_y=False
):

    df = select_budget(df, budget)

    architectures = ["resnet18", "smallcnn3"]

    positions = np.arange(len(architectures))
    width = 0.23

    fig, axes = create_figure(independent_y)

    for i, (ax, panel) in enumerate(
        zip(axes.flat, PANELS)
    ):

        dataset, method, title = panel
        subset = panel_data(df, dataset, method)

        for j, (attack, style) in enumerate(
            ATTACKS.items()
        ):

            data = subset[
                subset["attack"] == attack
            ]

            if data.empty:
                continue

            stats = summarize(
                data, "architecture", ycol
            ).reindex(architectures)

            if stats["mean"].isna().any():
                raise ValueError(
                    f"Missing architecture results for "
                    f"{dataset}, {method}, {attack}."
                )

            ax.bar(
                positions + (j - 1) * width,
                stats["mean"],
                width,
                yerr=stats["std"],
                color=style["color"],
                label=style["label"],
                capsize=3,
                edgecolor="white",
                linewidth=0.5,
            )

        ax.set_xticks(positions)
        ax.set_xticklabels(
            ["ResNet-18", "Small CNN"]
        )

        format_panel(ax, i, title)

    set_y_limits(
        axes, ycol, independent_y
    )

    budget_name = int(budget * 100)

    save_figure(
        fig,
        f"architecture_{ycol}_{budget_name}",
        f"Architecture comparison — {budget_name}% budget",
        "Model architecture",
        ylabel,
        independent_y,
    )


# ==========================================================
# Main execution
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Generate ML sensitivity figures."
    )

    parser.add_argument(
        "experiment",
        choices=[
            "epsilon",
            "step_size",
            "rho",
            "restarts",
            "architecture",
        ],
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--budget",
        type=float,
        choices=BUDGETS,
        default=0.25,
    )

    parser.add_argument(
        "--independent-y",
        action="store_true",
        help="Allow different y-axis scales between panels.",
    )

    args = parser.parse_args()

    experiment = args.experiment
    budget = args.budget
    budget_name = int(budget * 100)
    independent = args.independent_y

    suffix = "_independent" if independent else ""

    df = load_data(experiment, args.csv)

    if experiment != "architecture":

        df = df[
            df["architecture"] == "resnet18"
        ].copy()

    if df.empty:
        raise ValueError("No matching model results.")

    # ------------------------------------------------------
    # Epsilon and step-size sensitivity
    # ------------------------------------------------------

    if experiment in ["epsilon", "step_size"]:

        titles = {
            "epsilon": "Perturbation radius sensitivity",
            "step_size": "Attack step-size sensitivity",
        }

        plot_sensitivity(
            select_budget(df, budget),
            experiment,
            "robust_pct",
            "Robust accuracy",
            f"{experiment}_accuracy_{budget_name}{suffix}",
            f"{titles[experiment]} — {budget_name}% budget",
            independent,
        )

        plot_compute_calibration(
            df, experiment
        )

        if experiment == "epsilon":

            baseline = df[
                (df["epsilon_255"] == 8)
                & (df["step_size_255"] == 2)
            ]

            if baseline.empty:
                raise ValueError(
                    "Missing epsilon=8, step size=2 baseline."
                )

            plot_tradeoff(
                baseline,
                "robust_pct",
                "Robust accuracy",
                f"accuracy_vs_compute{suffix}",
                "Attack effectiveness versus computation",
                independent,
            )

            if "attack_time" in df.columns:

                plot_tradeoff(
                    baseline,
                    "attack_time",
                    "Runtime (seconds)",
                    f"runtime_vs_compute{suffix}",
                    "Runtime versus computation",
                    independent,
                )

            else:
                print(
                    "Skipping runtime plot: "
                    "no recognized runtime column."
                )

    # ------------------------------------------------------
    # Recomputation threshold sensitivity
    # ------------------------------------------------------

    elif experiment == "rho":

        data = df[
            df["attack"] == "spiking_pgd"
        ].copy()

        plot_sensitivity(
            data,
            "rho",
            "robust_pct",
            "Robust accuracy",
            f"rho_accuracy{suffix}",
            "Recomputation threshold sensitivity",
            independent,
        )

        plot_sensitivity(
            data,
            "rho",
            "compute_pct",
            "Achieved forward MACs",
            f"rho_compute{suffix}",
            "Recomputation threshold versus computation",
            independent,
        )

    # ------------------------------------------------------
    # Random restarts
    # ------------------------------------------------------

    elif experiment == "restarts":

        data = df[
            np.isclose(df["target_budget"], budget)
            & (df["attack"] != "full_pgd")
        ].copy()

        if data.empty:
            raise ValueError(
                f"No restart results for {budget_name}% budget."
            )

        plot_sensitivity(
            data,
            "restarts",
            "robust_pct",
            "Robust accuracy",
            f"restarts_accuracy_{budget_name}{suffix}",
            f"Random restart sensitivity — {budget_name}% budget",
            independent,
        )

        plot_sensitivity(
            data,
            "restarts",
            "compute_pct",
            "Cumulative forward MACs",
            f"restarts_compute_{budget_name}{suffix}",
            "Cumulative computation across restarts",
            independent,
        )

    # ------------------------------------------------------
    # Architecture comparison
    # ------------------------------------------------------

    elif experiment == "architecture":

        plot_architecture(
            df,
            budget,
            "robust_pct",
            "Robust accuracy",
            independent,
        )

        plot_architecture(
            df,
            budget,
            "compute_pct",
            "Achieved forward MACs",
            independent,
        )

    print("\nFinished generating figures.")


if __name__ == "__main__":
    main()
