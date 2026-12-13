"""Shared visuals taken directly from scripts/plot_sensitivity.py."""

from pathlib import Path

from matplotlib.lines import Line2D

from scripts import plot_sensitivity as reference


ATTACKS = reference.ATTACKS
ERRORBAR_STYLE = reference.ERRORBAR_STYLE
PANELS = reference.PANELS
plt = reference.plt


def apply_style():
    plt.rcParams.update(reference.PLOT_STYLE)


def create_panels(*, rows=2, columns=2, share_x=True, share_y=True):
    apply_style()
    height = 6.2 if rows == 2 else max(4.2, 3.1 * rows)
    return plt.subplots(rows, columns, figsize=(9, height), sharex=share_x,
                        sharey=share_y, squeeze=False)


def format_panel(ax, index, title):
    reference.format_panel(ax, index, title)


def attack_handles():
    return [
        Line2D([], [], label=style["label"], color=style["color"], marker=style["marker"],
               linestyle=style["linestyle"], markeredgecolor="white", markeredgewidth=.5)
        for style in ATTACKS.values()
    ]


def finish(fig, *, title, xlabel, ylabel, note, handles=(), tight=True):
    """Use the reference title, legend, labels, footer, and panel spacing."""
    fig.suptitle(title, fontsize=14, y=.99)
    fig.supxlabel(xlabel, fontsize=11, y=.065)
    fig.supylabel(ylabel, fontsize=11, x=.015)
    if handles:
        # Matplotlib fills legend columns. Supply entries in reading order by row.
        columns = min(len(handles), 3)
        ordered = []
        for column in range(columns):
            ordered.extend(handles[column::columns])
        fig.legend(handles=ordered, loc="upper center", bbox_to_anchor=(.5, .935),
                   ncol=columns)
    fig.text(.5, .015, note, ha="center", fontsize=9, color="#555555")
    if tight:
        fig.tight_layout(rect=[.035, .09, 1, .86], h_pad=2., w_pad=2.)


def save(fig, output, name):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = output / f"{name}.{extension}"
        fig.savefig(path, bbox_inches="tight", dpi=300)
        print(f"Saved {path}")
    plt.close(fig)
