"""Shared matplotlib settings."""

from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

ACCENT = "#e76624"
SURFACE = "#141417"
INK = "#efefef"
MUTED = "#9c9c9c"
GRID = "#2b2b30"
AXIS = "#474747"
CONTEXT = "#62626a"  # other series
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05"]

mpl.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 12,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "legend.frameon": False,
        "legend.labelcolor": MUTED,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
    }
)


def figure(title: str, subtitle: str, *, size=(12, 6.3), ncols=1, nrows=1, top=0.80, **grid):
    fig, axes = plt.subplots(nrows, ncols, figsize=size)
    fig.subplots_adjust(
        left=grid.pop("left", 0.08), right=grid.pop("right", 0.96), top=top, bottom=grid.pop("bottom", 0.12), **grid
    )
    x = 0.035
    fig.text(x, 0.935, title, fontsize=19, fontweight="bold", color=INK, va="center")
    fig.text(x, 0.878, subtitle, fontsize=12.5, color=MUTED, va="center")
    return fig, axes


def hbars(ax, labels, values, *, highlight=(), fmt="{:.0f}", xmax=None, height=0.42):
    """Horizontal bars, one highlighted."""
    colors = [ACCENT if i in highlight else CONTEXT for i in range(len(labels))]
    ys = range(len(labels))
    ax.barh(ys, values, height=height, color=colors)
    ax.set_yticks(list(ys), labels, color=INK)
    ax.invert_yaxis()
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    top = xmax or max(max(values), 1e-9) * 1.15
    ax.set_xlim(0, top)
    for y, v in zip(ys, values, strict=True):
        ax.text(v + top * 0.012, y, fmt.format(v), va="center", color=INK, fontsize=12)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
