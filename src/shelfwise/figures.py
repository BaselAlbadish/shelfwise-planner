"""Plots for the README."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .plotstyle import ACCENT, AXIS, CONTEXT, INK, MUTED, figure, hbars, save


def profit(result: dict, out: Path) -> None:
    rows = result["mean"]["policies"]
    best = rows["Perfect forecast"]["profit"]
    base = rows["Rule of thumb"]["profit"]
    ours = rows["Shelfwise"]["profit"]
    fig, ax = figure(
        f"Profit by policy (+{100 * (ours / base - 1):.0f}% over the rule of thumb)",
        "Percent of the profit of a perfect forecast. 117 days, five simulated chains.",
        left=0.24,
        bottom=0.05,
    )
    names = [n for n in rows if n != "Perfect forecast"]
    hbars(
        ax,
        names,
        [100 * rows[n]["profit"] / best for n in names],
        highlight=(names.index("Shelfwise"),),
        fmt="{:.1f}%",
        xmax=112,
    )
    save(fig, out / "profit.png")


def hidden(result: dict, out: Path) -> None:
    h = result["mean"]["hidden_demand"]
    fig, ax = figure(
        "Demand on days with an empty shelf",
        f"Average units per day on the {100 * h['share_of_days']:.0f}% of days that ended with an empty shelf.",
        left=0.25,
        bottom=0.05,
    )
    labels = ["Units sold", "Shelfwise estimate", "True demand"]
    hbars(ax, labels, [h["sold"], h["estimated"], h["real"]], highlight=(1,), fmt="{:.1f}")
    save(fig, out / "hidden-demand.png")


def coverage(result: dict, out: Path) -> None:
    rows = result["mean"]["forecast"]["below"]
    x = np.array([100 * float(k) for k in rows])
    y = np.array([100 * v for v in rows.values()])
    fig, ax = figure(
        f"The 90% level covers {100 * rows['0.9']:.0f}% of cases (forecast calibration)",
        "Share of cases with demand below each forecast quantile, 117 days after training.",
        left=0.09,
        right=0.93,
        bottom=0.13,
    )
    ax.plot([0, 100], [0, 100], color=AXIS, linestyle=(0, (5, 4)), linewidth=1.5)
    ax.text(30, 36, "Ideal", color=MUTED, ha="right")
    ax.plot(x, y, color=ACCENT, marker="o", markersize=9, markeredgecolor="#141417", markeredgewidth=2)
    k = int(np.argmin(abs(x - 90)))
    ax.annotate(
        f"{y[k]:.0f}% covered\nat the 90% level", (x[k], y[k]), xytext=(14, -34), textcoords="offset points", color=INK
    )
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 104)
    ax.yaxis.grid(True)
    ax.set_xlabel("Forecast level (%)")
    ax.set_ylabel("Cases below it (%)")
    save(fig, out / "coverage.png")


def truck(result: dict, out: Path) -> None:
    rows = result["mean"]["trucks"]
    gain = [r["shared_by_price"] / r["cut_equally"] - 1 for r in rows.values()]
    fig, ax = figure(
        "Extra profit from pricing truck space",
        "Compared with scaling all orders down equally.",
        left=0.2,
        bottom=0.05,
    )
    names = {"100%": "Normal truck", "75%": "Truck 25% smaller", "60%": "Truck 40% smaller"}
    ax.spines["left"].set_color(CONTEXT)
    hbars(ax, [names[k] for k in rows], [100 * g for g in gain], highlight=(len(gain) - 1,), fmt="+{:.1f}%")
    save(fig, out / "truck.png")


def write(root: Path, result: dict) -> None:
    out = root / "docs/assets"
    profit(result, out)
    hidden(result, out)
    coverage(result, out)
    truck(result, out)
