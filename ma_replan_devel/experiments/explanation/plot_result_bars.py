"""
    The result bar charts of the paper (eight robots), in one style: black outlines, white bars, a light color for
    the bars to tell apart, black left and bottom axes, bold axis titles, the value over each bar.
      goal_rate:  goal completion rate per replanning rule, TimedDijkstra (TD) vs space-time A* (ST-A*), of 160 robots
                  (8 robots x 20 seeds)
      replan:     average path updates per robot per replanning rule, the token rules (Merit, RR) in light green
      makespan:   average makespan per replanning rule, the token rules in light green
      planning_time: mean accumulated global planning time of all robots per episode with ST-A*, for N = 4, 6, 8
                  robots (Table III; RR not measured)

    python3 -m experiments.explanation.plot_result_bars [--only goal_rate replan makespan planning_time]
        [--out_dir ../plots/result]
    -> <out_dir>/goal_rate/goal_rate_8robots, <out_dir>/replan/replan_8robots, <out_dir>/makespan/makespan_8robots,
       <out_dir>/planning_time/planning_time_st (.pdf / .svg / .png)
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

METHODS = ["Distance", "Time", "RL", "Merit", "RR"]
TOKEN = {"Merit", "RR"}  # the rules where one robot at a time replans (a token)
GOAL_RATE = {  # % of the 160 robots that reached their goal
    "TD": [73.8, 28.1, 83.8, 81.3, 93.1],
    "ST-A*": [89.4, 100.0, 95.0, 98.8, 93.1],
}
PATH_UPDATES = [23.4, 33.6, 19.5, 3.7, 3.6]  # average per robot
MAKESPAN = [41.92, 47.10, 35.92, 36.73, 42.96]  # s, average
PLAN_METHODS = ["Distance", "Time", "RL", "Merit"]  # RR: its planning time was not measured
PLAN_TIME_ST = {  # s, ST-A*: mean accumulated global planning time of all robots per episode
    4: [1.96, 4.91, 1.53, 2.77],
    6: [4.49, 8.90, 3.30, 11.34],
    8: [10.76, 17.27, 13.79, 17.84],
}

WHITE, BLUE, GREEN = "white", "#BFD6F0", "#BFE3C6"
BLUE_MID = "#6FA3DA"  # the third step after WHITE and BLUE, for N = 8
EDGE = 0.8  # pt, the outline of the bars, the axes and the legend box
FIGSIZE = (3.5, 2.2)  # in, one IEEE column
XLABEL = "Replanning rule"
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "plots", "result")


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": EDGE,
        "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    })


def bars(ax, pos, values, width, colors, fmt: str, size: float = 6.5) -> None:
    ax.bar(pos, values, width, color=colors, edgecolor="black", linewidth=EDGE, zorder=3)
    top = ax.get_ylim()[1]
    for p, v in zip(pos, values):
        ax.text(p, v + 0.014 * top, format(v, fmt), ha="center", va="bottom", fontsize=size, color="black")


def axes(ax, ymax: float, ystep: float, ylabel: str, methods=METHODS) -> None:
    ax.set_xticks(np.arange(len(methods)), methods)
    ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.set_ylim(0, ymax)
    ax.set_yticks(np.arange(0, ymax - 1e-9, ystep))
    ax.set_ylabel(ylabel, fontweight="bold", fontsize=9)
    ax.set_xlabel(XLABEL, fontweight="bold", fontsize=9)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", direction="out", length=3, width=EDGE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def legend(ax, colors: dict) -> None:
    handles = [Patch(facecolor=c, edgecolor="black", linewidth=EDGE) for c in colors.values()]
    leg = ax.legend(handles, list(colors), ncol=len(colors), loc="lower right", bbox_to_anchor=(1.0, 1.0),
                    borderaxespad=0.2, handlelength=1.1, handleheight=1.1, columnspacing=1.2, fontsize=8,
                    frameon=True, fancybox=False, framealpha=1)
    leg.get_frame().set_edgecolor("black")
    leg.get_frame().set_linewidth(EDGE)


def save(fig, out_dir: str, name: str) -> None:
    fig.tight_layout(pad=0.3)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        path = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(path, dpi=300 if ext == "png" else None)
        print(os.path.normpath(path))
    plt.close(fig)


def goal_rate(out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    axes(ax, 110, 20, "Goal completion rate (%)")
    ax.set_yticks(range(0, 101, 20))
    x = np.arange(len(METHODS))
    width, gap = 0.34, 0.04  # bar width, the gap between the two bars of a group
    colors = {"TD": WHITE, "ST-A*": BLUE}
    for k, (name, rates) in enumerate(GOAL_RATE.items()):
        bars(ax, x + (k - 0.5) * (width + gap), rates, width, colors[name], ".1f")
    legend(ax, colors)
    save(fig, os.path.join(out_dir, "goal_rate"), "goal_rate_8robots")


def single(out_dir: str, sub: str, name: str, values, ymax: float, ystep: float, ylabel: str, fmt: str) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    axes(ax, ymax, ystep, ylabel)
    bars(ax, np.arange(len(METHODS)), values, 0.55, [GREEN if m in TOKEN else WHITE for m in METHODS], fmt)
    save(fig, os.path.join(out_dir, sub), name)


def planning_time(out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    axes(ax, 20.5, 5, "Global planning time (s)", PLAN_METHODS)
    x = np.arange(len(PLAN_METHODS))
    width, gap = 0.25, 0.025
    colors = {f"$N$ = {n}": c for n, c in zip(PLAN_TIME_ST, (WHITE, BLUE, BLUE_MID))}
    for k, (times, c) in enumerate(zip(PLAN_TIME_ST.values(), colors.values())):
        bars(ax, x + (k - 1) * (width + gap), times, width, c, ".2f", size=5.5)
    legend(ax, colors)
    save(fig, os.path.join(out_dir, "planning_time"), "planning_time_st")


FIGURES = {
    "goal_rate": goal_rate,
    "replan": lambda d: single(d, "replan", "replan_8robots", PATH_UPDATES, 40.5, 10, "Path updates per robot", ".1f"),
    "makespan": lambda d: single(d, "makespan", "makespan_8robots", MAKESPAN, 53, 10, "Makespan (s)", ".2f"),
    "planning_time": planning_time,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(FIGURES), default=list(FIGURES))
    parser.add_argument("--out_dir", default=DEFAULT_OUT)
    args = parser.parse_args()
    style()
    for name in args.only:
        FIGURES[name](args.out_dir)


if __name__ == "__main__":
    main()
