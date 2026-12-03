"""
Video of the time bids (--bid time / time_now of experiments/token_replan.py) of a run with --planner spacetime

- left: the robots on the map, their current plans, the token holder (black ring), the replans
- right, per robot and per cycle (1 s): the two bars of its bid, from now to the arrival
    current path: drive + waits left + penalty (conflict 50 m, blocked 100 m, / the plan speed)
    new plan:     0.9 s (the latency, on the old path) + drive + waits
  and the bid = the difference (0 below 0.5 s)

Needs the parts of the bids in the results (runs since the parts are logged). Run from ma_replan_devel with the env's
ffmpeg in PATH (scripts/common.sh):
python3 -m experiments.explanation.time_bid_video outputs/token_replan/4robot_timingmeasured_plannerspacetime_bidtime_now
"""

from __future__ import annotations

import argparse
import os
import pickle

import matplotlib
import matplotlib.font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.patches import Circle, Patch  # noqa: E402

from experiments.explanation.plot_spacetime import ROBOT_COLORS, pillars  # noqa: E402

for _font in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    if os.path.exists(_font):  # Hangul, the faces of the collection all have it
        matplotlib.font_manager.fontManager.addfont(_font)
_names = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [n for n in ("Noto Sans CJK JP", "Noto Sans CJK KR") if n in _names][:1] + ["DejaVu Sans"]
CURRENT, NEW, COMMIT, PENALTY = "#4a5263", "#1f45e0", "#b9c7fb", "#d7263d"
OUTCOME_LABELS = {"goal": "도착", "collision": "충돌"}
X_MAX = 60.0  # [s] of the bars, longer ones are cut with their value at the end
ROBOT_RADIUS = 1.0


def load(run_dir: str, variant: str, seed: int):
    with open(os.path.join(run_dir, "results", f"{variant}_seed{seed}.yaml")) as f:
        results = yaml.safe_load(f)
    with open(os.path.join(run_dir, "spacetime", f"{variant}_seed{seed}_plans.pkl"), "rb") as f:
        plans = pickle.load(f)
    return results, plans


def draw_bar(ax, y, parts, colors, hatches, height=0.8):
    x = 0.0
    for t, color, hatch in zip(parts, colors, hatches):
        if t <= 0:
            continue
        width = min(t, max(X_MAX - x, 0.0))
        if width > 0:
            ax.barh(y, width, left=x, height=height, color=color if hatch is None else "white", edgecolor=color,
                    hatch=hatch, linewidth=0.8 if hatch else 0)
        x += t
    return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--variant", default="merit_shared")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--title", default="")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    results, plans = load(args.run_dir, args.variant, args.seed)
    dt = plans["dt"]
    num_robots = plans["num_robots"]
    positions = [np.asarray(p) for p in plans["positions"]]
    num_steps = max(len(p) for p in positions)
    cycles = {r["robot"]: {c["cycle"]: c for c in r["cycles"]} for r in results}
    outcomes = {r["robot"]: r["outcome"] for r in results}
    cycle_steps = int(round(1.0 / dt))
    occ, res = pillars()
    n = occ.shape[0]

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax_map = fig.add_axes([0.02, 0.06, 0.40, 0.84])
    ax_bar = fig.add_axes([0.53, 0.13, 0.42, 0.77])
    out = args.out or os.path.join(args.run_dir, "videos", f"{args.variant}_seed{args.seed}_time_bid.mp4")
    writer = FFMpegWriter(fps=args.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    with writer.saving(fig, out, dpi=100):
        for k in range(num_steps):
            cycle = k // cycle_steps
            t = k * dt
            ax_map.clear()
            ax_bar.clear()
            for txt in list(fig.texts):
                txt.remove()
            # the map
            ax_map.imshow(occ.T, origin="lower", extent=(0, n * res, 0, n * res), cmap="Greys", alpha=0.55)
            holder = None
            for r in range(num_robots):
                log = cycles[r].get(cycle)
                if log is not None:
                    holder = log["holder"]
            for r in range(num_robots):
                color = ROBOT_COLORS[r]
                pos = positions[r][min(k, len(positions[r]) - 1)]
                done = k >= len(positions[r])
                adopted = [p for p in plans["adopted"][r] if p["post_step"] <= k]
                if adopted and not done:
                    path = np.asarray(adopted[-1]["shared_path"])
                    ax_map.plot(path[:, 0], path[:, 1], color=color, lw=1.6, alpha=0.8)
                trail = positions[r][:min(k, len(positions[r])) + 1]
                ax_map.plot(trail[:, 0], trail[:, 1], color=color, lw=1, ls=":", alpha=0.7)
                ax_map.plot(*plans["goals"][r], "*", color=color, ms=13, mec="black", mew=0.5)
                ax_map.add_patch(Circle(pos, ROBOT_RADIUS, color=color, alpha=0.35 if done else 0.85))
                ax_map.text(*pos, str(r), ha="center", va="center", color="white", fontsize=11, weight="bold")
                if r == holder and not done:
                    ax_map.add_patch(Circle(pos, ROBOT_RADIUS + 0.35, fill=False, lw=3, color="black"))
                log = cycles[r].get(cycle)
                if log is not None and log["replan"] and k - cycle * cycle_steps < 6:
                    ax_map.add_patch(Circle(pos, ROBOT_RADIUS + 0.9, fill=False, lw=2.5, color=NEW, ls="--"))
            ax_map.set_xlim(0, 25)
            ax_map.set_ylim(0, 25)
            ax_map.set_aspect("equal")
            ax_map.set_xticks([])
            ax_map.set_yticks([])
            ax_map.set_title("검은 고리 = 토큰, 파란 점선 = 재계획", fontsize=11, loc="left")
            # the bars
            labels, ticks = [], []
            for r in range(num_robots):
                y_cur, y_new = (num_robots - 1 - r) * 3 + 1.0, (num_robots - 1 - r) * 3
                log = cycles[r].get(cycle)
                ticks += [y_cur, y_new]
                labels += [f"robot {r}  지금 경로", "새 계획"]
                if log is None or "parts" not in log:
                    ax_bar.text(1, y_cur - 0.5, (OUTCOME_LABELS.get(outcomes[r], outcomes[r]) if k >= len(positions[r]) else "-"), va="center", fontsize=11,
                                color="#888")
                    continue
                p = log["parts"]
                end_cur = draw_bar(ax_bar, y_cur, [p["drive_current"], p["wait_current"], p["penalty_current"]],
                                   [CURRENT, CURRENT, PENALTY], [None, "///", "xx"])
                end_new = draw_bar(ax_bar, y_new, [p["commit"], p["drive_new"], p["wait_new"], p["penalty_new"]],
                                   [COMMIT, NEW, NEW, PENALTY], [None, None, "///", "xx"])
                for y, end in ((y_cur, end_cur), (y_new, end_new)):
                    ax_bar.text(min(end, X_MAX) + 0.6, y, f"{end:.1f} s" + (" ▶" if end > X_MAX else ""),
                                va="center", fontsize=9, color="#333")
                bid = log["bid"]
                badge = "  [토큰]" if log["holder"] == r else ""
                action = "  → 재계획" if log["replan"] else ""
                ax_bar.text(0.6, y_cur + 0.85, f"v = {p['speed']:.2f} m/s   bid = {bid:.2f} s{badge}{action}",
                            fontsize=10, color=ROBOT_COLORS[r], weight="bold")
            ax_bar.set_yticks(ticks)
            ax_bar.set_yticklabels(labels, fontsize=9)
            ax_bar.set_xlim(0, X_MAX + 8)
            ax_bar.set_ylim(-0.8, num_robots * 3 - 0.3)
            ax_bar.set_xticks(np.arange(0, X_MAX + 1, 10))
            ax_bar.set_xlabel("지금부터 걸리는 시간 [s]")
            for s in ("top", "right"):
                ax_bar.spines[s].set_visible(False)
            fig.text(0.02, 0.95, f"{args.title}   t = {t:4.1f} s   cycle {cycle}", fontsize=14, weight="bold")
            ax_bar.legend(handles=[Patch(color=CURRENT, label="주행 (지금 경로)"), Patch(color=NEW, label="주행 (새 계획)"),
                                   Patch(color=COMMIT, label="0.9 s 지연"),
                                   Patch(facecolor="white", edgecolor=CURRENT, hatch="///", label="대기"),
                                   Patch(facecolor="white", edgecolor=PENALTY, hatch="xx", label="penalty")],
                          loc="upper left", bbox_to_anchor=(-0.02, -0.09), ncol=5, frameon=False, fontsize=9,
                          handlelength=1.6, columnspacing=1.0)
            writer.grab_frame()
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
