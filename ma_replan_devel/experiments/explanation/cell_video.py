"""
Video of a run with --coordination cells (ma_replan/cell_coordination.py, experiments/token_replan.py)

- left: the map cut into cells, each reserved cell in the color of the robot that holds it, the robots
  (white ring: waiting for a cell, dashed arrow: a detour to make room for a robot of higher priority)
- right: per robot what it does at every step (moving / waiting / detour), with the time now marked

Run from ma_replan_devel with the env's ffmpeg in PATH (scripts/common.sh):
python3 -m experiments.explanation.cell_video outputs/token_replan/4robot_coordcells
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
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from experiments.explanation.plot_spacetime import ROBOT_COLORS, pillars  # noqa: E402
from ma_replan.cell_coordination import X_EDGES, Y_EDGES, center, is_square  # noqa: E402

for _font in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    if os.path.exists(_font):
        matplotlib.font_manager.fontManager.addfont(_font)
_names = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [n for n in ("Noto Sans CJK JP", "Noto Sans CJK KR") if n in _names][:1] + ["DejaVu Sans"]
STATE_COLORS = {"move": "#c9d1e6", "wait": "#d7263d", "detour": "#f0a202", "done": "#ffffff"}


def state_of(frame, r) -> str:
    if frame["done"][r]:
        return "done"
    if frame["detour"][r] is not None:
        return "detour"
    return "wait" if frame["waiting"][r] else "move"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--variant", default="merit_committed")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--title", default="")
    parser.add_argument("--name", default="cells", help="suffix of the video file")
    args = parser.parse_args()
    with open(os.path.join(args.run_dir, "cells", f"{args.variant}_seed{args.seed}_cells.pkl"), "rb") as f:
        data = pickle.load(f)
    frames, n, dt = data["frames"], data["num_robots"], data["dt"]
    occ, res = pillars()
    size = occ.shape[0] * res
    states = [[state_of(f, r) for f in frames] for r in range(n)]
    path_log = data.get("path_log", [])
    plans = [[(step, path) for step, robot, path in path_log if robot == r] for r in range(n)]
    replans = [[step for step, _ in plans[r][1:]] for r in range(n)]  # the first path is the one of the reset
    turns = [[t[0] for t in data.get("turn_log", []) if t[1] == r] for r in range(n)]  # --order wait: the decisions
    # the first frame a robot is done in: it stays parked from then on
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax = fig.add_axes([0.02, 0.06, 0.40, 0.84])
    ax_t = fig.add_axes([0.53, 0.30, 0.34, 0.45])
    out = os.path.join(args.run_dir, "videos", f"{args.variant}_seed{args.seed}_{args.name}.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    writer = FFMpegWriter(fps=args.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    labels = {"move": "이동", "wait": "칸을 기다림", "detour": "비켜 줌", "done": "도착"}
    with writer.saving(fig, out, dpi=100):
        for k, frame in enumerate(frames):
            ax.clear()
            ax_t.clear()
            for txt in list(fig.texts):
                txt.remove()
            ax.imshow(occ.T, origin="lower", extent=(0, size, 0, size), cmap="Greys", alpha=0.55)
            for x in X_EDGES[1:-1]:
                ax.plot([x, x], [0, 25], color="#b8bfd0", lw=0.6, ls=":")
            for y in Y_EDGES[1:-1]:
                ax.plot([0, 25], [y, y], color="#b8bfd0", lw=0.6, ls=":")
            for r in range(n):
                for (i, j) in frame["holds"][r]:
                    if is_square((i, j)):
                        ax.add_patch(Rectangle((X_EDGES[i], Y_EDGES[j]), X_EDGES[i + 1] - X_EDGES[i],
                                               Y_EDGES[j + 1] - Y_EDGES[j], color=ROBOT_COLORS[r],
                                               alpha=0.12 if frame["done"][r] else 0.32, lw=0))
            for r in range(n):
                now = [path for step, path in plans[r] if step <= k + 1]
                if now and not frame["done"][r]:  # the planned path, from the point nearest to the robot on
                    path = now[-1]
                    first = int(np.argmin(np.linalg.norm(path - np.asarray(frame["positions"][r]), axis=1)))
                    ax.plot(path[first:, 0], path[first:, 1], color=ROBOT_COLORS[r], lw=1.8, ls="--", alpha=0.9)
                if any(0 <= k + 1 - step < 8 for step in replans[r]):
                    ax.add_patch(Circle(frame["positions"][r], 1.7, fill=False, lw=2.5, color="#1f45e0"))
            for r in range(n):
                pos = np.asarray(frame["positions"][r])
                trail = np.array([f["positions"][r] for f in frames[: k + 1]])
                ax.plot(trail[:, 0], trail[:, 1], color=ROBOT_COLORS[r], lw=1.2, alpha=0.6)
                ax.add_patch(Circle(pos, 1.0, color=ROBOT_COLORS[r], alpha=0.35 if frame["done"][r] else 0.95))
                ax.text(*pos, str(r), ha="center", va="center", color="white", fontsize=11, weight="bold")
                state = states[r][k]
                if state == "wait":
                    ax.add_patch(Circle(pos, 1.3, fill=False, lw=2.5, color=STATE_COLORS["wait"]))
                if state == "detour":
                    target = center(tuple(frame["detour"][r]))
                    ax.annotate("", xy=target, xytext=pos, arrowprops=dict(arrowstyle="->", lw=2.5, ls="--",
                                                                            color=STATE_COLORS["detour"]))
            ax.set_xlim(0, 25)
            ax.set_ylim(0, 25)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title("색칠 = 예약한 칸, 점선 = 계획 경로, 실선 = 지나온 길, 파란 고리 = 재계획", fontsize=10, loc="left")
            # the timeline
            for r in range(n):
                y = n - 1 - r
                start = 0
                for m in range(1, len(frames) + 1):
                    if m == len(frames) or states[r][m] != states[r][start]:
                        ax_t.barh(y, (m - start) * dt, left=start * dt, height=0.6, color=STATE_COLORS[states[r][start]],
                                  edgecolor="none")
                        start = m
                for step in turns[r]:
                    ax_t.plot([step * dt] * 2, [y - 0.42, y + 0.42], color="#111111", lw=1.2, ls=":")
                for step in replans[r]:
                    ax_t.plot([step * dt] * 2, [y - 0.42, y + 0.42], color="#1f45e0", lw=2)
                ax_t.text(-0.6, y, f"robot {r}", ha="right", va="center", fontsize=10, color=ROBOT_COLORS[r],
                          weight="bold")
                ax_t.text(len(frames) * dt + 0.6, y, labels[states[r][k]], va="center", fontsize=10,
                          color="#333")
            ax_t.axvline(k * dt, color="black", lw=1.5)
            ax_t.set_xlim(0, len(frames) * dt)
            ax_t.set_ylim(-0.6, n - 0.4)
            ax_t.set_yticks([])
            ax_t.set_xlabel("시간 [s]")
            for s in ("top", "right", "left"):
                ax_t.spines[s].set_visible(False)
            ax_t.set_title("회색 = 이동, 빨강 = 칸을 기다림, 주황 = 비켜 줌, 파란 선 = 재계획"
                           + (", 점선 = 판단" if any(turns) else ""), fontsize=10, loc="left")
            fig.text(0.02, 0.95, f"{args.title}   t = {k * dt:4.1f} s", fontsize=14, weight="bold")
            pushes = ", ".join(f"robot {a} → robot {b}" for a, b in frame["pushes"])
            fig.text(0.53, 0.86, "우선순위: robot " + " > ".join(str(r) for r in frame.get("order", range(n))), fontsize=11, color="#333")
            fig.text(0.53, 0.81, f"비키라고 요청: {pushes}" if pushes else "", fontsize=11, color=STATE_COLORS["wait"])
            writer.grab_frame()
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
