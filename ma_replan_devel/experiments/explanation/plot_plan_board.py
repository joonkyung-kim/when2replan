"""
    The plan board (PlanBoard) at one moment, drawn like when2replan's default video (the same look as
    plot_mutual_wait.py): the run of the artifact "계획판 시각표 공유" (4 robots, seed 0, ST-A*, 1.6 m/s, length bid,
    exact positions), recorded with every message posted to the board.

    At time tau every robot's latest message on the board is its shared plan. Drawn per robot, in its color:
    - the trajectory so far (dots every 0.1 s) and the robot at tau,
    - the rest of its shared plan from tau (a dashed line),
    - where the others predict it from the board 1, 2, ... 5 s ahead (diamonds, darker = sooner),
    - the waits in the plan that are still ahead (a square at the wait point; around the robot if it stands on it).
    The plan, the predictions and the waits have markers of their own, not the dots and rings of plot_mutual_wait
    (remaining plan, replan, 1 s prediction), so the two figures are not mixed up.
    No text but the robot numbers; the legend is a file of its own.

    python3 -m experiments.explanation.plot_plan_board [--time 4 8 12]
    -> ../plots/plan_board/seed0_board_t4.0.svg, ..._t8.0.svg, ..._t12.0.svg, seed0_board_legend.svg (and .png)
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from typing import List

import numpy as np

from experiments.explanation.plot_mutual_wait import (
    HEAD, INK, LEGEND_SIZE, ICON, ITEM_GAP, BOX_PAD, K, LEGEND_MARGIN, MAP_PKL, MAP_W, PAD, S, Panel, draw_map,
    draw_robot, heading, rgb, robot_colors, save, text, text_width)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "plots", "plan_board")
DATA = os.path.join(OUT_DIR, "data", "seed0_board.json")
WAIT = (230, 160, 0)  # the waits of a space-time plan (as in the ST-A* explainer)
BEAD_R = 0.32  # m, half the diagonal of a prediction diamond
WAIT_SIDE = 0.8  # m, the wait square
WAIT_NOW_SIDE = 2.7  # m, the wait square around a robot that stands at its wait point (it would hide under the robot)
ROBOT_R = 1.0  # m, the robot radius of the default video


def board_at(data, step: int):
    """
    every robot's latest message posted at or before step
    """
    out = {}
    for m in data["messages"]:
        if m["step"] < step:  # as PlanBoard.visible: posted before this step
            out[m["robot"]] = m  # the messages are in posting order per robot
    return out


def plan_ahead(m, tau: float, dt: float):
    """
    the points of the message from tau on (absolute time = start * dt + t), and its waits that end after tau
    """
    t0 = m["start"] * dt
    pts = [(x, y) for x, y, t in zip(m["x"], m["y"], m["t"]) if t0 + t >= tau]
    waits = [((m["x"][i], m["y"][i]), t0 + a, t0 + b) for i, a, b in m["waits"] if t0 + b > tau]
    return pts, waits


def diamond(pn: Panel, q, h: float, fill: str) -> None:
    """
    a prediction: a diamond with half diagonal h px and a white edge
    """
    x, y = pn.P(q)
    pn.add(f'<polygon points="{x:.1f},{y - h:.1f} {x + h:.1f},{y:.1f} {x:.1f},{y + h:.1f} {x - h:.1f},{y:.1f}" '
           f'fill="{fill}" stroke="white" stroke-width="1.5"/>')


def at_wait(data, r: int, step: int, q) -> bool:
    """
    the wait point lies under the robot (within its radius), where the small square would hide
    """
    p = data["positions"][r][step]
    return float(np.hypot(p[0] - q[0], p[1] - q[1])) < ROBOT_R


def wait_square(pn: Panel, q, side: float) -> None:
    x, y = pn.P((q[0] - side / 2, q[1] - side / 2))
    pn.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{side * S:.1f}" height="{side * S:.1f}" fill="none" '
           f'stroke="{rgb(WAIT)}" stroke-width="5"/>')


def figure(data, polygons, tau: float, name: str) -> None:
    dt = data["dt"]
    step = int(round(tau / dt))
    parts: List[str] = []
    pn = Panel(parts, PAD, HEAD)
    draw_map(pn, polygons)
    n = len(data["positions"])
    for r in range(n):
        pn.circle(data["goals"][r], 0.5 * S, stroke=rgb(robot_colors(r)[0]), width=2)
    board = board_at(data, step)
    for r in range(n):  # the shared plans from tau, under everything else
        if step >= data["done"][str(r)]:
            continue
        pts, _ = plan_ahead(board[r], tau, dt)
        if len(pts) > 1:
            line = " ".join(f"{pn.P(q)[0]:.1f},{pn.P(q)[1]:.1f}" for q in pts)
            pn.add(f'<polyline points="{line}" fill="none" stroke="{rgb(robot_colors(r)[0], 0.85)}" stroke-width="3" '
                   f'stroke-dasharray="9 6" stroke-linejoin="round"/>')
    for r in range(n):  # the trajectories so far
        for q in data["positions"][r][:step + 1]:
            pn.circle(q, 0.1 * S, fill=rgb(robot_colors(r)[1]))
    for r in range(n):  # the waits ahead and the beads (the others' prediction from the board)
        if step >= data["done"][str(r)]:
            continue
        _, waits = plan_ahead(board[r], tau, dt)
        for q, _, _ in waits[:1]:  # consecutive wait entries share the point
            if not at_wait(data, r, step, q):
                wait_square(pn, q, WAIT_SIDE)
        beads = data["beads"][r][step] or []
        for k, q in reversed(list(enumerate(beads))):
            diamond(pn, q, BEAD_R * S, rgb(robot_colors(r)[0], 1.0 - 0.15 * k))
    for r in range(n):
        traj = np.asarray(data["positions"][r][:step + 1])
        draw_robot(pn, traj[-1], heading(traj), robot_colors(r)[0], str(r))
        if step < data["done"][str(r)] and any(at_wait(data, r, step, q) for q, _, _ in plan_ahead(board[r], tau, dt)[1][:1]):
            wait_square(pn, traj[-1], WAIT_NOW_SIDE)  # at its wait point: around the robot
    save(parts, int(HEAD + MAP_W * S + PAD), name, out_dir=OUT_DIR)
    posted = ", ".join(f"robot {r}: {board[r]['step'] * dt:.1f} s" for r in sorted(board))
    print(f"  board at {tau:.1f} s, messages posted at {posted}")


def legend_figure(name: str) -> None:
    """
    one row, like plot_mutual_wait's legend
    """
    items = [("ring", "robot"), ("goal", "goal"), ("dots", "trajectory"), ("plan", "shared plan (from the board)"),
             ("beads", "predicted +1 … +5 s"), ("wait", "wait in the plan")]
    widths = [ICON + text_width(lab, LEGEND_SIZE) for _, lab in items]
    inner = sum(widths) + ITEM_GAP * (len(items) - 1)
    box_h = LEGEND_SIZE + 2 * BOX_PAD + 6
    top = LEGEND_MARGIN
    y0 = top + box_h / 2 + 0.36 * LEGEND_SIZE
    parts = [f'<rect x="{LEGEND_MARGIN}" y="{top}" width="{inner + 2 * BOX_PAD:.1f}" height="{box_h}" rx="8" '
             f'fill="white" stroke="{rgb((150, 155, 170))}" stroke-width="2"/>']
    x = LEGEND_MARGIN + BOX_PAD
    for (kind, lab), w in zip(items, widths):
        cy, mx = y0 - 0.36 * LEGEND_SIZE, x + 16 * K

        def circle(cx_, r, fill="none", stroke="none", width=0.0):
            parts.append(f'<circle cx="{cx_:.1f}" cy="{cy:.1f}" r="{r * K:.1f}" fill="{fill}" stroke="{stroke}" '
                         f'stroke-width="{width * K:.1f}"/>')

        if kind == "ring":
            circle(mx, 14, stroke=rgb(INK), width=5.5)
        elif kind == "goal":
            circle(mx, 13, stroke=rgb(INK), width=3)
        elif kind == "dots":  # the trajectory colors of robots 0-3
            for k in range(8):
                circle(x + (3 + 4.0 * k) * K, 3.4, fill=rgb(robot_colors(k // 2)[1]))
        elif kind == "plan":
            parts.append(f'<line x1="{x:.1f}" y1="{cy:.1f}" x2="{x + 34 * K:.1f}" y2="{cy:.1f}" stroke="{rgb(INK, 0.85)}" '
                         f'stroke-width="{3 * K:.1f}" stroke-dasharray="{9 * K:.1f} {6 * K:.1f}"/>')
        elif kind == "beads":
            for k in reversed(range(3)):
                h, cx_ = 8 * K, x + (8 + 12 * k) * K
                parts.append(f'<polygon points="{cx_:.1f},{cy - h:.1f} {cx_ + h:.1f},{cy:.1f} {cx_:.1f},{cy + h:.1f} '
                             f'{cx_ - h:.1f},{cy:.1f}" fill="{rgb(INK, 1.0 - 0.3 * k)}" stroke="white" '
                             f'stroke-width="{1.2 * K:.1f}"/>')
        elif kind == "wait":
            a = 11 * K
            parts.append(f'<rect x="{mx - a:.1f}" y="{cy - a:.1f}" width="{2 * a:.1f}" height="{2 * a:.1f}" fill="none" '
                         f'stroke="{rgb(WAIT)}" stroke-width="{4 * K:.1f}"/>')
        text(parts, x + ICON, y0, lab, size=LEGEND_SIZE, color=INK)
        x += w + ITEM_GAP
    save(parts, int(round(top + box_h + LEGEND_MARGIN)), name, w=int(round(inner + 2 * BOX_PAD + 2 * LEGEND_MARGIN)),
         out_dir=OUT_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--time", type=float, nargs="+", default=[4.0, 8.0, 12.0], help="the moments to draw [s]")
    parser.add_argument("--data", default=DATA)
    args = parser.parse_args()
    with open(args.data) as f:
        data = json.load(f)
    with open(MAP_PKL, "rb") as f:
        polygons = [np.asarray(p) for p in pickle.load(f)]
    for tau in args.time:
        figure(data, polygons, tau, f"seed0_board_t{tau:.1f}")
    legend_figure("seed0_board_legend")


if __name__ == "__main__":
    main()
