"""
    Trajectory comparison of the mutual-wait case (artifact "계획판 시각표 공유", "서로 기다리며 멈추는 경우"):
    4 robots, seed 6, ST, tracker timing, length bid; left the original bid (conflict 50 + blocked 100), right blocked
    only (conflict 0 + blocked 100), where robots 0 and 2 stop in front of the crossing from about 15 s to the 50 s limit.

    Drawn like when2replan's default video (ma_replan/pygame_visualizer.py): white ground, dark pillars with the 1 m
    light grey inflation, y down, robot 0 green, the others in OTHER_ROBOT_COLORS (each trajectory in its robot's color),
    trajectory dots every 0.1 s, larger dots where the robot replanned, robots as rings with two wheels.

    Input: the two recorded runs (positions, plans, token cycles, 1 s predictions), kept in plots/mutual_wait/data/.

    python3 -m experiments.explanation.plot_mutual_wait
    -> ../plots/mutual_wait/seed6_conflict50_trajectories.svg, seed6_conflict0_trajectories.svg, seed6_legend.svg
       (and .png)
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import pickle
from typing import List, Optional, Sequence

import numpy as np

from ma_replan import pygame_visualizer as pv

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "..", "..", "..", "plots", "mutual_wait")
MAP_PKL = os.path.join(HERE, "..", "..", "outputs", "token_replan", "4robot_timingtracker_plannerspacetime", "replay",
                       "merit_shared_seed0_map.pkl")  # the 16 pillar map, as the default video gets it

S = 34.0  # px per m (the default video: 45)
MAP_W = 25.0
LINE = pv.LINE_WIDTH * S / pv.SCALE  # the robot ring, scaled like the rest
FONT = "Helvetica, Arial, sans-serif"
INK, MUTED = (20, 24, 36), (95, 100, 115)
PAD, HEAD = 34, 34  # one run per figure: only the map (the legend is a file of its own)
W = int(2 * PAD + MAP_W * S)


def rgb(c, a: float = 1.0) -> str:
    return f"rgb({c[0]},{c[1]},{c[2]})" if a >= 1.0 else f"rgba({c[0]},{c[1]},{c[2]},{a:.2f})"


def robot_colors(r: int):
    """
    (robot, trajectory, replan dot): the default video's robot colors, the trajectory in the robot's color
    """
    if r == 0:
        return pv.GREEN, pv.GREEN, pv.GREEN
    c = pv.OTHER_ROBOT_COLORS[r][0]
    return c, c, c


class Panel:
    def __init__(self, parts: List[str], ox: float, oy: float) -> None:
        self.parts, self.ox, self.oy = parts, ox, oy

    def P(self, p) -> tuple:
        return self.ox + p[0] * S, self.oy + p[1] * S  # y down, as in the default video

    def add(self, s: str) -> None:
        self.parts.append(s)

    def circle(self, p, r_px, fill="none", stroke="none", width=0.0, dash="") -> None:
        x, y = self.P(p)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r_px:.1f}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{width:.1f}"{d}/>')


def text(parts, x, y, s, size=20, color=INK, anchor="start", weight="normal", halo=False) -> None:
    style = f'font-family="{FONT}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}"'
    s = html.escape(s, quote=False)
    if halo:
        parts.append(f'<text x="{x:.1f}" y="{y:.1f}" {style} fill="none" stroke="white" stroke-width="5" '
                     f'stroke-linejoin="round">{s}</text>')
    parts.append(f'<text x="{x:.1f}" y="{y:.1f}" {style} fill="{rgb(color)}">{s}</text>')


def draw_map(pn: Panel, polygons) -> None:
    x0, y0 = pn.P((0, 0))
    pn.add(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{MAP_W * S:.1f}" height="{MAP_W * S:.1f}" fill="white" '
           f'stroke="{rgb((215, 218, 226))}" stroke-width="1.5"/>')
    r = pv.ROBOT_RADIUS
    for poly in polygons:  # the inflation: circles of the robot radius along the edges = a rounded rectangle
        p = np.asarray(poly)
        a, b = p.min(axis=0), p.max(axis=0)
        x, y = pn.P(a - r)
        pn.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{(b - a + 2 * r)[0] * S:.1f}" height="{(b - a + 2 * r)[1] * S:.1f}" '
               f'rx="{r * S:.1f}" fill="{rgb(pv.LIGHTGREY)}"/>')
    for poly in polygons:
        pts = " ".join(f"{pn.P(q)[0]:.1f},{pn.P(q)[1]:.1f}" for q in poly)
        pn.add(f'<polygon points="{pts}" fill="{rgb(pv.BLACK)}"/>')


def draw_robot(pn: Panel, p, yaw: float, color, label: Optional[str] = None) -> None:
    """
    pygame_visualizer.draw_robot: a ring of the robot radius and two wheels at the sides
    """
    pn.circle(p, pv.ROBOT_RADIUS * S - LINE / 2, fill=rgb((255, 255, 255), 0.75), stroke=rgb(color), width=LINE)
    wl, ww = pv.ROBOT_RADIUS * 0.4, pv.ROBOT_RADIUS * 0.2
    h, n = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    for side in (1, -1):
        c = np.asarray(p) + side * (pv.ROBOT_RADIUS - ww / 2.0) * n
        q = [c + wl * h + ww * n, c + wl * h - ww * n, c - wl * h - ww * n, c - wl * h + ww * n]
        pn.add(f'<polygon points="{" ".join(f"{pn.P(v)[0]:.1f},{pn.P(v)[1]:.1f}" for v in q)}" fill="{rgb(color)}"/>')
    if label is not None:
        x, y = pn.P(p)
        text(pn.parts, x, y + 8, label, size=22, color=color, anchor="middle", weight="bold")


def heading(traj: np.ndarray) -> float:
    for k in range(len(traj) - 1, 0, -1):
        d = traj[k] - traj[max(0, k - 5)]
        if np.hypot(*d) > 0.05:
            return math.atan2(d[1], d[0])
    return 0.0


def panel(parts, ox, oy, run, polygons, plans_of: Sequence[int] = (), predict: Sequence[int] = ()) -> None:
    pn = Panel(parts, ox, oy)
    draw_map(pn, polygons)
    n = run["num_robots"]
    for r in range(n):  # goals (the default video draws them under the map layer, thin rings)
        pn.circle(run["goals"][r], 0.5 * S, stroke=rgb(robot_colors(r)[0]), width=2)
    for r in plans_of:  # what is left of the robot's plan (its last message) from where it stands, as path dots
        m = run["messages"][str(r)][-1]
        plan = np.c_[m["x"], m["y"]]
        k = int(np.argmin(np.hypot(*(plan - np.asarray(run["positions"][r][-1])).T)))
        for q in plan[k::2]:
            pn.circle(q, 2.2, fill=rgb(robot_colors(r)[0], 0.6))
    dt = run["dt"]
    for r in range(n):
        traj = np.asarray(run["positions"][r])
        _, tc, rc = robot_colors(r)
        for p in traj:
            pn.circle(p, 0.1 * S, fill=rgb(tc))
        for c in run["cycles"][str(r)]:
            k = int(round(c["cycle"] / dt))
            if c["replan"] and k < len(traj):
                pn.circle(traj[k], 0.2 * S, fill=rgb(rc))
    for r in predict:  # where the other robots expect this one 1 s from now (the DWA keeps out of there)
        q = run["ahead"][r][len(run["positions"][r]) - 1]
        pn.circle(q, pv.ROBOT_RADIUS * S - 2, fill=rgb(robot_colors(r)[0], 0.10), stroke=rgb(robot_colors(r)[0]),
                  width=3, dash="9 6")
    for r in range(n):
        traj = np.asarray(run["positions"][r])
        draw_robot(pn, traj[-1], heading(traj), robot_colors(r)[0], str(r))


LEGEND_SIZE = 36  # legend font px; the icons, gaps and padding scale with it
K = LEGEND_SIZE / 30
ICON, ITEM_GAP, BOX_PAD = 44 * K, 30 * K, 14 * K  # legend: icon width, gap between items, padding
LEGEND_MARGIN = 2  # legend: white around its border (only the stroke)
LEGEND_FONT = "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf"  # what librsvg uses for Helvetica


def text_width(s: str, size: float) -> float:
    try:
        from PIL import ImageFont
        return ImageFont.truetype(LEGEND_FONT, int(size)).getlength(s)
    except (OSError, ImportError):
        return 0.55 * size * len(s)




LEGEND_ITEMS = [("ring", INK, "robot (last position)"), ("goal", INK, "goal"), ("dots", None, "trajectory"),
                ("big", INK, "replan"), ("plan", INK, "remaining plan (robots 0, 2)"), ("ghost", INK, "predicted 1 s ahead")]


def legend_item(parts, x, yy, kind, c, lab) -> None:
    """
    the icon (ICON wide, centered on the text's middle) and the label, x: the icon's left, yy: the text's baseline;
    sizes are for 30 px text, times K
    """
    cy, mx = yy - 0.36 * LEGEND_SIZE, x + 16 * K

    def circle(cx_, r, fill="none", stroke="none", width=0.0, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<circle cx="{cx_:.1f}" cy="{cy:.1f}" r="{r * K:.1f}" fill="{fill}" stroke="{stroke}" '
                     f'stroke-width="{width * K:.1f}"{d}/>')

    if kind == "ring":
        circle(mx, 14, stroke=rgb(c), width=5.5)
    elif kind == "dots":  # the trajectory colors of robots 0-3
        for k in range(8):
            circle(x + (3 + 4.0 * k) * K, 3.4, fill=rgb(robot_colors(k // 2)[1]))
    elif kind == "big":
        circle(mx, 9, fill=rgb(c))
    elif kind == "goal":
        circle(mx, 13, stroke=rgb(c), width=3)
    elif kind == "plan":
        for k in range(7):
            circle(x + (3 + 5 * k) * K, 2.8, fill=rgb(c, 0.7))
    elif kind == "ghost":
        circle(mx, 14, fill=rgb(c, 0.10), stroke=rgb(c), width=3.5, dash=f"{6 * K:.1f} {4 * K:.1f}")
    text(parts, x + ICON, yy, lab, size=LEGEND_SIZE, color=INK)


def arrivals(run) -> str:
    out = []
    for e in run["results"]:
        out.append(f"{e['robot']}: {e['time']:.1f} s" if e["outcome"] == "goal" else f"{e['robot']}: –")
    return "arrival  " + " · ".join(out)


def replans(run) -> str:
    return "replans (incl. the first plan)  " + " / ".join(str(e["replans"]) for e in run["results"])


def save(parts: List[str], h: int, name: str, w: int = W, out_dir: str = OUT_DIR) -> None:
    """
    the SVG, and a PNG rasterized like the explainer videos (librsvg)
    """
    os.makedirs(out_dir, exist_ok=True)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
           f'<rect width="100%" height="100%" fill="white"/>\n' + "\n".join(parts) + "\n</svg>\n")
    path = os.path.join(out_dir, name + ".svg")
    with open(path, "w") as f:
        f.write(svg)
    print(os.path.normpath(path))
    try:
        from PIL import Image
        from experiments.explanation import make_planner_videos as mv
        mv.W, mv.H = w, h
        Image.fromarray(mv.Raster()(svg)).save(path[:-4] + ".png")
        print(os.path.normpath(path[:-4] + ".png"))
    except (OSError, RuntimeError) as e:
        print(f"no PNG: {e}")


def figure(run, polygons, title: str, numbers: str, note: Sequence[str], waiting: Sequence[int], name: str) -> None:
    """
    the map of one run, no text (title, numbers and note are only printed); the legend is a file of its own
    """
    parts: List[str] = []
    print(f"{name}: {title}\n  {numbers}\n  " + " ".join(note))
    panel(parts, PAD, HEAD, run, polygons, plans_of=waiting, predict=waiting)
    save(parts, int(HEAD + MAP_W * S + PAD), name)


def legend_figure(name: str) -> None:
    """
    the legend of both figures (with the plan and the prediction) in one row, the image as wide as the row
    """
    widths = [ICON + text_width(lab, LEGEND_SIZE) for _, _, lab in LEGEND_ITEMS]
    inner = sum(widths) + ITEM_GAP * (len(LEGEND_ITEMS) - 1)
    box_h = LEGEND_SIZE + 2 * BOX_PAD + 6
    top = LEGEND_MARGIN
    y0 = top + box_h / 2 + 0.36 * LEGEND_SIZE  # the baseline that puts the text's middle at the box's middle
    parts = [f'<rect x="{LEGEND_MARGIN}" y="{top}" width="{inner + 2 * BOX_PAD:.1f}" height="{box_h}" rx="8" fill="white" '
             f'stroke="{rgb((150, 155, 170))}" stroke-width="2"/>']
    x = LEGEND_MARGIN + BOX_PAD
    for (kind, c, lab), w in zip(LEGEND_ITEMS, widths):
        legend_item(parts, x, y0, kind, c, lab)
        x += w + ITEM_GAP
    save(parts, int(round(top + box_h + LEGEND_MARGIN)), name, w=int(round(inner + 2 * BOX_PAD + 2 * LEGEND_MARGIN)))


def still_from(run, r: int) -> float:
    """
    from when the robot stays within 5 cm of its last position
    """
    q = np.asarray(run["positions"][r])
    far = np.nonzero(np.hypot(*(q - q[-1]).T) > 0.05)[0]
    return (far[-1] + 1) * run["dt"] if len(far) else 0.0


def collisions(run) -> str:
    stops = [c["collision"] for c in run["collisions"] if c["collision"]]
    robot = sum(1 for c in stops if c.get("cause") == "robot")
    contacts = sum(len(c["robot_contacts"]) for c in run["collisions"]) // 2
    return (f"Robot–robot collision stops {robot}, robot–wall collision stops {len(stops) - robot}, contacts {contacts}; "
            f"closest centers {run['min_center_dist']['dist']:.2f} m.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--original", default=os.path.join(OUT_DIR, "data", "seed6_conflict50.json"))
    parser.add_argument("--blocked_only", default=os.path.join(OUT_DIR, "data", "seed6_conflict0.json"))
    args = parser.parse_args()
    with open(args.original) as f:
        orig = json.load(f)
    with open(args.blocked_only) as f:
        only = json.load(f)
    with open(MAP_PKL, "rb") as f:
        polygons = [np.asarray(p) for p in pickle.load(f)]

    last = max(e["time"] for e in orig["results"])
    figure(orig, polygons, "Original bid: conflict 50 + blocked 100", f"{arrivals(orig)}   |   {replans(orig)}",
           [f"All four robots arrive by {last:.1f} s.", collisions(orig)], (), "seed6_conflict50_trajectories")
    stuck = [e["robot"] for e in only["results"] if e["outcome"] != "goal"]
    a, b = stuck[:2]
    figure(only, polygons, "Blocked only: conflict 0 + blocked 100", f"{arrivals(only)}   |   {replans(only)}",
           [f"Robots {a} and {b} stand still from {min(still_from(only, a), still_from(only, b)):.1f} s to the 50 s limit: "
            "each expects", "the other in the crossing 1 s later (dashed rings). Neither path is blocked and the bid is 0,",
            "so nobody replans. " + collisions(only)], stuck, "seed6_conflict0_trajectories")
    legend_figure("seed6_legend")


if __name__ == "__main__":
    main()
