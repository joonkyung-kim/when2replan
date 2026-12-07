"""
    Steps 3-6 of the TimedDijkstra explainer (the artifact "TimedDijkstra and space-time A*") as four SVGs, drawn in
    the style of the when2replan videos (scripts/pygame_visualizer.py: 45 px/m, black obstacles with a light grey
    inflation, robots as thick circles with two wheels, the ego robot green, the other robot purple, the goal a thin
    circle, the reference path as dots, "Time: ..." in the top left).

    The toy is the one of the artifact (same rules as ma_replan/shared_plans.py, method.md 5.5, smaller map):
      a 20 m x 14 m crossroads, A goes left -> right along y = 6, B goes top -> bottom along x = 10 (shared path),
      both at 1.6 m/s. Dijkstra on the map inflated by 1.1 m, conflict if |P_n - B(t_n + eta)| < 2.3 m for
      eta in {-1, 0, +1} s, then 9 discs (radius 1.3 m) at B(t_c + q), q = -1 .. +1 s every 0.25 s, not within
      2.5 m of A's start or goal, and plan again (at most 8 repairs).
    The y axis points up, as in the artifact (the videos draw y down).

    By default the figures have no text (only the robot letters A, B inside the robots) and are cropped to the map;
    the legend of each is a file of its own, one row (as plot_mutual_wait.py). --annotated: the old figures with the
    step title, the formulas, the labels and the legend under the map (as the explainer video draws them).

    python3 -m experiments.explanation.make_timed_dijkstra_svgs [--annotated]
    -> ../plots/timedijkstra/step{3,4,5,6}_*.svg (and .png), step{3,4,5,6}_*_legend.svg (and .png),
       steps3to6_grid.svg (and .png): the four in 2x2, (a)-(d) under them, one legend over them
"""

from __future__ import annotations

import heapq
import html
import math
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "plots", "timedijkstra")

# toy (same numbers as the artifact)
W_MAP, H_MAP, RES = 20.0, 14.0, 0.25
INFL, SPEED, CONFLICT_DIST, DISC_RADIUS, KEEP_CLEAR, HORIZON = 1.1, 1.6, 2.3, 1.3, 2.5, 15.0
BLOCKS = [(3, 0, 8.5, 4.5), (11.5, 0, 17, 4.5), (3, 7.5, 8.5, 11), (11.5, 7.5, 17, 11)]
A_START, A_GOAL = (1.5, 6.0), (18.5, 6.0)
B_START, B_GOAL = (10.0, 12.75), (10.0, 1.0)
NX, NY = round(W_MAP / RES), round(H_MAP / RES)

# when2replan video style (scripts/pygame_visualizer.py)
SCALE = 45  # px per m
ROBOT_RADIUS, LINE_WIDTH, GOAL_RADIUS = 1.0, 10, 1.0
BLACK, LIGHTGREY, WHITE = (20, 20, 40), (230, 230, 230), (255, 255, 255)
GREEN, LIGHTGREEN, DARKGREEN = (44, 150, 44), (152, 223, 138), (20, 90, 20)
PURPLE, LIGHTPURPLE, DARKPURPLE = (148, 103, 189), (197, 176, 213), (90, 50, 130)
AMBER = (255, 190, 0)
DISC_RED = (214, 39, 40)  # experiments/explanation/make_repair_replay.py
INK, MUTED = (31, 42, 68), (110, 118, 135)
FONT = "Helvetica, Arial, sans-serif"

TEXT = True  # False: Svg.text draws nothing (the text-free figures of main); the other scripts keep the text

# canvas: header, map, footer
MARGIN, HEADER, FOOTER = 30, 142, 92
CANVAS_W = int(W_MAP * SCALE) + 2 * MARGIN
CANVAS_H = HEADER + int(H_MAP * SCALE) + FOOTER


# ------------------------------------------------------------------ toy TimedDijkstra (port of the artifact's plan.js)
def cx(i: int) -> float:
    return (i + 0.5) * RES


def cell_of(p: Sequence[float]) -> Tuple[int, int]:
    return min(NX - 1, int(math.floor(p[0] / RES))), min(NY - 1, int(math.floor(p[1] / RES)))


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


XS, YS = np.meshgrid(cx(np.arange(NX)), cx(np.arange(NY)))  # [j, i]
_d = np.full((NY, NX), np.inf)
for x0, y0, x1, y1 in BLOCKS:
    dx = np.maximum.reduce([x0 - XS, XS - x1, np.zeros_like(XS)])
    dy = np.maximum.reduce([y0 - YS, YS - y1, np.zeros_like(YS)])
    _d = np.minimum(_d, np.hypot(dx, dy))
FREE = _d > INFL
MOVES = [(di, dj, math.hypot(di, dj) * RES) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]


def field(goal, discs) -> np.ndarray:
    ok = FREE.copy()
    for c in discs:
        ok &= np.hypot(XS - c[0], YS - c[1]) > DISC_RADIUS + INFL
    g = cell_of(goal)
    ok[g[1], g[0]] = True
    F = np.full((NY, NX), np.inf)
    F[g[1], g[0]] = 0.0
    heap = [(0.0, g[0], g[1])]
    while heap:
        d, i, j = heapq.heappop(heap)
        if d > F[j, i]:
            continue
        for di, dj, c in MOVES:
            a, b = i + di, j + dj
            if 0 <= a < NX and 0 <= b < NY and ok[b, a] and d + c < F[b, a]:
                F[b, a] = d + c
                heapq.heappush(heap, (d + c, a, b))
    return F


def descend(F: np.ndarray, start) -> Optional[List[Tuple[float, float]]]:
    i, j = cell_of(start)
    if not np.isfinite(F[j, i]):
        return None
    out = [(cx(i), cx(j))]
    while F[j, i] > 0:
        best, bv = None, math.inf
        for di, dj, c in MOVES:
            a, b = i + di, j + dj
            if 0 <= a < NX and 0 <= b < NY and F[b, a] + c < bv - 1e-9:
                bv, best = F[b, a] + c, (a, b)
        i, j = best
        out.append((cx(i), cx(j)))
    return out


def arc(path) -> List[float]:
    s = [0.0]
    for k in range(1, len(path)):
        s.append(s[-1] + dist(path[k - 1], path[k]))
    return s


B_PATH = descend(field(B_GOAL, []), B_START)


def snap(p) -> Tuple[float, float]:
    """
    the center of p's cell: the paths start and end at cell centers, so the robots and goals are drawn there
    """
    i, j = cell_of(p)
    return cx(i), cx(j)


A_START_C, A_GOAL_C, B_START_C, B_GOAL_C = snap(A_START), snap(A_GOAL), snap(B_START), snap(B_GOAL)
B_S = arc(B_PATH)
B_TIMES = [s / SPEED for s in B_S]


def at(path, times, t: float) -> Tuple[float, float]:
    if t <= times[0]:
        return path[0]
    for k in range(1, len(path)):
        if times[k] >= t:
            f = (t - times[k - 1]) / ((times[k] - times[k - 1]) or 1.0)
            return (path[k - 1][0] + f * (path[k][0] - path[k - 1][0]), path[k - 1][1] + f * (path[k][1] - path[k - 1][1]))
    return path[-1]


def pred_b(tau: float) -> Tuple[float, float]:
    return at(B_PATH, B_TIMES, max(tau, 0.0))


def conflict(path, times, window: float):
    for n, (p, t) in enumerate(zip(path, times)):
        if t > HORIZON:
            break
        for eta in (-window, 0.0, window):
            q = pred_b(t + eta)
            if dist(p, q) < CONFLICT_DIST:
                return dict(n=n, t=t, eta=eta, p=p, q=q, d=dist(p, q))
    return None


def timed_dijkstra(max_repairs: int = 8, window: float = 1.0):
    discs, steps = [], []
    for r in range(max_repairs + 1):
        path = descend(field(A_GOAL, discs), A_START)
        if path is None:
            steps.append(dict(r=r, path=None))
            break
        times = [s / SPEED for s in arc(path)]
        c = conflict(path, times, window)
        st = dict(r=r, path=path, times=times, discs=list(discs), conflict=c, length=arc(path)[-1])
        steps.append(st)
        if c is None:
            break
        add = [dict(c=pred_b(c["t"] + q), t=c["t"] + q) for q in np.arange(-window, window + 1e-9, 0.25)]
        st["add"] = [d for d in add if dist(d["c"], A_START) > KEEP_CLEAR and dist(d["c"], A_GOAL) > KEEP_CLEAR]
        if not st["add"]:
            break
        discs += [d["c"] for d in st["add"]]
    return steps


# ------------------------------------------------------------------ SVG drawing in the video style
def rgb(c, a: float = 1.0) -> str:
    return f"rgb({c[0]},{c[1]},{c[2]})" if a >= 1.0 else f"rgba({c[0]},{c[1]},{c[2]},{a:.2f})"


def X(x: float) -> float:
    return MARGIN + x * SCALE


def Y(y: float) -> float:
    return HEADER + (H_MAP - y) * SCALE


def m(v: float) -> float:
    return v * SCALE


class Svg:
    def __init__(self) -> None:
        self.parts: List[str] = []

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, size=22, color=INK, anchor="start", weight="normal", halo=True, italic=False,
             always: bool = False) -> None:
        if not (TEXT or always):
            return
        style = f'font-family="{FONT}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}"'
        style += ' font-style="italic"' if italic else ""
        s = html.escape(s, quote=False)
        if halo:
            self.add(f'<text x="{x:.1f}" y="{y:.1f}" {style} fill="none" stroke="white" stroke-width="6" '
                     f'stroke-linejoin="round" opacity="0.9">{s}</text>')
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" {style} fill="{rgb(color)}">{s}</text>')

    def circle(self, p, r_px, fill="none", stroke="none", width=0.0, dash="") -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<circle cx="{X(p[0]):.1f}" cy="{Y(p[1]):.1f}" r="{r_px:.1f}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{width}"{d}/>')

    def document(self, size: Tuple[int, int] = (CANVAS_W, CANVAS_H)) -> str:
        body = "\n".join(self.parts)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]}" height="{size[1]}" '
                f'viewBox="0 0 {size[0]} {size[1]}">\n<rect width="100%" height="100%" fill="white"/>\n'
                f"{body}\n</svg>\n")

    def save(self, name: str, out_dir: str = OUT_DIR, size: Tuple[int, int] = (CANVAS_W, CANVAS_H)) -> str:
        path = os.path.join(out_dir, name)
        with open(path, "w") as f:
            f.write(self.document(size))
        return path


def draw_map(s: Svg) -> None:
    # light grey inflation (pygame: circles of the robot radius along the obstacle edges), then the obstacles
    s.parts.insert(0, f'<defs><clipPath id="map"><rect x="{X(0)}" y="{Y(H_MAP)}" width="{m(W_MAP)}" '
                      f'height="{m(H_MAP)}"/></clipPath></defs>')
    s.add(f'<g clip-path="url(#map)">')
    for x0, y0, x1, y1 in BLOCKS:
        r = ROBOT_RADIUS
        s.add(f'<rect x="{X(x0 - r):.1f}" y="{Y(y1 + r):.1f}" width="{m(x1 - x0 + 2 * r):.1f}" '
              f'height="{m(y1 - y0 + 2 * r):.1f}" rx="{m(r):.1f}" fill="{rgb(LIGHTGREY)}"/>')
    for x0, y0, x1, y1 in BLOCKS:
        s.add(f'<rect x="{X(x0):.1f}" y="{Y(y1):.1f}" width="{m(x1 - x0):.1f}" height="{m(y1 - y0):.1f}" '
              f'fill="{rgb(BLACK)}"/>')
    s.add("</g>")
    s.add(f'<rect x="{X(0)}" y="{Y(H_MAP)}" width="{m(W_MAP)}" height="{m(H_MAP)}" fill="none" '
          f'stroke="{rgb(BLACK)}" stroke-width="2"/>')


def draw_goal(s: Svg, p, color) -> None:
    s.circle(p, m(GOAL_RADIUS / 2.0), stroke=rgb(color), width=2)


def draw_robot(s: Svg, p, yaw: float, color, ghost: bool = False) -> None:
    """
    pygame_visualizer.draw_robot: a ring of LINE_WIDTH px inside the robot radius, and two wheels at the sides;
    ghost (a predicted position): a dashed ring and no wheels
    """
    if ghost:
        s.circle(p, m(ROBOT_RADIUS) - 2, fill=rgb(color, 0.10), stroke=rgb(color), width=4, dash="10 7")
        return
    s.circle(p, m(ROBOT_RADIUS) - LINE_WIDTH / 2.0, stroke=rgb(color), width=LINE_WIDTH)
    wl, ww = ROBOT_RADIUS * 0.4, ROBOT_RADIUS * 0.2
    h, n = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    for side in (1, -1):
        c = np.asarray(p) + side * (ROBOT_RADIUS - ww / 2.0) * n
        pts = [c + wl * h + ww * n, c + wl * h - ww * n, c - wl * h - ww * n, c - wl * h + ww * n]
        s.add(f'<polygon points="{" ".join(f"{X(q[0]):.1f},{Y(q[1]):.1f}" for q in pts)}" fill="{rgb(color)}"/>')


def draw_dots(s: Svg, path, color, r: float = 0.05, alpha: float = 1.0) -> None:
    """
    pygame_visualizer: the reference path as dots of 0.05 m at the path points
    """
    for p in path:
        s.circle(p, max(m(r), 2.0), fill=rgb(color, alpha))


def draw_ticks(s: Svg, path, times, color, label_every: int, dx: float, dy: float, anchor="start",
               until: Optional[float] = None) -> None:
    """
    a mark every 1 s along a path (where the robot is at that time), labelled every label_every s
    """
    end = times[-1] if until is None else min(until, times[-1])
    t = 1
    while t < end:
        p = at(path, times, t)
        s.circle(p, 6, fill="white", stroke=rgb(color), width=3)
        if t % label_every == 0:
            s.text(X(p[0]) + dx, Y(p[1]) + dy, f"{t} s", size=19, color=color, anchor=anchor, weight="bold")
        t += 1


def draw_time(s: Svg, text: str) -> None:
    """
    pygame_visualizer: "Time: x s" in black at the top left of the frame
    """
    s.text(X(0) + 12, Y(H_MAP) + 44, text, size=40, color=BLACK, halo=True)


def header(s: Svg, step, title: str, *lines: str) -> None:
    """
    step: 1, 2, ... or a sub-step such as "2a"
    """
    s.text(MARGIN, 44, f"Step {step}.", size=30, color=INK, weight="bold", halo=False)
    s.text(MARGIN + 104 + 17 * (len(str(step)) - 1), 44, title, size=30, color=INK, weight="bold", halo=False)
    for k, line in enumerate(lines):
        s.text(MARGIN, 80 + 28 * k, line, size=20, color=MUTED, halo=False)


def legend(s: Svg, items, row: int = 0) -> None:
    """
    items: (kind, color, label), kind in robot, ghost, dots, tick, disc, ring, line, dashed
    """
    x, y = MARGIN + 4, HEADER + m(H_MAP) + 40 + row * 34
    for kind, color, lab in items:
        cy = y - 7
        if kind == "robot":
            s.add(f'<circle cx="{x + 11}" cy="{cy}" r="9" fill="none" stroke="{rgb(color)}" stroke-width="4"/>')
        elif kind == "ghost":
            s.add(f'<circle cx="{x + 11}" cy="{cy}" r="9" fill="{rgb(color, 0.1)}" stroke="{rgb(color)}" '
                  f'stroke-width="2.5" stroke-dasharray="4 3"/>')
        elif kind == "dots":
            for k in range(4):
                s.add(f'<circle cx="{x + 2 + 6 * k}" cy="{cy}" r="2.3" fill="{rgb(color)}"/>')
        elif kind == "faded":
            for k in range(4):
                s.add(f'<circle cx="{x + 2 + 6 * k}" cy="{cy}" r="2.3" fill="{rgb(color, 0.35)}"/>')
        elif kind == "tick":
            s.add(f'<circle cx="{x + 11}" cy="{cy}" r="6" fill="white" stroke="{rgb(color)}" stroke-width="3"/>')
        elif kind == "disc":
            s.add(f'<circle cx="{x + 11}" cy="{cy}" r="9" fill="{rgb(color, 0.35)}"/>')
        elif kind == "ring":
            s.add(f'<circle cx="{x + 11}" cy="{cy}" r="9" fill="none" stroke="{rgb(color, 0.7)}" stroke-width="2" '
                  f'stroke-dasharray="3 3"/>')
        elif kind == "line":
            s.add(f'<line x1="{x}" y1="{cy}" x2="{x + 22}" y2="{cy}" stroke="{rgb(color)}" stroke-width="4"/>')
        elif kind == "dot":
            s.add(f'<circle cx="{x + 11}" cy="{cy}" r="6" fill="{rgb(color)}"/>')
        elif kind == "dash":
            s.add(f'<line x1="{x}" y1="{cy}" x2="{x + 22}" y2="{cy}" stroke="{rgb(color, 0.6)}" stroke-width="2" '
                  f'stroke-dasharray="4 4"/>')
        elif kind == "slab":
            s.add(f'<rect x="{x + 2}" y="{cy - 9}" width="18" height="18" fill="{rgb(color, 0.18)}" '
                  f'stroke="{rgb(color, 0.5)}"/>')
        elif kind == "waitring":
            s.add(f'<circle cx="{x + 11}" cy="{cy}" r="8" fill="none" stroke="{rgb(color)}" stroke-width="4"/>')
        elif kind == "dotline":
            s.add(f'<line x1="{x}" y1="{cy}" x2="{x + 18}" y2="{cy}" stroke="{rgb(color)}" stroke-width="3"/>'
                  f'<circle cx="{x + 19}" cy="{cy}" r="5" fill="{rgb(color)}"/>')
        elif kind == "xline":
            s.add(f'<line x1="{x}" y1="{cy}" x2="{x + 10}" y2="{cy}" stroke="{rgb(color)}" stroke-width="3" '
                  f'stroke-dasharray="4 2"/><path d="M{x + 11},{cy - 5}L{x + 21},{cy + 5}M{x + 11},{cy + 5}'
                  f'L{x + 21},{cy - 5}" stroke="{rgb(color)}" stroke-width="3"/>')
        elif kind == "heat":
            s.add(f'<defs><linearGradient id="heat"><stop offset="0" stop-color="rgb(235,242,250)"/>'
                  f'<stop offset="1" stop-color="rgb(31,119,180)"/></linearGradient></defs>'
                  f'<rect x="{x - 6}" y="{cy - 7}" width="34" height="14" fill="url(#heat)"/>')
            x += 8
        elif kind == "goal":
            s.add(f'<circle cx="{x + 11}" cy="{cy}" r="7" fill="none" stroke="{rgb(color)}" stroke-width="2"/>')
        s.text(x + 30, y, lab, size=18, color=INK, halo=False)
        x += 30 + 9.6 * len(lab) + 26


def draw_discs(s: Svg, centers) -> None:
    """
    make_repair_replay.draw_discs: red discs of DISC_RADIUS and, dashed, the 2.4 m that Dijkstra keeps A's center from
    """
    for c in centers:
        s.circle(c, m(DISC_RADIUS + INFL), stroke=rgb(DISC_RED, 0.65), width=2, dash="6 5")
    for c in centers:
        s.circle(c, m(DISC_RADIUS), fill=rgb(DISC_RED, 0.16))
    for c in centers:
        s.circle(c, 3.5, fill=rgb(DISC_RED))


def scene(s: Svg, goal_a: str = "goal A") -> None:
    draw_map(s)
    draw_goal(s, A_GOAL_C, GREEN)
    draw_goal(s, B_GOAL_C, PURPLE)
    x = min(X(A_GOAL_C[0]) + 4.8 * len(goal_a), X(W_MAP) - 6)
    s.text(x, Y(A_GOAL_C[1]) + 52, goal_a, size=18, color=DARKGREEN, anchor="end")
    s.text(X(B_GOAL_C[0]) + 26, Y(B_GOAL_C[1]) + 7, "goal B", size=18, color=DARKPURPLE)


def robots(s: Svg) -> None:
    draw_robot(s, A_START_C, 0.0, GREEN)
    draw_robot(s, B_START_C, -math.pi / 2, PURPLE)
    if not TEXT:  # the letters inside the robots (on white, as the robot numbers of the other figures)
        for p in (A_START_C, B_START_C):
            s.circle(p, m(ROBOT_RADIUS) - LINE_WIDTH, fill=rgb(WHITE, 0.85))
        s.text(X(A_START_C[0]), Y(A_START_C[1]) + 9, "A", size=26, color=DARKGREEN, anchor="middle", weight="bold",
               halo=False, always=True)
        s.text(X(B_START_C[0]), Y(B_START_C[1]) + 9, "B", size=26, color=DARKPURPLE, anchor="middle", weight="bold",
               halo=False, always=True)
        return
    s.text(X(A_START_C[0]), Y(A_START_C[1]) + m(1.0) + 30, "A", size=24, color=DARKGREEN, anchor="middle", weight="bold")
    s.text(X(B_START_C[0]) - m(1.0) - 10, Y(B_START_C[1]) + 8, "B", size=24, color=DARKPURPLE, anchor="end",
           weight="bold")


CROP_PAD = 6  # px around the map in the text-free figures


def png(svg: str, w: int, h: int, path: str) -> None:
    from PIL import Image
    from experiments.explanation import make_planner_videos as mv
    mv.W, mv.H = w, h
    Image.fromarray(mv.Raster()(svg)).save(path)


def save_clean(s: Svg, name: str) -> str:
    """
    the figure cropped to the map (with CROP_PAD), SVG and PNG
    """
    x0, y0 = X(0) - CROP_PAD, Y(H_MAP) - CROP_PAD
    w, h = int(round(m(W_MAP) + 2 * CROP_PAD)), int(round(m(H_MAP) + 2 * CROP_PAD))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="{x0:.1f} {y0:.1f} {w} {h}">\n'
           f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w}" height="{h}" fill="white"/>\n' + "\n".join(s.parts) +
           "\n</svg>\n")
    path = os.path.join(OUT_DIR, name)
    with open(path, "w") as f:
        f.write(svg)
    png(svg, w, h, path[:-4] + ".png")
    return path


def legend_icon(out: List[str], kind: str, color, x: float, cy: float, K: Optional[float] = None) -> None:
    """
    the icon of a legend item (kind as legend()) from x, centered on cy, scaled by K (plot_mutual_wait's legends: K)
    """
    if K is None:
        from experiments.explanation.plot_mutual_wait import K
    mx = x + 16 * K

    def circle(cx_, r, fill="none", stroke="none", width=0.0, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<circle cx="{cx_:.1f}" cy="{cy:.1f}" r="{r * K:.1f}" fill="{fill}" stroke="{stroke}" '
                   f'stroke-width="{width * K:.1f}"{d}/>')

    if kind == "robot":
        circle(mx, 14, stroke=rgb(color), width=5.5)
    elif kind == "ghost":
        circle(mx, 14, fill=rgb(color, 0.1), stroke=rgb(color), width=3, dash=f"{5 * K:.1f} {3.5 * K:.1f}")
    elif kind in ("dots", "faded"):
        for k in range(5):
            circle(x + (4 + 6.5 * k) * K, 3.0, fill=rgb(color, 1.0 if kind == "dots" else 0.35))
    elif kind == "tick":
        circle(mx, 7, fill="white", stroke=rgb(color), width=3)
    elif kind == "disc":
        circle(mx, 13, fill=rgb(color, 0.3))
        circle(mx, 2.5, fill=rgb(color))
    elif kind == "ring":
        circle(mx, 14, stroke=rgb(color, 0.65), width=2, dash=f"{4 * K:.1f} {3 * K:.1f}")
    elif kind == "line":
        out.append(f'<line x1="{x:.1f}" y1="{cy:.1f}" x2="{x + 32 * K:.1f}" y2="{cy:.1f}" stroke="{rgb(color)}" '
                   f'stroke-width="{4 * K:.1f}"/>')
        for xx in (x, x + 32 * K):
            circle(xx, 4, fill=rgb(color))
    elif kind == "goal":
        circle(mx, 12, stroke=rgb(color), width=2.5)
    else:
        raise ValueError(kind)


def legend_file(items, name: str) -> str:
    """
    the legend of a figure as a file of its own: one row in a box, as plot_mutual_wait.legend_figure
    items: (kind, color, label) as legend()
    """
    from experiments.explanation.plot_mutual_wait import BOX_PAD, ICON, ITEM_GAP, K, LEGEND_MARGIN, LEGEND_SIZE, text_width
    widths = [ICON + text_width(lab, LEGEND_SIZE) for _, _, lab in items]
    inner = sum(widths) + ITEM_GAP * (len(items) - 1)
    box_h = LEGEND_SIZE + 2 * BOX_PAD + 6
    w, h = int(round(inner + 2 * BOX_PAD + 2 * LEGEND_MARGIN)), int(round(box_h + 2 * LEGEND_MARGIN))
    y0 = LEGEND_MARGIN + box_h / 2 + 0.36 * LEGEND_SIZE
    cy = y0 - 0.36 * LEGEND_SIZE
    out = [f'<rect x="{LEGEND_MARGIN}" y="{LEGEND_MARGIN}" width="{inner + 2 * BOX_PAD:.1f}" height="{box_h}" rx="8" '
           f'fill="white" stroke="{rgb((150, 155, 170))}" stroke-width="2"/>']
    x = LEGEND_MARGIN + BOX_PAD
    for (kind, color, lab), wd in zip(items, widths):
        legend_icon(out, kind, color, x, cy)
        out.append(f'<text x="{x + ICON:.1f}" y="{y0:.1f}" font-family="{FONT}" font-size="{LEGEND_SIZE}" '
                   f'fill="{rgb(INK)}">{html.escape(lab, quote=False)}</text>')
        x += wd + ITEM_GAP
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
           f'<rect width="100%" height="100%" fill="white"/>\n' + "\n".join(out) + "\n</svg>\n")
    path = os.path.join(OUT_DIR, name)
    with open(path, "w") as f:
        f.write(svg)
    png(svg, w, h, path[:-4] + ".png")
    return path


def finish(s: Svg, name: str, items, files: List[str]) -> None:
    """
    TEXT: the legend under the map, the whole canvas; else the map only and the legend as <name>_legend
    """
    if TEXT:
        legend(s, items)
        files.append(s.save(name))
        return
    files.append(save_clean(s, name))
    files.append(legend_file(items, name[:-4] + "_legend.svg"))
    PANELS[name] = list(s.parts)


PANELS = {}  # the text-free figures of main, for the 2x2 figure
GRID_LEGEND = [  # rows of the 2x2 figure's legend, the columns aligned
    [("robot", GREEN, "robot A"), ("robot", PURPLE, "robot B"), ("goal", INK, "goal"), ("tick", INK, "every 1 s")],
    [("dots", GREEN, "path of A"), ("faded", GREEN, "old path of A"), ("dots", PURPLE, "shared path of B")],
    [("ghost", INK, "A and B at the conflict"), ("line", DISC_RED, "distance < 2.3 m"),
     ("disc", DISC_RED, "B's predicted position"), ("ring", DISC_RED, "safety buffer")],
]
GRID_LEGEND_SIZE = 46  # px, the largest font of the 2x2 figure's legend (smaller if the columns do not fit)
GRID_GAP, GRID_PAD, CAPTION_H, CAPTION_SIZE = 30, 10, 84, 56  # px


def grid_figure(names: Sequence[str], out_name: str) -> str:
    """
    the four text-free figures in 2x2 with (a)-(d) under each, and one legend over them (rows of GRID_LEGEND, as
    wide as the grid)
    """
    from experiments.explanation.plot_mutual_wait import text_width
    pw, ph = int(round(m(W_MAP) + 2 * CROP_PAD)), int(round(m(H_MAP) + 2 * CROP_PAD))
    gw = 2 * pw + GRID_GAP
    out: List[str] = []
    # the legend: the largest font up to GRID_LEGEND_SIZE with which the aligned columns fit the grid's width; the
    # icons, gaps and padding scale with it (as plot_mutual_wait's legends: 44, 30, 14 px at 30 px)
    ncol = max(len(r) for r in GRID_LEGEND)
    for LEGEND_SIZE in range(GRID_LEGEND_SIZE, 19, -1):
        K = LEGEND_SIZE / 30
        ICON, ITEM_GAP, BOX_PAD = 44 * K, 30 * K, 14 * K
        widths = [[ICON + text_width(lab, LEGEND_SIZE) for _, _, lab in row] for row in GRID_LEGEND]
        cols = [max(w[c] for w in widths if c < len(w)) for c in range(ncol)]
        gap = (gw - 2 * BOX_PAD - sum(cols)) / (ncol - 1)
        if gap >= ITEM_GAP:
            break
    print(f"  grid legend: {LEGEND_SIZE} px font, {gap:.0f} px between the columns")
    row_h = LEGEND_SIZE * 1.45
    box_h = len(GRID_LEGEND) * row_h + 2 * BOX_PAD - (row_h - LEGEND_SIZE) + 6
    out.append(f'<rect x="{GRID_PAD}" y="{GRID_PAD}" width="{gw}" height="{box_h:.1f}" rx="8" fill="white" '
               f'stroke="{rgb((150, 155, 170))}" stroke-width="2"/>')
    for i, row in enumerate(GRID_LEGEND):
        y0 = GRID_PAD + BOX_PAD + 3 + i * row_h + 0.86 * LEGEND_SIZE
        x = GRID_PAD + BOX_PAD
        for c, (kind, color, lab) in enumerate(row):
            legend_icon(out, kind, color, x, y0 - 0.36 * LEGEND_SIZE, K)
            out.append(f'<text x="{x + ICON:.1f}" y="{y0:.1f}" font-family="{FONT}" font-size="{LEGEND_SIZE}" '
                       f'fill="{rgb(INK)}">{html.escape(lab, quote=False)}</text>')
            x += cols[c] + gap
    # the panels
    top = GRID_PAD + box_h + GRID_GAP
    x0, y0 = X(0) - CROP_PAD, Y(H_MAP) - CROP_PAD
    for k, name in enumerate(names):
        px, py = GRID_PAD + (k % 2) * (pw + GRID_GAP), top + (k // 2) * (ph + CAPTION_H)
        body = "\n".join(PANELS[name]).replace('id="map"', f'id="map{k}"').replace("url(#map)", f"url(#map{k})")
        out.append(f'<svg x="{px:.1f}" y="{py:.1f}" width="{pw}" height="{ph}" viewBox="{x0:.1f} {y0:.1f} {pw} {ph}">'
                   f'\n{body}\n</svg>')
        out.append(f'<text x="{px + pw / 2:.1f}" y="{py + ph + CAPTION_H * 0.72:.1f}" font-family="{FONT}" '
                   f'font-size="{CAPTION_SIZE}" text-anchor="middle" fill="{rgb(INK)}">({"abcd"[k]})</text>')
    w = int(round(gw + 2 * GRID_PAD))
    h = int(round(top + 2 * (ph + CAPTION_H) + GRID_PAD - 10))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
           f'<rect width="100%" height="100%" fill="white"/>\n' + "\n".join(out) + "\n</svg>\n")
    path = os.path.join(OUT_DIR, out_name)
    with open(path, "w") as f:
        f.write(svg)
    png(svg, w, h, path[:-4] + ".png")
    return path


def main() -> None:
    global TEXT
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotated", action="store_true", help="the old figures, with the text and the legend")
    TEXT = parser.parse_args().annotated
    os.makedirs(OUT_DIR, exist_ok=True)
    steps = timed_dijkstra()
    first, last = steps[0], steps[-1]
    c = first["conflict"]
    print(f"initial: {first['length']:.2f} m, arrive {first['times'][-1]:.2f} s; conflict t_c {c['t']:.2f} s "
          f"eta {c['eta']:+.0f} A {c['p']} B ({c['q'][0]:.2f}, {c['q'][1]:.2f}) d {c['d']:.2f} m; "
          f"discs {len(first['add'])}; final {last['length']:.2f} m, arrive {last['times'][-1]:.2f} s, "
          f"repairs {last['r']}, conflict {last['conflict']}")
    files = []

    # step 3: where B will be
    s = Svg()
    header(s, 3, "Predict where robot B will be",
           "B follows its shared path at 1.6 m/s and stays at its end:",
           "p_B(τ) = P_B( min(σ_now + v·τ, σ_end) ).   Marks every 1 s along both paths.")
    scene(s)
    draw_dots(s, B_PATH, PURPLE)
    draw_dots(s, first["path"], GREEN)
    draw_ticks(s, B_PATH, B_TIMES, PURPLE, 2, -14, 7, anchor="end")
    draw_ticks(s, first["path"], first["times"], GREEN, 2, 0, -14, anchor="middle")
    robots(s)
    b3 = pred_b(3.0)
    k = next(k for k, p in enumerate(B_PATH) if p[1] <= 6.0)
    t_cross = B_TIMES[k - 1] + (B_PATH[k - 1][1] - 6.0) / (B_PATH[k - 1][1] - B_PATH[k][1]) * (B_TIMES[k] - B_TIMES[k - 1])
    draw_time(s, "Time: 0.0 s")
    s.text(MARGIN + 4, HEADER + m(H_MAP) + 74, f"Example: after 3 s, B is 1.6 × 3 = 4.8 m down its path, at "
           f"({b3[0]:.2f}, {b3[1]:.2f}); it reaches the crossing (y = 6 m) at {t_cross:.2f} s.", size=17,
           color=MUTED, halo=False)
    finish(s, "step3_predict_B.svg", [("robot", GREEN, "robot A (planning)"), ("dots", GREEN, "path of A"),
                 ("robot", PURPLE, "robot B"), ("dots", PURPLE, "shared path of B"),
                 ("tick", INK, "position every 1 s")] if TEXT else
           [("robot", GREEN, "robot A (planning)"), ("robot", PURPLE, "robot B"), ("goal", INK, "goal"),
                 ("dots", GREEN, "path of A"), ("dots", PURPLE, "shared path of B"), ("tick", INK, "every 1 s")], files)

    # step 4: the earliest conflict
    s = Svg()
    header(s, 4, "Conflict check: find the earliest close approach",
           "Conflict at the first point n of A's path with  d = ‖P_n − p_B(t_n + η)‖ < 2r = 2.3 m,  η ∈ {−1, 0, +1} s",
           f"(B's time shifted by ±1 s, in case its speed is off).   Here t_c = {c['t']:.2f} s, η = {c['eta']:g} s.")
    scene(s)
    draw_dots(s, B_PATH, PURPLE)
    draw_dots(s, first["path"], GREEN)
    draw_ticks(s, first["path"], first["times"], GREEN, 2, 0, -14, anchor="middle", until=c["t"])
    robots(s)
    draw_robot(s, c["p"], 0.0, GREEN, ghost=True)
    draw_robot(s, c["q"], -math.pi / 2, PURPLE, ghost=True)
    s.add(f'<line x1="{X(c["p"][0]):.1f}" y1="{Y(c["p"][1]):.1f}" x2="{X(c["q"][0]):.1f}" y2="{Y(c["q"][1]):.1f}" '
          f'stroke="{rgb(DISC_RED)}" stroke-width="4"/>')
    for p in (c["p"], c["q"]):
        s.circle(p, 5, fill=rgb(DISC_RED))
    mid_x = (X(c["p"][0]) + X(c["q"][0])) / 2
    s.text(mid_x, Y(min(c["p"][1], c["q"][1])) + m(1.0) + 30, "d < 2r", size=22,
           color=DISC_RED, anchor="middle", weight="bold")
    s.text(X(c["p"][0]) - m(1.0) - 8, Y(c["p"][1]) + 40, f"A at t = {c['t']:.2f} s", size=18, color=DARKGREEN,
           anchor="end")
    s.text(X(c["q"][0]) + m(1.0) + 10, Y(c["q"][1]) - 16, f"B predicted at {c['t']:.2f} s", size=18,
           color=DARKPURPLE)
    draw_time(s, f"Time: {c['t']:.2f} s")
    finish(s, "step4_conflict.svg", [("ghost", GREEN, "predicted collision (A)"), ("ghost", PURPLE, "predicted collision (B)"),
                 ("line", DISC_RED, "d < 2r")] if TEXT else
           [("robot", GREEN, "robot A"), ("robot", PURPLE, "robot B"), ("goal", INK, "goal"),
                 ("dots", GREEN, "path of A"), ("dots", PURPLE, "shared path of B"), ("tick", GREEN, "A every 1 s"),
                 ("ghost", INK, "A and B at the conflict"), ("line", DISC_RED, "distance < 2.3 m")], files)

    # step 5: 9 discs where B will be
    s = Svg()
    add = first["add"]
    header(s, 5, f"Put {len(add)} discs where B will be",
           f"C = {{ p_B(t_c + q) : q = −1, −0.75, …, +1 s }},  i.e. B from {add[0]['t']:.2f} s to {add[-1]['t']:.2f} s.",
           "Disc radius ρ = 1.3 m; Dijkstra inflates it by 1.1 m, so A's center keeps 2.4 m away (dashed).")
    scene(s)
    draw_dots(s, B_PATH, PURPLE, alpha=0.45)
    draw_discs(s, [d["c"] for d in add])
    draw_dots(s, first["path"], GREEN)
    robots(s)
    top, bot = add[0]["c"], add[-1]["c"]
    s.text(X(top[0]) + m(DISC_RADIUS + INFL) + 12, Y(top[1]) + 6, f"B at {add[0]['t']:.2f} s", size=18,
           color=DISC_RED)
    s.text(X(bot[0]) + m(DISC_RADIUS + INFL) + 12, Y(bot[1]) + 6, f"B at {add[-1]['t']:.2f} s", size=18,
           color=DISC_RED)
    s.text(X(10) + m(DISC_RADIUS + INFL) + 12, Y(6.0) + 6, f"{len(add)} discs, 0.25 s apart", size=20,
           color=DISC_RED, weight="bold")
    draw_time(s, f"Time: {add[0]['t']:.2f}–{add[-1]['t']:.2f} s")
    s.text(MARGIN + 4, HEADER + m(H_MAP) + 74, "Discs within 2.5 m of A's start or goal are left out "
           "(they would close the start or goal).", size=17, color=MUTED, halo=False)
    finish(s, "step5_discs.svg", [("disc", DISC_RED, "B's predicted position"),
                 ("ring", DISC_RED, "inflated boundary"), ("dots", GREEN, "old path of A")] if TEXT else
           [("robot", GREEN, "robot A"), ("robot", PURPLE, "robot B"), ("goal", INK, "goal"),
                 ("dots", GREEN, "path of A"), ("faded", PURPLE, "shared path of B"),
                 ("disc", DISC_RED, "B's predicted position (1.3 m)"), ("ring", DISC_RED, "safety buffer")], files)

    # step 6: plan again and check again
    s = Svg()
    header(s, 6, "Plan again on the map with the discs, and check again",
           f"Check steps 2–4 again: no conflict on the new path → done after {last['r']} repair (at most 8).",
           f"Path {first['length']:.2f} m → {last['length']:.2f} m,  arrival {first['times'][-1]:.2f} s → "
           f"{last['times'][-1]:.2f} s.")
    scene(s, f"goal A, arrive {last['times'][-1]:.2f} s")
    draw_dots(s, B_PATH, PURPLE, alpha=0.45)
    draw_discs(s, last["discs"])
    draw_dots(s, first["path"], GREEN, alpha=0.3)
    draw_dots(s, last["path"], GREEN, r=0.07)
    robots(s)
    draw_ticks(s, last["path"], last["times"], GREEN, 5, -14, 7, anchor="end")
    draw_time(s, "Time: 0.0 s")
    s.text(MARGIN + 4, HEADER + m(H_MAP) + 74, "TimedDijkstra only changes the shape of the path; it cannot plan "
           "to stop and wait.", size=17, color=MUTED, halo=False)
    finish(s, "step6_replan.svg", [("dots", GREEN, "new path of A"),
                 ("faded", GREEN, "old path"), ("disc", DISC_RED, "B's predicted position"),
                 ("tick", GREEN, "A every 1 s")] if TEXT else
           [("robot", GREEN, "robot A"), ("robot", PURPLE, "robot B"), ("goal", INK, "goal"),
                 ("dots", GREEN, "new path of A"), ("faded", GREEN, "old path of A"), ("tick", GREEN, "A every 1 s"),
                 ("faded", PURPLE, "shared path of B"), ("disc", DISC_RED, "B's predicted position"),
                 ("ring", DISC_RED, "safety buffer")], files)

    if not TEXT:
        files.append(grid_figure(["step3_predict_B.svg", "step4_conflict.svg", "step5_discs.svg", "step6_replan.svg"],
                                 "steps3to6_grid.svg"))
    for f in files:
        print(os.path.normpath(f))


if __name__ == "__main__":
    main()
