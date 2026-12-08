"""
    The space-time A* explainer (the artifact "TimedDijkstra and space-time A*", ST-A* steps 1-6) as SVGs, in the
    style of the when2replan videos, like experiments/explanation/make_timed_dijkstra_svgs.py (same toy, same
    drawing helpers). Some steps are drawn in 3D (x, y and time up), where space-time is easier to see.

    The toy follows ma_replan/spacetime.py (method.md 6.1, 6.4): a state is (cell, 1 s bin), 15 bins; bin b is blocked
    by B's predicted positions at u = -W, -W + 0.25, ... with b - W < u < b + 1 + W (W = 0.5 s), discs of 1.3 m
    inflated by 1.1 m, not within 2.5 m of A's start or goal; moves to the 8 neighbours take len / 1.6 s, a wait goes
    to the start of the next bin; f = t + D_goal / 1.6; then the judge (the conflict check of TimedDijkstra with
    eta = +-0.5 s), and with a conflict extra discs and again (at most 4 repairs).

    python3 -m experiments.explanation.make_spacetime_astar_svgs
    -> ../plots/st_astar/*.svg
"""

from __future__ import annotations

import heapq
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.explanation import make_timed_dijkstra_svgs as td
from experiments.explanation.make_timed_dijkstra_svgs import (
    A_GOAL, A_GOAL_C, A_START, A_START_C, B_GOAL_C, B_PATH, B_START_C, BLACK, BLOCKS, CANVAS_H, CANVAS_W, DARKGREEN,
    DARKPURPLE, DISC_RADIUS, DISC_RED, FREE, GREEN, H_MAP, HEADER, INFL, INK, KEEP_CLEAR, LIGHTGREY, MARGIN, MOVES, MUTED,
    NX, NY, PURPLE, RES, SPEED, W_MAP, X, XS, Y, YS, Svg, arc, at, cell_of, conflict, cx, dist, draw_discs, draw_dots,
    draw_robot, draw_ticks, draw_time, field, header, legend, m, pred_b, rgb, robots, scene)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "plots", "st_astar")
NUM_BINS, BIN, WINDOW = 15, 1.0, 0.5
AMBER = (230, 160, 0)  # the waits (darker than the video's replan amber, to read on white)
AXIS_TEXT = 1.0  # scale of the axis numbers and labels (the grid of make_st_astar_grid.py sets it larger)
LABEL_TEXT = 1.0  # scale of the labels in the figures of steps 3 and 5, same use
COMPACT = False  # shorter labels placed for large text (the grid)
ONE_WAIT = False  # draw A's waits as one amber line, from the first wait's start to the last wait's end along the path
                  # (with the one-cell step between them); make_st_astar_panel_videos.py sets it


def ax(size: float, scale: Optional[float] = None) -> float:
    """
    a font size, scaled by AXIS_TEXT or scale (an int while it is whole, so the SVGs stay as they were)
    """
    v = size * (AXIS_TEXT if scale is None else scale)
    return int(v) if v == int(v) else round(v, 1)


# ------------------------------------------------------------------ toy space-time A* (port of the artifact's plan.js)
def keep(c) -> bool:
    return dist(c, A_START) > KEEP_CLEAR and dist(c, A_GOAL) > KEEP_CLEAR


def in_bin(u: float, b: int) -> bool:
    return b - WINDOW + 1e-9 < u < b + 1 + WINDOW - 1e-9


def bins(extra: List[Dict]) -> Tuple[List[np.ndarray], List[List[Dict]]]:
    """
    per bin: the free cells (True) and the discs (B's predicted positions, sample time u) that block it
    """
    blocked, discs = [], []
    for b in range(NUM_BINS):
        ok, lst = np.ones((NY, NX), bool), []
        k = 0
        while True:
            u = -WINDOW + 0.25 * k
            if u >= NUM_BINS + WINDOW + 1e-9:
                break
            k += 1
            if in_bin(u, b):
                c = pred_b(u)
                if keep(c):
                    lst.append(dict(c=c, u=u))
        lst += [dict(c=e["c"], u=e["t"], extra=True) for e in extra if in_bin(e["t"], b)]
        for d in lst:
            ok &= np.hypot(XS - d["c"][0], YS - d["c"][1]) > DISC_RADIUS + INFL
        blocked.append(ok)
        discs.append(lst)
    return blocked, discs


def space_time(max_repairs: int = 4):
    H = field(A_GOAL, [])
    extra, rounds = [], []
    for r in range(max_repairs + 1):
        blocked, bin_discs = bins(extra)
        s, g = cell_of(A_START), cell_of(A_GOAL)
        best = {(s[0], s[1], 0): 0.0}
        parent = {(s[0], s[1], 0): None}
        heap = [(H[s[1], s[0]] / SPEED, 0.0, s[0], s[1], 0)]
        found, expanded = None, []
        while heap:
            _, t, i, j, b = heapq.heappop(heap)
            k = (i, j, b)
            if best[k] < t:
                continue
            expanded.append((i, j, t))
            if (i, j) == g:
                found = k
                break
            succ = [(i + di, j + dj, t + c / SPEED) for di, dj, c in MOVES]
            if b < NUM_BINS:
                succ.append((i, j, (b + 1) * BIN))
            for a, c2, t2 in succ:
                if not (0 <= a < NX and 0 <= c2 < NY) or not FREE[c2, a]:
                    continue
                b2 = min(int(math.floor(t2 / BIN)), NUM_BINS)
                if b2 < NUM_BINS and not blocked[b2][c2, a]:
                    continue
                k2 = (a, c2, b2)
                if t2 < best.get(k2, math.inf) - 1e-9:
                    best[k2] = t2
                    parent[k2] = k
                    heapq.heappush(heap, (t2 + H[c2, a] / SPEED, t2, a, c2, b2))
        if found is None:
            rounds.append(dict(r=r, path=None, expanded=expanded, bin_discs=bin_discs, blocked=blocked))
            break
        pts, k = [], found
        while k is not None:
            pts.append(((cx(k[0]), cx(k[1])), best[k]))
            k = parent[k]
        pts.reverse()
        path, times = [p for p, _ in pts], [t for _, t in pts]
        waits = []
        for n in range(1, len(path)):
            if path[n] == path[n - 1]:
                if waits and waits[-1]["n"] == n - 1:
                    waits[-1].update(to=times[n], n=n)
                else:
                    waits.append(dict(p=path[n], start=times[n - 1], to=times[n], n=n))
        c = conflict(path, times, WINDOW)
        rd = dict(r=r, path=path, times=times, waits=waits, expanded=expanded, bin_discs=bin_discs, blocked=blocked,
                  conflict=c, arrive=times[-1], length=arc(path)[-1], H=H)
        rounds.append(rd)
        if c is None:
            break
        add = [dict(c=pred_b(c["t"] + q), t=c["t"] + q) for q in np.arange(-WINDOW, WINDOW + 1e-9, 0.25)]
        rd["add"] = [d for d in add if keep(d["c"]) and d["t"] >= 0]
        if not rd["add"]:
            break
        extra += rd["add"]
    return rounds


def closest(path, times, window: float):
    """
    the judge's closest approach: min over the path points and eta in {-W, 0, +W} of |P_n - p_B(t_n + eta)|
    """
    best = None
    for p, t in zip(path, times):
        for eta in (-window, 0.0, window):
            q = pred_b(t + eta)
            if best is None or dist(p, q) < best["d"]:
                best = dict(p=p, t=t, eta=eta, q=q, d=dist(p, q))
    return best


# ------------------------------------------------------------------ 3D (x, y, time up), orthographic
class Proj:
    """
    rotate the map by alpha about the time axis, look down at eps; time t is drawn kt m per s high
    """

    def __init__(self, alpha: float, eps: float, kt: float, box: Tuple[float, float, float, float],
                 corners: Sequence[Tuple[float, float, float]]) -> None:
        self.ca, self.sa = math.cos(math.radians(alpha)), math.sin(math.radians(alpha))
        self.ce, self.se = math.cos(math.radians(eps)), math.sin(math.radians(eps))
        self.kt = kt
        raw = [self.raw(*c) for c in corners]
        u0, u1 = min(r[0] for r in raw), max(r[0] for r in raw)
        v0, v1 = min(r[1] for r in raw), max(r[1] for r in raw)
        x0, y0, x1, y1 = box
        self.k = min((x1 - x0) / (u1 - u0), (y1 - y0) / (v1 - v0))
        self.ox = x0 + ((x1 - x0) - self.k * (u1 - u0)) / 2 - self.k * u0
        self.oy = y0 + ((y1 - y0) - self.k * (v1 - v0)) / 2 + self.k * v1

    def raw(self, x, y, t):
        xp, yp = x * self.ca - y * self.sa, x * self.sa + y * self.ca
        return xp, t * self.kt * self.ce + yp * self.se

    def __call__(self, x, y, t=0.0) -> Tuple[float, float]:
        u, v = self.raw(x, y, t)
        return self.ox + self.k * u, self.oy - self.k * v

    def depth(self, x, y, t=0.0) -> float:
        """
        larger = farther from the viewer
        """
        return (x * self.sa + y * self.ca) * self.ce - t * self.kt * self.se


def pts(points) -> str:
    return " ".join(f"{a:.1f},{b:.1f}" for a, b in points)


def capsule(p0, p1, r: float, n: int = 20) -> List[Tuple[float, float]]:
    """
    the union of discs of radius r centered on the segment p0 p1 (B moves on a straight line)
    """
    d = np.subtract(p1, p0)
    if np.hypot(*d) < 1e-9:
        return [(p0[0] + r * math.cos(a), p0[1] + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 2 * n, False)]
    a0 = math.atan2(d[1], d[0])
    out = [(p1[0] + r * math.cos(a), p1[1] + r * math.sin(a)) for a in np.linspace(a0 - math.pi / 2, a0 + math.pi / 2, n)]
    out += [(p0[0] + r * math.cos(a), p0[1] + r * math.sin(a))
            for a in np.linspace(a0 + math.pi / 2, a0 + 3 * math.pi / 2, n)]
    return out


def clip_box(poly, x0=0.0, y0=0.0, x1=W_MAP, y1=H_MAP):
    """
    Sutherland-Hodgman against the map
    """
    def clip(poly, inside, cut):
        out = []
        for k in range(len(poly)):
            a, b = poly[k - 1], poly[k]
            if inside(b):
                if not inside(a):
                    out.append(cut(a, b))
                out.append(b)
            elif inside(a):
                out.append(cut(a, b))
        return out

    def at_x(xc):
        return lambda a, b: (xc, a[1] + (xc - a[0]) / (b[0] - a[0]) * (b[1] - a[1]))

    def at_y(yc):
        return lambda a, b: (a[0] + (yc - a[1]) / (b[1] - a[1]) * (b[0] - a[0]), yc)

    for inside, cut in ((lambda p: p[0] >= x0, at_x(x0)), (lambda p: p[0] <= x1, at_x(x1)),
                        (lambda p: p[1] >= y0, at_y(y0)), (lambda p: p[1] <= y1, at_y(y1))):
        poly = clip(poly, inside, cut)
        if not poly:
            break
    return poly


def hull(points):
    p = sorted(set((round(a, 2), round(b, 2)) for a, b in points))
    if len(p) < 3:
        return p

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h

    return half(p)[:-1] + half(p[::-1])[:-1]


def rounded_rect(x0, y0, x1, y1, r, n=8):
    out = []
    for (cxr, cyr, a0) in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        out += [(cxr + r * math.cos(math.radians(a)), cyr + r * math.sin(math.radians(a))) for a in np.linspace(a0, a0 + 90, n)]
    return out


def floor_3d(s: Svg, P: Proj, a_path=None) -> None:
    corners = [(0, 0), (W_MAP, 0), (W_MAP, H_MAP), (0, H_MAP)]
    s.add(f'<polygon points="{pts(P(x, y) for x, y in corners)}" fill="white" stroke="{rgb(BLACK)}" stroke-width="2"/>')
    for x0, y0, x1, y1 in BLOCKS:
        poly = clip_box(rounded_rect(x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0, 1.0))
        s.add(f'<polygon points="{pts(P(x, y) for x, y in poly)}" fill="{rgb(LIGHTGREY)}"/>')
    for x0, y0, x1, y1 in BLOCKS:
        s.add(f'<polygon points="{pts(P(x, y) for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])}" fill="{rgb(BLACK)}"/>')
    for p in B_PATH:
        s.add(f'<circle cx="{P(*p)[0]:.1f}" cy="{P(*p)[1]:.1f}" r="1.8" fill="{rgb(PURPLE, 0.7)}"/>')
    if a_path is not None:
        for p in a_path:
            s.add(f'<circle cx="{P(*p)[0]:.1f}" cy="{P(*p)[1]:.1f}" r="1.8" fill="{rgb(GREEN, 0.5)}"/>')
    for c, col in ((A_GOAL_C, GREEN), (B_GOAL_C, PURPLE)):
        ring = [(c[0] + 0.5 * math.cos(a), c[1] + 0.5 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 36)]
        s.add(f'<polygon points="{pts(P(*q) for q in ring)}" fill="none" stroke="{rgb(col)}" stroke-width="2"/>')
    for c, col in ((A_START_C, GREEN), (B_START_C, PURPLE)):
        ring = [(c[0] + 0.88 * math.cos(a), c[1] + 0.88 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 48)]
        s.add(f'<polygon points="{pts(P(*q) for q in ring)}" fill="none" stroke="{rgb(col)}" stroke-width="6"/>')


def time_axis(s: Svg, P: Proj, at=(0.0, 0.0), t_max: float = NUM_BINS, label_every: int = 5) -> None:
    """
    the time axis at a corner of the map, and a faint box around the space-time volume
    """
    corners = [(0, 0), (W_MAP, 0), (W_MAP, H_MAP), (0, H_MAP)]
    s.add(f'<polygon points="{pts(P(cx_, cy_, t_max) for cx_, cy_ in corners)}" fill="none" '
          f'stroke="{rgb(INK, 0.18)}" stroke-width="1"/>')
    for cx_, cy_ in corners:
        s.add(f'<line x1="{P(cx_, cy_, 0)[0]:.1f}" y1="{P(cx_, cy_, 0)[1]:.1f}" x2="{P(cx_, cy_, t_max)[0]:.1f}" '
              f'y2="{P(cx_, cy_, t_max)[1]:.1f}" stroke="{rgb(INK, 0.18)}" stroke-width="1"/>')
    x, y = at
    s.add(f'<line x1="{P(x, y, 0)[0]:.1f}" y1="{P(x, y, 0)[1]:.1f}" x2="{P(x, y, t_max)[0]:.1f}" '
          f'y2="{P(x, y, t_max)[1]:.1f}" stroke="{rgb(INK)}" stroke-width="2"/>')
    for t in range(int(t_max) + 1):
        a = P(x, y, t)
        w = 9 if t % label_every == 0 else 5
        s.add(f'<line x1="{a[0] - w:.1f}" y1="{a[1]:.1f}" x2="{a[0]:.1f}" y2="{a[1]:.1f}" stroke="{rgb(INK)}" stroke-width="2"/>')
        if t % label_every == 0:
            s.text(a[0] - 14, a[1] + 6 * AXIS_TEXT, f"{t} s", size=ax(17), color=INK, anchor="end", halo=False)
    top = P(x, y, t_max)
    s.text(top[0], top[1] - 14 * AXIS_TEXT, "time", size=ax(19), color=INK, anchor="middle", weight="bold",
           halo=False)


def slabs(P: Proj, bin_discs, shade=None) -> List[Tuple[float, str]]:
    """
    per bin, the blocked region (the union of the inflated discs) as a prism from t = b to b + 1
    """
    prims = []
    for b, lst in enumerate(bin_discs):
        if not lst:
            continue
        ys = [d["c"][1] for d in lst]
        x = lst[0]["c"][0]
        poly = clip_box(capsule((x, min(ys)), (x, max(ys)), DISC_RADIUS + INFL))
        lo, hi = [P(px, py, b) for px, py in poly], [P(px, py, b + 1) for px, py in poly]
        alpha = 0.13 if shade is None or b in shade else 0.05
        svg = (f'<polygon points="{pts(hull(lo + hi))}" fill="{rgb(DISC_RED, alpha)}" stroke="{rgb(DISC_RED, 0.35)}" '
               f'stroke-width="1"/><polygon points="{pts(hi)}" fill="none" stroke="{rgb(DISC_RED, 0.55)}" '
               f'stroke-width="1.2" stroke-dasharray="5 4"/>')
        cy = (min(ys) + max(ys)) / 2
        prims.append((P.depth(x, cy, b + 0.5), svg))
    return prims


def b_line(P: Proj) -> List[Tuple[float, str]]:
    prims = []
    ts = np.arange(0, NUM_BINS + 1e-9, 0.25)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        a, b = pred_b(t0), pred_b(t1)
        prims.append((P.depth((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (t0 + t1) / 2) - 0.01,
                      f'<line x1="{P(*a, t0)[0]:.1f}" y1="{P(*a, t0)[1]:.1f}" x2="{P(*b, t1)[0]:.1f}" '
                      f'y2="{P(*b, t1)[1]:.1f}" stroke="{rgb(PURPLE)}" stroke-width="3"/>'))
    return prims


def a_line(P: Proj, rd) -> List[Tuple[float, str]]:
    prims = []
    path, times = rd["path"], rd["times"]
    for n in range(1, len(path)):
        a, b, t0, t1 = path[n - 1], path[n], times[n - 1], times[n]
        wait = a == b
        col, w = (AMBER, 6) if wait else (GREEN, 4)
        prims.append((P.depth((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (t0 + t1) / 2) - 0.02,
                      f'<line x1="{P(*a, t0)[0]:.1f}" y1="{P(*a, t0)[1]:.1f}" x2="{P(*b, t1)[0]:.1f}" '
                      f'y2="{P(*b, t1)[1]:.1f}" stroke="{rgb(col)}" stroke-width="{w}" stroke-linecap="round"/>'))
    return prims


def paint(s: Svg, prims) -> None:
    for _, svg in sorted(prims, key=lambda q: -q[0]):
        s.add(svg)


CANVAS3_H = 900
VIEW = (-38, 20, 0.85)  # azimuth, elevation [deg], m per s of time
BOX3 = (MARGIN + 60, HEADER + 10, CANVAS_W - MARGIN, CANVAS3_H - 100)
CORNERS3 = [(x, y, t) for x in (0, W_MAP) for y in (0, H_MAP) for t in (0, NUM_BINS)]


def legend3(s: Svg, items, row=0) -> None:
    """
    legend under a 3D figure
    """
    shift = CANVAS3_H - (HEADER + m(H_MAP) + 92)
    s.add(f'<g transform="translate(0,{shift})">')
    legend(s, items, row)
    s.add("</g>")


# ------------------------------------------------------------------ figures
def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    rounds = space_time()
    rd = rounds[-1]
    path, times, waits = rd["path"], rd["times"], rd["waits"]
    w0 = waits[0]
    wait_total = sum(w["to"] - w["start"] for w in waits)
    straight = td.timed_dijkstra()[0]
    cl = closest(path, times, WINDOW)
    files = []

    # step 1 (3D): a state is (cell, t);  step 2a-2d: how the blocked cells of a bin come about
    files.append(build_step1(w0["p"]).save("step1_state_3d.svg", OUT_DIR, (CANVAS_W, CANVAS3_H)))
    files.append(build_step2_board().save("step2_plan_board.svg", OUT_DIR, (CANVAS_W + BOARD_W, CANVAS_H)))
    files.append(build_step2a(rd).save("step2a_time_window.svg", OUT_DIR))
    files.append(build_step2b(rd).save("step2b_discs.svg", OUT_DIR))
    files.append(build_step2c(rd).save("step2c_blocked_cells.svg", OUT_DIR))
    files.append(build_step2d(rd).save("step2d_blocked_bins_3d.svg", OUT_DIR, (CANVAS_W, CANVAS3_H)))

    # step 3 (3D zoom): moves and the wait, at the first wait state
    files.append(step3(rd, w0))

    # step 4: cost and heuristic
    files.append(step4(rd, w0))

    # step 5: the path, with the waits (A's row over time, 3D, 2D)
    files.append(build_step5_row(rd).save("step5_row_bins.svg", OUT_DIR))
    s = Svg()
    header(s, 5, "Trace back from the goal: a repeated cell is a wait",
           f"A waits {waits[0]['start']:.2f}–{waits[0]['to']:.2f} s and {waits[1]['start']:.2f}–{waits[1]['to']:.2f} s "
           f"({wait_total:.2f} s) in front of the crossing, then goes straight on.",
           f"Path {rd['length']:.2f} m (same as without B),  arrival {straight['times'][-1]:.2f} s → {rd['arrive']:.2f} s.")
    scene(s, f"goal A, arrive {rd['arrive']:.2f} s")
    draw_dots(s, B_PATH, PURPLE, alpha=0.45)
    draw_dots(s, path, GREEN, r=0.07)
    robots(s)
    draw_ticks(s, path, times, GREEN, 100, 0, 0)
    for t in range(2, int(times[-1]) + 1, 2):
        if not any(w["start"] - 0.3 <= t <= w["to"] + 0.3 for w in waits):
            p = at(path, times, t)
            s.text(X(p[0]), Y(p[1]) + 30, f"{t} s", size=19, color=GREEN, anchor="middle", weight="bold")
    for w in waits:
        s.circle(w["p"], 11, stroke=rgb(AMBER), width=5)
    mid = X((waits[0]["p"][0] + waits[-1]["p"][0]) / 2)
    for k, w in enumerate(waits):
        s.text(mid, Y(w["p"][1]) - 58 + 24 * k, f"wait {w['start']:.2f}–{w['to']:.2f} s (x = {w['p'][0]:.3f} m)",
               size=18, color=(150, 100, 0), anchor="middle", weight="bold")
    draw_time(s, "Time: 0.0 s")
    legend(s, [("dots", GREEN, "path of A"), ("waitring", AMBER, "wait"), ("tick", GREEN, "A every 1 s"),
               ("dots", PURPLE, "shared path of B")])
    s.text(MARGIN + 4, HEADER + m(H_MAP) + 74, "Unlike TimedDijkstra, ST-A* can keep the short path and wait for B "
           "to pass.", size=17, color=MUTED, halo=False)
    files.append(s.save("step5_path.svg", OUT_DIR))

    files.append(build_step5_3d(rd).save("step5_path_3d.svg", OUT_DIR, (CANVAS_W, CANVAS3_H)))

    # step 6: the judge
    s = Svg()
    header(s, 6, "Judge: check again as TimedDijkstra does",
           f"Same check as TimedDijkstra with η ∈ {{−{WINDOW:g}, 0, +{WINDOW:g}}} s. If d < 2r, add discs and search again.",
           f"Closest here: A at {cl['t']:.2f} s, B at {cl['t'] + cl['eta']:.2f} s (η = {cl['eta']:g} s), "
           f"d = {cl['d']:.2f} m ≥ 2r = 2.3 m → the path is kept.".replace("= -", "= −"))
    scene(s, f"goal A")
    draw_dots(s, B_PATH, PURPLE, alpha=0.45)
    draw_dots(s, path, GREEN)
    robots(s)
    draw_robot(s, cl["p"], 0.0, GREEN, ghost=True)
    draw_robot(s, cl["q"], -math.pi / 2, PURPLE, ghost=True)
    s.add(f'<line x1="{X(cl["p"][0]):.1f}" y1="{Y(cl["p"][1]):.1f}" x2="{X(cl["q"][0]):.1f}" y2="{Y(cl["q"][1]):.1f}" '
          f'stroke="{rgb(INK)}" stroke-width="4"/>')
    for p in (cl["p"], cl["q"]):
        s.circle(p, 5, fill=rgb(INK))
    mid_x = (X(cl["p"][0]) + X(cl["q"][0])) / 2
    s.text(mid_x, Y(max(cl["p"][1], cl["q"][1])) - m(1.0) - 16, "d ≥ 2r", size=22, color=INK, anchor="middle",
           weight="bold")
    s.text(X(cl["p"][0]) - m(1.0) - 8, Y(cl["p"][1]) + 40, f"A at {cl['t']:.2f} s (waiting)", size=18,
           color=DARKGREEN, anchor="end")
    s.text(X(cl["q"][0]) + m(1.0) + 10, Y(cl["q"][1]) + 30, f"B predicted at {cl['t'] + cl['eta']:.2f} s", size=18,
           color=DARKPURPLE)
    draw_time(s, f"Time: {cl['t']:.2f} s")
    legend(s, [("ghost", GREEN, "A (closest approach)"), ("ghost", PURPLE, "B (closest approach, predicted)"),
               ("line", INK, "d ≥ 2r")])
    s.text(MARGIN + 4, HEADER + m(H_MAP) + 74, "If ST-A* finds no path at all, the planner falls back to TimedDijkstra.",
           size=17, color=MUTED, halo=False)
    files.append(s.save("step6_judge.svg", OUT_DIR))

    for f in files:
        print(os.path.normpath(f))


# ------------------------------------------------------------------ step 1 and 2 (also used by make_planner_videos)
STEP2_BIN = 4  # the bin that steps 2a-2c show
T_SHOW1 = 8  # step 1: the time axis to 8 s, 1 s tall enough to see the bins


def build_step1(col, turn: float = 0.0, show_start: bool = True) -> Svg:
    """
    a state is (cell, t): the space-time box, one cell over time (dashed) with its bins, and the start state
    """
    s = Svg()
    header(s, 1, "A state is (cell, time)",
           "The search runs in space and time: a state is a grid cell (0.25 m) and the time t A gets there.",
           f"Times fall into 1 s bins, b = ⌊t⌋, b = 0 … {NUM_BINS - 1} ({NUM_BINS} s). One cell at different times is "
           "different states.")
    P = Proj(VIEW[0] - 22 * turn, VIEW[1], 2 * VIEW[2], BOX3,
             [(x, y, t) for x in (0, W_MAP) for y in (0, H_MAP) for t in (0, T_SHOW1)])
    floor_3d(s, P)
    ring = [(0, 0), (W_MAP, 0), (W_MAP, H_MAP), (0, H_MAP)]
    for b in range(1, T_SHOW1 + 1):
        s.add(f'<polygon points="{pts(P(x, y, b) for x, y in ring)}" fill="none" stroke="{rgb(INK, 0.09)}" stroke-width="1"/>')
    time_axis(s, P, t_max=T_SHOW1, label_every=2)
    s.add(f'<line x1="{P(*col, 0)[0]:.1f}" y1="{P(*col, 0)[1]:.1f}" x2="{P(*col, T_SHOW1)[0]:.1f}" '
          f'y2="{P(*col, T_SHOW1)[1]:.1f}" stroke="{rgb(INK, 0.45)}" stroke-width="1.5" stroke-dasharray="4 4"/>')
    # the bins of that cell: a short tick at every whole second, the bin number in between
    for b in range(T_SHOW1 + 1):
        q = P(*col, b)
        s.add(f'<line x1="{q[0] - 6:.1f}" y1="{q[1]:.1f}" x2="{q[0] + 6:.1f}" y2="{q[1]:.1f}" stroke="{rgb(INK, 0.6)}" '
              f'stroke-width="2"/>')
        if b < T_SHOW1:
            q = P(*col, b + 0.5)
            s.text(q[0] + 12, q[1] + 6, f"bin {b}", size=16, color=MUTED)
    top = P(*col, T_SHOW1)
    s.text(top[0], top[1] - 12, "one cell over time", size=17, color=INK, anchor="middle")
    if show_start:
        q = P(*A_START_C, 0.0)
        s.add(f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="6" fill="{rgb(GREEN)}" stroke="white" stroke-width="2"/>')
        s.text(q[0], q[1] - 34, "start state: (A's start cell, t = 0 s)", size=18, color=DARKGREEN, anchor="middle", weight="bold")
    legend3(s, [("dot", GREEN, "start state of A"), ("dash", INK, "one cell over time"), ("robot", GREEN, "robot A"),
                ("robot", PURPLE, "robot B"), ("dots", PURPLE, "shared path of B")])
    return s


BOARD_W = 380  # px, the panel right of the map with B's message
BOARD_U = 4.0  # s, the time of the worked example of the board


def build_step2_board() -> Svg:
    """
    before 2a: what A reads from the plan board at t = 0 s, B's path with a time at every point (t = s / 1.6 m/s),
    and B's predicted position at any time u (interpolated between the two points around u)
    """
    s = Svg()
    header(s, 2, "What A reads from the plan board",
           f"B posted its path with a time at every point (distance from B's start / {SPEED:g} m/s). A reads it at "
           "t = 0 s,",
           f"so A knows where B will be at any time: the point of that time on B's path (interpolated).")
    scene(s)
    draw_dots(s, B_PATH, PURPLE, alpha=0.45)
    robots(s)
    td.draw_ticks(s, B_PATH, td.B_TIMES, PURPLE, 1, 14, 7)
    end = td.B_TIMES[-1]
    s.text(X(B_GOAL_C[0]) - 26, Y(B_GOAL_C[1]) + 7, f"{end:.2f} s", size=18, color=DARKPURPLE, anchor="end",
           weight="bold")
    # the worked example: u between the board's points k and k + 1
    k = max(i for i, t in enumerate(td.B_TIMES) if t <= BOARD_U)
    q = pred_b(BOARD_U)
    draw_robot(s, q, -math.pi / 2, PURPLE, ghost=True)
    s.text(X(q[0]) - m(1.0) - 12, Y(q[1]) + 6, f"B at {BOARD_U:.2f} s (predicted)", size=18, color=DARKPURPLE, anchor="end",
           weight="bold")
    draw_time(s, "Time: 0.0 s")
    legend(s, [("dots", PURPLE, "B's path on the board"), ("tick", PURPLE, "B every 1 s (predicted)"),
               ("ghost", PURPLE, f"B at {BOARD_U:.2f} s (predicted)"), ("robot", GREEN, "robot A")])

    # the board: B's message as A reads it
    x0, y0 = CANVAS_W + 4, Y(H_MAP)
    w, h = BOARD_W - 24, m(H_MAP)
    s.add(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10" fill="{rgb(PURPLE, 0.05)}" '
          f'stroke="{rgb(PURPLE, 0.6)}" stroke-width="2"/>')
    s.text(x0 + 18, y0 + 36, "Plan board", size=24, color=INK, weight="bold", halo=False)
    s.text(x0 + 18, y0 + 62, f"B's message, posted at 0.0 s ({len(B_PATH)} points)", size=16, color=MUTED, halo=False)
    cols = [x0 + 40, x0 + 130, x0 + 225, x0 + 320]  # right edges: k, t, x, y
    yy = y0 + 100
    for c, lab in zip(cols, ("k", "t [s]", "x [m]", "y [m]")):
        s.text(c, yy, lab, size=17, color=INK, anchor="end", weight="bold", halo=False)
    s.add(f'<line x1="{x0 + 14:.1f}" y1="{yy + 9:.1f}" x2="{x0 + w - 14:.1f}" y2="{yy + 9:.1f}" stroke="{rgb(INK, 0.4)}"/>')
    rows = [0, 1, 2, None, k - 1, k, k + 1, k + 2, None, len(B_PATH) - 1]
    for r in rows:
        yy += 29
        if r is None:
            s.text((cols[0] + cols[-1]) / 2 - 20, yy - 4, "⋮", size=20, color=MUTED, anchor="middle", halo=False)
            continue
        hot = r in (k, k + 1)
        if hot:
            s.add(f'<rect x="{x0 + 10:.1f}" y="{yy - 21:.1f}" width="{w - 20:.1f}" height="28" rx="5" '
                  f'fill="{rgb(PURPLE, 0.18)}"/>')
        p, t = B_PATH[r], td.B_TIMES[r]
        for c, v in zip(cols, (f"{r}", f"{t:.2f}", f"{p[0]:.3f}", f"{p[1]:.3f}")):
            s.text(c, yy, v, size=17, color=DARKPURPLE if hot else INK, anchor="end", weight="bold" if hot else "normal",
                   halo=False)
    # the example: u between rows k and k + 1
    (pa, ta), (pb, tb) = (B_PATH[k], td.B_TIMES[k]), (B_PATH[k + 1], td.B_TIMES[k + 1])
    f = (BOARD_U - ta) / (tb - ta)
    yy += 52
    lines = [(f"Where is B at {BOARD_U:.2f} s (predicted)?", True),
             (f"{ta:.2f} ≤ {BOARD_U:.2f} ≤ {tb:.2f}: between k = {k} and {k + 1}", False),
             (f"f = ({BOARD_U:.2f} − {ta:.2f}) / ({tb:.2f} − {ta:.2f}) = {f:.1f}", False),
             (f"y = {pa[1]:.3f} + {f:.1f} × ({pb[1]:.3f} − {pa[1]:.3f})", False),
             (f"→ y = {q[1]:.3f} m: B at ({q[0]:.3f}, {q[1]:.3f})", True)]
    for text_, bold in lines:
        s.text(x0 + 18, yy, text_, size=17, color=DARKPURPLE if bold else INK, weight="bold" if bold else "normal",
               halo=False)
        yy += 27
    return s


ROW_PX = 38  # px per s (per bin) of the row figure
ROW_LEFT = 78  # px, the row figure's left edge (the time labels left of it)


def build_step5_3d(rd) -> Svg:
    """
    A's path in space and time, over the stacked blocked cells of every bin
    """
    path, times, waits = rd["path"], rd["times"], rd["waits"]
    wait_total = sum(w["to"] - w["start"] for w in waits)
    s = Svg()
    header(s, 5, "At the goal, trace back (in space and time)",
           "A's path climbs in time; where it goes straight up, A stays in its cell (a wait).",
           f"It waits below B's blocked cells and crosses after B has passed ({wait_total:.2f} s of waiting).")
    P = Proj(VIEW[0], VIEW[1], VIEW[2], BOX3, CORNERS3)
    floor_3d(s, P, path)
    time_axis(s, P)
    paint(s, slabs(P, rd["bin_discs"]) + b_line(P) + a_line(P, rd))
    end = P(*path[-1], times[-1])
    s.text(end[0] + 10, end[1] - 8, f"A arrives, {rd['arrive']:.2f} s", size=ax(18, LABEL_TEXT), color=DARKGREEN, weight="bold")
    q = P(*waits[0]["p"], waits[0]["start"])
    s.text(q[0] - 12, q[1] + 4, "wait", size=ax(18, LABEL_TEXT), color=(150, 100, 0), anchor="end", weight="bold")
    legend3(s, [("line", GREEN, "A over time"), ("line", AMBER, "A waits"), ("line", PURPLE, "B over time (predicted)"),
                ("slab", DISC_RED, "blocked in a bin")])
    return s


def wait_span(path, times, t0: float, t1: float) -> List[Tuple[Tuple[float, float], float]]:
    """
    (point, time) along the path from t0 to t1, the ends interpolated
    """
    inner = [(p, t) for p, t in zip(path, times) if t0 < t < t1]
    return [(at(path, times, t0), t0)] + inner + [(at(path, times, t1), t1)]


def build_step5_row(rd, tau: Optional[float] = None, example: bool = True) -> Svg:
    """
    after step 4, before the 3D path: the 2d stack cut along A's row (y of A's start) as an x-t diagram, the blocked
    cells of each bin, where B's center is on the row, and A's plan with its waits;
    for the video: A's plan up to time tau; example: mark bin 4 as the example of steps 2a-2c
    """
    s = Svg()
    j = cell_of(A_START)[1]
    y_row = cx(j)
    t_cross = (B_START_C[1] - y_row) / SPEED
    b_cross = int(t_cross // BIN)
    rows = {b: [i for i in range(NX) if not rd["blocked"][b][j, i]] for b in range(NUM_BINS)}
    hit = [b for b in range(NUM_BINS) if rows[b]]
    w0, w1 = rd["waits"][0], rd["waits"][-1]
    header(s, 5, "A's row over time: wait, then cross",
           f"The 2d stack cut along A's row (y = {y_row:.3f} m). Rows: {BIN:g} s bins. Red: blocked by B in that bin.",
           f"Bins {hit[0]}–{hit[-1]} block the row: A waits in front of it ({w0['start']:.2f}–{w1['to']:.2f} s) and "
           f"crosses in bin {int(w1['to'] // BIN)}.")
    top = HEADER + 10

    def T(t: float) -> float:
        return top + (NUM_BINS - t) * ROW_PX

    x0, x1 = ROW_LEFT, CANVAS_W - MARGIN

    def X(x: float) -> float:  # the row's x, narrower than the map to leave room for the time axis
        return x0 + x / W_MAP * (x1 - x0)

    s.add(f'<rect x="{x0:.1f}" y="{T(NUM_BINS):.1f}" width="{x1 - x0:.1f}" height="{T(0) - T(NUM_BINS):.1f}" '
          f'fill="white" stroke="{rgb(INK)}" stroke-width="1.5"/>')
    # bin b: the highlighted example, the blocked runs, the bin lines
    if example:
        s.add(f'<rect x="{x0:.1f}" y="{T(b_cross + 1):.1f}" width="{x1 - x0:.1f}" height="{ROW_PX}" '
              f'fill="{rgb(PURPLE, 0.08)}"/>')
    for b, cells in rows.items():
        runs, start = [], None
        for i in range(NX + 1):
            on = i in cells
            if on and start is None:
                start = i
            if not on and start is not None:
                runs.append((start, i - 1))
                start = None
        for a, c in runs:
            xa, xb = X(cx(a) - RES / 2), X(cx(c) + RES / 2)
            s.add(f'<rect x="{xa:.1f}" y="{T(b + 1):.1f}" width="{xb - xa:.1f}" height="{ROW_PX}" '
                  f'fill="{rgb(DISC_RED, 0.30)}" stroke="{rgb(DISC_RED, 0.7)}" stroke-width="1.5"/>')
    for t in range(1, NUM_BINS):
        s.add(f'<line x1="{x0:.1f}" y1="{T(t):.1f}" x2="{x1:.1f}" y2="{T(t):.1f}" stroke="{rgb(INK, 0.15)}"/>')
    if example:
        s.add(f'<rect x="{x0:.1f}" y="{T(b_cross + 1):.1f}" width="{x1 - x0:.1f}" height="{ROW_PX}" fill="none" '
              f'stroke="{rgb(DARKPURPLE)}" stroke-width="2.5" stroke-dasharray="8 5"/>')
    # A's plan: x over time, the waits in amber (up to tau)
    path, times = rd["path"], rd["times"]
    tau = times[-1] if tau is None else min(tau, times[-1])
    n = sum(1 for t in times if t <= tau)
    path, times = list(path[:n]), list(times[:n])
    if n < len(rd["path"]) and tau > times[-1]:
        path.append(at(rd["path"], rd["times"], tau))
        times.append(tau)
    done = tau >= rd["times"][-1]
    pts = " ".join(f"{X(p[0]):.1f},{T(t):.1f}" for p, t in zip(path, times))
    s.add(f'<polyline points="{pts}" fill="none" stroke="{rgb(GREEN)}" stroke-width="4" stroke-linejoin="round"/>')
    if ONE_WAIT and tau > rd["waits"][0]["start"]:
        span = wait_span(rd["path"], rd["times"], rd["waits"][0]["start"], min(rd["waits"][-1]["to"], tau))
        s.add(f'<polyline points="{" ".join(f"{X(p[0]):.1f},{T(t):.1f}" for p, t in span)}" fill="none" '
              f'stroke="{rgb(AMBER)}" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>')
    for w in ([] if ONE_WAIT else rd["waits"]):
        if tau > w["start"]:
            s.add(f'<line x1="{X(w["p"][0]):.1f}" y1="{T(w["start"]):.1f}" x2="{X(w["p"][0]):.1f}" '
                  f'y2="{T(min(w["to"], tau)):.1f}" stroke="{rgb(AMBER)}" stroke-width="7" stroke-linecap="round"/>')
    ends = [] if COMPACT else [(path[0], times[0], "A starts, 0 s", "end", 24)]
    if COMPACT:  # right of the start, under A's line
        s.add(f'<circle cx="{X(path[0][0]):.1f}" cy="{T(times[0]):.1f}" r="6" fill="{rgb(GREEN)}"/>')
        s.text(X(path[0][0]) + 80, T(0) - 10, "A starts, 0 s", size=ax(17, LABEL_TEXT), color=DARKGREEN,
               weight="bold")
    if done:
        ends.append((path[-1], times[-1], f"A arrives, {times[-1]:.2f} s", "end", -10))
    else:
        s.add(f'<circle cx="{X(path[-1][0]):.1f}" cy="{T(tau):.1f}" r="7" fill="{rgb(GREEN)}" stroke="white" '
              f'stroke-width="2"/>')
    for p, t, lab, anchor, dx in ends:
        s.add(f'<circle cx="{X(p[0]):.1f}" cy="{T(t):.1f}" r="6" fill="{rgb(GREEN)}"/>')
        s.text(X(p[0]) + dx, T(t) - 14 * LABEL_TEXT, lab, size=ax(17, LABEL_TEXT), color=DARKGREEN, anchor=anchor, weight="bold")
    w0 = rd["waits"][0]
    if tau >= rd["waits"][-1]["to"] and COMPACT:  # two lines, left of the wait
        size = ax(17, LABEL_TEXT)
        base = T(rd["waits"][-1]["to"]) - 6
        s.text(X(w0["p"][0]) - 16, base, "A waits", size=size, color=(150, 100, 0), anchor="end", weight="bold")
        s.text(X(w0["p"][0]) - 16, base + size * 1.1, f"{w0['start']:.2f}–{rd['waits'][-1]['to']:.2f} s", size=size,
               color=(150, 100, 0), anchor="end", weight="bold")
    elif tau >= rd["waits"][-1]["to"]:
        s.text(X(w0["p"][0]) - 14, T(rd["waits"][-1]["to"] + 0.4),
               f"A waits {w0['start']:.2f}–{rd['waits'][-1]['to']:.2f} s", size=ax(17, LABEL_TEXT), color=(150, 100, 0),
               anchor="end", weight="bold")
    # B on A's row
    s.add(f'<circle cx="{X(B_START_C[0]):.1f}" cy="{T(t_cross):.1f}" r="8" fill="{rgb(PURPLE)}" stroke="white" '
          f'stroke-width="2"/>')
    s.text(X(B_START_C[0]) + 14, T(t_cross) + 6 * LABEL_TEXT, (f"B crosses at {t_cross:.2f} s" if COMPACT else f"B crosses robot A's route, {t_cross:.2f} s"), size=ax(17, LABEL_TEXT),
           color=DARKPURPLE, weight="bold")
    if example:
        s.text(x0 + 10, T(b_cross + 1) + 25, f"bin {b_cross} (example in 2a–2c)", size=17, color=DARKPURPLE,
               weight="bold")
    # axes: time (bins) on the left, x below
    for t in range(0, NUM_BINS + 1):
        s.add(f'<line x1="{x0 - 6:.1f}" y1="{T(t):.1f}" x2="{x0:.1f}" y2="{T(t):.1f}" stroke="{rgb(INK)}"/>')
        if t % 5 == 0 or t in (b_cross, b_cross + 1):
            s.text(x0 - 9, T(t) + 5 * AXIS_TEXT, f"{t} s", size=ax(14), color=INK, anchor="end", halo=False)
    for x in range(0, int(W_MAP) + 1, 2):
        s.add(f'<line x1="{X(x):.1f}" y1="{T(0):.1f}" x2="{X(x):.1f}" y2="{T(0) + 6:.1f}" stroke="{rgb(INK)}"/>')
        s.text(X(x), T(0) + 24 * AXIS_TEXT, f"{x}", size=ax(15), color=INK, anchor="middle", halo=False)
    s.text((x0 + x1) / 2, T(0) + 50 * AXIS_TEXT, "position along robot A's straight route, x [m]", size=ax(17), color=INK,
           anchor="middle", halo=False)
    s.text(x0 - 9, T(NUM_BINS) - 10 * AXIS_TEXT, "time ↑", size=ax(15), color=INK, anchor="end", halo=False)
    legend(s, [("slab", DISC_RED, "blocked on A's row in that bin"), ("dot", PURPLE, "B's center on A's row"),
               ("line", GREEN, "A's plan"), ("line", AMBER, "A waits")])
    return s


def bin_samples(b: int) -> List[Tuple[float, bool]]:
    """
    the sample times u from b - 1 to b + 2 s, 0.25 s apart, and whether they are in bin b's window
    """
    return [(u, in_bin(u, b)) for u in np.arange(b - 0.75, b + 1.75 + 1e-9, 0.25)]


def timeline(s: Svg, b: int, n_shown: int) -> None:
    """
    an inset (top left of the map): bin b on a time axis, the window b - W < u < b + 1 + W and the samples
    """
    x0, x1, y0, y1 = X(0.2), X(8.9), Y(13.95), Y(11.2)
    s.add(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" rx="8" fill="white" '
          f'stroke="{rgb(INK, 0.35)}" stroke-width="1.5"/>')

    def T(t):
        return x0 + 24 + (t - (b - 1)) / 3.0 * (x1 - x0 - 48)

    ya = y0 + 64
    s.add(f'<rect x="{T(b):.1f}" y="{y0 + 10:.1f}" width="{T(b + 1) - T(b):.1f}" height="{ya - y0 - 10:.1f}" '
          f'fill="{rgb(PURPLE, 0.10)}" stroke="{rgb(PURPLE, 0.5)}"/>')
    s.text((T(b) + T(b + 1)) / 2, y0 + 30, f"bin {b}", size=17, color=DARKPURPLE, anchor="middle", weight="bold",
           halo=False)
    s.text((T(b) + T(b + 1)) / 2, y0 + 50, f"[{b}, {b + 1}) s", size=15, color=DARKPURPLE, anchor="middle", halo=False)
    lo, hi = b - WINDOW, b + 1 + WINDOW
    s.add(f'<line x1="{T(lo):.1f}" y1="{ya:.1f}" x2="{T(hi):.1f}" y2="{ya:.1f}" stroke="{rgb(DISC_RED, 0.30)}" '
          f'stroke-width="12" stroke-linecap="butt"/>')
    s.add(f'<line x1="{T(b - 1):.1f}" y1="{ya:.1f}" x2="{T(b + 2):.1f}" y2="{ya:.1f}" stroke="{rgb(INK)}" stroke-width="1.5"/>')
    for t in range(b - 1, b + 3):
        s.add(f'<line x1="{T(t):.1f}" y1="{ya - 6:.1f}" x2="{T(t):.1f}" y2="{ya + 6:.1f}" stroke="{rgb(INK)}" stroke-width="1.5"/>')
        s.text(T(t), ya + 24, f"{t} s", size=15, color=INK, anchor="middle", halo=False)
    for t in (lo, hi):  # the window ends are open
        s.add(f'<circle cx="{T(t):.1f}" cy="{ya:.1f}" r="6" fill="white" stroke="{rgb(DISC_RED)}" stroke-width="2"/>')
        s.text(T(t), ya + 24, f"{t:g}", size=14, color=DISC_RED, anchor="middle", halo=False)
    for k, (u, inside) in enumerate(bin_samples(b)[:n_shown]):
        if inside:
            s.add(f'<circle cx="{T(u):.1f}" cy="{ya:.1f}" r="4.5" fill="{rgb(PURPLE)}"/>')
        elif abs(u - lo) > 1e-9 and abs(u - hi) > 1e-9:
            s.add(f'<circle cx="{T(u):.1f}" cy="{ya:.1f}" r="3.5" fill="white" stroke="{rgb(MUTED)}" stroke-width="1.5"/>')
    n_in = sum(1 for _, inside in bin_samples(b)[:n_shown] if inside)
    s.text(x0 + 12, y1 - 10, f"B between {b - WINDOW:g} and {b + 1 + WINDOW:g} s:  {n_in} position{'' if n_in == 1 else 's'}",
           size=15, color=INK, halo=False)


def b_positions(s: Svg, rd, b: int, n: int, labels: bool = True) -> None:
    for d in rd["bin_discs"][b][:n]:
        s.circle(d["c"], 5, fill=rgb(PURPLE), stroke="white", width=1.5)
        if labels:
            s.text(X(d["c"][0]) + 12, Y(d["c"][1]) + 5, f"B at {d['u']:.2f} s", size=15, color=DARKPURPLE)


def build_step2a(rd, b: int = STEP2_BIN, n_shown: Optional[int] = None) -> Svg:
    """
    which of B's predicted positions block bin b: the time window, then the positions on the map
    """
    lst = rd["bin_discs"][b]
    n_all = len(bin_samples(b))
    n_shown = n_all if n_shown is None else n_shown
    n_in = sum(1 for _, inside in bin_samples(b)[:n_shown] if inside)
    t_cross = (B_START_C[1] - cx(cell_of(A_START)[1])) / SPEED
    s = Svg()
    header(s, "2a", "Which positions of B block a bin?",
           f"Bin b is t ∈ [b, b + 1) s. It uses B's predicted positions every 0.25 s (…, b − 0.25, b, b + 0.25, …)",
           f"between b − {WINDOW:g} and b + 1 + {WINDOW:g} s: the bin ± {WINDOW:g} s.   Bin {b} (B crosses A's row at "
           f"{t_cross:.2f} s): {len(lst)} positions.")
    scene(s)
    draw_dots(s, B_PATH, PURPLE, alpha=0.30)
    robots(s)
    b_positions(s, rd, b, n_in)
    timeline(s, b, n_shown)
    legend(s, [("dot", PURPLE, "B's predicted position, in the time window"), ("faded", PURPLE, "shared path of B"),
               ("robot", GREEN, "robot A"), ("robot", PURPLE, "robot B")])
    s.text(MARGIN + 4, HEADER + m(H_MAP) + 74, f"A position within {KEEP_CLEAR:g} m of A's start or goal would be "
           "dropped (none here).", size=17, color=MUTED, halo=False)
    return s


def build_step2b(rd, b: int = STEP2_BIN, n_shown: Optional[int] = None, dims: bool = True) -> Svg:
    """
    every position of 2a becomes B's disc (1.3 m) and the boundary A's center must stay out of (1.3 + 1.1 m)
    """
    lst = rd["bin_discs"][b]
    n = len(lst) if n_shown is None else n_shown
    s = Svg()
    header(s, "2b", "Each position becomes a disc",
           f"B's disc has r = {DISC_RADIUS:g} m. A's center must stay {DISC_RADIUS:g} + {INFL:g} = {DISC_RADIUS + INFL:.1f} m "
           f"away ({INFL:g} m = A's radius 1.0 + 0.1 m),",
           f"so each position closes a circle of {DISC_RADIUS + INFL:.1f} m for A's center.   Bin {b}: {len(lst)} circles.")
    scene(s)
    draw_dots(s, B_PATH, PURPLE, alpha=0.30)
    draw_discs(s, [d["c"] for d in lst[:n]])
    robots(s)
    b_positions(s, rd, b, n, labels=False)
    if dims and n:
        c = lst[0]["c"]  # the top disc: the radii to the right, in the open middle row
        y = Y(c[1])
        x_c, x_r, x_b = X(c[0]), X(c[0] + DISC_RADIUS), X(c[0] + DISC_RADIUS + INFL)
        for xa, xb, col in ((x_c, x_r, DISC_RED), (x_r, x_b, INK)):
            s.add(f'<line x1="{xa:.1f}" y1="{y:.1f}" x2="{xb:.1f}" y2="{y:.1f}" stroke="{rgb(col)}" stroke-width="3"/>')
        for xa in (x_r, x_b):
            s.add(f'<line x1="{xa:.1f}" y1="{y - 7:.1f}" x2="{xa:.1f}" y2="{y + 7:.1f}" stroke="{rgb(INK)}" stroke-width="2"/>')
        s.text((x_c + x_r) / 2 + 6, y - 12, f"{DISC_RADIUS:g} m", size=17, color=DISC_RED, anchor="middle", weight="bold")
        s.text((x_r + x_b) / 2 + 4, y + 24, f"+{INFL:g} m", size=17, color=INK, anchor="middle", weight="bold")
        s.text(x_b + 8, y + 6, f"= {DISC_RADIUS + INFL:.1f} m", size=17, color=INK, weight="bold")
    draw_time(s, f"Time: {b}–{b + 1} s (bin {b})")
    legend(s, [("disc", DISC_RED, f"B's disc ({DISC_RADIUS:g} m)"), ("ring", DISC_RED, "inflated boundary (2.4 m)"),
               ("dot", PURPLE, "B's predicted position")])
    return s


def build_step2c(rd, b: int = STEP2_BIN, n_discs: Optional[int] = None, examples: bool = True) -> Svg:
    """
    the blocked cells of bin b, cell by cell: a free cell whose center is within 2.4 m of a position of 2a;
    two cells on A's row as examples
    """
    lst = rd["bin_discs"][b]
    n = len(lst) if n_discs is None else n_discs
    ok = np.ones((NY, NX), bool)
    for d in lst[:n]:
        ok &= np.hypot(XS - d["c"][0], YS - d["c"][1]) > DISC_RADIUS + INFL
    closed = ~ok & FREE
    row_y = A_START_C[1]
    near = [x for x in np.arange(cx(0), W_MAP, RES) if FREE[cell_of((x, row_y))[1], cell_of((x, row_y))[0]]]
    d_of = {x: min(dist((x, row_y), d["c"]) for d in lst) for x in near}
    x_open = max(x for x in near if x < lst[0]["c"][0] and d_of[x] > DISC_RADIUS + INFL)
    x_shut = x_open + RES
    k_near = min(range(len(lst)), key=lambda k: dist((x_shut, row_y), lst[k]["c"]))
    q = lst[k_near]["c"]
    s = Svg()
    header(s, "2c", "Blocked cells of the bin, cell by cell",
           f"A free cell (0.25 m) is blocked in bin {b} if its center is within {DISC_RADIUS + INFL:.1f} m of any of the "
           f"{len(lst)} positions.",
           f"On A's row (y = {row_y:.3f} m): x = {x_shut:.3f} is {d_of[x_shut]:.2f} m from B at {lst[k_near]['u']:.2f} s → "
           f"blocked; x = {x_open:.3f} is {d_of[x_open]:.2f} m → open.")
    scene(s)
    # a faint grid around the blocked cells, then the cells
    js, is_ = np.nonzero(np.hypot(XS - lst[0]["c"][0], np.clip(YS, lst[-1]["c"][1], lst[0]["c"][1]) - YS) < 3.2)
    for i, j in zip(is_, js):
        if FREE[j, i]:
            s.add(f'<rect x="{X(cx(i) - RES / 2):.1f}" y="{Y(cx(j) + RES / 2):.1f}" width="{m(RES):.2f}" '
                  f'height="{m(RES):.2f}" fill="none" stroke="{rgb(INK, 0.10)}" stroke-width="0.6"/>')
    for j, i in zip(*np.nonzero(closed)):
        s.add(f'<rect x="{X(cx(i) - RES / 2) + 0.6:.1f}" y="{Y(cx(j) + RES / 2) + 0.6:.1f}" width="{m(RES) - 1.2:.2f}" '
              f'height="{m(RES) - 1.2:.2f}" fill="{rgb(DISC_RED, 0.45)}"/>')
    for d in lst[:n]:
        s.circle(d["c"], m(DISC_RADIUS + INFL), stroke=rgb(DISC_RED, 0.45), width=1.5, dash="6 5")
    draw_dots(s, B_PATH, PURPLE, alpha=0.30)
    robots(s)
    b_positions(s, rd, b, n, labels=False)
    if examples:
        for x, col in ((x_open, DARKGREEN), (x_shut, DISC_RED)):
            s.add(f'<rect x="{X(x - RES / 2) - 1:.1f}" y="{Y(row_y + RES / 2) - 1:.1f}" width="{m(RES) + 2:.2f}" '
                  f'height="{m(RES) + 2:.2f}" fill="none" stroke="{rgb(col)}" stroke-width="3"/>')
        s.circle(q, 7, stroke=rgb(INK), width=2.5)
        # dimension lines: blocked above the row, open below
        for x, dy, col, lab in ((x_shut, -34, DISC_RED, f"{d_of[x_shut]:.2f} m ≤ 2.4 → blocked"),
                                (x_open, 34, DARKGREEN, f"{d_of[x_open]:.2f} m > 2.4 → open")):
            ya = Y(row_y) + dy
            s.add(f'<line x1="{X(x):.1f}" y1="{ya:.1f}" x2="{X(q[0]):.1f}" y2="{ya:.1f}" stroke="{rgb(col)}" stroke-width="2.5"/>')
            for xe in (X(x), X(q[0])):
                s.add(f'<line x1="{xe:.1f}" y1="{ya - 6:.1f}" x2="{xe:.1f}" y2="{ya + 6:.1f}" stroke="{rgb(col)}" '
                      f'stroke-width="2"/>')
            s.add(f'<line x1="{X(x):.1f}" y1="{ya:.1f}" x2="{X(x):.1f}" y2="{Y(row_y):.1f}" stroke="{rgb(col, 0.6)}" '
                  f'stroke-width="1" stroke-dasharray="3 3"/>')
            s.text(X(x) - 8, ya + 6, lab, size=17, color=col, anchor="end", weight="bold")
        s.text(X(q[0]) + 12, Y(q[1]) - 10, f"B at {lst[k_near]['u']:.2f} s", size=15, color=DARKPURPLE)
    draw_time(s, f"Time: {b}–{b + 1} s (bin {b})")
    legend(s, [("slab", DISC_RED, f"blocked in bin {b}"), ("ring", DISC_RED, "inflated boundary"),
               ("dot", PURPLE, "B's predicted position")])
    s.text(MARGIN + 4, HEADER + m(H_MAP) + 74, f"Only in bin {b}: a move or wait ending in bin {b} can't end on these "
           "cells. Grey cells are closed anyway.", size=17, color=MUTED, halo=False)
    return s


def build_step2d(rd, k: float = NUM_BINS, turn: float = 0.0) -> Svg:
    """
    all bins stacked over time (3D); k: show the first k bins
    """
    s = Svg()
    header(s, "2d", "Every bin the same way: stacked over time",
           "Each 1 s bin gets its own blocked cells (one red block per bin); stacked, they follow B down its corridor.",
           "After about 7 s B stays at its goal, so the same cells stay blocked up to 15 s.")
    P = Proj(VIEW[0] - 22 * turn, VIEW[1], VIEW[2], BOX3, CORNERS3)
    floor_3d(s, P)
    time_axis(s, P)
    n = int(k)
    ts = np.arange(0, min(k, NUM_BINS) + 1e-9, 0.25)
    paint(s, slabs(P, rd["bin_discs"][:n]) + b_line(P)[:max(0, len(ts) - 1)])
    legend3(s, [("slab", DISC_RED, "blocked in a bin (inflated boundary)"), ("line", PURPLE, "B over time (predicted)"),
                ("robot", GREEN, "robot A"), ("robot", PURPLE, "robot B")])
    return s



def step3(rd, w0) -> str:
    return build_step3(rd, w0).save("step3_actions_3d.svg", OUT_DIR, (CANVAS_W, CANVAS3_H))


def build_step3(rd, w0, n_moves: int = 8, wait: float = 1.0, notes: bool = True) -> Svg:
    """
    a close-up of space-time around the first wait state: the 8 moves (blocked ones crossed out) and the wait;
    for the video: only the first n_moves moves, the wait drawn to the fraction wait
    """
    i, j = cell_of(w0["p"])
    t0, b = w0["start"], int(w0["start"])
    blocked = rd["blocked"]
    s = Svg()
    header(s, 3, "Actions: move to one of 8 neighbours, or wait",
           "A move takes its length / 1.6 m/s (0.25 m: +0.16 s, diagonal: +0.22 s) and lands in the bin of its new time.",
           "A wait stays in the cell until the start of the next bin. Moves into cells blocked in that bin are not taken.")
    lo, hi = t0 - 0.25, b + 1.35
    xs = [cx(i + d) for d in (-2, -1, 0, 1, 2)]
    ys = [cx(j + d) for d in (-2, -1, 0, 1, 2)]
    x0, x1, y0, y1 = xs[0] - RES / 2, xs[-1] + RES / 2, ys[0] - RES / 2, ys[-1] + RES / 2
    corners = [(x, y, t) for x in (x0, x1) for y in (y0, y1) for t in (lo, hi)]
    P = Proj(-25, 30, SPEED, (MARGIN + 120, HEADER + 30, CANVAS_W - MARGIN - 170, CANVAS3_H - 120), corners)
    # the cells at the state's time: red if blocked in its bin
    for a in range(i - 2, i + 3):
        for c in range(j - 2, j + 3):
            sq = [(cx(a) - RES / 2, cx(c) - RES / 2), (cx(a) + RES / 2, cx(c) - RES / 2),
                  (cx(a) + RES / 2, cx(c) + RES / 2), (cx(a) - RES / 2, cx(c) + RES / 2)]
            fill = rgb(DISC_RED, 0.30) if not blocked[b][c, a] else "white"
            s.add(f'<polygon points="{pts(P(x, y, t0) for x, y in sq)}" fill="{fill}" stroke="{rgb(INK, 0.35)}" stroke-width="1"/>')
    # the next bin's plane
    sq = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    s.add(f'<polygon points="{pts(P(x, y, b + 1) for x, y in sq)}" fill="{rgb(INK, 0.04)}" stroke="{rgb(INK, 0.5)}" '
          f'stroke-width="1.5" stroke-dasharray="6 5"/>')
    lab = P(x1, y1, b + 1)
    s.text(lab[0] - 4, lab[1] - 14, f"bin {b + 1} starts (t = {b + 1}.00 s)", size=ax(18, LABEL_TEXT), color=INK, anchor="end")
    lab = P(x1, y0, t0)
    s.text(lab[0] + 10, lab[1] + 6, f"cells at t = {t0:.2f} s (bin {b})", size=ax(18, LABEL_TEXT), color=INK)
    # vertical guides
    for x, y in sq:
        s.add(f'<line x1="{P(x, y, lo)[0]:.1f}" y1="{P(x, y, lo)[1]:.1f}" x2="{P(x, y, hi)[0]:.1f}" y2="{P(x, y, hi)[1]:.1f}" '
              f'stroke="{rgb(INK, 0.15)}" stroke-width="1"/>')
    here = P(cx(i), cx(j), t0)
    prims = []
    for di, dj, c in MOVES[:n_moves]:
        a, cc, t2 = i + di, j + dj, t0 + c / SPEED
        b2 = int(math.floor(t2))
        ok = bool(blocked[b2][cc, a])
        q = P(cx(a), cx(cc), t2)
        col = GREEN if ok else DISC_RED
        dash = "" if ok else ' stroke-dasharray="6 4"'
        line = (f'<line x1="{here[0]:.1f}" y1="{here[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" stroke="{rgb(col)}" '
                f'stroke-width="3"{dash}/>')
        guide = (f'<line x1="{q[0]:.1f}" y1="{q[1]:.1f}" x2="{P(cx(a), cx(cc), t0)[0]:.1f}" y2="{P(cx(a), cx(cc), t0)[1]:.1f}" '
                 f'stroke="{rgb(col, 0.5)}" stroke-width="1" stroke-dasharray="2 3"/>')
        if ok:
            end = f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="6" fill="{rgb(GREEN)}" stroke="white" stroke-width="1.5"/>'
        else:
            end = (f'<path d="M{q[0] - 7:.1f},{q[1] - 7:.1f}L{q[0] + 7:.1f},{q[1] + 7:.1f}M{q[0] - 7:.1f},{q[1] + 7:.1f}'
                   f'L{q[0] + 7:.1f},{q[1] - 7:.1f}" stroke="{rgb(DISC_RED)}" stroke-width="3.5"/>')
        prims.append((P.depth(cx(a), cx(cc), t2), guide + line + end))
    paint(s, prims)
    top = P(cx(i), cx(j), t0 + wait * (b + 1 - t0))
    if wait > 0:
        s.add(f'<line x1="{here[0]:.1f}" y1="{here[1]:.1f}" x2="{top[0]:.1f}" y2="{top[1]:.1f}" stroke="{rgb(AMBER)}" '
              f'stroke-width="6" stroke-linecap="round"/>')
    if wait >= 1:
        s.add(f'<circle cx="{top[0]:.1f}" cy="{top[1]:.1f}" r="7" fill="{rgb(AMBER)}" stroke="white" stroke-width="1.5"/>')
    s.add(f'<circle cx="{here[0]:.1f}" cy="{here[1]:.1f}" r="8" fill="{rgb(DARKGREEN)}" stroke="white" stroke-width="2"/>')
    if wait >= 1:
        s.text(top[0] + 14, top[1] - 16, f"wait → ({b + 1}.00 s, bin {b + 1})", size=ax(19, LABEL_TEXT), color=(150, 100, 0),
               weight="bold")
    a_lab = f"A at {t0:.2f} s" if COMPACT else f"A at ({w0['p'][0]:.3f}, {w0['p'][1]:.3f}), {t0:.2f} s"
    s.text(here[0] - 14, here[1] + 28 * LABEL_TEXT, a_lab, size=ax(19, LABEL_TEXT),
           color=DARKGREEN, anchor="end", weight="bold")
    s.add(f'<g transform="translate(0,{CANVAS3_H - (HEADER + m(H_MAP) + 92)})">')
    legend(s, [("dotline", GREEN, "move, open"), ("xline", DISC_RED, "move into a blocked cell"),
               ("line", AMBER, "wait"), ("disc", DISC_RED, f"blocked in bin {b}")])
    if notes:
        s.text(MARGIN + 4, HEADER + m(H_MAP) + 74, f"B blocks the cells toward the crossing in bin {b}, so the only "
               "way on is to wait for bin " f"{b + 1}.", size=17, color=MUTED, halo=False)
    s.add("</g>")
    return s


def step4(rd, w0) -> str:
    return build_step4(rd, w0).save("step4_cost.svg", OUT_DIR)


_HEAT: Dict[int, Tuple[str, np.ndarray, float]] = {}


def build_step4(rd, w0, n_expanded: Optional[int] = None) -> Svg:
    """
    the heuristic h = D_goal / 1.6 on the map, the expanded states, and f at two states;
    for the video: only the first n_expanded expanded states, the last one marked with its f
    """
    s = Svg()
    header(s, 4, "Cost = arrival time, heuristic = distance left / speed",
           "f = t + h,  h = D_goal / 1.6 m/s (Dijkstra distance to the goal without B). A* expands the smallest f first.",
           f"The search expanded {len(rd['expanded'])} states before it reached the goal.")
    if id(rd) not in _HEAT:
        _HEAT[id(rd)] = heat(rd)
    cells, H, hmax = _HEAT[id(rd)]
    s.add(cells)
    finish_step4(s, rd, w0, H, hmax, n_expanded)
    return s


def heat(rd):
    """
    the heat map of h as SVG (once per run, it is 4,500 rectangles)
    """
    H = rd["H"] / SPEED
    hmax = float(np.nanmax(np.where(np.isfinite(H), H, np.nan)))
    # the cells between the drawn inflation (1.0 m) and the planner's (1.1 m) take the value of their neighbours
    Hd = H.copy()
    for _ in range(2):
        pad = np.pad(Hd, 1, constant_values=np.inf)
        near = np.min([pad[1 + dj:NY + 1 + dj, 1 + di:NX + 1 + di] for di in (-1, 0, 1) for dj in (-1, 0, 1)], axis=0)
        Hd = np.where(np.isfinite(Hd), Hd, near)
    H = Hd
    out = []
    for j in range(NY):
        for i in range(NX):
            if np.isfinite(H[j, i]):
                a = H[j, i] / hmax
                col = (int(242 - 132 * a), int(247 - 85 * a), int(252 - 45 * a))
                out.append(f'<rect x="{X(cx(i) - RES / 2):.1f}" y="{Y(cx(j) + RES / 2):.1f}" width="{m(RES) + 0.3:.1f}" '
                           f'height="{m(RES) + 0.3:.1f}" fill="{rgb(col)}"/>')
    return "\n".join(out), H, hmax


def finish_step4(s: Svg, rd, w0, H, hmax, n_expanded) -> None:
    scene(s)
    done = rd["expanded"] if n_expanded is None else rd["expanded"][:n_expanded]
    seen = sorted(set((cx(i), cx(j)) for i, j, _ in done))
    for p in seen:
        s.circle(p, 2.2, fill=rgb(INK, 0.8))
    robots(s)
    if n_expanded is not None:
        i, j, t = done[-1]
        q = (cx(i), cx(j))
        s.circle(q, 9, stroke=rgb(AMBER), width=4)
        text = f"t = {t:.2f} s, f = {t:.2f} + {H[j, i]:.2f} = {t + H[j, i]:.2f} s"
        half = 4.9 * len(text)  # about half the width at 18 px
        x = min(max(X(q[0]), X(0) + half + 8), X(W_MAP) - half - 8)
        s.text(x, Y(q[1]) - 22, text, size=18, color=(150, 100, 0), anchor="middle", weight="bold")
        s.text(X(W_MAP) - 10, Y(H_MAP) + 40, f"expanded: {len(done)}", size=26, color=INK, anchor="end")
        draw_time(s, "Time: 0.0 s")
        legend(s, [("heat", (31, 119, 180), f"h: 0 s (goal) → {hmax:.0f} s (far)"),
                   ("dot", INK, "cell of an expanded state"), ("waitring", AMBER, "state expanded now")])
        return
    i, j = cell_of(A_START_C)
    h0 = H[j, i]
    s.text(X(0) + 8, Y(A_START_C[1]) + m(1.0) + 58, f"start: f = 0 + {h0:.3f} = {h0:.3f} s", size=18,
           color=DARKGREEN, weight="bold")
    i, j = cell_of(w0["p"])
    hw = H[j, i]
    q = w0["p"]
    s.circle(q, 7, fill=rgb(DARKGREEN), stroke="white", width=2)
    s.text(X(q[0]), Y(q[1]) + 40, f"f = {w0['start']:.2f} + {hw:.3f} = {w0['start'] + hw:.3f} s", size=18,
           color=DARKGREEN, anchor="middle", weight="bold")
    draw_time(s, "Time: 0.0 s")
    legend(s, [("heat", (31, 119, 180), f"h: 0 s (goal) → {hmax:.0f} s (far)"), ("dot", INK, "cell of an expanded state"),
               ("robot", GREEN, "robot A"), ("robot", PURPLE, "robot B")])
    s.text(MARGIN + 4, HEADER + m(H_MAP) + 74, "h never overestimates (no path is shorter than D_goal), so the first "
           "arrival at the goal is the earliest.", size=17, color=MUTED, halo=False)



if __name__ == "__main__":
    main()
    rounds = space_time()
    last = rounds[-1]
    print(len(rounds), last["length"], last["arrive"], len(last["expanded"]),
          [(w["p"], round(w["start"], 2), round(w["to"], 2)) for w in last["waits"]], last["conflict"])
    on = [b for b in range(NUM_BINS) if not last["blocked"][b][cell_of((0, 6))[1]].all()]
    print("bins blocking y=6:", on, closest(last["path"], last["times"], WINDOW))
