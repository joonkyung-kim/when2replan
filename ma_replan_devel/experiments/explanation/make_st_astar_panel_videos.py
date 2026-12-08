"""
    One video per panel of the space-time A* grid (make_st_astar_grid.py), drawn the same way (Ⓐ / Ⓑ, the grid's text
    sizes, no headers), each showing its process step by step, with a status line under the panel, and a fifth video
    of the robots driving:
    (a) the blocked cells of each 1 s bin added one bin after the other, then the stack turned to see it in 3D;
    (b) from Ⓐ at 3.75 s: the 8 moves tried one by one (open / blocked in bin 3), then the wait to bin 4;
    (c) Ⓐ's route over time drawn as time goes on (moves, waits, crosses, arrives);
    (d) Ⓐ's path in space and time drawn as time goes on, Ⓐ and Ⓑ marked at the current time, then turned;
    (e) the robots on the map: Ⓐ driving its space-time A* path, Ⓑ its predicted path;
    (g) the search growing from the start state, in the look of (b): each expanded state with what its 9 actions
    found (open / reached earlier / blocked), the search tree so far, and the space-time shown growing with it;
    (f) the whole search: the expanded states at (x, y, t) in the order A* takes them out of its queue (straight on
    while f stays the same, then spreading where f is next smallest), then the path traced back from the goal.
    Ⓐ's two waits (3.75-5.00 s and 5.16-6.00 s, a one-cell step between them) are drawn as one amber line (st.ONE_WAIT).

    --sync: the five videos on one clock instead (same length, frame n of each is the same moment), each a file of its
    own: t runs 0-15 s at 1x; at 3.75 s, where Ⓐ reaches the crossing, the clock stops while (b) shows the search from
    that state, the other four hold. (a) highlights the bin of the current time, (a) and (d) draw the plane "now".

    python3 -m experiments.explanation.make_st_astar_panel_videos [--only a b c d e f g] [--sync] [--stills DIR]
    -> ../plots/st_astar/video_version/st_astar_{a_blocked_bins,b_search,c_route,d_path,e_motion,f_full_search,g_search_growing}.mp4
       ../plots/st_astar/video_version/sync/ the same names (--sync, a-e)
"""

from __future__ import annotations

import argparse
import heapq
import math
import os
import re
import shutil
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFont

from experiments.explanation import make_planner_videos as mv
from experiments.explanation import make_spacetime_astar_svgs as st
from experiments.explanation import make_st_astar_grid as g
from experiments.explanation import make_timed_dijkstra_svgs as td
from experiments.explanation.make_spacetime_astar_svgs import (
    AMBER, BOX3, CORNERS3, NUM_BINS, VIEW, Proj, ax, b_line, capsule, clip_box, floor_3d, hull, paint, pts, rounded_rect,
    slabs, time_axis)
from experiments.explanation.make_timed_dijkstra_svgs import (
    A_GOAL_C, B_GOAL_C, B_PATH, B_TIMES, DARKGREEN, DARKPURPLE, DISC_RADIUS, DISC_RED, FONT, GREEN, H_MAP, INFL, INK,
    MOVES, MUTED, PURPLE, RES, SPEED, W_MAP, X, Y, Svg, at, cell_of, cx, draw_dots, draw_robot, m, pred_b, rgb)

FPS = 20
OUT_DIR = os.path.join(st.OUT_DIR, "video_version")
SYNC_DIR = os.path.join(OUT_DIR, "sync")
NAMES = {"a": "st_astar_a_blocked_bins", "b": "st_astar_b_search", "c": "st_astar_c_route", "d": "st_astar_d_path",
         "e": "st_astar_e_motion", "f": "st_astar_f_full_search",
         "g": "st_astar_g_search_growing"}
PAD, TOP_GAP, STATUS_GAP = 40, 28, 22  # px: around everything, caption to panel, panel to status
CAPTION_SIZE, SUB_SIZE, STATUS_SIZE, LEGEND_SIZE, CLOCK_SIZE = 40, 32, 32, 30, 30
LEGEND_ROW, LEGEND_PAD, ITEM_GAP = 46, 20, 36
STATUS_LINE = 42  # px from one status line to the next
WAIT_TEXT = (150, 100, 0)
FONT_FILE = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
BOLD_FILE = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
T_END = float(NUM_BINS)  # the synced clock runs to the last bin's end
SIZE3, SIZE2 = (st.CANVAS_W, st.CANVAS3_H), (st.CANVAS_W, st.CANVAS_H)


# ------------------------------------------------------------------ frame layout
def width_of(s: str, size: float, bold: bool = False) -> float:
    return ImageFont.truetype(BOLD_FILE if bold else FONT_FILE, size).getlength(s.replace("Ⓐ", "OO").replace("Ⓑ", "OO"))


def text(x, y, s, size, anchor="start", weight="normal", color=INK) -> str:
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{rgb(color)}">{s}</text>')


def legend_mark(x, y, kind, color) -> Tuple[str, float]:
    """
    the mark of a legend entry at (x, y = baseline) and its width; the grid's marks plus dot, dots, fdots (faint),
    waitring and goal
    """
    k = LEGEND_SIZE / 28
    mid = y - LEGEND_SIZE * 0.35
    if kind == "dot":
        return (f'<circle cx="{x + 14 * k:.1f}" cy="{mid:.1f}" r="{8 * k:.1f}" fill="{rgb(color)}" stroke="white" '
                f'stroke-width="2"/>'), 42 * k
    if kind in ("dots", "fdots"):
        a = 1.0 if kind == "dots" else 0.45
        return "".join(f'<circle cx="{x + (4 + 10 * n) * k:.1f}" cy="{mid:.1f}" r="{3.2 * k:.1f}" '
                       f'fill="{rgb(color, a)}"/>' for n in range(3)), 42 * k
    if kind == "waitring":
        return (f'<circle cx="{x + 14 * k:.1f}" cy="{mid:.1f}" r="{11 * k:.1f}" fill="none" stroke="{rgb(color)}" '
                f'stroke-width="{5 * k:.1f}"/>'), 42 * k
    if kind == "earlier":
        return (f'<line x1="{x:.1f}" y1="{mid:.1f}" x2="{x + 20 * k:.1f}" y2="{mid:.1f}" stroke="{rgb(color)}" '
                f'stroke-width="{3 * k:.1f}" stroke-dasharray="4 3"/><circle cx="{x + 25 * k:.1f}" cy="{mid:.1f}" '
                f'r="{5 * k:.1f}" fill="white" stroke="{rgb(color)}" stroke-width="2"/>'), 42 * k
    if kind == "goal":
        return (f'<circle cx="{x + 14 * k:.1f}" cy="{mid:.1f}" r="{9 * k:.1f}" fill="none" stroke="{rgb(color)}" '
                f'stroke-width="2"/>'), 42 * k
    saved = g.LEGEND_SIZE
    g.LEGEND_SIZE = LEGEND_SIZE
    try:
        svg, _ = g.legend_item(x, y, kind, color, "")
    finally:
        g.LEGEND_SIZE = saved
    return re.sub(r"<text .*?</text>", "", svg), 42 * k


def legend_rows(items, w: float):
    """
    the legend entries in rows that fit in w: [[(item, width), ...], ...]
    """
    rows, cur, used = [], [], 0.0
    for kind, color, label in items:
        iw = 42 * LEGEND_SIZE / 28 + width_of(label, LEGEND_SIZE)
        if cur and used + ITEM_GAP + iw > w - 2 * LEGEND_PAD:
            rows.append(cur)
            cur, used = [], 0.0
        used += (ITEM_GAP if cur else 0.0) + iw
        cur.append(((kind, color, label), iw))
    return rows + [cur]


class Layout:
    """
    caption on top (the clock right of it in the synced videos), the panel (cut to box), a status line under it, the
    legend at the bottom
    """

    def __init__(self, caption: Sequence[str], box, legend, status_lines: int = 1) -> None:
        self.caption, self.box, self.legend = caption, box, legend
        bx, by, bw, bh = box
        self.w = int(max(bw, 1000) + 2 * PAD)
        self.w += self.w % 2
        self.rows = legend_rows(legend, self.w - 2 * PAD)
        self.panel_y = PAD + CAPTION_SIZE + 12 + SUB_SIZE + TOP_GAP
        self.status_y = self.panel_y + bh + STATUS_GAP + STATUS_SIZE
        self.status_lines = status_lines  # room for this many lines ("\n" in a status); fewer are centered in it
        self.legend_y = self.status_y + (status_lines - 1) * STATUS_LINE + 30
        legend_h = len(self.rows) * LEGEND_ROW - (LEGEND_ROW - LEGEND_SIZE) + 2 * LEGEND_PAD
        self.h = int(self.legend_y + legend_h + PAD)
        self.h += self.h % 2
        self.legend_h = legend_h

    def document(self, panel_doc: str, status: str, status_color=INK, clock: Optional[Tuple[float, bool]] = None) -> str:
        """
        clock: (t, paused) drawn at the top right
        """
        bx, by, bw, bh = self.box
        w = self.w
        body = [text(w / 2, PAD + CAPTION_SIZE * 0.85, self.caption[0], CAPTION_SIZE, "middle", "bold"),
                text(w / 2, PAD + CAPTION_SIZE + 12 + SUB_SIZE * 0.85, self.caption[1], SUB_SIZE, "middle",
                     color=MUTED)]
        if clock is not None:
            body.append(text(w - PAD, PAD + CAPTION_SIZE * 0.85, f"t = {clock[0]:.2f} s", CLOCK_SIZE, "end", "bold"))
            if clock[1]:
                body.append(text(w - PAD, PAD + CAPTION_SIZE + 12 + SUB_SIZE * 0.85, "clock paused", 24, "end", "bold",
                                 WAIT_TEXT))
        inner = g.symbol_svg(panel_doc).strip()
        body.append(re.sub(r"^<svg [^>]*>", f'<svg x="{(w - bw) / 2:.1f}" y="{self.panel_y:.1f}" width="{bw}" '
                                            f'height="{bh}" viewBox="{bx} {by} {bw} {bh}">', inner))
        lines = status.split("\n")
        y0 = self.status_y + (self.status_lines - len(lines)) * STATUS_LINE / 2
        for k, line in enumerate(lines):
            body.append(text(w / 2, y0 + k * STATUS_LINE, line, STATUS_SIZE, "middle", "bold", status_color))
        inner_w = max(sum(iw for _, iw in row) + ITEM_GAP * (len(row) - 1) for row in self.rows)
        fx = (w - inner_w) / 2 - LEGEND_PAD
        body.append(f'<rect x="{fx:.1f}" y="{self.legend_y:.1f}" width="{inner_w + 2 * LEGEND_PAD:.1f}" '
                    f'height="{self.legend_h:.1f}" rx="12" fill="white" stroke="{rgb(INK, 0.45)}" stroke-width="2"/>')
        for r, row in enumerate(self.rows):
            row_w = sum(iw for _, iw in row) + ITEM_GAP * (len(row) - 1)
            x, base = (w - row_w) / 2, self.legend_y + LEGEND_PAD + r * LEGEND_ROW + LEGEND_SIZE * 0.85
            for (kind, color, label), iw in row:
                mark, mw = legend_mark(x, base, kind, color)
                body.append(mark + text(x + mw, base, label, LEGEND_SIZE))
                x += iw + ITEM_GAP
        doc = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{self.h}" viewBox="0 0 {w} {self.h}">\n'
               f'<rect width="100%" height="100%" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")
        for ch, color in (("Ⓐ", GREEN), ("Ⓑ", PURPLE)):  # as the grid: every Ⓐ / Ⓑ bold in its robot's color
            doc = doc.replace(ch, f'<tspan fill="{rgb(color)}" font-weight="bold">{ch}</tspan>')
        return doc


def union_box(docs: Sequence[str], size) -> Tuple[int, int, int, int]:
    """
    the content box (as the grid cuts its panels) that holds every one of docs, so the panel does not jump
    """
    boxes = [g.content_box(d, size) for d in docs]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
    return x0, y0, x1 - x0, y1 - y0


# ------------------------------------------------------------------ encoding
class Encoder:
    def __init__(self, path: str, w: int, h: int, stills: Optional[str]) -> None:
        mv.W, mv.H = w, h
        self.raster, self.path, self.stills, self.frames, self.n_still = mv.Raster(), path, stills, 0, 0
        ffmpeg = shutil.which("ffmpeg") or os.path.join(sys.prefix, "bin", "ffmpeg")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                      "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                                      "yuv420p", "-crf", "18", path], stdin=subprocess.PIPE)
        self.last_doc, self.img = None, None

    def frame(self, doc: str, n: int = 1) -> None:
        if doc != self.last_doc:
            self.img, self.last_doc = self.raster(doc), doc
        for _ in range(n):
            self.proc.stdin.write(self.img.tobytes())
        self.frames += n

    def hold(self, doc: str, seconds: float) -> None:
        self.frame(doc, max(1, round(seconds * FPS)))
        self.still()

    def anim(self, seconds: float, draw: Callable[[float], str]) -> None:
        n = max(2, round(seconds * FPS))
        for k in range(n):
            self.frame(draw(k / (n - 1)))
        self.still()

    def still(self, tag: str = "") -> None:
        if self.stills:
            os.makedirs(self.stills, exist_ok=True)
            name = os.path.splitext(os.path.basename(self.path))[0]
            sub = "sync_" if os.path.basename(os.path.dirname(self.path)) == "sync" else ""
            Image.fromarray(self.img).save(os.path.join(self.stills, f"{sub}{name}_{tag or f'{self.n_still:02d}'}.png"))
            self.n_still += 1

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {self.path}")
        print(f"Saved {os.path.normpath(self.path)}: {self.frames / FPS:.1f} s, {self.frames} frames, "
              f"{mv.W}x{mv.H}")


# ------------------------------------------------------------------ what the panels share
def wait_span(rd) -> Tuple[float, float]:
    """
    Ⓐ's waits taken as one: from the first wait's start to the last wait's end
    """
    return rd["waits"][0]["start"], rd["waits"][-1]["to"]


def phase(rd, tau: float) -> Tuple[str, tuple]:
    """
    what Ⓐ does at tau, for the status line of (c), (d) and (e)
    """
    w0, w1 = wait_span(rd)
    arrive = rd["arrive"]
    if tau >= arrive - 1e-9:
        return f"Ⓐ arrived at {arrive:.2f} s", DARKGREEN
    if w0 - 1e-9 <= tau < w1:
        return f"t = {tau:5.2f} s:  Ⓐ waits for Ⓑ to pass (bin {int(tau)} blocks the crossing)", WAIT_TEXT
    if tau < w0:
        return f"t = {tau:5.2f} s:  Ⓐ moves toward the crossing", DARKGREEN
    return f"t = {tau:5.2f} s:  Ⓑ has passed, Ⓐ crosses", DARKGREEN


def now_plane(s: Svg, P: Proj, t: float) -> None:
    """
    the plane of the current time over the map, dashed (the synced videos)
    """
    corners = [(0, 0), (W_MAP, 0), (W_MAP, H_MAP), (0, H_MAP)]
    s.add(f'<polygon points="{pts(P(x, y, t) for x, y in corners)}" fill="{rgb(INK, 0.05)}" stroke="{rgb(INK, 0.7)}" '
          f'stroke-width="2" stroke-dasharray="10 6"/>')
    q = P(W_MAP, H_MAP, t)  # the back right corner, away from the labels at Ⓐ's goal
    s.text(q[0] + 10, q[1] + 8, "now", size=ax(15), color=INK, weight="bold")


def dot3(s: Svg, P: Proj, p, t: float, color) -> None:
    q = P(*p, t)
    s.add(f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="9" fill="{rgb(color)}" stroke="white" stroke-width="2.5"/>')


# ------------------------------------------------------------------ (a) blocked cells of every bin
def panel_a(rd, k: float, turn: float = 0.0) -> str:
    return st.build_step2d(rd, k, turn).document(SIZE3)


def panel_a_now(rd, t: float) -> str:
    """
    every bin's blocked cells, the bin of t strong, Ⓑ at t and the plane of t
    """
    s = Svg()
    P = Proj(VIEW[0], VIEW[1], VIEW[2], BOX3, CORNERS3)
    floor_3d(s, P)
    time_axis(s, P)
    b = min(int(t), NUM_BINS - 1)
    paint(s, slabs(P, rd["bin_discs"], shade={b}) + b_line(P))
    lst = rd["bin_discs"][b]  # the bin of t again, on top and stronger (as slabs() draws a bin)
    ys = [d["c"][1] for d in lst]
    poly = clip_box(capsule((lst[0]["c"][0], min(ys)), (lst[0]["c"][0], max(ys)), DISC_RADIUS + INFL))
    lo, hi = [P(px, py, b) for px, py in poly], [P(px, py, b + 1) for px, py in poly]
    s.add(f'<polygon points="{pts(hull(lo + hi))}" fill="{rgb(DISC_RED, 0.35)}" stroke="{rgb(DISC_RED, 0.9)}" '
          f'stroke-width="2"/><polygon points="{pts(hi)}" fill="none" stroke="{rgb(DISC_RED)}" stroke-width="2"/>')
    now_plane(s, P, t)
    dot3(s, P, pred_b(t), t, PURPLE)
    return s.document(SIZE3)


LEGEND_A = [("robot", GREEN, "robot A (Ⓐ)"), ("robot", PURPLE, "robot B (Ⓑ)"),
            ("slab", DISC_RED, "blocked by Ⓑ in a 1 s bin"), ("line", PURPLE, "Ⓑ over time (predicted)")]
CAPTION_A = ("(a) Blocked cells of every bin", "(stacked over time)")


def status_a(t: float) -> str:
    b = min(int(t), NUM_BINS - 1)
    if t >= B_TIMES[-1]:
        return f"bin {b} = {b}–{b + 1} s: Ⓑ is at its goal, its cells stay blocked"
    return f"bin {b} = {b}–{b + 1} s: the cells Ⓑ may be in are blocked"


def video_a(rd, stills) -> None:
    box = union_box([panel_a(rd, NUM_BINS, u) for u in (0.0, 0.5, 1.0)], SIZE3)
    lay = Layout(CAPTION_A, box, LEGEND_A)
    v = Encoder(os.path.join(OUT_DIR, NAMES["a"] + ".mp4"), lay.w, lay.h, stills)
    v.hold(lay.document(panel_a(rd, 0), "t = 0 s: the map, Ⓐ and Ⓑ at their starts"), 1.5)
    seconds_per_bin = 0.6
    v.anim(NUM_BINS * seconds_per_bin,
           lambda u: lay.document(panel_a(rd, 1e-6 + u * NUM_BINS), status_a(u * NUM_BINS - 1e-6)))
    done = f"all {NUM_BINS} bins stacked (0–{NUM_BINS} s): Ⓑ's corridor is closed while Ⓑ is in it"
    v.hold(lay.document(panel_a(rd, NUM_BINS), done), 2)
    v.anim(3, lambda u: lay.document(panel_a(rd, NUM_BINS, u), done))
    v.anim(3, lambda u: lay.document(panel_a(rd, NUM_BINS, 1 - u), done))
    v.hold(lay.document(panel_a(rd, NUM_BINS), done), 2)
    v.close()


# ------------------------------------------------------------------ (b) search from one state
def panel_b(rd, n: int, wait: float) -> str:
    return st.build_step3(rd, rd["waits"][0], n, wait, notes=False).document(SIZE3)


def b_steps(rd) -> List[Tuple[str, tuple]]:
    """
    the status of move 1..8 from Ⓐ's first wait state
    """
    w0 = rd["waits"][0]
    i, j = cell_of(w0["p"])
    out = []
    for n, (di, dj, c) in enumerate(MOVES, 1):
        t2 = w0["start"] + c / SPEED
        b2 = int(math.floor(t2))
        ok = bool(rd["blocked"][b2][j + dj, i + di])
        out.append((f"move {n}/8: arrives at {t2:.2f} s (bin {b2}) → " + ("open" if ok else "blocked by Ⓑ"),
                    DARKGREEN if ok else DISC_RED))
    return out


def b_texts(rd) -> Dict[str, Tuple[str, tuple]]:
    t0 = rd["waits"][0]["start"]
    b = int(t0)
    step = next(c for di, dj, c in MOVES if (di, dj) == (0, 1)) / SPEED  # one cell up (or down)
    t_back = t0 + 2 * step  # up and back to the same cell: 3.75 + 2 x 0.156 = 4.06 s
    return dict(state=(f"state: Ⓐ in its cell at t = {t0:.2f} s (bin {b})", INK),
                wait=(f"wait: stay in the cell until bin {b + 1} starts ({b + 1}.00 s)", WAIT_TEXT),
                done=(f"forward is blocked; waiting reaches this cell in bin {b + 1} first\n"
                      f"({b + 1:.2f} s vs {t_back:.2f} s via up/down)", WAIT_TEXT))


LEGEND_B = [("move", GREEN, "movable cell"), ("xmove", DISC_RED, "non-movable cell"), ("line", AMBER, "Ⓐ waits")]
CAPTION_B = ("(b) Search", "(from one state: move or wait)")


def legend_b(rd):
    return LEGEND_B + [("slab", DISC_RED, f"blocked by Ⓑ in bin {int(rd['waits'][0]['start'])}")]


def video_b(rd, stills) -> None:
    box = union_box([panel_b(rd, 8, 1.0), panel_b(rd, 0, 0.0)], SIZE3)
    lay = Layout(CAPTION_B, box, legend_b(rd), status_lines=2)
    tx = b_texts(rd)
    v = Encoder(os.path.join(OUT_DIR, NAMES["b"] + ".mp4"), lay.w, lay.h, stills)
    v.hold(lay.document(panel_b(rd, 0, 0), *tx["state"]), 2)
    for n, s in enumerate(b_steps(rd), 1):
        v.hold(lay.document(panel_b(rd, n, 0), *s), 1.2)
    v.anim(1.2, lambda u: lay.document(panel_b(rd, 8, u), *tx["wait"]))
    v.hold(lay.document(panel_b(rd, 8, 1.0), *tx["done"]), 3.5)
    v.close()


# ------------------------------------------------------------------ (c) Ⓐ's route over time
def panel_c(rd, tau: float, now: Optional[float] = None) -> str:
    """
    the row figure up to tau; now: a dashed line at that time (the synced video)
    """
    doc = st.build_step5_row(rd, tau, example=False).document(SIZE2)
    if now is None:
        return doc
    y = st.HEADER + 10 + (NUM_BINS - now) * st.ROW_PX  # build_step5_row's T(now)
    x0, x1 = st.ROW_LEFT, st.CANVAS_W - st.MARGIN
    line = (f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x1:.1f}" y2="{y:.1f}" stroke="{rgb(INK, 0.7)}" stroke-width="2" '
            f'stroke-dasharray="10 6"/>' + text(x1 + 8, y + 10, "now", ax(15), weight="bold"))
    head, tail = doc.rsplit("</svg>", 1)
    return head + line + "\n</svg>" + tail


LEGEND_C = [("line", GREEN, "plan of Ⓐ"), ("line", AMBER, "Ⓐ waits"), ("slab", DISC_RED, "blocked by Ⓑ in a 1 s bin"),
            ("dot", PURPLE, "Ⓑ on Ⓐ's route")]
CAPTION_C = ("(c) Route of Ⓐ over time", "(wait, then cross)")


def end_c(rd) -> str:
    w0, w1 = wait_span(rd)
    return f"Ⓐ waits {w0:.2f}–{w1:.2f} s, crosses after Ⓑ, arrives at {rd['arrive']:.2f} s"


def video_c(rd, stills) -> None:
    arrive = rd["arrive"]
    box = union_box([panel_c(rd, arrive), panel_c(rd, 0.0), panel_c(rd, 4.0)], SIZE2)
    lay = Layout(CAPTION_C, box, LEGEND_C)
    v = Encoder(os.path.join(OUT_DIR, NAMES["c"] + ".mp4"), lay.w, lay.h, stills)
    v.hold(lay.document(panel_c(rd, 0.0), "t =  0.00 s:  Ⓐ starts; red: where Ⓑ blocks Ⓐ's route", DARKGREEN), 2)
    speed = 1.5  # s of plan per s of video
    v.anim(arrive / speed, lambda u: lay.document(panel_c(rd, u * arrive), *phase(rd, u * arrive)))
    v.hold(lay.document(panel_c(rd, arrive), end_c(rd), DARKGREEN), 3.5)
    v.close()


# ------------------------------------------------------------------ (d) Ⓐ's path in space and time
def a_line_one_wait(P: Proj, rd, cut) -> List[Tuple[float, str]]:
    """
    st.a_line on the cut path, with the whole wait span amber
    """
    w0, w1 = wait_span(rd)
    prims = []
    path, times = cut["path"], cut["times"]
    for n in range(1, len(path)):
        a, b, t0, t1 = path[n - 1], path[n], times[n - 1], times[n]
        wait = w0 - 1e-9 <= t0 and t1 <= w1 + 1e-9
        col, w = (AMBER, 6) if wait else (GREEN, 4)
        prims.append((P.depth((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (t0 + t1) / 2) - 0.02,
                      f'<line x1="{P(*a, t0)[0]:.1f}" y1="{P(*a, t0)[1]:.1f}" x2="{P(*b, t1)[0]:.1f}" '
                      f'y2="{P(*b, t1)[1]:.1f}" stroke="{rgb(col)}" stroke-width="{w}" stroke-linecap="round" '
                      f'stroke-linejoin="round"/>'))
    return prims


def panel_d(rd, tau: float, turn: float = 0.0, now: Optional[float] = None) -> str:
    """
    as st.build_step5_3d (the grid's panel d): Ⓐ's path up to tau, Ⓐ and Ⓑ marked at tau, turned by turn;
    now: the plane of that time, and Ⓐ / Ⓑ marked at it also after Ⓐ arrived (the synced video)
    """
    path, times = rd["path"], rd["times"]
    s = Svg()
    P = Proj(VIEW[0] - 22 * turn, VIEW[1], VIEW[2], BOX3, CORNERS3)
    floor_3d(s, P, path)
    time_axis(s, P)
    paint(s, slabs(P, rd["bin_discs"]) + b_line(P) + a_line_one_wait(P, rd, mv.cut(rd, tau)))
    if now is not None:
        now_plane(s, P, now)
    if tau >= times[-1]:
        end = P(*path[-1], times[-1])
        s.text(end[0] + 10, end[1] - 8, f"A arrives, {rd['arrive']:.2f} s", size=ax(18, st.LABEL_TEXT),
               color=DARKGREEN, weight="bold")
    w0 = rd["waits"][0]
    if tau >= w0["start"]:
        q = P(*w0["p"], w0["start"])
        s.text(q[0] - 12, q[1] + 4, "wait", size=ax(18, st.LABEL_TEXT), color=WAIT_TEXT, anchor="end", weight="bold")
    t_mark = tau if now is None else now
    if now is not None or tau < times[-1]:
        dot3(s, P, at(path, times, min(t_mark, times[-1])), t_mark, GREEN)
        dot3(s, P, pred_b(t_mark), t_mark, PURPLE)
    return s.document(SIZE3)


LEGEND_D = [("line", GREEN, "plan of Ⓐ"), ("line", AMBER, "Ⓐ waits"), ("line", PURPLE, "Ⓑ over time (predicted)"),
            ("slab", DISC_RED, "blocked by Ⓑ in a 1 s bin"), ("dot", GREEN, "Ⓐ now"), ("dot", PURPLE, "Ⓑ now (predicted)")]
CAPTION_D = ("(d) Path of Ⓐ", "(in space and time)")


def video_d(rd, stills) -> None:
    arrive = rd["arrive"]
    box = union_box([panel_d(rd, arrive, u) for u in (0.0, 0.5, 1.0)] + [panel_d(rd, 0.0)], SIZE3)
    lay = Layout(CAPTION_D, box, LEGEND_D)
    v = Encoder(os.path.join(OUT_DIR, NAMES["d"] + ".mp4"), lay.w, lay.h, stills)
    v.hold(lay.document(panel_d(rd, 0.0), "t =  0.00 s:  Ⓐ starts; time goes up", DARKGREEN), 2)
    speed = 1.5
    v.anim(arrive / speed, lambda u: lay.document(panel_d(rd, u * arrive), *phase(rd, u * arrive)))
    end = (f"Ⓐ arrives, {arrive:.2f} s: straight up = wait under Ⓑ's blocked cells", DARKGREEN)
    v.hold(lay.document(panel_d(rd, arrive), *end), 2)
    v.anim(3, lambda u: lay.document(panel_d(rd, arrive, u), *end))
    v.anim(3, lambda u: lay.document(panel_d(rd, arrive, 1 - u), *end))
    v.hold(lay.document(panel_d(rd, arrive), *end), 2)
    v.close()


# ------------------------------------------------------------------ (e) the robots on the map
def label(s: Svg, p, ch: str, below: bool) -> None:
    if below:
        s.text(X(p[0]), Y(p[1]) + m(1.0) + 40, ch, size=36, color=INK, anchor="middle", weight="bold")
    else:
        s.text(X(p[0]) + m(1.0) + 12, Y(p[1]) + 13, ch, size=36, color=INK, weight="bold")  # right: Ⓐ comes from the left


def panel_e(rd, t: float) -> str:
    """
    the map at time t: Ⓐ on its space-time A* path, Ⓑ on its predicted path, the trajectories so far, the wait
    """
    path, times = rd["path"], rd["times"]
    w0, w1 = wait_span(rd)
    s = Svg()
    td.draw_map(s)
    td.draw_goal(s, A_GOAL_C, GREEN)
    td.draw_goal(s, B_GOAL_C, PURPLE)
    draw_dots(s, B_PATH, PURPLE, alpha=0.45)
    draw_dots(s, path, GREEN, r=0.07, alpha=0.45)
    for pth, tms, col in ((path, times, DARKGREEN), (B_PATH, B_TIMES, DARKPURPLE)):  # every 0.2 s so far
        u = 0.0
        while u <= min(t, tms[-1]) + 1e-9:
            s.circle(at(pth, tms, u), 4, fill=rgb(col))
            u += 0.2
    a, b = at(path, times, min(t, times[-1])), pred_b(t)
    if w0 - 1e-9 <= t < w1:
        s.circle(a, m(1.0) + 8, stroke=rgb(AMBER), width=8)
        s.text(X(a[0]), Y(a[1]) - m(1.0) - 22, f"waiting {t - w0:.1f} s", size=30, color=WAIT_TEXT, anchor="middle",
               weight="bold")
    draw_robot(s, a, mv.heading(path, times, min(t, times[-1] - 0.01), 0.0), GREEN)
    draw_robot(s, b, mv.heading(B_PATH, B_TIMES, min(t, B_TIMES[-1] - 0.01), -math.pi / 2), PURPLE)
    label(s, a, "Ⓐ", True)
    label(s, b, "Ⓑ", False)
    return s.document(SIZE2)


LEGEND_E = [("robot", GREEN, "robot A (Ⓐ)"), ("robot", PURPLE, "robot B (Ⓑ)"), ("goal", INK, "goal"),
            ("fdots", GREEN, "plan of Ⓐ"), ("fdots", PURPLE, "Ⓑ's path (predicted)"),
            ("dots", DARKGREEN, "Ⓐ so far"), ("dots", DARKPURPLE, "Ⓑ so far"), ("waitring", AMBER, "Ⓐ waits")]
CAPTION_E = ("(e) Robots on the map", "(Ⓐ drives its space-time A* path)")


def video_e(rd, stills) -> None:
    arrive = rd["arrive"]
    box = union_box([panel_e(rd, 0.0), panel_e(rd, 4.5), panel_e(rd, arrive)], SIZE2)
    lay = Layout(CAPTION_E, box, LEGEND_E)
    v = Encoder(os.path.join(OUT_DIR, NAMES["e"] + ".mp4"), lay.w, lay.h, stills)
    v.hold(lay.document(panel_e(rd, 0.0), "t =  0.00 s:  Ⓐ and Ⓑ at their starts", DARKGREEN), 2)
    t_end = arrive + 0.5
    speed = 1.5
    v.anim(t_end / speed, lambda u: lay.document(panel_e(rd, u * t_end), *phase(rd, u * t_end)))
    v.hold(lay.document(panel_e(rd, t_end), end_c(rd), DARKGREEN), 3)
    v.close()


# ------------------------------------------------------------------ the synced versions
def sync_keys(rd) -> List[tuple]:
    """
    one key per frame, the same for the five videos: ("t", t) on the clock, ("search", n_moves, wait) while the clock
    stops at Ⓐ's first wait state and (b) shows the search
    """
    t_w = rd["waits"][0]["start"]
    keys: List[tuple] = [("t", 0.0)] * round(1.5 * FPS)
    n = round(t_w * FPS)  # 1x
    keys += [("t", t_w * k / n) for k in range(n)]
    keys += [("t", t_w)] * round(0.5 * FPS)
    for k in range(len(MOVES) + 1):
        keys += [("search", k, 0.0)] * round((1.5 if k == 0 else 1.0) * FPS)
    nw = round(1.2 * FPS)
    keys += [("search", len(MOVES), k / (nw - 1)) for k in range(nw)]
    keys += [("search", len(MOVES), 1.0)] * round(2.0 * FPS)
    n = round((T_END - t_w) * FPS)
    keys += [("t", t_w + (T_END - t_w) * k / n) for k in range(1, n + 1)]
    keys += [("t", T_END)] * round(2.5 * FPS)
    return keys


def sync_video(name: str, rd, stills) -> None:
    t_w = rd["waits"][0]["start"]
    arrive = rd["arrive"]
    paused = ("Ⓐ is at the crossing: (b) shows the search from this state", WAIT_TEXT)
    if name == "a":
        lay = Layout(CAPTION_A, union_box([panel_a_now(rd, 0.0), panel_a_now(rd, T_END)], SIZE3), LEGEND_A)

        def doc(t, key):
            st_ = ("the search (b) reads these blocked cells", WAIT_TEXT) if key[0] == "search" else (status_a(t), INK)
            return panel_a_now(rd, t), st_
    elif name == "b":
        lay = Layout(CAPTION_B, union_box([panel_b(rd, 8, 1.0), panel_b(rd, 0, 0.0)], SIZE3), legend_b(rd),
                     status_lines=2)
        steps, tx = b_steps(rd), b_texts(rd)
        w0, w1 = wait_span(rd)

        def doc(t, key):
            if key[0] == "search":
                n, wait = key[1], key[2]
                if wait > 0:
                    s = tx["wait"] if wait < 1 or key != ("search", len(MOVES), 1.0) else tx["done"]
                else:
                    s = steps[n - 1] if n else tx["state"]
                return panel_b(rd, n, wait), s
            if t < t_w:
                return panel_b(rd, 0, 0), (f"Ⓐ reaches this state at {t_w:.2f} s", INK)
            if t < w1:
                return panel_b(rd, 8, 1.0), (f"Ⓐ waits as the search chose ({w0:.2f}–{w1:.2f} s)", WAIT_TEXT)
            if t < arrive:
                return panel_b(rd, 8, 1.0), ("Ⓑ has passed: Ⓐ crosses", DARKGREEN)
            return panel_b(rd, 8, 1.0), (f"Ⓐ arrived at {arrive:.2f} s", DARKGREEN)
    elif name == "c":
        lay = Layout(CAPTION_C, union_box([panel_c(rd, arrive, T_END), panel_c(rd, 0.0, 0.0)], SIZE2), LEGEND_C)

        def doc(t, key):
            return panel_c(rd, min(t, arrive), t), (paused if key[0] == "search" else phase(rd, t))
    elif name == "d":
        lay = Layout(CAPTION_D, union_box([panel_d(rd, arrive, now=T_END), panel_d(rd, 0.0, now=0.0)], SIZE3),
                     LEGEND_D)

        def doc(t, key):
            return panel_d(rd, min(t, arrive), now=t), (paused if key[0] == "search" else phase(rd, t))
    else:
        lay = Layout(CAPTION_E, union_box([panel_e(rd, 0.0), panel_e(rd, 4.5), panel_e(rd, T_END)], SIZE2), LEGEND_E)

        def doc(t, key):
            return panel_e(rd, t), (paused if key[0] == "search" else phase(rd, t))

    v = Encoder(os.path.join(SYNC_DIR, NAMES[name] + ".mp4"), lay.w, lay.h, stills)
    keys = sync_keys(rd)
    check = {round(2.0 * FPS) + 40, keys.index(("search", 5, 0.0)) + 5,
             next(i for i, k in enumerate(keys) if k[0] == "t" and k[1] > 5.0 and i > keys.index(("search", 5, 0.0))),
             len(keys) - 1}
    for i, key in enumerate(keys):
        t = t_w if key[0] == "search" else key[1]
        panel, (status, color) = doc(t, key)
        v.frame(lay.document(panel, status, color, clock=(t, key[0] == "search")))
        if i in check:
            v.still(f"f{i:04d}")
    v.close()


# ------------------------------------------------------------------ (f) the whole search
def tail(rd, t_cut: float):
    """
    Ⓐ's path from t_cut to the goal (the first point interpolated): the path traced back from the goal to t_cut
    """
    path, times = rd["path"], rd["times"]
    p = [at(path, times, t_cut)] + [q for q, t in zip(path, times) if t > t_cut]
    return dict(path=p, times=[t_cut] + [t for t in times if t > t_cut])


def panel_f(rd, n: int, turn: float = 0.0, trace: float = 0.0) -> str:
    """
    the first n expanded states at (x, y, t) in space-time, the last one ringed, the state of (b) marked once it is
    expanded; trace: the found path drawn back from the goal (0 to 1)
    """
    ex, H = rd["expanded"][:n], rd["H"]
    k_b = b_index(rd)
    s = Svg()
    P = Proj(VIEW[0] - 22 * turn, VIEW[1], VIEW[2], BOX3, CORNERS3)
    floor_3d(s, P)
    time_axis(s, P)
    prims = slabs(P, rd["bin_discs"], shade=set()) + b_line(P)  # every bin faint
    for i, j, t in ex:
        q = P(cx(i), cx(j), t)
        prims.append((P.depth(cx(i), cx(j), t), f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="3.4" '
                                                f'fill="{rgb(INK, 0.6)}"/>'))
    if trace > 0:
        arrive = rd["arrive"]
        prims += a_line_one_wait(P, rd, tail(rd, arrive * (1 - trace)))
    paint(s, prims)
    if n > k_b:  # the state of (b)
        i, j, t = rd["expanded"][k_b]
        q = P(cx(i), cx(j), t)
        s.add(f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="9" fill="{rgb(DARKGREEN)}" stroke="white" stroke-width="2.5"/>')
        s.text(q[0] - 14, q[1] - 12, "(b)", size=ax(18, st.LABEL_TEXT), color=DARKGREEN, anchor="end", weight="bold")
    if 0 < n and trace == 0:  # the state expanded now
        i, j, t = ex[-1]
        q = P(cx(i), cx(j), t)
        s.add(f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="11" fill="none" stroke="{rgb(AMBER)}" stroke-width="4"/>')
    return s.document(SIZE3)


def b_index(rd) -> int:
    """
    the place of the state of (b) (Ⓐ's first wait state) in the expansion order
    """
    w0 = rd["waits"][0]
    c = cell_of(w0["p"])
    return next(k for k, (i, j, t) in enumerate(rd["expanded"]) if (i, j) == c and abs(t - w0["start"]) < 1e-9)


LEGEND_F = [("dot", INK, "expanded state (cell, time)"), ("waitring", AMBER, "expanded now"),
            ("dot", DARKGREEN, "state of (b), 3.75 s"), ("slab", DISC_RED, "blocked by Ⓑ in a 1 s bin"),
            ("line", PURPLE, "Ⓑ over time (predicted)"), ("line", GREEN, "plan of Ⓐ"), ("line", AMBER, "Ⓐ waits")]
CAPTION_F = ("(f) The whole search", "(states in the order A* expands them)")


def video_f(rd, stills) -> None:
    ex, H = rd["expanded"], rd["H"]
    N, k_b, arrive = len(ex), b_index(rd), rd["arrive"]
    w0, w1 = wait_span(rd)
    box = union_box([panel_f(rd, N, u, 1.0) for u in (0.0, 0.5, 1.0)] + [panel_f(rd, 0)], SIZE3)
    lay = Layout(CAPTION_F, box, LEGEND_F, status_lines=2)
    v = Encoder(os.path.join(OUT_DIR, NAMES["f"] + ".mp4"), lay.w, lay.h, stills)

    def status(n: int) -> Tuple[str, tuple]:
        i, j, t = ex[n - 1]
        f = t + H[j, i] / SPEED
        head = f"expanded {n}/{N}:  t = {t:.2f} s,  f = {t:.2f} + {H[j, i] / SPEED:.2f} = {f:.2f} s"
        if n <= k_b + 1:
            return head + "\nstraight toward the goal: every step keeps f the same", DARKGREEN
        if n < N:
            return head, INK
        return head + "\nthe goal comes out of the queue: the earliest arrival", DARKGREEN

    i, j, _ = ex[0]
    v.hold(lay.document(panel_f(rd, 0), f"start: Ⓐ at 0 s, f = 0 + {H[j, i] / SPEED:.2f} = {H[j, i] / SPEED:.2f} s\n"
                        "A* takes the state with the smallest f = t + h out of its queue", INK), 2)
    for n in range(1, k_b + 1):  # straight on, slowly
        v.frame(lay.document(panel_f(rd, n), *status(n)), 4)
    v.hold(lay.document(panel_f(rd, k_b + 1), f"expanded {k_b + 1}/{N}: the state of (b), Ⓐ at {w0:.2f} s\n"
                        "its forward moves are blocked by Ⓑ", WAIT_TEXT), 3)
    n = k_b + 1
    while n < N:  # then faster: 1 state a frame, after 100 more 3 a frame
        n = min(N, n + (1 if n < k_b + 101 else 3))
        v.frame(lay.document(panel_f(rd, n), *status(n)))
    v.hold(lay.document(panel_f(rd, N), *status(N)), 2)
    trace = ("trace back from the goal: the path of Ⓐ\n"
             f"waits {w0:.2f}–{w1:.2f} s, arrives at {arrive:.2f} s", DARKGREEN)
    v.anim(2.5, lambda u: lay.document(panel_f(rd, N, trace=max(u, 1e-3)), *trace))
    v.hold(lay.document(panel_f(rd, N, trace=1.0), *trace), 2)
    v.anim(3, lambda u: lay.document(panel_f(rd, N, u, 1.0), *trace))
    v.anim(3, lambda u: lay.document(panel_f(rd, N, 1 - u, 1.0), *trace))
    v.hold(lay.document(panel_f(rd, N, trace=1.0), *trace), 2)
    v.close()


# ------------------------------------------------------------------ (g) the search, growing from the start state
def search_log(rd) -> List[dict]:
    """
    the A* of st.space_time on the final round's blocked bins, recorded: per expanded state its parent and what each
    of its 9 actions found: open (a new or earlier record), earlier (that cell and bin was reached earlier) or blocked
    (by Ⓑ in that bin, or a wall)
    """
    H, blocked = rd["H"], rd["blocked"]
    s0, g0 = cell_of(td.A_START), cell_of(td.A_GOAL)
    best = {(s0[0], s0[1], 0): 0.0}
    parent = {(s0[0], s0[1], 0): None}
    heap = [(H[s0[1], s0[0]] / SPEED, 0.0, s0[0], s0[1], 0)]
    log = []
    while heap:
        _, t, i, j, b = heapq.heappop(heap)
        k = (i, j, b)
        if best[k] < t:
            continue
        e = dict(i=i, j=j, t=t, f=t + H[j, i] / SPEED, parent=parent[k], succ=[])
        log.append(e)
        if (i, j) == g0:
            break
        acts = [(i + di, j + dj, t + c / SPEED, False) for di, dj, c in MOVES]
        if b < NUM_BINS:
            acts.append((i, j, (b + 1) * st.BIN, True))
        for a, c2, t2, wait in acts:
            if not (0 <= a < td.NX and 0 <= c2 < td.NY):
                continue
            b2 = min(int(math.floor(t2 / st.BIN)), NUM_BINS)
            if not td.FREE[c2, a] or (b2 < NUM_BINS and not blocked[b2][c2, a]):
                e["succ"].append((a, c2, t2, "blocked", wait))
                continue
            k2 = (a, c2, b2)
            if t2 < best.get(k2, math.inf) - 1e-9:
                best[k2] = t2
                parent[k2] = (i, j, t)
                heapq.heappush(heap, (t2 + H[c2, a] / SPEED, t2, a, c2, b2))
                e["succ"].append((a, c2, t2, "open", wait))
            else:
                e["succ"].append((a, c2, t2, "earlier", wait))
    return log


FULL = (0.0, W_MAP, 0.0, H_MAP, 0.0, float(NUM_BINS))  # region: x0, x1, y0, y1, t0, t1


def near(i: int, j: int, t: float) -> Tuple[float, ...]:
    """
    the close-up of (b) around a state: 2 cells each way, from just before t to just after the next bin starts
    """
    return (cx(i - 2) - RES / 2, cx(i + 2) + RES / 2, cx(j - 2) - RES / 2, cx(j + 2) + RES / 2, 0.0,
            math.floor(t) + 1.35)


def union(r, q) -> Tuple[float, ...]:
    return (min(r[0], q[0]), max(r[1], q[1]), min(r[2], q[2]), max(r[3], q[3]), min(r[4], q[4]), max(r[5], q[5]))


def square(r) -> Tuple[float, ...]:
    """
    r with its shorter side (x or y) grown to at least half the longer one, about its middle, inside the map
    """
    x0, x1, y0, y1, t0, t1 = r
    need = 0.5 * max(x1 - x0, y1 - y0)
    if x1 - x0 < need:
        m_ = (x0 + x1) / 2
        x0, x1 = max(0.0, m_ - need / 2), min(W_MAP, m_ + need / 2)
    if y1 - y0 < need:
        m_ = (y0 + y1) / 2
        y0, y1 = max(0.0, m_ - need / 2), min(H_MAP, m_ + need / 2)
    return x0, x1, y0, y1, t0, t1


def zoom_of(r) -> float:
    """
    0 at the close-up of one state, 1 at the whole space-time
    """
    w0, w = 5 * RES, max(r[1] - r[0], r[3] - r[2])
    return min(1.0, max(0.0, (w - w0) / (W_MAP - w0)))


def inside(r, x, y, t, tol: float = 1e-6) -> bool:
    return r[0] - tol <= x <= r[1] + tol and r[2] - tol <= y <= r[3] + tol and r[4] - tol <= t <= r[5] + tol


def panel_g(rd, log, n: int, r, trace: float = 0.0, show_acts: bool = True) -> str:
    """
    space-time cut to region r (the camera): the floor, the bins (faint planes while close), Ⓑ's blocked cells, the
    search tree of the first n expanded states, the actions of the n-th; trace: the found path, drawn back from the goal
    """
    z = zoom_of(r)
    x0, x1, y0, y1, t0, t1 = r
    P = Proj(-25 + (VIEW[0] + 25) * z, 30 + (VIEW[1] - 30) * z, SPEED + (VIEW[2] - SPEED) * z, BOX3,
             [(x, y, t) for x in (x0, x1) for y in (y0, y1) for t in (t0, t1)])
    s = Svg()
    floor = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    s.add(f'<polygon points="{pts(P(x, y, t0) for x, y in floor)}" fill="white" stroke="{rgb(td.BLACK)}" '
          f'stroke-width="2"/>')
    for bx0, by0, bx1, by1 in td.BLOCKS:  # the walls, cut to the region
        poly = clip_box(rounded_rect(bx0 - 1.0, by0 - 1.0, bx1 + 1.0, by1 + 1.0, 1.0), x0, y0, x1, y1)
        if len(poly) > 2:
            s.add(f'<polygon points="{pts(P(x, y, t0) for x, y in poly)}" fill="{rgb(td.LIGHTGREY)}"/>')
    for bx0, by0, bx1, by1 in td.BLOCKS:
        poly = clip_box([(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], x0, y0, x1, y1)
        if len(poly) > 2:
            s.add(f'<polygon points="{pts(P(x, y, t0) for x, y in poly)}" fill="{rgb(td.BLACK)}"/>')
    grid = 0.35 * min(1.0, max(0.0, (6.0 - (x1 - x0)) / 4.0))  # the cells, while close
    if grid > 0.01:
        k0, k1 = math.ceil(x0 / RES - 1e-9), math.floor(x1 / RES + 1e-9)
        for k in range(k0, k1 + 1):
            a, b = P(k * RES, y0, t0), P(k * RES, y1, t0)
            s.add(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{rgb(INK, grid)}"/>')
        k0, k1 = math.ceil(y0 / RES - 1e-9), math.floor(y1 / RES + 1e-9)
        for k in range(k0, k1 + 1):
            a, b = P(x0, k * RES, t0), P(x1, k * RES, t0)
            s.add(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{rgb(INK, grid)}"/>')
    for c, col, rad, w in ((td.A_START_C, GREEN, 0.88, 6), (td.B_START_C, PURPLE, 0.88, 6), (A_GOAL_C, GREEN, 0.5, 2),
                           (B_GOAL_C, PURPLE, 0.5, 2)):
        ring = [(c[0] + rad * math.cos(a), c[1] + rad * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 64)]
        for qa, qb in zip(ring[:-1], ring[1:]):  # the arcs inside the region (not cut into a polygon)
            if inside(r, *qa, t0) and inside(r, *qb, t0):
                a2, b2 = P(*qa, t0), P(*qb, t0)
                s.add(f'<line x1="{a2[0]:.1f}" y1="{a2[1]:.1f}" x2="{b2[0]:.1f}" y2="{b2[1]:.1f}" stroke="{rgb(col)}" '
                      f'stroke-width="{w}" stroke-linecap="round"/>')
    # the time axis at the region's corner (x0, y0)
    a, b = P(x0, y0, t0), P(x0, y0, t1)
    s.add(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{rgb(INK)}" stroke-width="2"/>')
    every = 1 if t1 - t0 <= 6 else 2 if t1 - t0 <= 10 else 5
    for t in range(math.ceil(t0), math.floor(t1) + 1):
        q = P(x0, y0, t)
        w = 9 if t % every == 0 else 5
        s.add(f'<line x1="{q[0] - w:.1f}" y1="{q[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" stroke="{rgb(INK)}" '
              f'stroke-width="2"/>')
        if t % every == 0:
            s.text(q[0] - 14, q[1] + 6 * st.AXIS_TEXT, f"{t} s", size=ax(17), color=INK, anchor="end", halo=False)
    s.text(b[0], b[1] - 14 * st.AXIS_TEXT, "time", size=ax(19), color=INK, anchor="middle", weight="bold", halo=False)
    prims = []
    planes = 0.5 * (1 - min(1.0, z * 3))  # the bin planes, while close
    for bb in range(math.ceil(t0 + 1e-9), math.floor(t1) + 1):
        if planes > 0.02 and bb > t0:
            prims.append((P.depth((x0 + x1) / 2, (y0 + y1) / 2, bb) + 50,
                          f'<polygon points="{pts(P(x, y, bb) for x, y in floor)}" fill="{rgb(INK, 0.04 * planes)}" '
                          f'stroke="{rgb(INK, planes)}" stroke-width="1.5" stroke-dasharray="6 5"/>'))
    for bb, lst in enumerate(rd["bin_discs"]):  # Ⓑ's blocked cells, cut to the region
        lo, hi = max(bb, t0), min(bb + 1, t1)
        if not lst or hi <= lo:
            continue
        ys = [d["c"][1] for d in lst]
        poly = clip_box(capsule((lst[0]["c"][0], min(ys)), (lst[0]["c"][0], max(ys)), DISC_RADIUS + INFL), x0, y0, x1, y1)
        if len(poly) < 3:
            continue
        a3, b3 = [P(px, py, lo) for px, py in poly], [P(px, py, hi) for px, py in poly]
        cyy = sum(p[1] for p in poly) / len(poly)
        cxx = sum(p[0] for p in poly) / len(poly)
        prims.append((P.depth(cxx, cyy, (lo + hi) / 2),
                      f'<polygon points="{pts(hull(a3 + b3))}" fill="{rgb(DISC_RED, 0.12)}" stroke="{rgb(DISC_RED, 0.35)}" '
                      f'stroke-width="1"/><polygon points="{pts(b3)}" fill="none" stroke="{rgb(DISC_RED, 0.5)}" '
                      f'stroke-width="1.2" stroke-dasharray="5 4"/>'))
    tb = np.arange(0, NUM_BINS + 1e-9, 0.1)  # Ⓑ over time
    for ta, tc in zip(tb[:-1], tb[1:]):
        pa, pc = pred_b(ta), pred_b(tc)
        if inside(r, *pa, ta) and inside(r, *pc, tc):
            qa, qc = P(*pa, ta), P(*pc, tc)
            prims.append((P.depth(*pa, ta) - 0.01, f'<line x1="{qa[0]:.1f}" y1="{qa[1]:.1f}" x2="{qc[0]:.1f}" '
                                                   f'y2="{qc[1]:.1f}" stroke="{rgb(PURPLE)}" stroke-width="3"/>'))
    small = 2.4 + 2.6 * (1 - z)  # node size: larger while close
    fade = 1.0 - 0.7 * trace  # the tree fades while the path is traced
    for e in log[:n]:  # the search tree: each expanded state and the edge from its parent
        p = (cx(e["i"]), cx(e["j"]))
        if not inside(r, *p, e["t"]):
            continue
        q = P(*p, e["t"])
        if e["parent"] is not None:
            pi, pj, pt = e["parent"]
            pp = P(cx(pi), cx(pj), pt)
            col = AMBER if (pi, pj) == (e["i"], e["j"]) else GREEN
            prims.append((P.depth(*p, e["t"]) + 0.001, f'<line x1="{pp[0]:.1f}" y1="{pp[1]:.1f}" x2="{q[0]:.1f}" '
                                                     f'y2="{q[1]:.1f}" stroke="{rgb(col, 0.75 * fade)}" stroke-width="{1.5 + 1.5 * (1 - z):.1f}"/>'))
        prims.append((P.depth(*p, e["t"]), f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="{small:.1f}" '
                                           f'fill="{rgb(INK, 0.7 * fade)}"/>'))
    if trace > 0:
        prims += a_line_one_wait(P, rd, tail(rd, rd["arrive"] * (1 - trace)))
    paint(s, prims)
    k_b = b_index(rd)
    if n > k_b:  # the state of (b)
        e = log[k_b]
        q = P(cx(e["i"]), cx(e["j"]), e["t"])
        s.add(f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="9" fill="{rgb(DARKGREEN)}" stroke="white" stroke-width="2.5"/>')
        s.text(q[0] - 14, q[1] - 12, "(b)", size=ax(18, st.LABEL_TEXT), color=DARKGREEN, anchor="end", weight="bold")
    if n > 0 and show_acts and trace == 0:  # the state expanded now and what its actions found
        e = log[n - 1]
        here = P(cx(e["i"]), cx(e["j"]), e["t"])
        lw = 1.5 + 1.5 * (1 - z)
        for a, c2, t2, kind, wait in e["succ"]:
            q = P(cx(a), cx(c2), t2)
            if wait:
                col, dash = (AMBER, "") if kind == "open" else ((150, 150, 160), ' stroke-dasharray="4 3"')
            else:
                col, dash = {"open": (GREEN, ""), "earlier": ((150, 150, 160), ' stroke-dasharray="4 3"'),
                             "blocked": (DISC_RED, ' stroke-dasharray="6 4"')}[kind]
            s.add(f'<line x1="{here[0]:.1f}" y1="{here[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" stroke="{rgb(col)}" '
                  f'stroke-width="{lw + (2 if wait and kind == "open" else 1):.1f}"{dash}/>')
            e7 = 3 + 4 * (1 - z)
            if kind == "blocked":
                s.add(f'<path d="M{q[0] - e7:.1f},{q[1] - e7:.1f}L{q[0] + e7:.1f},{q[1] + e7:.1f}M{q[0] - e7:.1f},'
                      f'{q[1] + e7:.1f}L{q[0] + e7:.1f},{q[1] - e7:.1f}" stroke="{rgb(DISC_RED)}" stroke-width="3"/>')
            else:
                s.add(f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="{e7 - 1:.1f}" fill="{rgb(col) if kind == "open" else "white"}" '
                      f'stroke="{rgb(col) if kind != "open" else "white"}" stroke-width="1.5"/>')
        s.add(f'<circle cx="{here[0]:.1f}" cy="{here[1]:.1f}" r="{8 + 4 * (1 - z):.1f}" fill="none" stroke="{rgb(AMBER)}" '
              f'stroke-width="4"/>')
    return s.document(SIZE3)


LEGEND_G = [("dot", INK, "expanded state"), ("waitring", AMBER, "expanded now"), ("move", GREEN, "move, open"),
            ("line", AMBER, "wait"), ("xmove", DISC_RED, "non-movable cell"), ("earlier", (150, 150, 160), "reached earlier"),
            ("dot", DARKGREEN, "state of (b)"), ("slab", DISC_RED, "blocked by Ⓑ in a 1 s bin"),
            ("line", PURPLE, "Ⓑ over time (predicted)")]
CAPTION_G = ("(g) Search, growing", "(from the start state: move or wait, state after state)")


def video_g(rd, stills) -> None:
    log = search_log(rd)
    assert [(e["i"], e["j"], e["t"]) for e in log] == [tuple(x) for x in rd["expanded"]], "not the search of st"
    N, k_b, arrive = len(log), b_index(rd), rd["arrive"]
    w0, w1 = wait_span(rd)
    # the frames: (n expanded, phase), phase: search / full (zoom out to the whole space-time) / trace (u)
    plan: List[tuple] = [(0, "search", 0.0)] * round(1.5 * FPS)
    for n in range(1, N + 1):
        if n <= 4:
            k = round(1.4 * FPS)
        elif n <= k_b:
            k = round(0.3 * FPS)
        elif n == k_b + 1:
            k = round(3.0 * FPS)
        elif n <= 150:
            k = 1
        else:
            k = 1 if n % 2 == 0 or n == N else 0
        plan += [(n, "search", 0.0)] * k
    plan += [(N, "search", 0.0)] * round(1.5 * FPS)
    plan += [(N, "full", 0.0)] * round(2.0 * FPS)
    nt = round(2.5 * FPS)
    plan += [(N, "trace", (k + 1) / nt) for k in range(nt)]
    plan += [(N, "trace", 1.0)] * round(2.5 * FPS)

    def target(n: int, phase: str, prev):
        if phase != "search":
            return FULL
        e = log[max(n - 1, 0)]
        r = union(prev, near(e["i"], e["j"], e["t"]))
        for a, c2, t2, _, _ in (e["succ"] if n > 0 else []):  # the actions of the state expanded now
            r = union(r, (cx(a) - RES / 2, cx(a) + RES / 2, cx(c2) - RES / 2, cx(c2) + RES / 2, 0.0, t2 + 0.1))
        return square(r)

    def status(n: int, phase: str) -> Tuple[str, tuple]:
        if phase == "trace":
            return (f"trace back from the goal: the path of Ⓐ\nwaits {w0:.2f}–{w1:.2f} s, arrives at {arrive:.2f} s",
                    DARKGREEN)
        if n == 0:
            e = log[0]
            return (f"start: Ⓐ at 0 s, f = 0 + {e['f']:.2f} = {e['f']:.2f} s\n"
                    "A* takes the state with the smallest f = t + h out of its queue", INK)
        e = log[n - 1]
        head = f"expanded {n}/{N}:  t = {e['t']:.2f} s,  f = {e['f']:.2f} s"
        if n == k_b + 1:
            return head + "\nthe state of (b): its forward moves are blocked by Ⓑ", WAIT_TEXT
        if n <= k_b:
            return head + "\nstraight toward the goal: every step keeps f the same", DARKGREEN
        if n == N:
            return head + "\nthe goal comes out of the queue: the earliest arrival", DARKGREEN
        return head, INK

    # the crop: the panel's box at the start, the end and a middle frame
    cams, cam, tgt = [], None, None
    for n, phase, u in plan:
        tgt = target(n, phase, tgt if tgt is not None else near(log[0]["i"], log[0]["j"], 0.0))
        cam = tgt if cam is None else tuple(c + (q - c) * 0.12 for c, q in zip(cam, tgt))
        cams.append(cam)
    probe = [0, len(plan) // 3, len(plan) // 2, len(plan) - 1]
    box = union_box([panel_g(rd, log, plan[k][0], cams[k], plan[k][2] if plan[k][1] == "trace" else 0.0)
                     for k in probe], SIZE3)
    lay = Layout(CAPTION_G, box, LEGEND_G, status_lines=2)
    v = Encoder(os.path.join(OUT_DIR, NAMES["g"] + ".mp4"), lay.w, lay.h, stills)
    marks = {round(1.5 * FPS) + 2, next(k for k, p in enumerate(plan) if p[0] == k_b + 1) + 30,
             next(k for k, p in enumerate(plan) if p[0] == 200), next(k for k, p in enumerate(plan) if p[1] == "full") - 1,
             len(plan) - 1}
    for k, ((n, phase, u), cam) in enumerate(zip(plan, cams)):
        v.frame(lay.document(panel_g(rd, log, n, cam, u if phase == "trace" else 0.0, phase == "search"),
                             *status(n, phase)))
        if k in marks:
            v.still(f"f{k:04d}")
    v.close()


VIDEOS = {"a": video_a, "b": video_b, "c": video_c, "d": video_d, "e": video_e, "f": video_f, "g": video_g}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=sorted(VIDEOS), default=sorted(VIDEOS))
    parser.add_argument("--sync", action="store_true", help="the five videos on one clock, in video_version/sync/")
    parser.add_argument("--stills", default=None, help="a directory for a few PNG checks")
    args = parser.parse_args()
    rd = st.space_time()[-1]
    st.ONE_WAIT = True  # Ⓐ's two waits as one amber line
    with g.without_text_blocks():  # the grid's look: no headers or legends in the panels, its text sizes
        for name in args.only:
            if args.sync and name in ("f", "g"):
                print(f"({name}) has no synced version (it is the search, not the clock)")
            elif args.sync:
                sync_video(name, rd, args.stills)
            else:
                VIDEOS[name](rd, args.stills)


if __name__ == "__main__":
    main()
