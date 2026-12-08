"""
    Explanation video of the bid (merit_token.compute_bid, length bid) and the token, from the runs of the mutual-wait
    videos (4 robots, seed 6, ST-A* without the judge, tracker timing; make_mutual_wait_video.py), drawn as they are:

        cost = remaining path length + 100 if the path is blocked now + 50 if it conflicts with a shared plan
        bid  = cost_current - cost_new   (0 below 0.5 m)

    - four cases: (1) conflict, robot 0 at 1 s; (2) blocked, robot 2 at 9 s; (3) only shorter, robot 3 at 4 s, all
      of run (a); (4) robot 0 at 14 s in (b) (no conflict penalty: bid 0) and in (c) (penalty 50 again: replan)
    - the token over the cycles 6-9 s of run (a): the holder replans if its bid is > 0, the highest bid of the others
      gets the token of the next cycle

    Input: the runs in plots/mutual_wait/data and what each bid looked at (record_bid_details.py) in plots/bid/data.

    python3 -m experiments.explanation.make_bid_explained_video [--stills DIR]
    -> ../plots/bid/video/bid_explained.mp4, and each of the scenes 1-5 as a video of its own: bid_1_conflict.mp4,
       bid_2_blocked.mp4, bid_3_shorter.mp4, bid_4_penalty.mp4, bid_5_token.mp4 (--only full / split)
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.explanation import make_mutual_wait_video as mw
from experiments.explanation import make_planner_videos as mv
from experiments.explanation import plot_mutual_wait as pm
from experiments.explanation.plot_mutual_wait import INK, MUTED, S, rgb, text

W, H, FPS = 1920, 1080, 20
OUT = os.path.join(pm.OUT_DIR, "..", "bid", "video", "bid_explained.mp4")
DATA = os.path.join(pm.OUT_DIR, "..", "bid", "data")
MAP_X, MAP_Y = 40, 170  # the map, 25 m at S = 34 px/m: 850 px
PANEL_X = 960  # the right panel
K = 5.0  # px per m of the cost bars
LEN_C, BLOCK_C, CONF_C, NEW_C = (125, 130, 145), (205, 55, 55), (225, 145, 20), (35, 95, 200)
RUNS = {"a": "seed6_conflict50", "b": "seed6_conflict0", "c": "seed6_conflict0to50_at13"}


# ------------------------------------------------------------------ data
def load():
    runs, bids = {}, {}
    for key, name in RUNS.items():
        with open(os.path.join(pm.OUT_DIR, "data", name + ".json")) as f:
            runs[key] = json.load(f)
        with open(os.path.join(DATA, name + "_bids.json")) as f:
            bids[key] = {(b["robot"], b["cycle"]): b for b in json.load(f)["bids"]}
    with open(pm.MAP_PKL, "rb") as f:
        polygons = [np.asarray(p) for p in pickle.load(f)]
    return runs, bids, polygons


def parts_of(rec) -> Tuple[float, float, float]:
    """
    (length, blocked penalty, conflict penalty) of cost_current
    """
    block = 100.0 if rec["is_blocked"] else 0.0
    conf = rec["penalty"] if rec["is_conflict"] else 0.0
    return rec["cost_current"] - block - conf, block, conf


def new_parts(rec) -> Tuple[float, float]:
    conf = rec["penalty"] if rec["new_conflict"] else 0.0
    return rec["cost_new"] - conf, conf


# ------------------------------------------------------------------ drawing
def svg(parts: List[str]) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            f'<rect width="100%" height="100%" fill="white"/>\n' + "\n".join(parts) + "\n</svg>\n")


def head(parts: List[str], title: str, sub: str = "", t: Optional[float] = None) -> None:
    text(parts, MAP_X, 62, title, size=42, color=INK, weight="bold")
    if sub:
        text(parts, MAP_X, 112, sub, size=30, color=INK)
    if t is not None:
        text(parts, MAP_X + 850, 152, f"t = {t:.1f} s", size=30, color=INK, anchor="end", weight="bold")


def map_at(parts: List[str], run, polygons, t: float, dim: bool = False, token: Optional[int] = None,
           marks: bool = True) -> pm.Panel:
    k = min(int(round(t / run["dt"])), run["steps"] - 1)
    mw.draw_run(parts, MAP_X, MAP_Y, run, polygons, k, marks)
    pn = pm.Panel(parts, MAP_X, MAP_Y)
    if token is not None:  # the token holder: a black ring
        p = run["positions"][token][min(k, len(run["positions"][token]) - 1)]
        pn.circle(p, pm.pv.ROBOT_RADIUS * S + 12, stroke=rgb(INK), width=5)
        x, y = pn.P(p)
        text(parts, x, y + pm.pv.ROBOT_RADIUS * S + 44, "token", size=26, color=INK, anchor="middle", weight="bold",
             halo=True)
    if dim:
        parts.append(f'<rect x="{MAP_X}" y="{MAP_Y}" width="{850}" height="{850}" fill="white" fill-opacity="0.62"/>')
    return pn


def robot_on_top(pn: pm.Panel, run, r: int, t: float) -> None:
    k = min(int(round(t / run["dt"])), len(run["positions"][r]) - 1)
    traj = np.asarray(run["positions"][r][:k + 1])
    pm.draw_robot(pn, traj[-1], pm.heading(traj), pm.robot_colors(r)[0], str(r))


def path_dots(pn: pm.Panel, path, color, u: float = 1.0, r: float = 3.6, every: int = 2) -> None:
    path = np.asarray(path)
    n = int(round(u * len(path)))
    for q in path[:n:every]:
        pn.circle(q, r, fill=rgb(color))


def path_line(pn: pm.Panel, path, color, u: float = 1.0, width: float = 5.0, dash: str = "") -> None:
    path = np.asarray(path)
    n = max(2, int(round(u * len(path))))
    pts = " ".join(f"{pn.P(q)[0]:.1f},{pn.P(q)[1]:.1f}" for q in path[:n])
    d = f' stroke-dasharray="{dash}"' if dash else ""
    pn.add(f'<polyline points="{pts}" fill="none" stroke="{rgb(color)}" stroke-width="{width}" '
           f'stroke-linecap="round" stroke-linejoin="round"{d}/>')


def label(parts, pn: pm.Panel, p, s: str, dx=0.0, dy=-40.0, color=INK, size=26, anchor="middle") -> None:
    x, y = pn.P(p)
    text(parts, x + dx, y + dy, s, size=size, color=color, anchor=anchor, weight="bold", halo=True)


def bar(parts, x, y, segs: Sequence[Tuple[float, tuple, str]], height=58) -> float:
    """
    segments (meters, color, label inside) from x; returns the end x
    """
    for m, c, lab in segs:
        if m <= 0:
            continue
        w = m * K
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{height}" fill="{rgb(c)}"/>')
        if lab and w > bold_width(lab, 27) + 20:
            text(parts, x + w / 2, y + height / 2 + 10, lab, size=27, color=(255, 255, 255), anchor="middle",
                 weight="bold")
        elif lab:  # too narrow: under the bar
            text(parts, x, y + height + 30, lab, size=24, color=INK)
        x += w
    return x


def cost_panel(parts, rec, x0: float, y0: float, u_cur: float, u_pen: float, u_new: float, show_bid: bool,
               title: Optional[str] = None) -> None:
    """
    the two bars of a bid and the bid; u_*: how far each part has grown (0..1)
    """
    length, block, conf = parts_of(rec)
    nlen, nconf = new_parts(rec)
    y = y0
    if title:
        text(parts, x0, y, title, size=32, color=INK, weight="bold")
        y += 22
    text(parts, x0, y + 30, "current path", size=28, color=INK, weight="bold")
    segs = [(length * u_cur, LEN_C, f"length {length:.1f}")]
    if u_pen > 0:
        segs += [(block * u_pen, BLOCK_C, "+100 blocked"), (conf * u_pen, CONF_C, f"+{conf:.0f} conflict")]
    end = bar(parts, x0, y + 44, segs)
    if u_cur >= 1 and (u_pen >= 1 or (block == 0 and conf == 0)):
        text(parts, end + 14, y + 84, f"{rec['cost_current']:.2f} m", size=30, color=INK, weight="bold")
    if u_new > 0:
        text(parts, x0, y + 170, "new path (from p̂)", size=28, color=INK, weight="bold")
        segs = [(nlen * u_new, NEW_C, f"length {nlen:.1f}")]
        if nconf:
            segs.append((nconf * u_new, CONF_C, f"+{nconf:.0f}"))
        end = bar(parts, x0, y + 184, segs)
        if u_new >= 1:
            text(parts, end + 14, y + 224, f"{rec['cost_new']:.2f} m", size=30, color=INK, weight="bold")
    if show_bid:
        raw = rec["cost_current"] - rec["cost_new"]
        xa, xb = x0 + rec["cost_new"] * K, x0 + rec["cost_current"] * K
        yy = y + 300
        if xb - xa > 4:
            parts.append(f'<line x1="{xa:.1f}" y1="{yy:.1f}" x2="{xb:.1f}" y2="{yy:.1f}" stroke="{rgb(INK)}" '
                         f'stroke-width="4"/>')
            for xx in (xa, xb):
                parts.append(f'<line x1="{xx:.1f}" y1="{yy - 14:.1f}" x2="{xx:.1f}" y2="{yy + 14:.1f}" '
                             f'stroke="{rgb(INK)}" stroke-width="4"/>')
        s = f"bid = {rec['cost_current']:.2f} − {rec['cost_new']:.2f} = {raw:.2f} m"
        if rec["bid"] == 0.0:
            s += "  < 0.5  →  bid 0"
        text(parts, x0, yy + 56, s, size=32, color=INK, weight="bold")


def lines(parts, x, y, rows: Sequence[str], size=29, gap=42, color=INK, weight="normal") -> None:
    for j, s in enumerate(rows):
        text(parts, x, y + gap * j, s, size=size, color=color, weight=weight)


# ------------------------------------------------------------------ video
class Writer:
    def __init__(self, path: str, stills: Optional[str]) -> None:
        mv.W, mv.H = W, H
        self.raster = mv.Raster()
        ffmpeg = shutil.which("ffmpeg") or os.path.join(sys.prefix, "bin", "ffmpeg")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path, self.stills, self.frames, self.scene = path, stills, 0, 0
        self.proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                      f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                      "-crf", "18", path], stdin=subprocess.PIPE)
        self.last = None

    def frame(self, parts: List[str], n: int = 1) -> None:
        self.last_parts = parts
        img = self.raster(svg(parts))
        for _ in range(n):
            self.proc.stdin.write(img.tobytes())
        self.frames += n
        self.last = img

    def hold(self, parts: List[str], seconds: float) -> None:
        self.frame(parts, max(1, round(seconds * FPS)))
        self.still()

    def anim(self, seconds: float, draw: Callable[[float], List[str]]) -> None:
        n = max(2, round(seconds * FPS))
        for k in range(n):
            self.frame(draw(k / (n - 1)))
        self.still()

    def still(self) -> None:
        if self.stills and self.last is not None:
            from PIL import Image
            os.makedirs(self.stills, exist_ok=True)
            Image.fromarray(self.last).save(os.path.join(self.stills, f"bid_{self.scene:02d}.png"))
            self.scene += 1

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        print(f"Saved {os.path.normpath(self.path)}: {self.frames / FPS:.1f} s, {self.frames} frames")


def bold_width(s: str, size: float) -> float:
    try:
        from PIL import ImageFont
        return ImageFont.truetype("/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf", int(size)).getlength(s)
    except (OSError, ImportError):
        return 0.6 * size * len(s)


def ease(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def intro(v: Writer) -> None:
    def draw(u: float) -> List[str]:
        p: List[str] = []
        text(p, W / 2, 200, "How a robot bids for the token", size=56, color=INK, anchor="middle", weight="bold")
        rows = [("Every 1 s (one cycle), every robot computes", 0.0),
                ("cost = remaining path length  + 100 if blocked  + 50 if in conflict", 0.15),
                ("bid = cost_current − cost_new      (0 if below 0.5 m)", 0.3),
                ("Only the token holder replans, and only if its bid > 0.", 0.45),
                ("The highest bid of the others gets the token of the next cycle.", 0.6)]
        for j, (s, at) in enumerate(rows):
            if u >= at:
                bold = j in (1, 2)
                text(p, W / 2, 340 + 110 * j, s, size=40 if bold else 34, color=INK, anchor="middle",
                     weight="bold" if bold else "normal")
        text(p, W / 2, 960, "4 robots, seed 6 · ST-A* global planner · DWA local planner", size=28, color=MUTED,
             anchor="middle")
        return p

    v.anim(3.0, draw)
    v.hold(draw(1.0), 5.0)


def case_scene(v: Writer, runs, bids, polygons, key: str, robot: int, cycle: int, title: str, sub: str,
               notes: Sequence[str], other: Optional[int] = None, play: float = 2.0) -> None:
    run, rec = runs[key], bids[key][(robot, cycle)]
    t = float(cycle)
    color = pm.robot_colors(robot)[0]
    rem = np.asarray(rec["remaining"])
    newp = None if rec["new_path"] is None else np.asarray(rec["new_path"])
    conflict = rec["conflict"]
    involved = {robot} | ({conflict["other"]} if conflict else set()) | ({other} if other is not None else set())

    def base(stage: Dict[str, float]) -> List[str]:
        p: List[str] = []
        head(p, title, sub, t)
        pn = map_at(p, run, polygons, t, dim=True, marks=False)
        for r in sorted(involved):
            robot_on_top(pn, run, r, t)
        path_dots(pn, rem, color, stage.get("cur", 0.0), r=4.2)
        if stage.get("pen", 0.0) > 0 and rec["is_blocked"]:
            for j in rec["blocked_points"][::2]:
                pn.circle(rem[j], 6.5, fill=rgb(BLOCK_C))
            mid = rem[rec["blocked_points"][len(rec["blocked_points"]) // 2]]
            label(p, pn, mid, "blocked", dx=-40, dy=10, color=BLOCK_C, size=30, anchor="end")
        if stage.get("pen", 0.0) > 0 and conflict:
            conflict_marks(p, pn, conflict, robot)
        if stage.get("new", 0.0) > 0 and newp is not None:
            path_line(pn, newp, NEW_C, stage["new"], width=5, dash="12 8")
            pn.circle(rec["start"], 9, fill="white", stroke=rgb(NEW_C), width=4)
        cost_panel(p, rec, PANEL_X, 200, stage.get("cur", 0.0), stage.get("pen", 0.0), stage.get("new", 0.0),
                   stage.get("bid", 0.0) > 0)
        if stage.get("cur", 0.0) > 0:
            lines(p, PANEL_X, 680, notes[: 1 + int(stage.get("pen", 0) > 0) + int(stage.get("new", 0) > 0)])
        if stage.get("bid", 0.0) > 0:
            holder = rec["holder"]
            if holder == robot:
                s = (f"Robot {robot} holds the token and its bid > 0  →  it replans" if rec["replan"] else
                     f"Robot {robot} holds the token, but its bid is 0  →  no replan")
            else:
                s = f"Robot {holder} holds the token  →  robot {robot} does not replan now"
            box(p, PANEL_X, 930, s)
        return p

    v.hold(base({}), 1.5)
    v.anim(2.0, lambda u: base({"cur": ease(u)}))
    v.hold(base({"cur": 1}), 1.0)
    if rec["is_blocked"] or rec["is_conflict"]:
        v.anim(1.5, lambda u: base({"cur": 1, "pen": ease(u)}))
        v.hold(base({"cur": 1, "pen": 1}), 2.5)
    v.anim(2.0, lambda u: base({"cur": 1, "pen": 1, "new": ease(u)}))
    v.hold(base({"cur": 1, "pen": 1, "new": 1}), 1.5)
    v.hold(base({"cur": 1, "pen": 1, "new": 1, "bid": 1}), 3.5)
    if play > 0:  # the run goes on: the replan ring, the new plan
        def go(u: float) -> List[str]:
            p: List[str] = []
            tt = t + u * play
            head(p, title, sub, tt)
            map_at(p, run, polygons, tt)
            cost_panel(p, rec, PANEL_X, 200, 1, 1, 1, True)
            lines(p, PANEL_X, 680, notes)
            return p

        v.anim(play, go)
        v.hold(go(1.0), 1.0)


def conflict_marks(p: List[str], pn: pm.Panel, conflict: dict, robot: int) -> None:
    """
    where this robot and the other one are predicted at the conflict: dashed rings, a line, the times beside them
    """
    a, b = np.asarray(conflict["own_pt"]), np.asarray(conflict["other_pt"])
    color, oc = pm.robot_colors(robot)[0], pm.robot_colors(conflict["other"])[0]
    R = pm.pv.ROBOT_RADIUS * S
    pn.circle(a, R, fill=rgb(color, 0.15), stroke=rgb(color), width=4, dash="10 6")
    pn.circle(b, R, fill=rgb(oc, 0.15), stroke=rgb(oc), width=4, dash="10 6")
    (xa, ya), (xb, yb) = pn.P(a), pn.P(b)
    p.append(f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" stroke="{rgb(CONF_C)}" stroke-width="5"/>')
    for (x, y), (xo, _), r, c, tt in (((xa, ya), (xb, yb), robot, color, conflict["time"]),
                                      ((xb, yb), (xa, ya), conflict["other"], oc, conflict["other_time"])):
        right = x >= xo
        text(p, x + (R + 10 if right else -R - 10), y + 9, f"{r} at {tt:.1f} s", size=26, color=c,
             anchor="start" if right else "end", weight="bold", halo=True)


def conflict_note(conflict: dict, robot: int) -> str:
    return (f"Robots {robot} and {conflict['other']} at {conflict['time']:.1f} / {conflict['other_time']:.1f} s: "
            f"{conflict['dist']:.2f} m apart < 2.3 m  →  +50")


def box(parts, x, y, s: str, size=30) -> None:
    w = bold_width(s, size) + 44
    parts.append(f'<rect x="{x:.1f}" y="{y - size - 14:.1f}" width="{w:.1f}" height="{size + 34:.1f}" rx="10" '
                 f'fill="{rgb(INK)}"/>')
    text(parts, x + 22, y + 2, s, size=size, color=(255, 255, 255), weight="bold")


def compare_scene(v: Writer, runs, bids, polygons) -> None:
    """
    (4): robot 0 at 14 s, the same place and the same conflict with robot 2 in (b) and (c); only the penalty differs
    """
    rb, rc = bids["b"][(0, 14)], bids["c"][(0, 14)]
    run, t = runs["c"], 14.0
    title = "④ The same situation, with and without the conflict penalty"
    sub = "Robot 0 at 14 s: robots 0 and 2 wait for each other. New path: the same route, timed again from now"
    conflict = rc["conflict"]
    color, oc = pm.robot_colors(0)[0], pm.robot_colors(2)[0]

    def draw(stage: Dict[str, float]) -> List[str]:
        p: List[str] = []
        head(p, title, sub, t)
        pn = map_at(p, run, polygons, t, dim=True, marks=False)
        for r in (0, 2):
            robot_on_top(pn, run, r, t)
        path_dots(pn, rc["remaining"], color, 1.0, r=4.2)
        conflict_marks(p, pn, conflict, 0)
        if stage.get("new", 0) > 0:
            path_line(pn, rc["new_path"], NEW_C, 1.0, width=5, dash="12 8")
        cost_panel(p, rb, PANEL_X, 160, 1, 1, stage.get("new", 0), stage.get("bid", 0) > 0,
                   title="(b) blocked only: conflict penalty 0")
        p.append(f'<line x1="{PANEL_X}" y1="556" x2="{W - 40}" y2="556" stroke="{rgb((200, 204, 214))}" stroke-width="2"/>')
        if stage.get("c", 0) > 0:
            cost_panel(p, rc, PANEL_X, 596, 1, stage.get("c", 0), stage.get("new", 0), stage.get("bid", 0) > 0,
                       title="(c) conflict + blocked from 13 s: penalty 50")
        if stage.get("bid", 0) > 0:
            box(p, PANEL_X, 1052, "(b) bid 0: no replan, waits to 50 s   ·   (c) replan", size=28)
        return p

    v.hold(draw({}), 3.5)
    v.anim(1.5, lambda u: draw({"c": ease(u)}))
    v.hold(draw({"c": 1}), 2.0)
    v.anim(1.5, lambda u: draw({"c": 1, "new": ease(u)}))
    v.hold(draw({"c": 1, "new": 1, "bid": 1}), 5.0)

    def go(u: float) -> List[str]:
        p: List[str] = []
        tt = t + 3.0 * u
        head(p, title, "(c): robot 0 replans at 14 s, robot 2 at 15 s, and both move on", tt)
        map_at(p, run, polygons, tt)
        p.append(f'<line x1="{PANEL_X}" y1="556" x2="{W - 40}" y2="556" stroke="{rgb((200, 204, 214))}" stroke-width="2"/>')
        cost_panel(p, rc, PANEL_X, 596, 1, 1, 1, True, title="(c) conflict + blocked from 13 s: penalty 50")
        cost_panel(p, rb, PANEL_X, 160, 1, 1, 1, True, title="(b) blocked only: conflict penalty 0")
        return p

    v.anim(3.0, go)
    v.hold(go(1.0), 1.0)


def token_scene(v: Writer, runs, polygons) -> None:
    run = runs["a"]
    cycles: Dict[int, Dict[int, dict]] = {}
    for r, cs in run["cycles"].items():
        for c in cs:
            cycles.setdefault(c["cycle"], {})[int(r)] = c
    title = "⑤ The token: who may replan"
    x0, base_y, scale = PANEL_X + 40, 660, 2.6  # bars: px per m

    def chart(p, c: int, stage: int) -> None:
        bs = cycles[c]
        holder = next(iter(bs.values()))["holder"]
        text(p, PANEL_X, 210, f"Bids of cycle {c} s", size=34, color=INK, weight="bold")
        p.append(f'<line x1="{x0 - 20}" y1="{base_y}" x2="{x0 + 4 * 190}" y2="{base_y}" stroke="{rgb(INK)}" '
                 f'stroke-width="2"/>')
        others = {r: b["bid"] for r, b in bs.items() if r != holder}
        best = max(others, key=others.get)
        for r in range(4):
            b = bs[r]
            x = x0 + 190 * r
            h = b["bid"] * scale
            c_r = pm.robot_colors(r)[0]
            if h > 0:
                p.append(f'<rect x="{x:.1f}" y="{base_y - h:.1f}" width="110" height="{h:.1f}" fill="{rgb(c_r)}"/>')
            tags = " ".join(s for s, on in (("B", b["blocked"]), ("C", b["conflict"])) if on)
            text(p, x + 55, base_y - h - 14, f"{b['bid']:.1f}", size=28, color=INK, anchor="middle", weight="bold")
            text(p, x + 55, base_y + 40, f"robot {r}", size=28, color=INK, anchor="middle", weight="bold")
            if tags:
                text(p, x + 55, base_y + 76, tags, size=24, color=MUTED, anchor="middle")
            if r == holder:
                p.append(f'<rect x="{x - 10:.1f}" y="{base_y - max(h, 0) - 56:.1f}" width="130" '
                         f'height="{max(h, 0) + 66:.1f}" fill="none" stroke="{rgb(INK)}" stroke-width="4" rx="8"/>')
                text(p, x + 55, base_y + 112, "token", size=26, color=INK, anchor="middle", weight="bold")
            if stage >= 2 and r == best:
                p.append(f'<rect x="{x - 10:.1f}" y="{base_y - h - 56:.1f}" width="130" height="{h + 66:.1f}" '
                         f'fill="none" stroke="{rgb(INK)}" stroke-width="4" stroke-dasharray="10 7" rx="8"/>')
        hb = bs[holder]
        rows = [f"Holder: robot {holder}, bid {hb['bid']:.1f}  →  " + ("replans" if hb["replan"] else "no replan")]
        if stage >= 2:
            rows.append(f"Highest of the others: robot {best} ({others[best]:.1f})  →  token at {c + 1} s")
        lines(p, PANEL_X, 860, rows, size=30, gap=48, weight="bold")
        text(p, PANEL_X, 1000, "B: blocked (+100)   C: conflict (+50)", size=26, color=MUTED)

    for c in (6, 7, 8, 9):
        holder = next(iter(cycles[c].values()))["holder"]

        def still(stage: int, c=c, holder=holder) -> List[str]:
            p: List[str] = []
            head(p, title, "The token of a cycle goes to the highest bid of the cycle before (the holder excluded)",
                 float(c))
            map_at(p, run, polygons, float(c), token=holder)
            chart(p, c, stage)
            return p

        v.hold(still(1), 3.0)
        v.hold(still(2), 3.0)
        nxt = next(iter(cycles[c + 1].values()))["holder"]

        def go(u: float, c=c, holder=holder, nxt=nxt) -> List[str]:
            p: List[str] = []
            tt = c + u
            head(p, title, "The token of a cycle goes to the highest bid of the cycle before (the holder excluded)", tt)
            map_at(p, run, polygons, tt, token=holder if u < 1 else nxt)
            chart(p, c, 2)
            return p

        v.anim(1.5, go)


def outro(v: Writer) -> None:
    p: List[str] = []
    text(p, W / 2, 220, "Summary", size=56, color=INK, anchor="middle", weight="bold")
    rows = ["① Conflict with a shared plan: +50 on the current path → bid ≈ 50",
            "② Blocked now (another robot on the path): +100 → bid ≈ 100",
            "③ Only a shorter path: the bid is the length saved (8.9 m)",
            "④ Without the conflict penalty, a mutual wait gives bid 0: nobody replans",
            "⑤ One replan per cycle: the token holder, if its bid > 0"]
    for j, s in enumerate(rows):
        text(p, 260, 360 + 110 * j, s, size=36, color=INK)
    v.hold(p, 7.0)


def scenes(runs, bids, polygons) -> List[Tuple[str, Callable[[Writer], None]]]:
    """
    (file name of the scene's own video, the scene)
    """
    return [
        ("bid_1_conflict", lambda v: case_scene(
            v, runs, bids, polygons, "a", 0, 1, "① Conflict: the current path meets a shared plan",
            "Robot 0 at 1 s (run (a): conflict + blocked)",
            ["Remaining path of robot 0: its length is the base cost",
             conflict_note(bids["a"][(0, 1)]["conflict"], 0),
             "New path from p̂ (where DWA puts it at the end of the cycle)"])),
        ("bid_2_blocked", lambda v: case_scene(
            v, runs, bids, polygons, "a", 2, 9, "② Blocked: another robot is on the current path",
            "Robot 2 at 9 s (run (a))",
            ["Remaining path of robot 2", "Robot 0 stands on it (seen by the lidar): +100", "New path around robot 0"],
            other=0)),
        ("bid_3_shorter", lambda v: case_scene(
            v, runs, bids, polygons, "a", 3, 4, "③ Only shorter: no penalty, the bid is the length saved",
            "Robot 3 at 4 s (run (a))",
            ["Remaining path of robot 3: no conflict, not blocked", "New path: 8.9 m shorter"])),
        ("bid_4_penalty", lambda v: compare_scene(v, runs, bids, polygons)),
        ("bid_5_token", lambda v: token_scene(v, runs, polygons)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stills", default=None)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--only", choices=["all", "full", "split"], default="all",
                        help="full: the whole video; split: each of the scenes 1-5 as a video of its own")
    args = parser.parse_args()
    runs, bids, polygons = load()
    if args.only in ("all", "full"):
        v = Writer(args.out, args.stills)
        intro(v)
        for _, scene in scenes(runs, bids, polygons):
            scene(v)
        outro(v)
        v.close()
    if args.only in ("all", "split"):
        for name, scene in scenes(runs, bids, polygons):
            v = Writer(os.path.join(os.path.dirname(args.out), name + ".mp4"), None)
            scene(v)
            v.hold(v.last_parts, 1.0)  # 1 s on the last frame
            v.close()

if __name__ == "__main__":
    main()
