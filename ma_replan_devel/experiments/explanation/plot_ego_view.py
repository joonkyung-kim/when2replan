"""
    What one robot (the ego) sees on the plan board when it replans, drawn like plot_plan_board.py (the run of
    "계획판 시각표 공유": 4 robots, seed 0, ST-A*, 1.6 m/s, length bid, exact positions). Default: robot 0's replan
    posted at 7.9 s (decided at 7.0 s, the plan starts at 7.9 s from where DWA puts it then), the plan with the wait.

    1. <name>_view: the whole map at the planning step. The others' shared plans (dashed, the messages the board
       shows at that step) with their predicted positions +1 ... +5 s (diamonds, as in plot_plan_board), the ego's
       path before the replan (grey dashed), its new plan (solid) with its own positions +1 ... +5 s (diamonds with
       a dark edge) and its wait (square).
    2. <name>_bins: the time bins of the space-time search, one panel per 1 s bin, around the crossing. In bin k the
       search blocks for the ego's center every predicted position of the others from t0 + k - 0.25 s to t0 + k + 1.25 s
       as a disc of 1.3 m (the other robot) + 1.0 m (the ego's radius) + 0.1 m (inflation) = 2.4 m (spacetime._obstacles
       with JUDGE). The ego's plan in the bin (thick) stays out of them.
    3. <name>.mp4 (--video): the view (3 s), then the plan in time from t0 to t0 + 8 s at half speed. In each frame the
       blocked region of the bin of that time, the others' predicted centers (diamonds) and the ego's planned center
       (the diamond with a dark edge), and the distance from it to the nearest blocked center when under 3.2 m.
    No text in 1 and 2 but the robot numbers and the bin times; the legends are files of their own.

    python3 -m experiments.explanation.plot_ego_view [--video] [--plans <run>/spacetime/merit_shared_seed0_plans.pkl]
    (--plans: take the plan from the run's pickle again, into ../plots/plan_board/data/seed0_ego<r>_step<k>.json)
    -> ../plots/plan_board/seed0_ego0_step79_view.svg, ..._bins.svg, ..._view_legend.svg, ..._bins_legend.svg (and .png)
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from typing import List, Optional

import numpy as np

from experiments.explanation.plot_mutual_wait import (
    INK, LEGEND_SIZE, ICON, ITEM_GAP, BOX_PAD, K, LEGEND_MARGIN, MAP_PKL, MAP_W, PAD, HEAD, S, Panel, draw_map,
    draw_robot, heading, rgb, robot_colors, save, text, text_width)
from experiments.explanation.plot_plan_board import (
    DATA, OUT_DIR, WAIT, WAIT_SIDE, BEAD_R, board_at, plan_ahead, diamond, wait_square, at_wait)

EGO, STEP = 0, 79
BLOCK_R = 1.3 + 1.0 + 0.1  # m, shared.DISC_RADIUS + robot radius + inflation: blocked for the ego's center
BINS = range(6)  # the bins drawn in <name>_bins
CROP = (8.0, 5.0, 19.5, 18.0)  # m, x0, y0, x1, y1 of a bin panel
OLD = (150, 150, 160)  # the ego's path before the replan
GAP = 24  # px between the bin panels
TITLE = 34  # px above a bin panel for its times


def extract(plans_pkl: str, ego: int, step: int, out: str) -> None:
    with open(plans_pkl, "rb") as f:
        P = pickle.load(f)
    q = [a for a in P["adopted"][ego] if a["post_step"] == step][0]
    keep = dict(ego=ego, step=step, start_step=int(q["start_step"]), t0=float(q["t0"]),
                start=np.round(q["start"], 3).tolist(), goal=np.round(q["goal"], 3).tolist(),
                path=np.round(q["path"], 3).tolist(), times=np.round(q["times"], 4).tolist(),
                waits=[[int(n), round(float(a), 4), round(float(b), 4)] for n, a, b in q["waits"]],
                discs=[[[int(r), round(float(t), 3), round(float(c[0]), 3), round(float(c[1]), 3)] for r, t, c in d]
                       for d in q["discs"]],
                others_now={str(r): np.round(p, 3).tolist() for r, p in q["others_now"].items()})
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(keep, f)
    print(os.path.normpath(out))


def at(path: np.ndarray, times: np.ndarray, t) -> np.ndarray:
    t = np.clip(np.atleast_1d(t), times[0], times[-1])
    return np.stack((np.interp(t, times, path[:, 0]), np.interp(t, times, path[:, 1])), axis=1)


def polyline(pn: Panel, pts, color: str, width: float, dash: str = "") -> None:
    if len(pts) < 2:
        return
    d = f' stroke-dasharray="{dash}"' if dash else ""
    line = " ".join(f"{pn.P(q)[0]:.1f},{pn.P(q)[1]:.1f}" for q in pts)
    pn.add(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" '
           f'stroke-linecap="round"{d}/>')


def ego_diamond(pn: Panel, q, alpha: float) -> None:
    """
    the ego's own planned position: the prediction diamond with a dark edge
    """
    x, y = pn.P(q)
    h = BEAD_R * S * 1.15
    pn.add(f'<polygon points="{x:.1f},{y - h:.1f} {x + h:.1f},{y:.1f} {x:.1f},{y + h:.1f} {x - h:.1f},{y:.1f}" '
           f'fill="{rgb(robot_colors(EGO)[0], alpha)}" stroke="{rgb(INK)}" stroke-width="2"/>')


def draw_view(pn: Panel, data, ego, polygons) -> None:
    dt, step, t0 = data["dt"], ego["step"], ego["t0"]
    path, times = np.asarray(ego["path"]), np.asarray(ego["times"])
    draw_map(pn, polygons)
    n = len(data["positions"])
    for r in range(n):
        pn.circle(data["goals"][r], 0.5 * S, stroke=rgb(robot_colors(r)[0]), width=2)
    board = board_at(data, step)
    others = [r for r in range(n) if r != EGO and step < data["done"][str(r)]]
    for r in others:  # the others' shared plans from now
        pts, _ = plan_ahead(board[r], t0, dt)
        polyline(pn, pts, rgb(robot_colors(r)[0], 0.85), 3, "9 6")
    old, _ = plan_ahead(board[EGO], t0, dt)  # the ego's path before the replan
    polyline(pn, old, rgb(OLD, 0.9), 3, "4 6")
    polyline(pn, path, rgb(robot_colors(EGO)[0], 0.9), 5)  # the new plan
    for q in data["positions"][EGO][:step + 1]:
        pn.circle(q, 0.1 * S, fill=rgb(robot_colors(EGO)[1]))
    for r in others:
        for q, _, _ in plan_ahead(board[r], t0, dt)[1][:1]:
            if not at_wait(data, r, step, q):
                wait_square(pn, q, WAIT_SIDE)
        for k, q in reversed(list(enumerate(data["beads"][r][step] or []))):
            diamond(pn, q, BEAD_R * S, rgb(robot_colors(r)[0], 1.0 - 0.15 * k))
    if ego["waits"]:
        wait_square(pn, path[ego["waits"][0][0]], WAIT_SIDE)
    for k in reversed(range(5)):
        ego_diamond(pn, at(path, times, k + 1.0)[0], 1.0 - 0.15 * k)
    for r in range(n):
        traj = np.asarray(data["positions"][r][:step + 1])
        draw_robot(pn, traj[-1], heading(traj), robot_colors(r)[0], str(r))


def view_figure(data, ego, polygons, name: str) -> None:
    dt, step, t0 = data["dt"], ego["step"], ego["t0"]
    parts: List[str] = []
    draw_view(Panel(parts, PAD, HEAD), data, ego, polygons)
    save(parts, int(HEAD + MAP_W * S + PAD), name, out_dir=OUT_DIR)
    board = board_at(data, step)
    posted = ", ".join(f"robot {r}: {board[r]['step'] * dt:.1f} s" for r in sorted(board))
    print(f"  robot {EGO} plans at {t0:.1f} s (decided at {ego['start_step'] * dt:.1f} s), "
          f"the board shows messages posted at {posted}")


def blocked(pn: Panel, centers, color) -> None:
    """
    the union of the 2.4 m discs around the centers, light, with its edge
    """
    color = np.asarray(color, dtype=float)
    pn.add('<g opacity="0.45">')
    for c in centers:
        pn.circle(c, BLOCK_R * S + 1.5, fill=rgb(tuple(int(v) for v in color)))
    for c in centers:
        pn.circle(c, BLOCK_R * S - 1.5, fill=rgb(tuple(int(round(v)) for v in color + 0.6 * (255 - color))))
    pn.add('</g>')


def bins_figure(data, ego, polygons, name: str) -> None:
    t0 = ego["t0"]
    path, times = np.asarray(ego["path"]), np.asarray(ego["times"])
    x0, y0, x1, y1 = CROP
    pw, ph = (x1 - x0) * S, (y1 - y0) * S
    parts: List[str] = []
    for i, b in enumerate(BINS):
        ox, oy = PAD + i * (pw + GAP), HEAD + TITLE
        pn = Panel(parts, ox - x0 * S, oy - y0 * S)
        parts.append(f'<clipPath id="c{i}"><rect x="{ox:.1f}" y="{oy:.1f}" width="{pw:.1f}" height="{ph:.1f}"/></clipPath>')
        parts.append(f'<g clip-path="url(#c{i})">')
        draw_map(pn, polygons)
        polyline(pn, path, rgb(robot_colors(EGO)[0], 0.3), 3)  # the whole new plan, faint
        by_robot = {}
        for r, t, x, y in ego["discs"][b]:
            by_robot.setdefault(r, []).append((t, (x, y)))
        for r, samples in sorted(by_robot.items()):  # what the search blocks in this bin
            blocked(pn, [c for _, c in samples], robot_colors(r)[0])
        for r, samples in sorted(by_robot.items()):  # the predicted centers over the bin's window
            samples.sort()
            polyline(pn, [c for _, c in samples], rgb(robot_colors(r)[0]), 3)
            diamond(pn, samples[0][1], BEAD_R * S, rgb(robot_colors(r)[0]))
        seg_t = np.linspace(b, b + 1.0, 21)
        seg = at(path, times, seg_t)
        polyline(pn, seg, rgb(robot_colors(EGO)[0]), 7)
        for n_, a, d in ego["waits"]:
            if a < b + 1.0 and d > b and d - a > 0.5:
                wait_square(pn, path[n_], WAIT_SIDE)
        ego_diamond(pn, seg[0], 1.0)
        parts.append('</g>')
        parts.append(f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="none" '
                     f'stroke="{rgb((200, 200, 205))}" stroke-width="1.5"/>')
        text(parts, ox + pw / 2, oy - 10, f"{t0 + b:.1f} – {t0 + b + 1:.1f} s", size=26, anchor="middle")
    w = int(2 * PAD + len(BINS) * pw + (len(BINS) - 1) * GAP)
    save(parts, int(HEAD + TITLE + ph + PAD), name, w=w, out_dir=OUT_DIR)


# ------------------------------------------------------------------ the video
VIDEO_TOP = 60  # px, the title bar above the map
VIDEO_FPS = 20
VIDEO_SLOW = 0.5  # video time per plan time (0.5: half speed)
VIDEO_SPAN = 8.0  # s of the plan from t0


def predict(m, seen, step: int, dt: float, times) -> np.ndarray:
    """
    PlanBoard.predict with POSITIONS = "exact" and TIMING = "spacetime" (without PROGRESS): along the message from
    the time of its point nearest to the robot (within a wait: the time since the start of the path)
    """
    path, T = np.stack((m["x"], m["y"]), axis=1), np.asarray(m["t"])
    near = int(np.argmin(np.linalg.norm(path - np.asarray(seen), axis=1)))
    first = last = near
    while first > 0 and np.array_equal(path[first - 1], path[near]):
        first -= 1
    while last + 1 < len(path) and np.array_equal(path[last + 1], path[near]):
        last += 1
    anchor = float(np.clip((step - m["start"]) * dt, T[first], T[last]))
    t = np.clip(anchor + np.atleast_1d(times) - step * dt, anchor, T[-1])
    return np.stack((np.interp(t, T, path[:, 0]), np.interp(t, T, path[:, 1])), axis=1)


def video_frame(data, ego, polygons, tau: Optional[float]) -> List[str]:
    """
    tau None: the ego's view at t0 (the figure); else the plan at time tau: the blocked region of tau's bin, the
    others' predicted centers and the ego's planned center at tau
    """
    from experiments.explanation.plot_mutual_wait import W
    dt, step, t0 = data["dt"], ego["step"], ego["t0"]
    path, times = np.asarray(ego["path"]), np.asarray(ego["times"])
    parts: List[str] = []
    pn = Panel(parts, PAD, VIDEO_TOP + HEAD)
    green = robot_colors(EGO)[0]
    if tau is None:
        draw_view(pn, data, ego, polygons)
        text(parts, PAD, 44, f"robot {EGO} replans at {t0:.1f} s: the plan board it sees", size=30)
    else:
        u = tau - t0
        b = min(int(np.floor(u + 1e-9)), len(ego["discs"]) - 1)
        draw_map(pn, polygons)
        n = len(data["positions"])
        for r in range(n):
            pn.circle(data["goals"][r], 0.5 * S, stroke=rgb(robot_colors(r)[0]), width=2)
        board = board_at(data, step)
        others = [r for r in range(n) if r != EGO and step < data["done"][str(r)]]
        now = {r: predict(board[r], ego["others_now"][str(r)], step, dt, tau)[0] for r in others}
        for r in others:  # the others' shared plans ahead of their predicted position
            ahead = predict(board[r], ego["others_now"][str(r)], step, dt, np.arange(tau, tau + 30.0, 0.1))
            polyline(pn, ahead, rgb(robot_colors(r)[0], 0.85), 3, "9 6")
        by_robot = {}
        for r, t, x, y in ego["discs"][b]:
            by_robot.setdefault(r, []).append((x, y))
        mx0, my0 = pn.P((0.0, 0.0))
        parts.append(f'<clipPath id="map"><rect x="{mx0:.1f}" y="{my0:.1f}" width="{MAP_W * S:.1f}" '
                     f'height="{MAP_W * S:.1f}"/></clipPath><g clip-path="url(#map)">')
        for r, centers in sorted(by_robot.items()):
            blocked(pn, centers, robot_colors(r)[0])
        parts.append('</g>')
        polyline(pn, at(path, times, np.linspace(0.0, u, 60)), rgb(green, 0.3), 5)  # the ego's plan: done, ahead
        polyline(pn, at(path, times, np.linspace(u, times[-1], 200)), rgb(green, 0.9), 5)
        me = at(path, times, u)[0]
        waiting = [w for w in ego["waits"] if w[1] - 1e-6 <= u <= w[2] + 1e-6]
        if waiting:
            wait_square(pn, me, WAIT_SIDE * 1.3)
        near = min(((float(np.hypot(me[0] - x, me[1] - y)), (x, y)) for r, t, x, y in ego["discs"][b]),
                   default=None)
        label = None
        if near is not None and near[0] < 3.2:  # how close the ego's center is to the nearest blocked center
            polyline(pn, [me, near[1]], rgb(INK, 0.7), 2, "4 4")
            pn.circle(near[1], 4, fill=rgb(INK))
            a, c = np.asarray(pn.P(me)), np.asarray(pn.P(near[1]))
            nrm = np.array([c[1] - a[1], a[0] - c[0]]) / max(np.linalg.norm(c - a), 1e-6)
            nrm = nrm if nrm[0] > 0 else -nrm  # to the right of the line
            q = (a + c) / 2 + 14 * nrm
            label = (q[0], q[1] + 8, f"{near[0]:.2f} m")
        for r in others:
            diamond(pn, now[r], BEAD_R * S * 1.4, rgb(robot_colors(r)[0]))
        x, y = pn.P(me)
        h = BEAD_R * S * 1.6
        parts.append(f'<polygon points="{x:.1f},{y - h:.1f} {x + h:.1f},{y:.1f} {x:.1f},{y + h:.1f} {x - h:.1f},{y:.1f}" '
                     f'fill="{rgb(green)}" stroke="{rgb(INK)}" stroke-width="2.5"/>')
        if label is not None:
            text(parts, *label, size=22, anchor="start", halo=True)
        text(parts, PAD, 44, f"robot {EGO}'s plan in time:  t = {tau:5.2f} s", size=30)
        state = f"bin {t0 + b:.1f} – {t0 + b + 1:.1f} s" + ("  ·  waits" if waiting else "")
        text(parts, W - PAD, 44, state, size=26, anchor="end", color=WAIT if waiting else INK)
    return parts


def make_video(data, ego, polygons, name: str) -> None:
    import shutil
    import subprocess
    import sys
    from experiments.explanation import make_planner_videos as mv
    from experiments.explanation.plot_mutual_wait import W
    h = int(VIDEO_TOP + HEAD + MAP_W * S + PAD)
    h += h % 2
    mv.W, mv.H = W, h
    raster = mv.Raster()

    def svg(parts):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}">\n'
                f'<rect width="100%" height="100%" fill="white"/>\n' + "\n".join(parts) + "\n</svg>\n")

    out = os.path.join(OUT_DIR, name + ".mp4")
    ffmpeg = shutil.which("ffmpeg") or os.path.join(sys.prefix, "bin", "ffmpeg")
    proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{h}",
                             "-r", str(VIDEO_FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", out],
                            stdin=subprocess.PIPE)
    frames = 0

    def put(parts, n=1):
        nonlocal frames
        img = raster(svg(parts)).tobytes()
        for _ in range(n):
            proc.stdin.write(img)
        frames += n

    put(video_frame(data, ego, polygons, None), 3 * VIDEO_FPS)
    n = int(round(VIDEO_SPAN / VIDEO_SLOW * VIDEO_FPS))
    for k in range(n + 1):
        put(video_frame(data, ego, polygons, ego["t0"] + VIDEO_SPAN * k / n))
    put(video_frame(data, ego, polygons, ego["t0"] + VIDEO_SPAN), 2 * VIDEO_FPS - 1)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {out}")
    print(f"{os.path.normpath(out)}: {frames / VIDEO_FPS:.1f} s, {frames} frames")


def legend_figure(items, name: str) -> None:
    widths = [ICON + text_width(lab, LEGEND_SIZE) for _, lab in items]
    inner = sum(widths) + ITEM_GAP * (len(items) - 1)
    box_h = LEGEND_SIZE + 2 * BOX_PAD + 6
    top = LEGEND_MARGIN
    y0 = top + box_h / 2 + 0.36 * LEGEND_SIZE
    parts = [f'<rect x="{LEGEND_MARGIN}" y="{top}" width="{inner + 2 * BOX_PAD:.1f}" height="{box_h}" rx="8" '
             f'fill="white" stroke="{rgb((150, 155, 170))}" stroke-width="2"/>']
    x = LEGEND_MARGIN + BOX_PAD
    green = robot_colors(EGO)[0]
    for (kind, lab), w in zip(items, widths):
        cy, mx = y0 - 0.36 * LEGEND_SIZE, x + 16 * K

        def line(color, width, dash=""):
            d = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(f'<line x1="{x:.1f}" y1="{cy:.1f}" x2="{x + 34 * K:.1f}" y2="{cy:.1f}" stroke="{color}" '
                         f'stroke-width="{width * K:.1f}" stroke-linecap="round"{d}/>')

        def dia(cx_, h, fill, edge="white", ew=1.2):
            parts.append(f'<polygon points="{cx_:.1f},{cy - h:.1f} {cx_ + h:.1f},{cy:.1f} {cx_:.1f},{cy + h:.1f} '
                         f'{cx_ - h:.1f},{cy:.1f}" fill="{fill}" stroke="{edge}" stroke-width="{ew * K:.1f}"/>')

        if kind == "ring":
            parts.append(f'<circle cx="{mx:.1f}" cy="{cy:.1f}" r="{14 * K:.1f}" fill="none" stroke="{rgb(INK)}" '
                         f'stroke-width="{5.5 * K:.1f}"/>')
        elif kind == "goal":
            parts.append(f'<circle cx="{mx:.1f}" cy="{cy:.1f}" r="{13 * K:.1f}" fill="none" stroke="{rgb(INK)}" '
                         f'stroke-width="{3 * K:.1f}"/>')
        elif kind == "dots":
            for k in range(8):
                parts.append(f'<circle cx="{x + (3 + 4.0 * k) * K:.1f}" cy="{cy:.1f}" r="{3.4 * K:.1f}" '
                             f'fill="{rgb(robot_colors(EGO)[1])}"/>')
        elif kind == "plan":
            line(rgb(INK, 0.85), 3, f"{9 * K:.1f} {6 * K:.1f}")
        elif kind == "old":
            line(rgb(OLD, 0.9), 3, f"{4 * K:.1f} {6 * K:.1f}")
        elif kind == "new":
            line(rgb(green, 0.9), 5)
        elif kind == "seg":
            line(rgb(green), 7)
        elif kind == "center":
            line(rgb(INK), 3)
            dia(x + 6 * K, 8 * K, rgb(INK))
        elif kind == "beads":
            for k in reversed(range(3)):
                dia(x + (8 + 10 * k) * K, 8 * K, rgb(INK, 1.0 - 0.3 * k))
        elif kind == "ego_beads":
            for k in reversed(range(3)):
                dia(x + (8 + 10 * k) * K, 8.5 * K, rgb(green, 1.0 - 0.3 * k), rgb(INK), 2)
        elif kind == "ego_bead":
            dia(mx, 9 * K, rgb(green), rgb(INK), 2)
        elif kind == "blocked":
            grey = np.asarray(INK, dtype=float)
            parts.append(f'<circle cx="{mx:.1f}" cy="{cy:.1f}" r="{14 * K:.1f}" fill="{rgb(tuple(int(round(v)) for v in grey + 0.6 * (255 - grey)), 0.45)}" '
                         f'stroke="{rgb(INK, 0.45)}" stroke-width="{2 * K:.1f}"/>')
        elif kind == "wait":
            a = 11 * K
            parts.append(f'<rect x="{mx - a:.1f}" y="{cy - a:.1f}" width="{2 * a:.1f}" height="{2 * a:.1f}" '
                         f'fill="none" stroke="{rgb(WAIT)}" stroke-width="{4 * K:.1f}"/>')
        text(parts, x + ICON, y0, lab, size=LEGEND_SIZE, color=INK)
        x += w + ITEM_GAP
    save(parts, int(round(top + box_h + LEGEND_MARGIN)), name, w=int(round(inner + 2 * BOX_PAD + 2 * LEGEND_MARGIN)),
         out_dir=OUT_DIR)


VIEW_ITEMS = [("ring", "robot"), ("goal", "goal"), ("dots", "ego trajectory"), ("plan", "others' shared plan"),
              ("beads", "others +1 … +5 s"), ("old", "ego path before"), ("new", "ego new plan"),
              ("ego_beads", "ego +1 … +5 s"), ("wait", "wait")]
BINS_ITEMS = [("blocked", "blocked for the ego (2.4 m discs)"), ("center", "others' predicted center"),
              ("seg", "ego plan in the bin"), ("ego_bead", "ego at the bin start"), ("wait", "ego waits")]


def main() -> None:
    global EGO
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plans", default=None, help="the run's spacetime/<variant>_seed0_plans.pkl, to extract again")
    parser.add_argument("--ego", type=int, default=EGO)
    parser.add_argument("--step", type=int, default=STEP, help="the post step of the ego's replan")
    parser.add_argument("--video", action="store_true", help="also <name>.mp4: the view, then the plan in time")
    args = parser.parse_args()
    EGO = args.ego
    name = f"seed0_ego{args.ego}_step{args.step}"
    ego_json = os.path.join(OUT_DIR, "data", name + ".json")
    if args.plans:
        extract(args.plans, args.ego, args.step, ego_json)
    with open(DATA) as f:
        data = json.load(f)
    with open(ego_json) as f:
        ego = json.load(f)
    with open(MAP_PKL, "rb") as f:
        polygons = [np.asarray(p) for p in pickle.load(f)]
    view_figure(data, ego, polygons, name + "_view")
    bins_figure(data, ego, polygons, name + "_bins")
    legend_figure(VIEW_ITEMS, name + "_view_legend")
    legend_figure(BINS_ITEMS, name + "_bins_legend")
    if args.video:
        make_video(data, ego, polygons, name)


if __name__ == "__main__":
    main()
