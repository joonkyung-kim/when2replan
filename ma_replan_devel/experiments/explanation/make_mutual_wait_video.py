"""
    Video of the mutual-wait case (plot_mutual_wait.py's two runs, played over time, side by side):
    4 robots, seed 6, ST-A* without the judge (MA_REPLAN_ST_JUDGE=0), tracker timing, length bid; left the original bid
    (conflict 50 + blocked 100), right blocked only (conflict 0 + blocked 100), where robots 0 and 2 stop in front of
    the crossing from about 15 s to the 50 s limit.

    Drawn like the trajectory figures (plot_mutual_wait.py): trajectory dots every 0.1 s, larger dots at replans,
    each robot's current plan (its last message) as small dots from where it stands, and the dashed ring where the
    other robots expect it 1 s from now, drawn only in a deadlock (two or more robots waiting at the same time). A robot
    that has not moved 5 cm in the last 1 s gets a "waiting" label; a robot that replans gets a "replan" label and a
    ring that spreads and fades over REPLAN_MARK (1 s, one token cycle) from the replan.

    (c): the run of (b), but the bids count the conflict penalty (50) again from 13 s on (record_penalty_switch.py);
    the same as (b) until robot 0 replans in the 14 s cycle (its plan is posted at 14.9 s), robot 2 in the 15 s one.

    Played at 2x (one 0.1 s step per frame at 20 fps); after both left robots and robots 1 and 3 on the right have
    arrived, nothing moves any more, and that part is played at 8x.

    python3 -m experiments.explanation.make_mutual_wait_video
    -> ../plots/mutual_wait/video/seed6_mutual_wait.mp4 ((a) | (b)), seed6_switch_at13.mp4 ((b) | (c)), and one video per
       run: seed6_conflict50.mp4, seed6_conflict0.mp4, seed6_conflict0to50_at13.mp4; seed6_abc.mp4: (a) | (b) | (c),
       without the status lines; the legend of all of them: seed6_video_legend.svg (and .png)
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
from typing import List, Optional, Sequence

import numpy as np

from experiments.explanation import make_planner_videos as mv
from experiments.explanation import plot_mutual_wait as pm
from experiments.explanation.plot_mutual_wait import INK, MUTED, S, MAP_W, rgb, text

FPS = 20
VIDEO_DIR = os.path.join(pm.OUT_DIR, "video")
MAP_PX = MAP_W * S
PAD = 40
TOP = 125  # the clock and the two titles
BOTTOM = 140  # the status lines (the legend is an image of its own: legend_figure)
WAIT = (190, 120, 0)  # the "waiting" label
STILL_D, STILL_T = 0.05, 1.0  # waiting: moved less than 5 cm in the last 1 s
REPLAN_MARK = 1.0  # [s] a replanning robot is marked this long from its replan (one token cycle)
FAST_AFTER = 1.5  # s after the last arrival that still has something moving: from then on 8x

RUNS = {"a": ("seed6_conflict50", "(a) Conflict + blocked"),
        "b": ("seed6_conflict0", "(b) Blocked only"),
        "c": ("seed6_conflict0to50_at13", "(c) Blocked only → conflict + blocked at 13 s")}
VIDEOS = {"seed6_mutual_wait": "ab", "seed6_conflict50": "a", "seed6_conflict0": "b",  # video name: its runs
          "seed6_switch_at13": "bc", "seed6_conflict0to50_at13": "c", "seed6_abc": "abc"}
NO_STATUS = {"seed6_abc"}  # videos without the status lines under the maps
LEGEND = [("ring", INK, "robot"), ("goal", INK, "goal"), ("dots", None, "trajectory"), ("big", INK, "replan"),
          ("plan", INK, "current plan"), ("ghost", INK, "expected 1 s later")]


def run_end(run) -> float:
    """
    the run's last time: its last step, or the last arrival / time limit if that is later (21.5 s vs step 214)
    """
    return max((run["steps"] - 1) * run["dt"], max(e["time"] for e in run["results"]))


def arrived(run, r: int, k: int) -> bool:
    return run["results"][r]["outcome"] == "goal" and k >= len(run["positions"][r]) - 1


def waiting_since(run, r: int, k: int) -> Optional[float]:
    """
    the time from which the robot has stood still (within STILL_D of where it is now, for at least STILL_T), or None
    """
    q = np.asarray(run["positions"][r][:k + 1])
    if arrived(run, r, k) or k * run["dt"] < STILL_T:
        return None
    far = np.nonzero(np.hypot(*(q - q[-1]).T) > STILL_D)[0]
    since = (far[-1] + 1) * run["dt"] if len(far) else 0.0
    return since if k * run["dt"] - since >= STILL_T else None


def draw_run(parts: List[str], ox: float, oy: float, run, polygons, k: int, marks: bool = True) -> None:
    """
    the map at step k (t = k dt); marks: the replan marks (off for a still that explains the replan first)
    """
    pn = pm.Panel(parts, ox, oy)
    pm.draw_map(pn, polygons)
    n, dt, t = run["num_robots"], run["dt"], k * run["dt"]
    for r in range(n):
        pn.circle(run["goals"][r], 0.5 * S, stroke=rgb(pm.robot_colors(r)[0]), width=2)
    now = [min(k, len(run["positions"][r]) - 1) for r in range(n)]
    for r in range(n):  # the current plan from where the robot stands
        if arrived(run, r, k):
            continue
        msgs = [m for m in run["messages"][str(r)] if m["post"] <= k]
        if not msgs:
            continue
        plan = np.c_[msgs[-1]["x"], msgs[-1]["y"]]
        j = int(np.argmin(np.hypot(*(plan - np.asarray(run["positions"][r][now[r]])).T)))
        for q in plan[j::2]:
            pn.circle(q, 2.2, fill=rgb(pm.robot_colors(r)[0], 0.6))
    for r in range(n):
        traj = np.asarray(run["positions"][r][:now[r] + 1])
        c = pm.robot_colors(r)[1]
        for p in traj:
            pn.circle(p, 0.1 * S, fill=rgb(c))
        for cyc in run["cycles"][str(r)]:
            j = int(round(cyc["cycle"] / dt))
            if cyc["replan"] and cyc["cycle"] <= t + 1e-9 and j < len(traj):
                pn.circle(traj[j], 0.2 * S, fill=rgb(c))
    waiting = {r: waiting_since(run, r, k) for r in range(n)}
    waiting = {r: v for r, v in waiting.items() if v is not None}
    deadlock = waiting if len(waiting) >= 2 else {}  # two or more robots waiting at the same time
    for r in deadlock:  # where the other robots expect this one 1 s from now, only while it is in the deadlock
        q = run["ahead"][r][now[r]]
        if q is not None:  # none at step 0 (no prediction yet)
            c = pm.robot_colors(r)[0]
            pn.circle(q, pm.pv.ROBOT_RADIUS * S - 2, fill=rgb(c, 0.10), stroke=rgb(c), width=3, dash="9 6")
    for r in range(n):
        traj = np.asarray(run["positions"][r][:now[r] + 1])
        pm.draw_robot(pn, traj[-1], pm.heading(traj), pm.robot_colors(r)[0], str(r))
    labels = {}  # robot: (text, color) above / below it
    for r, since in waiting.items():  # above the robot, or below if another waiting robot is lower
        others = [run["positions"][o][now[o]][1] for o in waiting if o != r]
        below = bool(others) and np.mean(others) < run["positions"][r][now[r]][1]
        labels[r] = {below: (f"waiting {t - since:.1f} s", WAIT)}
    for r in range(n):  # a robot that replanned within REPLAN_MARK: a ring that spreads and fades, and a label
        if not marks or arrived(run, r, k):
            continue
        ages = [t - c["cycle"] for c in run["cycles"][str(r)] if c["replan"] and 0.0 <= t - c["cycle"] < REPLAN_MARK]
        if not ages:
            continue
        u = min(ages) / REPLAN_MARK
        c = pm.robot_colors(r)[0]
        pn.add(f'<circle cx="{pn.P(run["positions"][r][now[r]])[0]:.1f}" cy="{pn.P(run["positions"][r][now[r]])[1]:.1f}" '
               f'r="{pm.pv.ROBOT_RADIUS * S + 6 + 22 * u:.1f}" fill="none" stroke="{rgb(c)}" stroke-width="6" '
               f'stroke-opacity="{1.0 - 0.8 * u:.2f}"/>')
        side = labels.get(r, {})
        below = (not next(iter(side))) if side else False  # the side the waiting label does not use
        side[below] = ("replan", c)
        labels[r] = side
    for r, side in labels.items():
        x, y = pn.P(run["positions"][r][now[r]])
        for below, (s, c) in side.items():
            yy = y + pm.pv.ROBOT_RADIUS * S + 34 if below else y - pm.pv.ROBOT_RADIUS * S - 12
            text(parts, x, yy, s, size=26, color=c, anchor="middle", weight="bold", halo=True)


def status(run, t: float) -> List[str]:
    """
    the arrivals by t; at the run's end also who did not arrive and the collision stops (robot–robot, robot–wall)
    """
    done = sorted((e["time"], e["robot"]) for e in run["results"] if e["outcome"] == "goal" and e["time"] <= t + 1e-9)
    lines = ["arrived  " + (", ".join(f"{r} ({tt:.1f} s)" for tt, r in done) if done else "–")]
    if t < run_end(run) - 1e-9:
        return lines
    late = [e["robot"] for e in run["results"] if e["outcome"] != "goal"]
    limit = max(e["time"] for e in run["results"])
    lines.append(f"robots {' and '.join(map(str, late))}: not arrived by the {limit:.0f} s limit" if late else
                 f"all {run['num_robots']} arrived by {limit:.1f} s")
    stops = [c["collision"] for c in run["collisions"] if c["collision"]]
    robot = sum(1 for c in stops if c.get("cause") == "robot")
    lines.append(f"collision stops: robot–robot {robot}, robot–wall {len(stops) - robot}")
    return lines


def legend_figure(name: str = "seed6_video_legend") -> None:
    """
    the legend of the videos as an image of its own (one row in a box, as plot_mutual_wait.legend_figure)
    """
    widths = [pm.ICON + pm.text_width(lab, pm.LEGEND_SIZE) for _, _, lab in LEGEND]
    inner = sum(widths) + pm.ITEM_GAP * (len(LEGEND) - 1)
    box_h = pm.LEGEND_SIZE + 2 * pm.BOX_PAD + 6
    m = pm.LEGEND_MARGIN
    parts = [f'<rect x="{m}" y="{m}" width="{inner + 2 * pm.BOX_PAD:.1f}" height="{box_h:.1f}" rx="8" fill="white" '
             f'stroke="{rgb((150, 155, 170))}" stroke-width="2"/>']
    x, base = m + pm.BOX_PAD, m + box_h / 2 + 0.36 * pm.LEGEND_SIZE
    for (kind, c, lab), w in zip(LEGEND, widths):
        pm.legend_item(parts, x, base, kind, c, lab)
        x += w + pm.ITEM_GAP
    pm.save(parts, int(round(box_h + 2 * m)), name, w=int(round(inner + 2 * pm.BOX_PAD + 2 * m)), out_dir=VIDEO_DIR)


def frame_svg(runs, names, polygons, t: float, speed: int, w: int, h: int, show_status: bool = True) -> str:
    parts: List[str] = []
    text(parts, w / 2, 52, f"t = {t:4.1f} s", size=40, color=INK, anchor="middle", weight="bold")
    text(parts, w - PAD, 52, f"{speed}× speed", size=28, color=MUTED, anchor="end")
    for i, (run, (_, head)) in enumerate(zip(runs, names)):
        ox = PAD + i * (MAP_PX + PAD)
        k = min(int(round(t / run["dt"])), run["steps"] - 1)
        text(parts, ox, TOP - 20, head, size=34, color=INK, weight="bold")
        draw_run(parts, ox, TOP, run, polygons, k)
        for j, line in enumerate(status(run, t) if show_status else []):
            text(parts, ox, TOP + MAP_PX + 42 + 34 * j, line, size=26, color=INK if j == 0 else MUTED)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
            f'<rect width="100%" height="100%" fill="white"/>\n' + "\n".join(parts) + "\n</svg>\n")


def timeline(runs) -> List[tuple]:
    """
    (t, speed) per frame: 2x (one 0.1 s step per frame) until FAST_AFTER after the last arrival, then 8x
    """
    end = max(run_end(r) for r in runs)
    last = max(e["time"] for r in runs for e in r["results"] if e["outcome"] == "goal")
    fast = min(end, last + FAST_AFTER)
    out, t = [], 0.0
    while t < end - 1e-9:
        speed = 2 if t < fast - 1e-9 else 8
        out.append((t, speed))
        t = round(t + speed / FPS, 6)
    out.append((end, out[-1][1] if out else 2))
    return out


def render(runs, names, polygons, path: str, stills: Optional[str] = None, show_status: bool = True) -> None:
    w = int(PAD + len(runs) * (MAP_PX + PAD))
    w += w % 2
    h = int(TOP + MAP_PX + (BOTTOM if show_status else PAD))
    h += h % 2
    mv.W, mv.H = w, h
    raster = mv.Raster()
    ffmpeg = shutil.which("ffmpeg") or os.path.join(sys.prefix, "bin", "ffmpeg")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", path],
                            stdin=subprocess.PIPE)
    frames = [(0.0, 2)] * FPS + timeline(runs)  # 1 s on the start
    frames += [frames[-1]] * (3 * FPS)  # 3 s on the end
    img, last_key = None, None
    for n, (t, speed) in enumerate(frames):
        if (t, speed) != last_key:
            img = raster(frame_svg(runs, names, polygons, t, speed, w, h, show_status))
            last_key = (t, speed)
        proc.stdin.write(img.tobytes())
        if stills and n in (FPS, len(frames) // 3, len(frames) // 2, len(frames) - 1):
            from PIL import Image
            os.makedirs(stills, exist_ok=True)
            Image.fromarray(img).save(os.path.join(stills, f"{os.path.basename(path)[:-4]}_{n:04d}.png"))
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {path}")
    print(f"Saved {os.path.normpath(path)}: {len(frames) / FPS:.1f} s, {len(frames)} frames, {w}x{h}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stills", default=None, help="a directory for a few PNG stills")
    parser.add_argument("--only", nargs="*", choices=sorted(VIDEOS), default=sorted(VIDEOS))
    args = parser.parse_args()
    runs = {}
    for key, (name, _) in RUNS.items():
        with open(os.path.join(pm.OUT_DIR, "data", name + ".json")) as f:
            runs[key] = json.load(f)
    with open(pm.MAP_PKL, "rb") as f:
        polygons = [np.asarray(p) for p in pickle.load(f)]
    for video in args.only:
        keys = VIDEOS[video]
        render([runs[k] for k in keys], [RUNS[k] for k in keys], polygons, os.path.join(VIDEO_DIR, video + ".mp4"),
               args.stills, video not in NO_STATUS)
    legend_figure()

if __name__ == "__main__":
    main()
