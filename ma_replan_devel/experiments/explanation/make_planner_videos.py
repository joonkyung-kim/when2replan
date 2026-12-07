"""
    Explainer videos of TimedDijkstra and space-time A* on the toy of the SVG figures
    (make_timed_dijkstra_svgs.py, make_spacetime_astar_svgs.py): the same drawing (when2replan video style), animated.
    Every frame is an SVG, rasterized with librsvg (ctypes) and encoded with ffmpeg (H.264).

    python3 -m experiments.explanation.make_planner_videos [--which td st] [--stills DIR]
    -> ../plots/timedijkstra/video_explaination/timed_dijkstra_explained.mp4
       ../plots/st_astar/video_explaination/st_astar_explained.mp4
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import re
import shutil
import subprocess
import sys
from typing import Callable, List, Optional, Tuple

import numpy as np

from experiments.explanation import make_spacetime_astar_svgs as st
from experiments.explanation import make_timed_dijkstra_svgs as td
from experiments.explanation.make_spacetime_astar_svgs import (
    AMBER, BOX3, CORNERS3, NUM_BINS, VIEW, WINDOW, Proj, a_line, build_step3, build_step4, closest, floor_3d, legend3,
    paint, pts, slabs, space_time, time_axis)
from experiments.explanation.make_timed_dijkstra_svgs import (
    A_GOAL_C, A_START_C, B_PATH, B_START_C, B_TIMES, BLACK, DARKGREEN, DARKPURPLE, DISC_RADIUS, DISC_RED, GREEN, H_MAP,
    HEADER, INFL, INK, LIGHTPURPLE, MARGIN, MUTED, PURPLE, W_MAP, X, Y, Svg, at, dist, draw_discs, draw_dots, draw_robot,
    draw_ticks, draw_time, header, legend, m, pred_b, rgb, scene)

W, H, FPS = 960, 900, 20
ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "plots")
TRAIL = (0, 120, 255)  # pygame_visualizer: the trajectory of the ego robot
WAIT_TEXT = (150, 100, 0)


# ------------------------------------------------------------------ SVG -> RGB (librsvg + cairo through ctypes)
class Raster:
    def __init__(self) -> None:
        self.rsvg = ctypes.CDLL("librsvg-2.so.2")
        self.cairo = ctypes.CDLL("libcairo.so.2")
        self.gobject = ctypes.CDLL("libgobject-2.0.so.0")
        vp = ctypes.c_void_p
        self.rsvg.rsvg_handle_new_from_data.restype = vp
        self.rsvg.rsvg_handle_new_from_data.argtypes = [ctypes.c_char_p, ctypes.c_size_t, vp]
        self.rsvg.rsvg_handle_render_document.argtypes = [vp, vp, ctypes.POINTER(_Rect), vp]
        self.cairo.cairo_image_surface_create.restype = vp
        self.cairo.cairo_create.restype = vp
        self.cairo.cairo_create.argtypes = [vp]
        self.cairo.cairo_set_source_rgb.argtypes = [vp, ctypes.c_double, ctypes.c_double, ctypes.c_double]
        self.cairo.cairo_paint.argtypes = [vp]
        self.cairo.cairo_image_surface_get_data.restype = vp
        self.cairo.cairo_image_surface_get_data.argtypes = [vp]
        self.cairo.cairo_image_surface_get_stride.argtypes = [vp]
        self.cairo.cairo_surface_flush.argtypes = [vp]
        self.cairo.cairo_destroy.argtypes = [vp]
        self.cairo.cairo_surface_destroy.argtypes = [vp]
        self.gobject.g_object_unref.argtypes = [vp]

    def __call__(self, svg: str) -> np.ndarray:
        data = svg.encode()
        handle = self.rsvg.rsvg_handle_new_from_data(data, len(data), None)
        if not handle:
            raise RuntimeError("librsvg could not parse a frame")
        surf = self.cairo.cairo_image_surface_create(0, W, H)  # ARGB32
        cr = self.cairo.cairo_create(surf)
        self.cairo.cairo_set_source_rgb(cr, 1.0, 1.0, 1.0)  # white behind a document narrower than the frame
        self.cairo.cairo_paint(cr)
        if not self.rsvg.rsvg_handle_render_document(handle, cr, ctypes.byref(_Rect(0, 0, W, H)), None):
            raise RuntimeError("librsvg could not render a frame")
        self.cairo.cairo_surface_flush(surf)
        stride = self.cairo.cairo_image_surface_get_stride(surf)
        buf = (ctypes.c_ubyte * (stride * H)).from_address(self.cairo.cairo_image_surface_get_data(surf))
        rgb_ = np.frombuffer(buf, np.uint8).reshape(H, stride)[:, :W * 4].reshape(H, W, 4)[:, :, [2, 1, 0]].copy()
        self.cairo.cairo_destroy(cr)
        self.cairo.cairo_surface_destroy(surf)
        self.gobject.g_object_unref(handle)
        return rgb_


class _Rect(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("width", ctypes.c_double), ("height", ctypes.c_double)]


class Video:
    def __init__(self, path: str, stills: Optional[str] = None) -> None:
        ffmpeg = shutil.which("ffmpeg") or os.path.join(sys.prefix, "bin", "ffmpeg")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path, self.stills, self.frames, self.scenes = path, stills, 0, 0
        self.raster = Raster()
        self.proc = subprocess.Popen(
            [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
             "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", path], stdin=subprocess.PIPE)
        self.last = None

    def frame(self, s: Svg, n: int = 1, size: Optional[Tuple[int, int]] = None, view=None) -> None:
        """
        size: the document's own size if it is not the frame's (librsvg fits it into the frame);
        view: (x, y, w, h) of the document shown in the frame, w / h = W / H (a zoom)
        """
        doc = s.document(size or (W, H))
        if view is not None:
            doc = re.sub(r'width="[^"]*" height="[^"]*" viewBox="[^"]*"',
                         f'width="{W}" height="{H}" viewBox="{" ".join(f"{v:.2f}" for v in view)}"', doc, count=1)
        img = self.raster(doc)
        for _ in range(n):
            self.proc.stdin.write(img.tobytes())
        self.frames += n
        self.last = img

    def hold(self, s: Svg, seconds: float, size: Optional[Tuple[int, int]] = None, view=None) -> None:
        self.frame(s, max(1, round(seconds * FPS)), size, view)
        self.still()

    def anim(self, seconds: float, draw: Callable[[float], Svg]) -> None:
        """
        draw(u) for u from 0 to 1
        """
        n = max(2, round(seconds * FPS))
        for k in range(n):
            self.frame(draw(k / (n - 1)))
        self.still()

    def still(self) -> None:
        if self.stills and self.last is not None:
            from PIL import Image
            os.makedirs(self.stills, exist_ok=True)
            name = os.path.splitext(os.path.basename(self.path))[0]
            Image.fromarray(self.last).save(os.path.join(self.stills, f"{name}_{self.scenes:02d}.png"))
            self.scenes += 1

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {self.path}")
        print(f"Saved {os.path.normpath(self.path)}: {self.frames / FPS:.1f} s, {self.frames} frames")


# ------------------------------------------------------------------ drawing helpers
def title(s: Svg, text: str, *lines: str) -> None:
    s.text(MARGIN, 44, text, size=30, color=INK, weight="bold", halo=False)
    for k, line in enumerate(lines):
        s.text(MARGIN, 80 + 28 * k, line, size=20, color=MUTED, halo=False)


def heading(path, times, t: float, default: float) -> float:
    for dt in (0.05, 0.2, 0.5, 1.0, 2.0, 4.0):
        a, b = at(path, times, t - dt), at(path, times, t + dt)
        if dist(a, b) > 1e-6:
            return math.atan2(b[1] - a[1], b[0] - a[0])
    return default


def robot(s: Svg, p, yaw: float, color, label: str, label_color, below: bool) -> None:
    draw_robot(s, p, yaw, color)
    if below:
        s.text(X(p[0]), Y(p[1]) + m(1.0) + 30, label, size=24, color=label_color, anchor="middle", weight="bold")
    else:
        s.text(X(p[0]) - m(1.0) - 10, Y(p[1]) + 8, label, size=24, color=label_color, anchor="end", weight="bold")


def robots_at(s: Svg, a=A_START_C, a_yaw=0.0, b=B_START_C, b_yaw=-math.pi / 2) -> None:
    robot(s, a, a_yaw, GREEN, "A", DARKGREEN, True)
    robot(s, b, b_yaw, PURPLE, "B", DARKPURPLE, False)


def ghost(s: Svg, p, color, strong: bool = True) -> None:
    if strong:
        draw_robot(s, p, 0.0, color, ghost=True)
    else:
        s.circle(p, m(1.0) - 2, stroke=rgb(color, 0.45), width=2, dash="5 5")


def dist_line(s: Svg, p, q, color, width=4, dash="") -> None:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    s.add(f'<line x1="{X(p[0]):.1f}" y1="{Y(p[1]):.1f}" x2="{X(q[0]):.1f}" y2="{Y(q[1]):.1f}" stroke="{rgb(color)}" '
          f'stroke-width="{width}"{d}/>')


def trail(s: Svg, path, times, tau: float, color, every: float = 0.2) -> None:
    t = 0.0
    while t <= tau + 1e-9:
        s.circle(at(path, times, t), 2.6, fill=rgb(color))
        t += every


def corner_text(s: Svg, text: str, color=INK) -> None:
    s.text(X(W_MAP) - 10, Y(H_MAP) + 40, text, size=24, color=color, anchor="end")


def check_frame(s: Svg, path, times, tau: float, window: float, conflict_d: float = 2.3) -> Tuple[float, int]:
    """
    the check at time tau: A where its path says, B at tau + eta for eta in {-W, 0, +W}; returns the closest d
    """
    a = at(path, times, tau)
    qs = [(eta, pred_b(tau + eta)) for eta in (-window, 0.0, window)]
    best = min(qs, key=lambda e: dist(a, e[1]))
    for eta, q in qs:
        if eta != 0.0:
            ghost(s, q, PURPLE, strong=False)
            s.text(X(q[0]) + m(1.0) + 6, Y(q[1]) + 6, f"η = {eta:+g} s", size=15, color=DARKPURPLE)
    ghost(s, qs[1][1], PURPLE)
    ghost(s, a, GREEN)
    for eta, q in qs:
        if eta != best[0]:
            dist_line(s, a, q, (150, 150, 160), 1.5, "4 4")
    d = dist(a, best[1])
    dist_line(s, a, best[1], DISC_RED if d < conflict_d else INK, 4)
    return d, best[0]


# ------------------------------------------------------------------ TimedDijkstra
def td_video(out: str, stills: Optional[str]) -> None:
    steps = td.timed_dijkstra()
    first, last = steps[0], steps[-1]
    P0, T0, P1, T1 = first["path"], first["times"], last["path"], last["times"]
    c, add = first["conflict"], first["add"]
    k = next(k for k, p in enumerate(B_PATH) if p[1] <= 6.0)
    t_cross = B_TIMES[k - 1] + (B_PATH[k - 1][1] - 6.0) / (B_PATH[k - 1][1] - B_PATH[k][1]) * (B_TIMES[k] - B_TIMES[k - 1])
    v = Video(out, stills)

    # intro
    s = Svg()
    title(s, "TimedDijkstra: avoid B by changing the path",
          "A (green) plans to its goal. B (purple) has shared its path and drives it at 1.6 m/s.",
          "TimedDijkstra predicts where B will be and bends A's path around it. A never stops to wait.")
    scene(s)
    draw_dots(s, B_PATH, PURPLE)
    robots_at(s)
    draw_time(s, "Time: 0.0 s")
    legend(s, [("robot", GREEN, "robot A (planning)"), ("robot", PURPLE, "robot B"), ("dots", PURPLE, "shared path of B"),
               ("goal", GREEN, "goal of A")])
    v.hold(s, 5)

    # step 1: Dijkstra
    def s1(u: float) -> Svg:
        s = Svg()
        header(s, 1, "Plan: Dijkstra on the inflated map",
               f"The map is inflated by 1.1 m; Dijkstra gives the shortest path to the goal: {first['length']:.2f} m.",
               "This is the path A would take if B were not there.")
        scene(s)
        draw_dots(s, B_PATH, PURPLE, alpha=0.45)
        draw_dots(s, P0[:1 + int(u * (len(P0) - 1))], GREEN)
        robots_at(s)
        draw_time(s, "Time: 0.0 s")
        legend(s, [("dots", GREEN, "path of A"), ("dots", PURPLE, "shared path of B")])
        return s

    v.anim(3, s1)
    v.hold(s1(1), 2)

    # step 2: times along A's path
    def s2(u: float) -> Svg:
        s = Svg()
        header(s, 2, "Give every point of A's path a time",
               "t_n = σ_n / 1.6 m/s: the length of the path up to point n, divided by the speed.",
               f"Example: x = 8.125 m is 6.5 m along the path → 6.5 / 1.6 = 4.06 s. Goal: "
               f"{first['length']:.2f} / 1.6 = {T0[-1]:.2f} s.")
        scene(s)
        draw_dots(s, B_PATH, PURPLE, alpha=0.45)
        draw_dots(s, P0, GREEN)
        robots_at(s)
        draw_ticks(s, P0, T0, GREEN, 2, 0, -14, anchor="middle", until=u * T0[-1] + 1e-6)
        draw_time(s, "Time: 0.0 s")
        legend(s, [("dots", GREEN, "path of A"), ("tick", GREEN, "A every 1 s")])
        return s

    v.anim(3, s2)
    v.hold(s2(1), 2)

    # step 3: where B will be
    b_end = B_TIMES[-1]

    def s3(u: float) -> Svg:
        tau = u * (b_end + 0.5)
        s = Svg()
        header(s, 3, "Predict where B will be",
               "p_B(τ) = P_B( min(σ_now + 1.6·τ, σ_end) ): B along its shared path at 1.6 m/s, then it stays at its end.",
               f"Example: after 3 s B is 1.6 × 3 = 4.8 m down its path, at ({pred_b(3)[0]:.2f}, {pred_b(3)[1]:.2f}).")
        scene(s)
        draw_dots(s, B_PATH, PURPLE)
        draw_dots(s, P0, GREEN)
        draw_ticks(s, P0, T0, GREEN, 2, 0, -14, anchor="middle")
        draw_ticks(s, B_PATH, B_TIMES, PURPLE, 2, -14, 7, anchor="end", until=tau + 1e-6)
        robots_at(s)
        ghost(s, pred_b(tau), PURPLE)
        draw_time(s, f"Time: {tau:.1f} s")
        legend(s, [("ghost", PURPLE, "B predicted at this time"), ("tick", PURPLE, "B every 1 s"),
                   ("tick", GREEN, "A every 1 s")])
        return s

    v.anim(4.5, s3)
    v.hold(s3(1), 1.5)

    # step 4: the check, up to the first conflict
    def s4(u: float, done: bool = False) -> Svg:
        tau = u * c["t"]
        s = Svg()
        header(s, 4, "Check: walk along A's path and compare with B",
               "At each point: d = ‖P_n − p_B(t_n + η)‖ with η = −1, 0, +1 s (B a second early or late).",
               f"Conflict if d < 2r = 2.3 m. The first one: t_c = {c['t']:.2f} s, η = {c['eta']:g} s, d = {c['d']:.2f} m.")
        scene(s)
        draw_dots(s, B_PATH, PURPLE, alpha=0.45)
        draw_dots(s, P0, GREEN)
        robots_at(s)
        d, _ = check_frame(s, P0, T0, tau, 1.0)
        a = at(P0, T0, tau)
        if done:
            s.text((X(a[0]) + X(pred_b(tau)[0])) / 2, Y(min(a[1], pred_b(tau)[1])) + m(1.0) + 30, "d < 2r", size=22,
                   color=DISC_RED, anchor="middle", weight="bold")
        corner_text(s, f"d = {d:.2f} m", DISC_RED if d < 2.3 else INK)
        draw_time(s, f"Time: {tau:.2f} s")
        legend(s, [("ghost", GREEN, "A on its path"), ("ghost", PURPLE, "B predicted (η = 0)"),
                   ("line", INK, "closest of η = −1, 0, +1")])
        return s

    v.anim(4.5, s4)
    v.hold(s4(1, True), 3)

    # step 5: 9 discs
    def s5(u: float, done: bool = False) -> Svg:
        n = len(add) if done else 1 + min(len(add) - 1, int(u * len(add)))
        s = Svg()
        header(s, 5, f"Block where B will be: {len(add)} discs",
               f"C = {{ p_B(t_c + q) : q = −1, −0.75, …, +1 s }}: B from {add[0]['t']:.2f} s to {add[-1]['t']:.2f} s.",
               "Disc radius 1.3 m; Dijkstra inflates it by 1.1 m (inflated boundary): A's center keeps 2.4 m away.")
        scene(s)
        draw_dots(s, B_PATH, PURPLE, alpha=0.45)
        draw_discs(s, [d["c"] for d in add[:n]])
        draw_dots(s, P0, GREEN)
        robots_at(s)
        if not done:
            q = add[n - 1]
            ghost(s, q["c"], PURPLE)
            s.text(X(q["c"][0]) + m(DISC_RADIUS + INFL) + 12, Y(q["c"][1]) + 6, f"B at {q['t']:.2f} s", size=19,
                   color=DISC_RED, weight="bold")
            draw_time(s, f"Time: {q['t']:.2f} s")
        else:
            s.text(X(10) + m(DISC_RADIUS + INFL) + 12, Y(6.0) + 6, f"{len(add)} discs, 0.25 s apart", size=20,
                   color=DISC_RED, weight="bold")
            draw_time(s, f"Time: {add[0]['t']:.2f}–{add[-1]['t']:.2f} s")
        legend(s, [("disc", DISC_RED, "B's predicted position"), ("ring", DISC_RED, "inflated boundary"),
                   ("dots", GREEN, "old path of A")])
        return s

    v.anim(4.5, s5)
    v.hold(s5(1, True), 2.5)

    # step 6: plan again
    def s6(u: float, ticks: float = 0.0) -> Svg:
        s = Svg()
        header(s, 6, "Plan again on the map with the discs",
               f"The crossing is closed, so Dijkstra goes around the top: {last['length']:.2f} m.",
               f"Times again: {last['length']:.2f} / 1.6 = {T1[-1]:.2f} s to the goal.")
        scene(s, f"goal A, arrive {T1[-1]:.2f} s" if ticks >= 1 else "goal A")
        draw_dots(s, B_PATH, PURPLE, alpha=0.45)
        draw_discs(s, last["discs"])
        draw_dots(s, P0, GREEN, alpha=0.3)
        draw_dots(s, P1[:1 + int(u * (len(P1) - 1))], GREEN, r=0.07)
        robots_at(s)
        if ticks > 0:
            draw_ticks(s, P1, T1, GREEN, 5, -14, 7, anchor="end", until=ticks * T1[-1] + 1e-6)
        draw_time(s, "Time: 0.0 s")
        legend(s, [("dots", GREEN, "new path of A"), ("faded", GREEN, "old path"),
                   ("disc", DISC_RED, "B's predicted position"), ("tick", GREEN, "A every 1 s")])
        return s

    v.anim(3, s6)
    v.anim(2, lambda u: s6(1, u))
    v.hold(s6(1, 1), 1.5)

    # step 6: check again
    cl = closest(P1, T1, 1.0)

    def s7(u: float, done: bool = False) -> Svg:
        tau = u * T1[-1]
        s = Svg()
        header(s, 6, "Check again (steps 2–4) on the new path",
               "No point of the new path has d < 2r → done after 1 repair (at most 8 repairs;",
               "if the discs close every way, the last path is kept and the conflict is left).")
        scene(s)
        draw_dots(s, B_PATH, PURPLE, alpha=0.45)
        draw_discs(s, last["discs"])
        draw_dots(s, P1, GREEN, r=0.07)
        robots_at(s)
        lo = min(min(dist(at(P1, T1, t), pred_b(t + e)) for e in (-1, 0, 1)) for t in np.linspace(0, tau, 60))
        check_frame(s, P1, T1, tau, 1.0)
        corner_text(s, f"closest so far: {lo:.2f} m" + (" ≥ 2r" if done else ""))
        draw_time(s, f"Time: {tau:.2f} s")
        legend(s, [("ghost", GREEN, "A on its new path"), ("ghost", PURPLE, "B predicted (η = 0)"),
                   ("line", INK, "closest of η = −1, 0, +1")])
        return s

    v.anim(6, s7)
    v.hold(s7(1, True), 2)

    # result: both drive
    t_end = T1[-1] + 0.5

    def s8(u: float) -> Svg:
        tau = u * t_end
        s = Svg()
        title(s, "Result: A drives the detour",
              f"B passes the crossing at {t_cross:.2f} s while A is in the top corridor.",
              f"A arrives at {T1[-1]:.2f} s (straight path without B: {T0[-1]:.2f} s).")
        scene(s)
        draw_dots(s, B_PATH, PURPLE, alpha=0.45)
        draw_dots(s, P1, GREEN, r=0.07)
        trail(s, P1, T1, min(tau, T1[-1]), TRAIL)
        trail(s, B_PATH, B_TIMES, min(tau, B_TIMES[-1]), LIGHTPURPLE)
        a, b = at(P1, T1, tau), pred_b(tau)
        robots_at(s, a, heading(P1, T1, min(tau, T1[-1] - 0.01), 0.0), b,
                  heading(B_PATH, B_TIMES, min(tau, B_TIMES[-1] - 0.01), -math.pi / 2))
        corner_text(s, f"distance A–B: {dist(a, b):.1f} m")
        draw_time(s, f"Time: {tau:.1f} s")
        legend(s, [("dots", TRAIL, "trajectory of A"), ("dots", LIGHTPURPLE, "trajectory of B"),
                   ("dots", GREEN, "path of A")])
        return s

    v.anim(t_end / 2, s8)
    v.hold(s8(1), 3)
    v.close()


# ------------------------------------------------------------------ space-time A*
def b_line_until(P: Proj, tau: float):
    prims = []
    ts = np.arange(0, tau + 1e-9, 0.25)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        a, b = pred_b(t0), pred_b(t1)
        prims.append((P.depth((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (t0 + t1) / 2) - 0.01,
                      f'<line x1="{P(*a, t0)[0]:.1f}" y1="{P(*a, t0)[1]:.1f}" x2="{P(*b, t1)[0]:.1f}" '
                      f'y2="{P(*b, t1)[1]:.1f}" stroke="{rgb(PURPLE)}" stroke-width="3"/>'))
    return prims


def cut(rd, tau: float):
    """
    A's path and times up to tau (the last point interpolated)
    """
    path, times = rd["path"], rd["times"]
    n = sum(1 for t in times if t <= tau)
    p, t = list(path[:n]), list(times[:n])
    if n < len(path) and tau > t[-1]:
        p.append(at(path, times, tau))
        t.append(tau)
    return dict(path=p, times=t)


def zoom(view, size):
    """
    view (x, y, w, h) grown to the frame's aspect ratio around its center
    """
    x, y, w, h = view
    w2, h2 = max(w, h * W / H), max(h, w * H / W)
    return x - (w2 - w) / 2, y - (h2 - h) / 2, w2, h2


def board_views(size):
    """
    the zooms of the plan board scene: (from, to, hold seconds)
    """
    full = zoom((0, 0, *size), size)
    left = zoom((0, 0, st.CANVAS_W, size[1]), size)
    pad = 24
    panel = zoom((st.CANVAS_W + 4 - pad, Y(H_MAP) - pad, st.BOARD_W - 24 + 2 * pad, m(H_MAP) + 2 * pad), size)
    return [(full, left, 4.5), (left, panel, 7)]


def st_video(out: str, stills: Optional[str]) -> None:
    rd = space_time()[-1]
    path, times, waits = rd["path"], rd["times"], rd["waits"]
    w0 = waits[0]
    wait_total = sum(w["to"] - w["start"] for w in waits)
    straight = td.timed_dijkstra()
    cl = closest(path, times, WINDOW)
    v = Video(out, stills)

    # intro
    s = Svg()
    title(s, "Space-time A*: avoid B by waiting",
          "A searches over states (cell, time). The cells where B will be are blocked per 1 s bin.",
          "So A can keep the short path and wait in front of the crossing until B has passed.")
    scene(s)
    draw_dots(s, B_PATH, PURPLE)
    robots_at(s)
    draw_time(s, "Time: 0.0 s")
    legend(s, [("robot", GREEN, "robot A (planning)"), ("robot", PURPLE, "robot B"), ("dots", PURPLE, "shared path of B"),
               ("goal", GREEN, "goal of A")])
    v.hold(s, 5)

    # step 1: states (3D, turning)
    col = w0["p"]
    v.hold(st.build_step1(col, 0.0, False), 2)
    v.hold(st.build_step1(col), 2.5)
    v.anim(3, lambda u: st.build_step1(col, u))
    v.anim(3, lambda u: st.build_step1(col, 1 - u))

    # step 2: what A reads from the plan board; wider than the frame, so: all of it, the map at full size, the board
    board, size = st.build_step2_board(), (st.CANVAS_W + st.BOARD_W, st.CANVAS_H)
    v.hold(board, 3, size)
    for a, b, seconds in board_views(size):
        n = round(1.2 * FPS)
        for k in range(n):
            e = (k / (n - 1)) ** 2 * (3 - 2 * k / (n - 1))  # eased
            v.frame(board, 1, size, tuple(p + (q - p) * e for p, q in zip(a, b)))
        v.hold(board, seconds, size, b)

    # step 2a: the time window of bin 4 and B's positions in it; 2b: their discs; 2c: the blocked cells
    n_samples = len(st.bin_samples(st.STEP2_BIN))
    v.hold(st.build_step2a(rd, n_shown=0), 2)
    v.anim(4.5, lambda u: st.build_step2a(rd, n_shown=int(round(u * n_samples))))
    v.hold(st.build_step2a(rd), 3)
    n_pos = len(rd["bin_discs"][st.STEP2_BIN])
    v.anim(3, lambda u: st.build_step2b(rd, n_shown=int(round(u * n_pos)), dims=False))
    v.hold(st.build_step2b(rd), 4)
    v.anim(3, lambda u: st.build_step2c(rd, n_discs=max(1, int(round(u * n_pos))), examples=False))
    v.hold(st.build_step2c(rd), 5)

    # step 2: one bin after the other (2D)
    def s2(tau: float) -> Svg:
        b = min(int(tau), 8)
        lst = rd["bin_discs"][b]
        s = Svg()
        header(s, "2d", "Every bin the same way, one after the other",
               "Bin b is blocked by B's predicted positions from b − 0.25 to b + 1.25 s (0.25 s apart, 7 positions):",
               f"the bin itself ± {WINDOW:g} s.")
        scene(s)
        draw_dots(s, B_PATH, PURPLE, alpha=0.45)
        draw_discs(s, [d["c"] for d in lst])
        draw_dots(s, straight[0]["path"], GREEN, alpha=0.35)
        robots_at(s)
        ghost(s, pred_b(tau), PURPLE)
        closed = not rd["blocked"][b][td.cell_of((0, 6.0))[1]].all()
        corner_text(s, f"bin {b}: crossing {'closed' if closed else 'open'}", DISC_RED if closed else DARKGREEN)
        draw_time(s, f"Time: {tau:.1f} s (bin {b})")
        legend(s, [("disc", DISC_RED, "B's predicted position"), ("ring", DISC_RED, "inflated boundary"),
                   ("ghost", PURPLE, "B now (predicted)"), ("faded", GREEN, "straight path of A")])
        return s

    v.anim(9 * 1.2, lambda u: s2(u * 8.99))
    v.hold(s2(8.99), 1)

    # step 2d (3D): the bins stacked
    v.anim(6, lambda u: st.build_step2d(rd, u * NUM_BINS))
    v.anim(3, lambda u: st.build_step2d(rd, NUM_BINS, u))
    v.anim(3, lambda u: st.build_step2d(rd, NUM_BINS, 1 - u))

    # step 3: moves and the wait (3D close-up)
    v.hold(build_step3(rd, w0, 0, 0, False), 1)
    for n in range(1, 9):
        v.hold(build_step3(rd, w0, n, 0, False), 0.45)
    v.anim(1, lambda u: build_step3(rd, w0, 8, u, False))
    v.hold(build_step3(rd, w0), 3.5)

    # step 4: A* expands states
    n_exp = len(rd["expanded"])
    v.anim(8, lambda u: build_step4(rd, w0, max(1, int(round(u * n_exp)))))
    v.hold(build_step4(rd, w0), 3)

    # step 5: A's row over time (the 2d stack cut along A's row), A's plan drawn as time goes on
    v.anim(6, lambda u: st.build_step5_row(rd, u * times[-1]))
    v.hold(st.build_step5_row(rd), 3.5)

    # step 5 (3D): A's path in space and time
    def s5b(tau: float, turn: float = 0.0) -> Svg:
        s = Svg()
        header(s, 5, "Trace back (in space and time)",
               "A's path climbs in time; where it goes straight up, A stays in its cell (a wait).",
               f"It waits below B's blocked cells and crosses after B has passed ({wait_total:.2f} s of waiting).")
        P = Proj(VIEW[0] - 22 * turn, VIEW[1], VIEW[2], BOX3, CORNERS3)
        floor_3d(s, P, path)
        time_axis(s, P)
        paint(s, slabs(P, rd["bin_discs"]) + b_line_until(P, NUM_BINS) + a_line(P, cut(rd, tau)))
        if tau >= times[-1]:
            end = P(*path[-1], times[-1])
            s.text(end[0] + 10, end[1] - 8, f"A arrives, {rd['arrive']:.2f} s", size=18, color=DARKGREEN, weight="bold")
        if tau >= waits[0]["start"]:
            q = P(*waits[0]["p"], waits[0]["start"])
            s.text(q[0] - 12, q[1] + 4, "wait", size=18, color=WAIT_TEXT, anchor="end", weight="bold")
        legend3(s, [("line", GREEN, "A over time"), ("line", AMBER, "A waits"), ("line", PURPLE, "B over time (predicted)"),
                    ("slab", DISC_RED, "blocked in a bin")])
        return s

    v.anim(5, lambda u: s5b(u * times[-1]))
    v.anim(3, lambda u: s5b(times[-1], u))
    v.anim(3, lambda u: s5b(times[-1], 1 - u))

    # step 5 (2D): trace back on the map
    def s5(u: float, rings: bool = False) -> Svg:
        s = Svg()
        header(s, 5, "Trace back from the goal: a repeated cell is a wait",
               f"A waits {waits[0]['start']:.2f}–{waits[0]['to']:.2f} s and {waits[1]['start']:.2f}–{waits[1]['to']:.2f} s "
               f"({wait_total:.2f} s) in front of the crossing, then goes straight on.",
               f"Path {rd['length']:.2f} m (same as without B),  arrival {straight[0]['times'][-1]:.2f} s → {rd['arrive']:.2f} s.")
        scene(s, f"goal A, arrive {rd['arrive']:.2f} s" if rings else "goal A")
        draw_dots(s, B_PATH, PURPLE, alpha=0.45)
        n = int(u * (len(path) - 1))
        draw_dots(s, path[len(path) - 1 - n:], GREEN, r=0.07)
        robots_at(s)
        if rings:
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
                       size=18, color=WAIT_TEXT, anchor="middle", weight="bold")
        draw_time(s, "Time: 0.0 s")
        legend(s, [("dots", GREEN, "path of A"), ("waitring", AMBER, "wait"), ("tick", GREEN, "A every 1 s"),
                   ("dots", PURPLE, "shared path of B")])
        return s

    v.anim(3, s5)
    v.hold(s5(1, True), 3)

    # step 6: the judge
    def s6(tau: float, done: bool = False) -> Svg:
        s = Svg()
        header(s, 6, "Judge: check again as TimedDijkstra does",
               f"Same check with η ∈ {{−{WINDOW:g}, 0, +{WINDOW:g}}} s. If d < 2r, add discs and search again (at most 4 times).",
               f"Closest: A at {cl['t']:.2f} s, B at {cl['t'] + cl['eta']:.2f} s (η = {cl['eta']:g} s), d = {cl['d']:.2f} m"
               .replace("= -", "= −") + " ≥ 2r → the path is kept.")
        scene(s)
        draw_dots(s, B_PATH, PURPLE, alpha=0.45)
        draw_dots(s, path, GREEN)
        robots_at(s)
        d, _ = check_frame(s, path, times, tau, WINDOW)
        if done:
            a, q = cl["p"], cl["q"]
            s.text((X(a[0]) + X(q[0])) / 2, Y(max(a[1], q[1])) - m(1.0) - 16, "d ≥ 2r", size=22, color=INK,
                   anchor="middle", weight="bold")
        corner_text(s, f"d = {d:.2f} m")
        draw_time(s, f"Time: {tau:.2f} s")
        legend(s, [("ghost", GREEN, "A on its path"), ("ghost", PURPLE, "B predicted (η = 0)"),
                   ("line", INK, "closest of η = −0.5, 0, +0.5")])
        return s

    v.anim(cl["t"] / 1.5, lambda u: s6(u * cl["t"]))
    v.hold(s6(cl["t"], True), 3)
    v.anim((times[-1] - cl["t"]) / 3, lambda u: s6(cl["t"] + u * (times[-1] - cl["t"])))
    v.hold(s6(times[-1]), 1)

    # result: both drive, A waits
    t_end = times[-1] + 0.5

    def s7(u: float) -> Svg:
        tau = u * t_end
        s = Svg()
        title(s, "Result: A waits, then crosses behind B",
              f"A waits {wait_total:.2f} s in front of the crossing and arrives at {rd['arrive']:.2f} s on the {rd['length']:.2f} m path.",
              f"Without B: {straight[0]['times'][-1]:.2f} s. TimedDijkstra (detour, no waiting): {straight[-1]['times'][-1]:.2f} s.")
        scene(s)
        draw_dots(s, B_PATH, PURPLE, alpha=0.45)
        draw_dots(s, path, GREEN, r=0.07)
        trail(s, path, times, min(tau, times[-1]), TRAIL)
        trail(s, B_PATH, B_TIMES, min(tau, B_TIMES[-1]), LIGHTPURPLE)
        a, b = at(path, times, tau), pred_b(tau)
        waiting = next((w for w in waits if w["start"] <= tau < w["to"]), None)
        if waiting:
            s.circle(a, m(1.0) + 8, stroke=rgb(AMBER), width=8)
            s.text(X(a[0]), Y(a[1]) - m(1.0) - 20, f"waiting until {waiting['to']:.2f} s", size=19, color=WAIT_TEXT,
                   anchor="middle", weight="bold")
        robots_at(s, a, heading(path, times, min(tau, times[-1] - 0.01), 0.0), b,
                  heading(B_PATH, B_TIMES, min(tau, B_TIMES[-1] - 0.01), -math.pi / 2))
        corner_text(s, f"distance A–B: {dist(a, b):.1f} m")
        draw_time(s, f"Time: {tau:.1f} s")
        legend(s, [("dots", TRAIL, "trajectory of A"), ("dots", LIGHTPURPLE, "trajectory of B"),
                   ("waitring", AMBER, "A waits"), ("dots", GREEN, "path of A")])
        return s

    v.anim(t_end / 1.5, s7)
    v.hold(s7(1), 3)
    v.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--which", nargs="+", choices=["td", "st"], default=["td", "st"])
    parser.add_argument("--stills", default=None, help="also save the last frame of every scene as PNG here")
    args = parser.parse_args()
    if "td" in args.which:
        td_video(os.path.join(ROOT, "timedijkstra", "video_explaination", "timed_dijkstra_explained.mp4"), args.stills)
    if "st" in args.which:
        st_video(os.path.join(ROOT, "st_astar", "video_explaination", "st_astar_explained.mp4"), args.stills)


if __name__ == "__main__":
    main()
