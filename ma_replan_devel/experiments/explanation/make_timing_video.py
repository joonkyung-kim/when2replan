"""
    What --timing tracker changes (shared_plans.TIMING = "tracker", ma_replan/unicycle_tracker.py) and how it runs,
    on merit_shared with 4 robots, seed 0:
      0. one replan from the start: the bids and the token, the 0.9 s on the old path, Dijkstra from the end of it
         and the red discs where the new path meets the shared paths of the others
      1. the sender: the times attached to a shared path, DWA's 0.1 s steps on the committed part and the rollout of
         the unicycle tracker from p_hat, against SPEED (1.6 m/s) and where the robot really was
      2. the receiver: the point of the shared path nearest to where the sender is seen is "now", and the position
         tau later is the point whose time is tau later, against the old 1.6 m/s from that point and the true position
      3. the run: the replay with the +1 s / +2 s / +3 s predictions of every robot from its timetable

    Everything is drawn from the recorded runs (experiments/explanation/record.py) and the replays of
    experiments/token_replan.py. The times of the shared paths are computed again from the robot states of the replay
    and checked against the recorded ones, and so are the mean prediction errors of the log.

    python3 -m experiments.explanation.make_timing_video   # -> video/explanation/timing_tracker_explained.mp4
    python3 -m experiments.explanation.make_timing_video --stills DIR
"""

from __future__ import annotations

import argparse
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

from ma_replan import pygame_visualizer as pv  # noqa: E402
from ma_replan import shared_plans as shared  # noqa: E402
from ma_replan import unicycle_tracker as ut  # noqa: E402
from ma_replan.paths import OUTPUT_DIR  # noqa: E402
from experiments.explanation.record import CACHE_DIR  # noqa: E402
from experiments.explanation.make_repair_replay import (  # noqa: E402
    DISC_RED, DT, FPS, HEIGHT, INK, MUTED, OUT_DIR, PANEL_BG, PANEL_W, WIDTH, Fonts, color_of, cross, dashed_circle,
    draw_discs, label, m, polyline, px)

VARIANT = "merit_shared"
NUM_ROBOTS = 4
LATENCY = 9  # steps of the committed part
HORIZONS = (1.0, 2.0, 3.0)  # [s] predictions shown
ERROR_HORIZONS = (1.0, 3.0)  # [s] the prediction errors of the log
GOOD = (30, 140, 60)
OLD_GREY = (130, 130, 130)
TRUE_BLACK = (20, 20, 20)
HIGHLIGHT = (255, 236, 179)


# ---------------------------------------------------------------- data

class Run:
    """
    One recorded run: frames of the replay, shared paths (with times in tracker mode), results
    Frame k is the state after step k + 1, so the state at clock c (steps since the reset) is frame c - 1
    """

    def __init__(self, timing: str, num_robots: int = NUM_ROBOTS, variant: str = VARIANT) -> None:
        import navigation_stack_py.gym_env  # noqa: F401, the pickled frames refer to navigation_stack_py.common

        self.timing = timing
        suffix = "" if timing == "speed" else f"_timing{timing}"
        self.num_robots, self.variant = num_robots, variant
        out = OUTPUT_DIR / "token_replan" / f"{num_robots}robot{suffix}"
        with open(out / "replay" / f"{VARIANT}_seed0_data.pkl", "rb") as f:
            self.frames = pickle.load(f)
        with open(out / "replay" / f"{VARIANT}_seed0_map.pkl", "rb") as f:
            self.polygons = pickle.load(f)
        self.rec = load_record(timing, num_robots, variant)
        self.results = {r["robot"]: r for r in yaml.safe_load((out / "results" / f"{VARIANT}_seed0.yaml").read_text())}
        self.states: List[Dict[int, object]] = []
        for frame in self.frames:
            states = {0: frame["robot_state"]}
            for other in frame["other_robots"]:
                states[other["robot_id"]] = other["robot_state"]
            self.states.append(states)
        self.done_step = {r: int(round(self.results[r]["time"] / DT)) for r in self.results}
        self.holders = {}
        for r in self.results.values():
            for c in r["cycles"]:
                self.holders[c["cycle"]] = c["holder"]
        self.committed = {(r["robot"], r["step"]) for r in self.rec["replans"] if r["committed"] is not None}
        self.repairs = {(r["robot"], r["step"]): r for r in self.rec["repairs"]}
        self.posts = self.rec["posts"]
        for post in self.posts:
            post["cum"] = shared.arc_length(post["path"])

    def cycle_log(self, robot: int, cycle: int) -> Optional[dict]:
        return next((c for c in self.results[robot]["cycles"] if c["cycle"] == cycle), None)

    def pos(self, robot: int, clock: int) -> np.ndarray:
        clock = int(np.clip(clock, 1, len(self.frames)))
        return np.array(self.states[clock - 1][robot].pos[:2], dtype=float)

    def visible_post(self, robot: int, clock: int) -> Optional[dict]:
        best = None
        for post in self.posts:
            if post["robot"] == robot and post["step"] < clock:
                best = post
        return best

    def nearest(self, robot: int, clock: int) -> Tuple[Optional[dict], int]:
        post = self.visible_post(robot, clock)
        if post is None:
            return None, 0
        return post, int(np.argmin(np.linalg.norm(post["path"] - self.pos(robot, clock), axis=1)))

    def predict(self, robot: int, clock: int, tau: float, timing: Optional[str] = None) -> np.ndarray:
        """
        PlanBoard.predict: where robot is tau [s] after clock, as the others see it at clock
        :param timing: "tracker" (the times of the shared path) or "speed" (SPEED from the nearest point)
        """
        timing = self.timing if timing is None else timing
        seen = self.pos(robot, clock)
        post, n = self.nearest(robot, clock)
        if post is None or self.done_step[robot] < clock:
            return seen
        path, cum = post["path"], post["cum"]
        if timing == "tracker":
            t = post["times"]
            q = np.clip(t[n] + tau, t[n], t[-1])
            return np.array([np.interp(q, t, path[:, 0]), np.interp(q, t, path[:, 1])])
        s = np.clip(cum[n] + shared.SPEED * tau, cum[n], cum[-1])
        return np.array([np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])])

    def prediction_errors(self, timing: Optional[str] = None) -> Dict[float, np.ndarray]:
        """
        SpeedTracker.errors of all robots: every robot predicts every other robot after each step it runs
        """
        errors = {h: [] for h in ERROR_HORIZONS}
        for receiver in range(self.num_robots):
            last = self.done_step[receiver]
            for clock in range(1, last + 1):
                for other in range(self.num_robots):
                    if other == receiver or self.done_step[other] < clock:
                        continue
                    for h in ERROR_HORIZONS:
                        due = clock + int(round(h / DT))
                        if due <= last:
                            errors[h].append(np.linalg.norm(self.pos(other, due) - self.predict(other, clock, h, timing)))
        return {h: np.array(e) for h, e in errors.items()}


def load_record(timing: str, num_robots: int = NUM_ROBOTS, variant: str = VARIANT) -> dict:
    name = f"{variant}_seed0" + ("" if num_robots == NUM_ROBOTS else f"_{num_robots}robot") \
        + ("" if timing == "speed" else f"_timing{timing}") + ".pkl"
    path = CACHE_DIR / name
    if not path.exists():
        from experiments.explanation.record import record

        data = record(variant, 0, num_robots, timing=None if timing == "speed" else timing)
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(data, f)
    with open(path, "rb") as f:
        return pickle.load(f)


class Sent:
    """
    One shared path of the tracker run: its times computed again with the tracker from the state of the replay
    """

    def __init__(self, run: Run, post: dict) -> None:
        self.run = run
        self.robot, self.step = post["robot"], post["step"]
        assert (self.robot, self.step) in run.committed, "a shared path with a committed part"
        self.path, self.times, self.cum = post["path"], post["times"], post["cum"]
        self.t_request = (self.step - LATENCY) * DT  # time of path[0]
        state = run.states[self.step - 1][self.robot]  # the robot's state at the post, as shared.tracker_state reads it
        yaw, speed, turn_rate = float(state.yaw), max(float(state.linear_vel[0]), 0.0), float(state.angular_vel)
        rest, self.rollout = ut.track(self.path[LATENCY:], yaw, speed, turn_rate, fallback_speed=shared.SPEED)
        again = np.concatenate((DT * np.arange(LATENCY), LATENCY * DT + rest))
        assert np.allclose(again, self.times), f"robot {self.robot} step {self.step}: the times are not the same"
        rest_path = self.path[LATENCY:]
        self.off_path = max(float(np.min(np.linalg.norm(rest_path - q, axis=1))) for q in self.rollout[:, :2])
        self.cycle = (self.step - LATENCY) // 10
        later = [p["step"] for p in run.posts if p["robot"] == self.robot and p["step"] > self.step]
        self.used_until = min(later[0] if later else np.inf, run.done_step[self.robot])  # clock

    def at(self, t: float) -> np.ndarray:
        """
        Point of the timetable at t [s] from path[0]
        """
        return np.array([np.interp(t, self.times, self.path[:, 0]), np.interp(t, self.times, self.path[:, 1])])

    def at_speed(self, t: float) -> np.ndarray:
        s = min(shared.SPEED * t, self.cum[-1])
        return np.array([np.interp(s, self.cum, self.path[:, 0]), np.interp(s, self.cum, self.path[:, 1])])

    def true_pos(self, t: float) -> Optional[np.ndarray]:
        """
        Where the robot really was t [s] after path[0], while it used this path
        """
        clock = self.step - LATENCY + int(round(t / DT))
        return self.run.pos(self.robot, clock) if clock <= self.used_until else None

    def true_speeds(self) -> Tuple[np.ndarray, np.ndarray]:
        clocks = np.arange(self.step - LATENCY + 1, int(min(self.used_until, len(self.run.frames))) + 1)
        return (clocks - (self.step - LATENCY)) * DT, np.array([self.run.states[c - 1][self.robot].linear_vel[0] for c in clocks])


def choose_sent(run: Run) -> dict:
    """
    The first replan with red discs whose shared path is used for the longest, after the first cycle (the token of
    the first cycle starts at robot 0, without bids)
    """
    best = None
    for post in run.posts:
        key = (post["robot"], post["step"])
        if key not in run.committed or key not in run.repairs or len(run.repairs[key]["tried"]) < 2:
            continue
        if (post["step"] - LATENCY) // 10 < 2:
            continue
        later = [p["step"] for p in run.posts if p["robot"] == post["robot"] and p["step"] > post["step"]]
        used = min(later[0] if later else np.inf, run.done_step[post["robot"]]) - post["step"]
        if best is None or used > best[0] + 20:
            best = (used, post)
    return best[1]


def choose_moment(run: Run) -> Tuple[int, int, int]:
    """
    (receiver, sender, clock): two robots closest to each other while the sender follows a replanned shared path
    and keeps moving for 3 s
    """
    best = None
    horizon = int(round(HORIZONS[-1] / DT))
    for clock in range(LATENCY + 2, len(run.frames) - horizon):
        for sender in range(NUM_ROBOTS):
            post = run.visible_post(sender, clock)
            if post is None or post["step"] == 0 or run.done_step[sender] < clock + horizon:
                continue
            for receiver in range(NUM_ROBOTS):
                if receiver == sender or run.done_step[receiver] < clock:
                    continue
                d = float(np.linalg.norm(run.pos(sender, clock) - run.pos(receiver, clock)))
                if best is None or d < best[0]:
                    best = (d, receiver, sender, clock)
    return best[1:]


# ---------------------------------------------------------------- drawing

def side_label(layer, font, text: str, at, dx: float, dy: float, color) -> None:
    """
    A label dx [m] right of at, or dx left of it near the right edge of the map
    """
    right = at[0] > pv.WINDOW_WIDTH * 0.7
    label(layer, font, text, (at[0] + (-m(dx) if right else m(dx)), at[1] + m(dy)), color,
          anchor="midright" if right else "midleft")


def fade(layer: pygame.Surface) -> None:
    layer.fill((255, 255, 255, 120))


def tick(layer, center, color, filled: bool, r: int = 9) -> None:
    if filled:
        pygame.draw.circle(layer, (255, 255, 255, 255), center, r + 3)
        pygame.draw.circle(layer, color + (255,), center, r)
    else:
        pygame.draw.circle(layer, (255, 255, 255, 255), center, r + 2)
        pygame.draw.circle(layer, color + (255,), center, r, 3)


def true_dot(layer, center) -> None:
    pygame.draw.circle(layer, (255, 255, 255, 255), center, 9)
    cross(layer, TRUE_BLACK + (255,), center, 7, 4)


def draw_committed(layer, fonts: Fonts, sent: Sent, with_label: bool,
                   start_text: str = "◉ 출발점 (0.9 s): 여기서부터 가상 로봇") -> None:
    part = sent.path[: LATENCY + 1]
    polyline(layer, (255, 255, 255, 255), part, 11)
    polyline(layer, (20, 20, 20, 255), part, 5)
    for p in part[1:-1]:
        pygame.draw.circle(layer, (20, 20, 20, 255), px(p), 4)
    pygame.draw.circle(layer, (255, 255, 255, 255), px(part[0]), 10)
    pygame.draw.circle(layer, (20, 20, 20, 255), px(part[0]), 10, 3)
    pygame.draw.circle(layer, (255, 255, 255, 255), px(part[-1]), 15)
    pygame.draw.circle(layer, (20, 20, 20, 255), px(part[-1]), 15, 5)
    pygame.draw.circle(layer, (20, 20, 20, 255), px(part[-1]), 5)
    if with_label:
        p0, p1 = px(part[0]), px(part[-1])
        side_label(layer, fonts.small, "○ 요청 위치 (시각 0)", p0, 1.2, 2.4, (60, 60, 60))
        side_label(layer, fonts.map, start_text, p1, 1.2, 1.4, (20, 20, 20))


def draw_sender(layer, fonts: Fonts, sent: Sent, j: Optional[int], compare: bool) -> None:
    """
    :param j: rollout steps shown (None: all)
    :param compare: also the ticks at SPEED and the true positions
    """
    fade(layer)
    me = color_of(sent.robot)
    polyline(layer, me + (100,), sent.path, 9)
    roll = sent.rollout if j is None else sent.rollout[: j + 1]
    reached = LATENCY + int(roll[-1, 7])
    polyline(layer, me + (255,), sent.path[LATENCY: reached + 1], 6)
    t_now = LATENCY * DT + (len(roll) - 1) * DT
    # the timetable every 1 s, labels every 5 s
    t_end = sent.times[-1]
    for k in range(1, int(t_end) + 1):
        if k > t_now:
            break
        q = px(sent.at(k))
        tick(layer, q, me, True)
        if k % 5 == 0:
            label(layer, fonts.map, f"{k} s", (q[0] + 16, q[1] - 18), me)
    if compare:
        for k in range(1, int(sent.cum[-1] / shared.SPEED) + 1):
            q = px(sent.at_speed(k))
            tick(layer, q, OLD_GREY, False, 8)
            if k % 5 == 0:
                label(layer, fonts.small, f"{k} s", (q[0] - 16, q[1] + 22), OLD_GREY, anchor="midright")
        for k in range(1, int(t_end) + 2):
            p = sent.true_pos(k)
            if p is not None:
                true_dot(layer, px(p))
                if k % 5 == 0:
                    label(layer, fonts.small, f"{k} s", (px(p)[0] + 14, px(p)[1] + 22), TRUE_BLACK)
    draw_committed(layer, fonts, sent, with_label=not compare)
    if len(roll) > 1:  # where the virtual robot went
        polyline(layer, (20, 20, 20, 255), roll[:, :2], 2)
    if j is not None:
        x, y, yaw, v, w, tx, ty, _ = roll[-1]
        c = px((x, y))
        pygame.draw.line(layer, (90, 90, 90, 255), c, px((tx, ty)), 2)
        pygame.draw.circle(layer, (255, 255, 255, 160), c, m(pv.ROBOT_RADIUS))
        dashed_circle(layer, me + (255,), c, m(pv.ROBOT_RADIUS), 4)
        pygame.draw.line(layer, me + (255,), c, px((x + np.cos(yaw), y + np.sin(yaw))), 5)
        t = px((tx, ty))
        pygame.draw.polygon(layer, (20, 20, 20, 255), [(t[0], t[1] - 11), (t[0] + 11, t[1]), (t[0], t[1] + 11),
                                                       (t[0] - 11, t[1])])
        side_label(layer, fonts.map, "가상 로봇 (시각 계산용, 실제 로봇 아님)", c, 1.3, -1.0, me)


def draw_receiver(layer, fonts: Fonts, run: Run, receiver: int, sender: int, clock: int, now: int) -> None:
    """
    The predictions made at clock, and the sender's true position up to now (>= clock)
    """
    fade(layer)
    me = color_of(sender)
    post, n = run.nearest(sender, clock)
    polyline(layer, me + (110,), post["path"], 9)
    pygame.draw.circle(layer, tuple(pv.AMBER) + (255,), px(run.pos(receiver, now)), m(1.0), 8)
    rp = px(run.pos(receiver, now))
    label(layer, fonts.map, f"robot {receiver} (받는 쪽)", (rp[0] + m(1.2), rp[1] + m(1.2)), color_of(receiver))
    q = px(post["path"][n])
    pygame.draw.circle(layer, (255, 255, 255, 255), q, 13)
    pygame.draw.circle(layer, TRUE_BLACK + (255,), q, 13, 4)
    side_label(layer, fonts.map, f"가장 가까운 점: 시각표 {post['times'][n]:.1f} s = 지금", q, 1.4, 0.5, TRUE_BLACK)
    for h in HORIZONS:
        a, b = px(run.predict(sender, clock, h, "tracker")), px(run.predict(sender, clock, h, "speed"))
        tick(layer, b, OLD_GREY, False, 10)
        tick(layer, a, me, True, 10)
        label(layer, fonts.map, f"+{h:.0f} s", (a[0] + 16, a[1] - 16), me)
        label(layer, fonts.small, f"+{h:.0f} s", (b[0] - 16, b[1] + 20), OLD_GREY, anchor="midright")
        due = clock + int(round(h / DT))
        if due <= now:
            true_dot(layer, px(run.pos(sender, due)))
    sp = px(run.pos(sender, now))
    pygame.draw.circle(layer, me + (255,), sp, m(1.0), 5)


def draw_run(layer, fonts: Fonts, run: Run, clock: int, flashes: Dict[int, int]) -> None:
    layer.fill((0, 0, 0, 0))
    for r in range(NUM_ROBOTS):
        if run.done_step[r] < clock or run.visible_post(r, clock) is None:
            continue
        me = color_of(r)
        points = [run.pos(r, clock)] + [run.predict(r, clock, h) for h in HORIZONS]
        polyline(layer, me + (200,), points, 3)
        for k, p in enumerate(points[1:]):
            pygame.draw.circle(layer, (255, 255, 255, 255), px(p), 10 - 2 * k + 3)
            pygame.draw.circle(layer, me + (255 - 50 * k,), px(p), 10 - 2 * k)
        if flashes.get(r, -1) >= clock:
            p = px(run.pos(r, clock))
            label(layer, fonts.map, f"robot {r}: 경로 + 시각표 공유", (p[0] + m(1.3), p[1] - m(1.3)), me)


# ---------------------------------------------------------------- panel

class Panel:
    def __init__(self, win: pygame.Surface, fonts: Fonts) -> None:
        self.win, self.fonts = win, fonts
        self.x0 = pv.WINDOW_WIDTH
        self.x = self.x0 + 36

    def begin(self, part: int, title: str) -> int:
        pygame.draw.rect(self.win, PANEL_BG, (self.x0, 0, PANEL_W, HEIGHT))
        pygame.draw.line(self.win, (210, 214, 222), (self.x0, 0), (self.x0, HEIGHT), 2)
        y = 28
        self.win.blit(self.fonts.small.render("공유 경로 시각표: --timing tracker", True, MUTED), (self.x, y))
        y += 36
        parts = ["0. 재계획", "1. 시각표 만들기", "2. 받는 쪽 예측", "3. 실제 동작"]
        x = self.x
        for k, name in enumerate(parts):
            active = k == part
            img = (self.fonts.bold if active else self.fonts.text).render(name, True, INK if active else (165, 170, 182))
            if active:
                pygame.draw.rect(self.win, HIGHLIGHT, (x - 8, y - 4, img.get_width() + 16, 40), border_radius=8)
            self.win.blit(img, (x, y))
            x += img.get_width() + 26
        y += 56
        self.win.blit(self.fonts.title.render(title, True, INK), (self.x, y))
        return y + 56

    def lines(self, y: int, lines, step: int = 36) -> int:
        for item in lines:
            if item is None:
                y += step // 2
                continue
            text, col = item[:2]
            font = self.fonts.bold if len(item) > 2 and item[2] else self.fonts.text
            self.win.blit(font.render(text, True, col), (self.x, y))
            y += step
        return y

    def chart(self, y: int, series, t_max: float, title: str, height: int = 250) -> int:
        """
        series: (times, speeds, color, width, dashed)
        """
        f = self.fonts
        self.win.blit(f.bold.render(title, True, INK), (self.x, y))
        y += 40
        left, w, h = self.x + 50, PANEL_W - 130, height
        pygame.draw.rect(self.win, (255, 255, 255), (left, y, w, h))
        v_max = 2.2
        for v in (0.0, 1.0, 2.0):
            yy = y + h - int(v / v_max * h)
            pygame.draw.line(self.win, (225, 228, 235), (left, yy), (left + w, yy), 1)
            self.win.blit(f.small.render(f"{v:.0f}", True, MUTED), (left - 26, yy - 13))
        for t in range(0, int(t_max) + 1, 5):
            xx = left + int(t / t_max * w)
            self.win.blit(f.small.render(f"{t}", True, MUTED), (xx - 8, y + h + 4))
        self.win.blit(f.small.render("v [m/s]", True, MUTED), (left + 8, y + h - 30))
        self.win.blit(f.small.render("t [s]", True, MUTED), (left + w - 40, y + h + 4))
        pygame.draw.rect(self.win, (190, 194, 204), (left, y, w, h), 1)
        for ts, vs, col, width, dashed in series:
            if len(ts) < 2:
                continue
            pts = [(left + int(min(t, t_max) / t_max * w), y + h - int(np.clip(v, 0, v_max) / v_max * h))
                   for t, v in zip(ts, vs)]
            if dashed:
                for a, b in zip(pts[:-1], pts[1:]):
                    length = max(np.hypot(b[0] - a[0], b[1] - a[1]), 1.0)
                    for u in np.arange(0.0, length, 16.0):
                        u1 = min(u + 9.0, length)
                        pygame.draw.line(self.win, col, (a[0] + (b[0] - a[0]) * u / length, a[1] + (b[1] - a[1]) * u / length),
                                         (a[0] + (b[0] - a[0]) * u1 / length, a[1] + (b[1] - a[1]) * u1 / length), width)
            else:
                pygame.draw.lines(self.win, col, False, pts, width)
        return y + h + 40

    def legend(self, y: int, rows) -> None:
        self.win.blit(self.fonts.bold.render("기호", True, INK), (self.x, y))
        y += 42
        s = pygame.Surface((90, 40), pygame.SRCALPHA)
        for draw, text in rows:
            s.fill((0, 0, 0, 0))
            draw(s)
            self.win.blit(s, (self.x, y - 6))
            self.win.blit(self.fonts.small.render(text, True, INK), (self.x + 104, y))
            y += 40


# ---------------------------------------------------------------- the three parts

def draw_replan(layer, fonts: Fonts, run: Run, sent: Sent, stage: int, clock: int, i: int = 0) -> None:
    """
    Part 0 on the map: 0 the token, 1 the 0.9 s on the old path, 2 try i of Dijkstra, 3 the path taken
    """
    fade(layer)
    robot, me = sent.robot, color_of(sent.robot)
    rep = run.repairs[(sent.robot, sent.step)]
    for o in range(NUM_ROBOTS):
        post = run.visible_post(o, clock)
        if o == robot or post is None or run.done_step[o] < clock:
            continue
        polyline(layer, color_of(o) + (110,), post["path"], 9)
        if stage == 0:
            side_label(layer, fonts.map, f"robot {o} 공유 경로", px(run.pos(o, clock)), 1.3, 0.0, color_of(o))
    if stage <= 1:
        old = run.visible_post(robot, clock)
        if old is not None:
            polyline(layer, me + (255,), old["path"], 4)
    pygame.draw.circle(layer, tuple(pv.AMBER) + (255,), px(run.pos(robot, clock)), m(1.0), 8)
    if stage == 0:
        side_label(layer, fonts.map, f"robot {robot}: 토큰 + bid > 0 → 재계획", px(run.pos(robot, clock)), 1.3, -1.3, me)
        return
    if stage >= 2:
        discs = rep["discs"] if stage == 3 else ([] if i == 0 else rep["discs_per_try"][i - 1])
        draw_discs(layer, discs, alpha=110)
        if stage == 2:
            for k in range(i):
                polyline(layer, (120, 120, 120, 140), rep["tried"][k], 3)
            polyline(layer, me + (255,), rep["tried"][i], 6)
            conflict = rep["conflicts"][i]
            if conflict is not None:
                other, t, point = conflict
                cross(layer, DISC_RED + (255,), px(point), 16, 6)
                side_label(layer, fonts.map, f"t ≈ {t:.1f} s에 robot {other}와 2.3 m 안", px(point), 0.8, -0.8, DISC_RED)
        else:
            polyline(layer, me + (255,), sent.path, 7)
    draw_committed(layer, fonts, sent, with_label=stage == 1, start_text="◉ 새 경로 출발점 (0.9 s 뒤 예상 위치)")


def part_replan(out, win, canvas, layer, fonts, run: Run, sent: Sent, still=None) -> None:
    robot, me = sent.robot, color_of(sent.robot)
    rep = run.repairs[(sent.robot, sent.step)]
    cycle = sent.cycle
    request = cycle * 10
    replay = pv.Replay(run.frames, run.polygons)
    for k in range(request):
        replay.draw(canvas, k)
    panel = Panel(win, fonts)
    previous = run.holders.get(cycle - 1)
    bids = {r: run.cycle_log(r, cycle - 1) for r in range(NUM_ROBOTS)}
    mine = run.cycle_log(robot, cycle)
    legend = [
        (lambda d: pygame.draw.line(d, (120, 120, 120, 110), (4, 20), (86, 20), 9), "다른 로봇의 공유 경로 (색 = 로봇)"),
        (lambda d: pygame.draw.line(d, me, (4, 20), (86, 20), 4), f"robot {robot}의 지금 경로 / 새 경로"),
        (lambda d: (pygame.draw.line(d, (20, 20, 20), (12, 20), (68, 20), 5),
                    pygame.draw.circle(d, (255, 255, 255), (12, 20), 8), pygame.draw.circle(d, (20, 20, 20), (12, 20), 8, 3),
                    pygame.draw.circle(d, (255, 255, 255), (72, 20), 13), pygame.draw.circle(d, (20, 20, 20), (72, 20), 13, 4)),
         "요청 위치 ○ → 0.9 s 주행 → 출발점 ◉"),
        (lambda d: pygame.draw.circle(d, DISC_RED + (110,), (45, 20), 16), "빨간 원: 다른 로봇 예측 위치 (장애물로 추가)"),
        (lambda d: cross(d, DISC_RED + (255,), (45, 20), 12, 5), "겹치는 곳"),
    ]

    def frame(stage: int, clock: int, i: int, n: int):
        win.blit(canvas, (0, 0))
        draw_replan(layer, fonts, run, sent, stage, clock, i)
        win.blit(layer, (0, 0))
        win.blit(fonts.time.render(f"Time: {clock * DT:.1f} s", True, (0, 0, 0)), pv.FONT_LOCATION)
        y = panel.begin(0, f"robot {robot}의 재계획 한 번")
        if stage == 0:
            lines = [("1초마다 모든 로봇이 bid를 냄 (단위 m)", INK, True),
                     ("bid = 지금 경로 비용 − 새 경로 비용", INK),
                     ("  지금 경로: 남은 길이 (+100 막힘, +50 겹침)", MUTED),
                     ("  새 경로: 출발점까지 + 새 Dijkstra 길이 (+50 겹침)", MUTED),
                     ("  0.5 m 이하로 좋아지면 0", MUTED), None,
                     (f"① t = {cycle - 1}~{cycle} s의 bid → 다음 토큰", INK, True)]
            if all(b is None for b in bids.values()):
                lines.append(("첫 주기: bid가 없어 robot 0부터 시작", MUTED))
            for r in range(NUM_ROBOTS):
                b = bids[r]
                if b is None:
                    continue
                note = "  (직전 토큰, 제외)" if r == previous else ("  ← 가장 큼 → 토큰" if r == robot else "")
                lines.append((f"robot {r}:  bid {b['bid']:6.2f}{note}", color_of(r)))
            lines += [None, (f"② t = {cycle} s: 토큰을 가진 robot {robot}의 bid", INK, True),
                      (f"지금 경로 {mine['cost_current']:.1f} m" + ("  (겹침 +50 포함)" if mine["conflict"] else "")
                       + ("  (막힘 +100 포함)" if mine["blocked"] else ""), INK),
                      (f"새 경로 {mine['cost_new']:.1f} m", INK),
                      (f"bid {mine['bid']:.1f} > 0 → 재계획 (나머지는 경로 유지)", GOOD, True)]
        elif stage == 1:
            lines = [(f"t = {cycle} s 재계획 요청", INK, True),
                     ("경로 계획에 1 s 걸린다고 봄 (when2replan)", INK),
                     ("그동안 0.9 s는 옛 경로로 계속 주행 (검은 선)", INK),
                     ("→ 새 경로는 0.9 s 뒤 예상 위치 ◉에서 출발", INK),
                     ("◉: 요청 때 DWA가 예측한 0.9 s 뒤 위치", MUTED)]
        else:
            lines = [("Dijkstra: ◉ → 목표, 0.1 m 격자의 최단 경로", INK, True),
                     ("기둥·라이다로 본 로봇은 로봇 반경만큼 부풀린 장애물", MUTED),
                     ("겹침 검사: 새 경로를 시각표(tracker)대로 따라가며", INK),
                     ("다른 로봇의 예측 위치와 2.3 m 안이면 겹침", INK),
                     ("→ 그 로봇의 예측 위치에 빨간 원을 넣고 다시 Dijkstra", INK), None]
            shown = len(rep["tried"]) if stage == 3 else i + 1
            for k in range(shown):
                conflict = rep["conflicts"][k]
                if conflict is None:
                    lines.append((f"시도 {k + 1}: 겹침 없음 → 채택", GOOD, k == shown - 1))
                else:
                    lines.append((f"시도 {k + 1}: t ≈ {conflict[1]:.1f} s robot {conflict[0]}와 겹침 → 빨간 원",
                                  DISC_RED, k == shown - 1))
            if stage == 3:
                if rep["conflicts"][-1] is not None:
                    lines.append(("겹침이 남은 마지막 경로를 사용", DISC_RED))
                lines += [None, (f"t = {sent.step * DT:.1f} s: 이 경로를 공유 → 1부: 시각 붙이기", INK, True)]
        panel.lines(y, lines)
        panel.legend(HEIGHT - 260, legend)
        if still is not None:
            still(win)
            return
        for _ in range(n):
            pv.write_frame(out, win)

    frame(0, request, 0, 100)
    for clock in range(request, sent.step + 1):
        if clock > request:
            replay.draw(canvas, clock - 1)
        if still is None or clock == sent.step:
            frame(1, clock, 0, 3 if clock < sent.step else 50)
    for i in range(len(rep["tried"])):
        frame(2, sent.step, i, 40)
    frame(3, sent.step, 0, 50)


def part_sender(out, win, canvas, layer, fonts, run: Run, sent: Sent, still=None) -> None:
    replay = pv.Replay(run.frames, run.polygons)
    for k in range(sent.step):
        replay.draw(canvas, k)
    time_text = fonts.time.render(f"Time: {sent.step * DT:.1f} s", True, (0, 0, 0))
    panel = Panel(win, fonts)
    me = color_of(sent.robot)
    t_true, v_true = sent.true_speeds()
    t_axis = max(sent.times[-1], t_true[-1] if len(t_true) else 0.0) + 1.0
    roll_t = LATENCY * DT + DT * np.arange(len(sent.rollout))
    pre_t = DT * np.arange(LATENCY + 1)
    pre_v = np.r_[0.0, np.linalg.norm(np.diff(sent.path[: LATENCY + 1], axis=0), axis=1) / DT]
    pre_v[0] = pre_v[1]
    legend = [
        (lambda d: (pygame.draw.line(d, (20, 20, 20), (12, 20), (68, 20), 5),
                    pygame.draw.circle(d, (255, 255, 255), (12, 20), 8), pygame.draw.circle(d, (20, 20, 20), (12, 20), 8, 3),
                    pygame.draw.circle(d, (255, 255, 255), (72, 20), 13), pygame.draw.circle(d, (20, 20, 20), (72, 20), 13, 4)),
         "committed 0.9 s (DWA 예측, 0.1 s 점)"),
        (lambda d: tick(d, (45, 20), me, True), "tracker 시각표 1 s마다"),
        (lambda d: tick(d, (45, 20), OLD_GREY, False, 8), "이전: 1.6 m/s 가정 1 s마다"),
        (lambda d: true_dot(d, (45, 20)), "실제 위치 (DWA 주행) 1 s마다"),
        (lambda d: (dashed_circle(d, me + (255,), (30, 20), 17, 3, 16), pygame.draw.line(d, (90, 90, 90), (30, 20), (76, 20), 2),
                    pygame.draw.polygon(d, (20, 20, 20), [(76, 12), (84, 20), (76, 28), (68, 20)])),
         "가상 로봇과 1.0 m 앞 조향 점"),
        (lambda d: pygame.draw.line(d, (20, 20, 20), (6, 20), (84, 20), 2), "가상 로봇이 실제로 간 궤적"),
    ]

    def frame(j: Optional[int], compare: bool, stage: int, n: int):
        win.blit(canvas, (0, 0))
        draw_sender(layer, fonts, sent, j, compare)
        win.blit(layer, (0, 0))
        win.blit(time_text, pv.FONT_LOCATION)
        y = panel.begin(1, f"robot {sent.robot}이 새 경로에 시각을 붙이기")
        lines = [(f"t = {sent.step * DT:.1f} s에 새 경로 공유 (요청 t = {sent.t_request:.1f} s)", MUTED), None]
        steps = [("① 0 ~ 0.9 s: DWA가 이미 예측한 구간 → 0.1 s 간격", INK, stage == 0),
                 ("② 출발점 ◉부터: unicycle tracker rollout → 각 점 도착 시각", INK, stage == 1),
                 ("③ 경로 점 + 시각을 함께 공유", INK, stage == 2)]
        lines += steps + [None]
        if stage == 1 and j is not None:
            x, y_, yaw, v, w, *_ = sent.rollout[j]
            lines += [(f"t = {roll_t[j]:4.1f} s   v = {v:.2f} m/s   ω = {w:+.2f} rad/s", me, True),
                      ("가상 로봇이 Dijkstra 경로를 따라 달림 (pure pursuit)", INK),
                      ("경로 위 1.0 m 앞 점(◆)을 향해 조향 → 경로를 바짝 따라감", INK),
                      ("경로 점마다: 가상 로봇이 그 점을 지난 시각 = 시각표", INK),
                      ("한계는 DWA와 같음: v ≤ 2.0, |ω| ≤ 2.0, 가속 2.5, 각가속 4.0", MUTED),
                      ("장애물은 보지 않음 (경로가 이미 기둥을 피해 감)", MUTED)]
        elif stage == 0:
            lines += [("이전 방식: 받는 쪽이 1.6 m/s로 간다고 가정", MUTED),
                      ("새 방식: 보내는 쪽이 자기 모델로 시각을 계산", INK),
                      ("(DMA-RRT/CL-RRT의 closed-loop 예측과 같은 구조)", MUTED)]
        else:
            n_pts = len(sent.path)
            lines += [(f"끝 도착: tracker {sent.times[-1]:.1f} s, 1.6 m/s 가정 {sent.cum[-1] / shared.SPEED:.1f} s", INK),
                      (f"보내는 크기: 점 {n_pts}개 × 2 + 시각 {n_pts}개", MUTED),
                      (f"가상 로봇 궤적(검은 선)과 경로의 차이: 최대 {sent.off_path:.2f} m", INK),
                      ("실제 DWA는 가상 로봇보다 느림 (×: 실제 위치)", INK),
                      (f"이 경로 사용: {(sent.used_until - sent.step + LATENCY) * DT:.1f} s 동안 (다음 재계획까지)", MUTED)]
        y = panel.lines(y, lines)
        y += 6
        series = [(pre_t, pre_v, (20, 20, 20), 3, False)]
        upto = len(sent.rollout) if j is None else j + 1
        series.append((roll_t[:upto], sent.rollout[:upto, 3], me, 4, False))
        if compare:
            series.append(([0.0, t_axis], [shared.SPEED, shared.SPEED], OLD_GREY, 3, True))
            series.append((t_true, v_true, (60, 60, 60), 2, False))
        title = "속도: tracker (색), 1.6 가정 (회색 점선), 실제 (검정)" if compare else "tracker 속도 v(t)"
        panel.chart(y, series, t_axis, title, height=220)
        panel.legend(HEIGHT - 300, legend)
        if still is not None:
            still(win)
            return
        for _ in range(n):
            pv.write_frame(out, win)

    frame(0, False, 0, 40)  # the shared path and the committed part
    for j in range(0, len(sent.rollout), 2):
        frame(j, False, 1, 1)
        if still is not None:
            break
    frame(len(sent.rollout) - 1, False, 1, 15)
    frame(None, True, 2, 80)


def part_receiver(out, win, canvas, layer, fonts, run: Run, moment, errors, still=None) -> None:
    receiver, sender, clock = moment
    replay = pv.Replay(run.frames, run.polygons)
    for k in range(clock):
        replay.draw(canvas, k)
    panel = Panel(win, fonts)
    me = color_of(sender)
    post, n = run.nearest(sender, clock)
    legend = [
        (lambda d: (pygame.draw.circle(d, (255, 255, 255), (45, 20), 13), pygame.draw.circle(d, TRUE_BLACK, (45, 20), 13, 4)),
         "보이는 위치에서 가장 가까운 경로 점"),
        (lambda d: tick(d, (45, 20), me, True, 10), "tracker 시각표로 예측 (+1/+2/+3 s)"),
        (lambda d: tick(d, (45, 20), OLD_GREY, False, 10), "이전: 1.6 m/s로 예측"),
        (lambda d: true_dot(d, (45, 20)), "그 시각의 실제 위치"),
    ]

    def frame(now: int, n_frames: int):
        win.blit(canvas, (0, 0))
        draw_receiver(layer, fonts, run, receiver, sender, clock, now)
        win.blit(layer, (0, 0))
        win.blit(fonts.time.render(f"Time: {now * DT:.1f} s", True, (0, 0, 0)), pv.FONT_LOCATION)
        y = panel.begin(2, f"robot {receiver}이 robot {sender}의 위치를 예측")
        lines = [(f"t = {clock * DT:.1f} s, 받은 경로: t = {post['step'] * DT:.1f} s 공유", MUTED), None,
                 ("① 지금 보이는 위치에서 가장 가까운 경로 점", INK),
                 (f"② 그 점의 시각표 시각 {post['times'][n]:.1f} s를 '지금'으로", INK),
                 ("③ τ초 뒤 = 시각표가 그보다 τ 큰 점", INK),
                 ("이전 방식: 그 점에서 1.6·τ m 앞", MUTED),
                 None,
                 ("τ      tracker     1.6 m/s 가정", INK, True)]
        for h in HORIZONS:
            due = clock + int(round(h / DT))
            if due <= now:
                true = run.pos(sender, due)
                a = np.linalg.norm(true - run.predict(sender, clock, h, "tracker"))
                b = np.linalg.norm(true - run.predict(sender, clock, h, "speed"))
                lines.append((f"+{h:.0f} s    {a:5.2f} m      {b:5.2f} m", INK))
            else:
                lines.append((f"+{h:.0f} s       …", MUTED))
        lines += [None, ("이 실행 전체의 평균 예측 오차", INK, True),
                  (f"1 s 뒤: tracker {errors['tracker'][1.0]:.2f} m, 1.6 m/s {errors['speed'][1.0]:.2f} m", INK),
                  (f"3 s 뒤: tracker {errors['tracker'][3.0]:.2f} m, 1.6 m/s {errors['speed'][3.0]:.2f} m", INK),
                  ("(같은 실행의 공유 경로에 두 방식을 적용)", MUTED)]
        panel.lines(y, lines)
        panel.legend(HEIGHT - 220, legend)
        if still is not None:
            still(win)
            return
        for _ in range(n_frames):
            pv.write_frame(out, win)

    frame(clock, 50)
    if still is not None:
        return
    horizon = int(round(HORIZONS[-1] / DT))
    for now in range(clock + 1, clock + horizon + 1):
        replay.draw(canvas, now - 1)
        frame(now, 15 if (now - clock) % 10 == 0 else 1)
    frame(clock + horizon, 50)


def part_run(out, win, canvas, layer, fonts, run: Run, speed_run: Run, still=None) -> None:
    replay = pv.Replay(run.frames, run.polygons)
    panel = Panel(win, fonts)
    flashes: Dict[int, int] = {}
    posts_by_step: Dict[int, List[dict]] = {}
    for post in run.posts:
        if post["step"] > 0:
            posts_by_step.setdefault(post["step"], []).append(post)
    log: List[Tuple[float, int]] = []
    legend = [
        (lambda d: (pygame.draw.line(d, (120, 120, 120), (10, 20), (80, 20), 3),
                    pygame.draw.circle(d, (120, 120, 120), (30, 20), 10), pygame.draw.circle(d, (120, 120, 120), (52, 20), 8),
                    pygame.draw.circle(d, (120, 120, 120), (72, 20), 6)),
         "시각표로 본 +1 / +2 / +3 s 위치 (색 = 로봇)"),
    ]
    for k in range(len(run.frames)):
        clock = k + 1
        replay.draw(canvas, k)
        for post in posts_by_step.get(clock - 1, []):
            flashes[post["robot"]] = clock + 15
            log.append((post["step"] * DT, post["robot"]))
        if still is not None and k < 60:
            continue
        win.blit(canvas, (0, 0))
        draw_run(layer, fonts, run, clock, flashes)
        win.blit(layer, (0, 0))
        win.blit(fonts.time.render(f"Time: {clock * DT:.1f} s", True, (0, 0, 0)), pv.FONT_LOCATION)
        y = panel.begin(3, "merit_shared · 4대 · seed 0")
        holder = run.holders.get(clock // 10)
        if holder is not None:
            pygame.draw.circle(win, color_of(holder), (panel.x + 12, y + 16), 11)
            win.blit(fonts.text.render(f"토큰: robot {holder}", True, INK), (panel.x + 32, y))
        y += 48
        lines = [("모든 로봇이 공유 경로를 시각표로 예측", INK),
                 ("Dijkstra 겹침 검사와 DWA 벌점에 같은 예측 사용", MUTED),
                 ("자기 경로의 시각도 tracker로 계산", MUTED), None,
                 ("최근 공유", INK, True)]
        for t, r in log[-4:][::-1]:
            lines.append((f"t = {t:4.1f} s  robot {r}: 경로 {len(run.visible_post(r, clock)['path']) if run.visible_post(r, clock) else 0}점 + 시각", color_of(r)))
        for _ in range(4 - min(len(log), 4)):
            lines.append(("", INK))
        lines += [None, ("도착 시각 [s]   1.6 m/s 가정   tracker", INK, True)]
        for r in range(NUM_ROBOTS):
            a, b = speed_run.results[r], run.results[r]
            mark = "도착" if clock * DT >= b["time"] - 1e-9 else ""
            lines.append((f"robot {r}            {a['time']:5.1f}           {b['time']:5.1f}  {mark}", color_of(r)))
        lines += [("seed 하나의 결과: 좋고 나쁨은 판단 불가", MUTED)]
        panel.lines(y, lines)
        panel.legend(HEIGHT - 120, legend)
        if still is not None:
            still(win)
            return
        pv.write_frame(out, win)
    for _ in range(30):
        pv.write_frame(out, win)


# ---------------------------------------------------------------- main

def prepare():
    run = Run("tracker")
    speed_run = Run("speed")
    sent = Sent(run, choose_sent(run))
    checked = 0
    for post in run.posts:  # all the shared paths of replans: the times are computed again from the replay
        if post["step"] > 0 and (post["robot"], post["step"]) in run.committed:
            Sent(run, post)
            checked += 1
    errors = {}
    for name, r in (("tracker", run), ("speed", speed_run)):
        e = r.prediction_errors()
        errors[name] = {h: float(np.mean(v)) for h, v in e.items()}
    print(f"times of {checked} shared paths computed again from the replay: same")
    print(f"prediction errors (mean, 1 s / 3 s): tracker {errors['tracker'][1.0]:.2f} / {errors['tracker'][3.0]:.2f} m, "
          f"speed {errors['speed'][1.0]:.2f} / {errors['speed'][3.0]:.2f} m")
    moment = choose_moment(run)
    print(f"sender: robot {sent.robot} at step {sent.step}, receiver moment: {moment}")
    return run, speed_run, sent, moment, errors


def make(out_path: str) -> None:
    run, speed_run, sent, moment, errors = prepare()
    pygame.init()
    fonts = Fonts()
    win = pygame.Surface((WIDTH, HEIGHT))
    canvas = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT))
    layer = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT), pygame.SRCALPHA)
    out = pv.open_video_writer(out_path, WIDTH, HEIGHT, FPS)
    part_replan(out, win, canvas, layer, fonts, run, sent)
    part_sender(out, win, canvas, layer, fonts, run, sent)
    part_receiver(out, win, canvas, layer, fonts, run, moment, errors)
    part_run(out, win, canvas, layer, fonts, run, speed_run)
    out.stdin.close()
    if out.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {out_path}")
    pygame.quit()
    print(f"Saved {out_path}")


def stills(out_dir: str) -> None:
    run, speed_run, sent, moment, errors = prepare()
    pygame.init()
    fonts = Fonts()
    win = pygame.Surface((WIDTH, HEIGHT))
    canvas = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT))
    layer = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT), pygame.SRCALPHA)
    os.makedirs(out_dir, exist_ok=True)
    count = [0]

    def save(surface):
        pygame.image.save(surface, os.path.join(out_dir, f"{count[0]:02d}.png"))
        count[0] += 1

    part_replan(None, win, canvas, layer, fonts, run, sent, still=save)
    part_sender(None, win, canvas, layer, fonts, run, sent, still=save)
    part_receiver(None, win, canvas, layer, fonts, run, moment, errors, still=save)
    part_run(None, win, canvas, layer, fonts, run, speed_run, still=save)
    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stills", type=str, default=None, help="only save a few frames as png here")
    args = parser.parse_args()
    if args.stills:
        stills(args.stills)
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    make(str(OUT_DIR / "timing_tracker_explained.mp4"))


if __name__ == "__main__":
    main()
