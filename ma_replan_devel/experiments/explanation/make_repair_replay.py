"""
    The replay of a merit_shared run (the visualizer of experiments/token_replan.py) that stops at every replan and
    shows what TimedDijkstra does (ma_replan/shared_plans.py):
      1. the shared paths of the others that the robot sees (PlanBoard)
      2. the new path, planned from the end of the committed part (0.9 s ahead)
      3. the rollout: the robot along its path at SPEED, the others along their shared paths at SPEED, until the first
         time a robot comes within CONFLICT_DIST at t - 1 s, t or t + 1 s (HORIZON 15 s)
      4. the red discs around the predicted positions of that robot from t_c - 1 s to t_c + 1 s, and the next path
      5. the path taken (no conflict, or the last path if the discs close the way / after MAX_REPAIRS repairs)
    Robots in conflict at the same time are listed with their distances (shared.TIE_BREAK chooses one of them).

    Everything is drawn from the recorded run (experiments/explanation/record.py), and the conflicts recomputed here
    are checked against the recorded ones.

    With --timing tracker (the run of experiments/token_replan.py --timing tracker), the times along the paths are those
    of the unicycle tracker (ma_replan/unicycle_tracker.py) instead of SPEED: the others along the timetables of their
    shared paths, the robot along the rollout of the tracker from its state at the replan.

    python3 -m experiments.explanation.make_repair_replay --tie_break distance
    -> video/explanation/repair_replay_merit_shared_seed0_tiedistance.mp4
    python3 -m experiments.explanation.make_repair_replay --tie_break order --timing tracker
    -> video/explanation/repair_replay_merit_shared_seed0_timingtracker.mp4
"""

from __future__ import annotations

import argparse
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

from ma_replan import pygame_visualizer as pv  # noqa: E402
from ma_replan import shared_plans as shared  # noqa: E402
from ma_replan.paths import DEVEL_DIR, OUTPUT_DIR  # noqa: E402
from ma_replan import unicycle_tracker as ut  # noqa: E402
from experiments.explanation.record import CACHE_DIR  # noqa: E402

VARIANT = "merit_shared"
NUM_ROBOTS = 4
OUT_DIR = DEVEL_DIR / "video" / "explanation"
FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
PANEL_W = 760
WIDTH, HEIGHT = pv.WINDOW_WIDTH + PANEL_W, pv.WINDOW_HEIGHT
FPS = pv.RENDER_FPS  # the replay runs in real time
DT = pv.CONTROL_TIME_INTERVAL

DISC_RED = (214, 39, 40)
CHECK_GREY = (90, 90, 90)
INK = (31, 42, 68)
MUTED = (110, 118, 135)
PANEL_BG = (246, 247, 250)
ACCEPT = (30, 140, 60)

STEPS = [
    "공유 경로 받기 (PlanBoard)",
    "새 경로 계획 (Dijkstra)",
    "rollout 하며 겹침 검사",
    "빨간 원 추가 → 2로",
    "경로 채택 → 공유",
]


def color_of(robot: int) -> Tuple[int, int, int]:
    return tuple(pv.GREEN) if robot == 0 else tuple(pv.OTHER_ROBOT_COLORS[robot][0])


def px(p) -> Tuple[int, int]:
    return pv.rhu(p[0] * pv.SCALE + pv.CENTER[0]), pv.rhu(p[1] * pv.SCALE + pv.CENTER[1])


def m(length: float) -> int:
    return pv.rhu(length * pv.SCALE)


# ---------------------------------------------------------------- data

class Run:
    def __init__(self, tie_break: str, timing: str = "speed") -> None:
        import navigation_stack_py.gym_env  # noqa: F401, the pickled frames refer to navigation_stack_py.common

        suffix = run_suffix(tie_break, timing)
        replay = OUTPUT_DIR / "token_replan" / f"{NUM_ROBOTS}robot{suffix}" / "replay"
        with open(replay / f"{VARIANT}_seed0_data.pkl", "rb") as f:
            self.frames = pickle.load(f)
        with open(replay / f"{VARIANT}_seed0_map.pkl", "rb") as f:
            self.polygons = pickle.load(f)
        self.rec = load_record(tie_break, timing)
        self.tie_break = tie_break
        self.timing = timing
        self.states = []  # per frame: robot -> AgentState
        for frame in self.frames:
            states = {0: frame["robot_state"]}
            for other in frame["other_robots"]:
                states[other["robot_id"]] = other["robot_state"]
            self.states.append(states)
        self.positions = []  # per frame: robot -> position
        for frame in self.frames:
            pos = {0: np.array(frame["robot_state"].pos[:2], dtype=float)}
            for other in frame["other_robots"]:
                pos[other["robot_id"]] = np.array(other["robot_state"].pos[:2], dtype=float)
            self.positions.append(pos)
        results = {r["robot"]: r for r in self.rec["results"]}
        self.done_step = {r: int(round(results[r]["time"] / DT)) for r in results}
        self.holders = {}
        for r in results.values():
            for c in r["cycles"]:
                self.holders[c["cycle"]] = c["holder"]
        self.events: Dict[int, List[dict]] = {}  # frame index -> replans at that frame
        for rep in self.rec["repairs"]:
            self.events.setdefault(rep["step"] - 1, []).append(rep)
        self.replans = {(r["robot"], r["step"]): r for r in self.rec["replans"]}

    def visible_post(self, robot: int, step: int) -> Optional[dict]:
        best = None
        for post in self.rec["posts"]:
            if post["robot"] == robot and post["step"] < step:
                best = post
        return best

    def predict(self, robot: int, step: int, t: float) -> np.ndarray:
        """
        PlanBoard.predict: where the others see robot at time t (>= now) at this step, along the timetable of the
        shared path with --timing tracker, at SPEED otherwise
        """
        seen = self.positions[step - 1][robot]
        post = self.visible_post(robot, step)
        if post is None or self.done_step[robot] < step:
            return seen
        path = post["path"]
        cum = shared.arc_length(path)
        nearest = int(np.argmin(np.linalg.norm(path - seen, axis=1)))
        if self.timing == "tracker":
            times = post["times"]
            q = np.clip(times[nearest] + max(t, step * DT) - step * DT, times[nearest], times[-1])
            return np.array([np.interp(q, times, path[:, 0]), np.interp(q, times, path[:, 1])])
        s = np.clip(cum[nearest] + shared.SPEED * (max(t, step * DT) - step * DT), cum[nearest], cum[-1])
        return np.array([np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])])


def run_suffix(tie_break: str, timing: str) -> str:
    return ("" if tie_break == "order" else f"_tie{tie_break}") + ("" if timing == "speed" else f"_timing{timing}")


def load_record(tie_break: str, timing: str = "speed") -> dict:
    name = f"{VARIANT}_seed0{run_suffix(tie_break, timing)}.pkl"
    path = CACHE_DIR / name
    if not path.exists():
        from experiments.explanation.record import record

        data = record(VARIANT, 0, NUM_ROBOTS, tie_break=tie_break, timing=None if timing == "speed" else timing)
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(data, f)
    with open(path, "rb") as f:
        return pickle.load(f)


class Replan:
    """
    One replan of the run, with the conflicts recomputed from the shared plans (checked against the record)
    """

    def __init__(self, run: Run, rep: dict) -> None:
        self.run = run
        self.robot = rep["robot"]
        self.step = rep["step"]
        self.t0 = self.step * DT
        self.others = [r for r in range(NUM_ROBOTS) if r != self.robot]
        self._times = {}  # id of a path -> times along it from path[0]
        self.tried = [np.asarray(p) for p in rep["tried"]]
        self.recorded = rep["conflicts"]
        self.discs = [[]] + [[np.asarray(c) for c in d] for d in rep.get("discs_per_try", [])]
        self.final = np.asarray(rep["final"])
        taken = run.replans.get((self.robot, self.step))
        self.committed = None if taken is None or taken["committed"] is None else np.asarray(taken["committed"])
        self.request_pos = None if taken is None else np.asarray(taken["start"])
        self.checks = [self.check(p) for p in self.tried]
        for i, (check, recorded) in enumerate(zip(self.checks, self.recorded)):
            mine = None if check is None else (check["other"], check["time"])
            theirs = None if recorded is None else (recorded[0], recorded[1])
            assert (mine is None) == (theirs is None) and (mine is None or (mine[0] == theirs[0]
                                                                              and abs(mine[1] - theirs[1]) < 1e-6)), \
                f"robot {self.robot} step {self.step} try {i}: recomputed {mine}, recorded {theirs}"

    def path_times(self, path: np.ndarray) -> np.ndarray:
        """
        Times along this robot's path from path[0], as shared.first_conflict uses them: at SPEED, or with --timing
        tracker the rollout of the tracker from the robot's state at the replan (shared.own_times)
        """
        key = id(path)
        if key not in self._times:
            if self.run.timing == "tracker":
                state = self.run.states[self.step - 1][self.robot]
                self._times[key] = ut.track_times(path, float(state.yaw), max(float(state.linear_vel[0]), 0.0),
                                                  float(state.angular_vel), max_time=shared.HORIZON + shared.TIME_WINDOW,
                                                  fallback_speed=shared.SPEED)
            else:
                self._times[key] = shared.arc_length(path) / shared.SPEED
        return self._times[key]

    def point_at(self, path: np.ndarray, t: float) -> np.ndarray:
        times = self.t0 + self.path_times(path)
        return np.array([np.interp(t, times, path[:, 0]), np.interp(t, times, path[:, 1])])

    def times(self, path: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        t = self.t0 + self.path_times(path)
        mask = t <= self.t0 + shared.HORIZON
        return path[mask][::3], t[mask][::3]

    def hit(self, point: np.ndarray, t: float, other: int) -> Tuple[float, float]:
        """
        Closest of the predicted positions of other at t - 1 s, t, t + 1 s: (distance, shift)
        """
        best = (np.inf, 0.0)
        for shift in (-shared.TIME_WINDOW, 0.0, shared.TIME_WINDOW):
            d = float(np.linalg.norm(point - self.run.predict(other, self.step, t + shift)))
            if d < best[0]:
                best = (d, shift)
        return best

    def check(self, path: np.ndarray) -> Optional[dict]:
        """
        shared.first_conflict with all robots in conflict at its time
        """
        points, times = self.times(path)
        for point, t in zip(points, times):
            hits = {}
            for other in self.others:
                d, shift = self.hit(point, t, other)
                if d < shared.CONFLICT_DIST:
                    hits[other] = (d, shift)
            if hits:
                if self.run.tie_break == "distance":
                    other = min(hits, key=lambda o: hits[o][0])
                else:
                    other = min(hits)
                return dict(time=float(t), point=point, other=other, hits=hits)
        return None

    def new_discs(self, i: int) -> List[Tuple[np.ndarray, bool]]:
        """
        The 9 disc centers after try i, and whether each was added (not too close to the start or the goal)
        """
        check = self.checks[i]
        added = self.discs[i + 1][len(self.discs[i]):] if i + 1 < len(self.discs) else []
        out = []
        for q in np.arange(-shared.TIME_WINDOW, shared.TIME_WINDOW + 1e-9, 0.25):
            c = self.run.predict(check["other"], self.step, check["time"] + q)
            out.append((c, any(np.linalg.norm(c - a) < 1e-3 for a in added)))
        return out

    def outcome(self) -> str:
        if self.checks[-1] is None:
            return "accepted"
        if len(self.discs) > len(self.tried):
            return "blocked"
        return "out_of_repairs" if len(self.tried) == shared.MAX_REPAIRS + 1 else "no_discs"

    def path_end_time(self, i: int) -> float:
        return self.t0 + self.path_times(self.tried[i])[-1]


# ---------------------------------------------------------------- drawing

class Fonts:
    def __init__(self) -> None:
        self.time = pygame.font.Font(None, pv.FONT_SIZE)
        self.title = pygame.font.Font(FONT_BOLD, 34)
        self.big = pygame.font.Font(FONT_BOLD, 30)
        self.text = pygame.font.Font(FONT_REGULAR, 25)
        self.bold = pygame.font.Font(FONT_BOLD, 25)
        self.small = pygame.font.Font(FONT_REGULAR, 21)
        self.map = pygame.font.Font(FONT_BOLD, 24)


def dashed_circle(surf, color, center, radius: int, width: int = 3, dashes: int = 28) -> None:
    rect = pygame.Rect(center[0] - radius, center[1] - radius, 2 * radius, 2 * radius)
    for k in range(dashes):
        if k % 2 == 0:
            a0 = 2 * np.pi * k / dashes
            pygame.draw.arc(surf, color, rect, a0, a0 + 2 * np.pi / dashes, width)


def polyline(surf, color, points, width: int) -> None:
    if len(points) >= 2:
        pygame.draw.lines(surf, color, False, [px(p) for p in points], width)


def label(surf, font, text: str, pos, color=INK, bg=(255, 255, 255, 225), anchor="midleft") -> None:
    img = font.render(text, True, color)
    rect = img.get_rect(**{anchor: pos})
    box = pygame.Surface((rect.w + 12, rect.h + 4), pygame.SRCALPHA)
    box.fill(bg)
    surf.blit(box, (rect.x - 6, rect.y - 2))
    surf.blit(img, rect)


def cross(surf, color, center, size: int = 16, width: int = 5) -> None:
    x, y = center
    pygame.draw.line(surf, color, (x - size, y - size), (x + size, y + size), width)
    pygame.draw.line(surf, color, (x - size, y + size), (x + size, y - size), width)


def draw_discs(surf, centers, alpha: int = 90, ring: bool = False) -> None:
    """
    Red discs of radius DISC_RADIUS, with ring: the 2.4 m that Dijkstra keeps the robot's center away from them
    """
    for c in centers:
        pygame.draw.circle(surf, DISC_RED + (alpha,), px(c), m(shared.DISC_RADIUS))
        if ring:
            dashed_circle(surf, DISC_RED + (170,), px(c), m(shared.DISC_RADIUS + 1.1), 2, 36)


class Scene:
    """
    What the overlay of one frame shows
    """

    def __init__(self, r: Replan, phase: int, i: int = 0, tau: Optional[float] = None, show_hit: bool = False,
                 discs_shown: int = 0, final: bool = False) -> None:
        self.r, self.phase, self.i, self.tau = r, phase, i, tau
        self.show_hit, self.discs_shown, self.final = show_hit, discs_shown, final


def draw_start(layer: pygame.Surface, fonts: Fonts, r: "Replan", with_label: bool) -> None:
    """
    On top of everything: where the replan was requested, the 0.9 s the robot drives on its old path meanwhile
    (DWA's prediction), and its end, where the new path starts
    """
    if r.committed is None or r.request_pos is None:
        return
    part = np.vstack((r.request_pos[None], r.committed))
    polyline(layer, (255, 255, 255, 255), part, 11)
    polyline(layer, (20, 20, 20, 255), part, 5)
    pygame.draw.circle(layer, (255, 255, 255, 255), px(r.request_pos), 10)
    pygame.draw.circle(layer, (20, 20, 20, 255), px(r.request_pos), 10, 3)
    start = px(r.committed[-1])
    pygame.draw.circle(layer, (255, 255, 255, 255), start, 17)
    pygame.draw.circle(layer, (20, 20, 20, 255), start, 17, 5)
    pygame.draw.circle(layer, (20, 20, 20, 255), start, 6)
    if with_label:
        right = start[0] > pv.WINDOW_WIDTH * 0.7
        dx = -m(1.4) if right else m(1.4)
        anchor = "midright" if right else "midleft"
        label(layer, fonts.map, "◉ 새 경로 출발점 = 0.9 s 뒤 예측 위치", (start[0] + dx, start[1] + m(1.3)), (20, 20, 20),
              anchor=anchor)
        req = px(r.request_pos)
        label(layer, fonts.small, "○ 요청한 위치 (0.9 s 전)", (req[0] + dx, req[1] + m(2.1)), (60, 60, 60), anchor=anchor)


def draw_overlay(layer: pygame.Surface, fonts: Fonts, s: Scene) -> None:
    _draw_overlay(layer, fonts, s)
    draw_start(layer, fonts, s.r, with_label=s.phase in (0, 1) and not s.final)


def _draw_overlay(layer: pygame.Surface, fonts: Fonts, s: Scene) -> None:
    r = s.r
    run = r.run
    layer.fill((255, 255, 255, 120))  # fade the replay
    # the shared paths of the others, as seen at this step
    for o in r.others:
        post = run.visible_post(o, r.step)
        if post is not None and run.done_step[o] >= r.step:
            polyline(layer, color_of(o) + (110,), post["path"], 9)
        pygame.draw.circle(layer, color_of(o) + (255,), px(run.positions[r.step - 1][o]), m(1.0), 4)
    if s.phase == 0:
        for o in r.others:
            post = run.visible_post(o, r.step)
            pos = run.positions[r.step - 1][o]
            text = f"robot {o}: 도착, 정지" if run.done_step[o] < r.step else \
                ("공유 경로 없음" if post is None else f"robot {o} 경로 (t = {post['step'] * DT:.1f} s 공유)")
            right = px(pos)[0] > pv.WINDOW_WIDTH * 0.7
            label(layer, fonts.map, text, (px(pos)[0] + (-m(1.2) if right else m(1.2)), px(pos)[1]), color_of(o),
                  anchor="midright" if right else "midleft")
    # discs added so far
    discs = r.discs[-1] if s.final else r.discs[s.i]
    draw_discs(layer, discs)
    # the replanning robot: request position, committed part, start of the new path
    me = color_of(r.robot)
    pygame.draw.circle(layer, tuple(pv.AMBER) + (255,), px(run.positions[r.step - 1][r.robot]), m(1.0), 8)
    if s.phase == 0:
        return
    if s.final:
        path = r.final
        polyline(layer, me + (255,), path, 7)
        end = r.checks[-1]
        if end is not None:
            pygame.draw.circle(layer, DISC_RED + (255,), px(end["point"]), 12, 4)
        return
    # the paths tried before, faint
    for k in range(s.i):
        polyline(layer, (120, 120, 120, 120), r.tried[k], 3)
    path = r.tried[s.i]
    polyline(layer, me + (255,), path, 7)
    check = r.checks[s.i]
    if s.tau is not None:
        # end of the checked part (15 s)
        points, times = r.times(path)
        if r.path_end_time(s.i) > r.t0 + shared.HORIZON:
            end = r.point_at(path, r.t0 + shared.HORIZON)
            pygame.draw.circle(layer, INK + (255,), px(end), 8)
            label(layer, fonts.small, "15 s", (px(end)[0] + 12, px(end)[1]), INK)
        own = r.point_at(path, s.tau)
        for o in r.others:
            band = np.array([run.predict(o, r.step, t) for t in np.arange(s.tau - 1.0, s.tau + 1.0 + 1e-9, 0.1)])
            polyline(layer, color_of(o) + (170,), band, 14)
            dashed_circle(layer, color_of(o) + (255,), px(run.predict(o, r.step, s.tau)), m(1.0), 4)
        pygame.draw.circle(layer, me + (150,), px(own), m(1.0))
        dashed_circle(layer, CHECK_GREY + (255,), px(own), m(shared.CONFLICT_DIST), 3, 40)
        if s.show_hit and check is not None:
            for o, (d, shift) in sorted(check["hits"].items(), key=lambda x: x[1][0]):
                q = run.predict(o, r.step, check["time"] + shift)
                chosen = o == check["other"]
                col = DISC_RED if chosen else (150, 150, 150)
                pygame.draw.line(layer, col + (255,), px(own), px(q), 5 if chosen else 3)
                pygame.draw.circle(layer, col + (255,), px(q), 10)
                when = {-1.0: "τ−1 s", 0.0: "τ", 1.0: "τ+1 s"}[shift]
                label(layer, fonts.map, f"robot {o} ({when}) {d:.2f} m", (px(q)[0] + 14, px(q)[1] + (0 if chosen else 28)),
                      col if chosen else (90, 90, 90))
            cross(layer, DISC_RED + (255,), px(own))
    if s.discs_shown:
        for k, (c, kept) in enumerate(r.new_discs(s.i)[: s.discs_shown]):
            if kept:
                draw_discs(layer, [c], alpha=150, ring=True)
            else:
                cross(layer, (120, 120, 120, 255), px(c), 10, 4)


def draw_panel(win: pygame.Surface, fonts: Fonts, run: Run, frame: int, scene: Optional[Scene]) -> None:
    x0 = pv.WINDOW_WIDTH
    pygame.draw.rect(win, PANEL_BG, (x0, 0, PANEL_W, HEIGHT))
    pygame.draw.line(win, (210, 214, 222), (x0, 0), (x0, HEIGHT), 2)
    x = x0 + 36
    y = 30
    title = "merit_shared · 4대 · seed 0" + (" · tracker 시각" if run.timing == "tracker" else "")
    win.blit(fonts.title.render(title, True, INK), (x, y))
    y += 52
    rule = "가장 가까운 로봇" if run.tie_break == "distance" else "로봇 번호 순"
    win.blit(fonts.text.render(f"같은 시각에 여러 대와 겹치면: {rule}", True, MUTED), (x, y))
    y += 50
    step = frame + 1
    holder = run.holders.get(step // 10)
    if scene is None:
        win.blit(fonts.big.render("▶ 재생", True, INK), (x, y))
    else:
        win.blit(fonts.big.render(f"■ 정지: robot {scene.r.robot} 재계획", True, color_of(scene.r.robot)), (x, y))
    y += 50
    if holder is not None:
        pygame.draw.circle(win, color_of(holder), (x + 12, y + 16), 11)
        win.blit(fonts.text.render(f"토큰: robot {holder}", True, INK), (x + 32, y))
    y += 56
    # the steps of TimedDijkstra
    for k, text in enumerate(STEPS):
        active = scene is not None and (scene.phase == k or (scene.final and k == 4))
        col = INK if active else (165, 170, 182)
        if active:
            pygame.draw.rect(win, (255, 236, 179), (x - 12, y - 4, PANEL_W - 48, 40), border_radius=8)
        win.blit((fonts.bold if active else fonts.text).render(f"{k + 1}. {text}", True, col), (x, y))
        y += 44
    y += 16
    for line, col in detail_lines(scene):
        win.blit(fonts.text.render(line, True, col), (x, y))
        y += 36
    draw_legend(win, fonts, x, HEIGHT - 450, run.timing)


def detail_lines(s: Optional[Scene]) -> List[Tuple[str, Tuple[int, int, int]]]:
    if s is None:
        return [("재계획할 때마다 멈추고 과정을 보여줍니다", MUTED)]
    r = s.r
    lines = [(f"계획 시각 t = {r.t0:.1f} s (요청 후 0.9 s)", INK)]
    if s.phase == 0:
        lines += [("다른 로봇의 공유 경로와 지금 위치를 받음", INK),
                  ("굵은 반투명 선 = 공유 경로", MUTED)]
        if r.committed is not None:
            err = float(np.linalg.norm(r.run.positions[r.step - 1][r.robot] - r.committed[-1]))
            lines += [("요청 후 0.9 s 동안 로봇은 옛 경로로 주행", INK),
                      (f"→ 지금 로봇은 출발점 ◉ 근처 (차이 {err:.2f} m)", INK)]
        return lines
    if s.final:
        out = r.outcome()
        n = len(r.tried) - 1
        if out == "accepted":
            lines += [(f"겹침 없음 → 채택 (원 추가 {n}번)", ACCEPT)]
        elif out == "blocked":
            lines += [("원 때문에 길이 막힘", DISC_RED), ("→ 겹침이 남은 마지막 경로 사용", DISC_RED)]
        elif out == "out_of_repairs":
            lines += [(f"원 추가 {shared.MAX_REPAIRS}번 한도", DISC_RED), ("→ 겹침이 남은 마지막 경로 사용", DISC_RED)]
        else:
            lines += [("넣을 원이 없음 (모두 시작/목표 근처)", DISC_RED), ("→ 겹침이 남은 마지막 경로 사용", DISC_RED)]
        lines += [("이 경로를 다른 로봇에게 공유", INK)]
        return lines
    lines += [(f"시도 {s.i + 1} (최대 {shared.MAX_REPAIRS + 1})", INK)]
    check = r.checks[s.i]
    if s.phase == 1:
        lines += [("출발점 ◉ (0.9 s 뒤 예측 위치)에서 목표까지", MUTED),
                  ("시도 1은 원 없이, 이후는 쌓인 원을 피해서", MUTED)]
    if s.phase >= 2 and s.tau is not None:
        lines += [(f"τ = {s.tau:5.2f} s", INK),
                  ("모두 시각표(tracker)대로 간다고 가정" if r.run.timing == "tracker"
                   else "모두 공유 경로를 1.6 m/s로 간다고 가정", MUTED),
                  ("상대의 τ−1 s ~ τ+1 s 위치가 회색 원(2.3 m) 안이면 겹침", MUTED)]
    if s.show_hit and check is not None:
        hits = sorted(check["hits"].items(), key=lambda x: x[1][0])
        o = check["other"]
        lines += [(f"겹침: robot {o}, {check['hits'][o][0]:.2f} m < 2.3 m", DISC_RED)]
        if len(hits) > 1:
            others = ", ".join(f"robot {k} {d:.2f} m" for k, (d, _) in hits if k != o)
            lines += [(f"같은 시각: {others}", MUTED), (f"→ robot {o}만 원으로 추가", MUTED)]
    if s.phase == 2 and s.show_hit and check is None:
        lines += [("15 s 안에 겹침 없음", ACCEPT)]
    if s.phase == 3:
        new = r.new_discs(s.i)
        kept = sum(k for _, k in new)
        lines += [(f"robot {check['other']}의 τ−1 s ~ τ+1 s 예측 위치", INK),
                  (f"0.25 s 간격 9개 중 {kept}개 추가 (반경 1.3 m)", INK)]
        if kept < len(new):
            lines += [("시작/목표 2.5 m 안의 원은 제외 (회색 ×)", MUTED)]
    return lines


def draw_legend(win, fonts: Fonts, x: int, y: int, timing: str = "speed") -> None:
    win.blit(fonts.bold.render("기호", True, INK), (x, y))
    y += 44
    s = pygame.Surface((90, 40), pygame.SRCALPHA)

    def row(draw, text):
        nonlocal y
        s.fill((0, 0, 0, 0))
        draw(s)
        win.blit(s, (x, y - 6))
        win.blit(fonts.small.render(text, True, INK), (x + 104, y))
        y += 40

    win.blit(fonts.small.render("색 = 각 로봇의 색", True, MUTED), (x + 80, y - 40))
    row(lambda d: pygame.draw.line(d, (120, 120, 120, 110), (4, 20), (86, 20), 9), "다른 로봇의 공유 경로")
    row(lambda d: pygame.draw.line(d, (80, 80, 80, 255), (4, 20), (86, 20), 7), "재계획 로봇이 시도한 경로")
    row(lambda d: (pygame.draw.line(d, (20, 20, 20), (12, 20), (68, 20), 5),
                   pygame.draw.circle(d, (255, 255, 255), (12, 20), 8), pygame.draw.circle(d, (20, 20, 20), (12, 20), 8, 3),
                   pygame.draw.circle(d, (255, 255, 255), (72, 20), 14), pygame.draw.circle(d, (20, 20, 20), (72, 20), 14, 4),
                   pygame.draw.circle(d, (20, 20, 20), (72, 20), 5)),
        "요청 위치 ○ → 0.9 s 주행 → 출발점 ◉")
    row(lambda d: pygame.draw.circle(d, (120, 120, 120, 150), (45, 20), 17), "τ에서 나의 위치 (" + ("tracker 시각표" if timing == "tracker" else "1.6 m/s") + ")")
    row(lambda d: (pygame.draw.line(d, (120, 120, 120, 170), (4, 20), (86, 20), 12),
                   dashed_circle(d, (60, 60, 60, 255), (45, 20), 17, 3, 16)), "τ에서 상대의 예측 위치와 ±1 s 띠")
    row(lambda d: dashed_circle(d, CHECK_GREY + (255,), (45, 20), 19, 3, 20), "겹침 검사 거리 2.3 m")
    row(lambda d: (pygame.draw.circle(d, DISC_RED + (110,), (45, 20), 13), dashed_circle(d, DISC_RED + (160,), (45, 20), 19, 2, 20)),
        "빨간 원 1.3 m (점선 2.4 m: 경로 중심이 못 들어옴)")
    row(lambda d: cross(d, DISC_RED + (255,), (45, 20), 12, 4), "처음 겹치는 곳")
    row(lambda d: cross(d, (120, 120, 120, 255), (45, 20), 9, 3), "제외된 원 (시작/목표 2.5 m 안)")


# ---------------------------------------------------------------- video

def scenes_of(r: Replan) -> List[Tuple[Scene, int]]:
    """
    (scene, number of frames) for one replan
    """
    out = [(Scene(r, 0), 20)]
    for i in range(len(r.tried)):
        out.append((Scene(r, 1, i), 12))
        check = r.checks[i]
        end = check["time"] if check is not None else min(r.t0 + shared.HORIZON, r.path_end_time(i))
        step = 0.25 if check is not None else 0.75
        for tau in list(np.arange(r.t0, end, step)) + [end]:
            out.append((Scene(r, 2, i, tau), 1))
        out.append((Scene(r, 2, i, end, show_hit=True), 30 if check is not None else 12))
        if check is not None and i + 1 < len(r.discs):
            for n in range(1, 10):
                out.append((Scene(r, 3, i, None, discs_shown=n), 2))
            out.append((Scene(r, 3, i, None, discs_shown=9), 20))
    out.append((Scene(r, 4, len(r.tried) - 1, final=True), 20))
    return out


def make(tie_break: str, out_path: str, timing: str = "speed") -> None:
    run = Run(tie_break, timing)
    pygame.init()
    fonts = Fonts()
    win = pygame.Surface((WIDTH, HEIGHT))
    canvas = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT))
    layer = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT), pygame.SRCALPHA)
    replay = pv.Replay(run.frames, run.polygons)
    out = pv.open_video_writer(out_path, WIDTH, HEIGHT, FPS)
    replans = 0
    for k in range(len(run.frames)):
        replay.draw(canvas, k)
        time_text = fonts.time.render(f"Time: {(k + 1) * DT:.1f} s", True, (0, 0, 0))  # frame k: after step k + 1
        win.blit(canvas, (0, 0))
        win.blit(time_text, pv.FONT_LOCATION)
        draw_panel(win, fonts, run, k, None)
        pv.write_frame(out, win)
        for rep in run.events.get(k, []):
            r = Replan(run, rep)
            replans += 1
            for scene, n in scenes_of(r):
                win.blit(canvas, (0, 0))
                draw_overlay(layer, fonts, scene)
                win.blit(layer, (0, 0))
                win.blit(time_text, pv.FONT_LOCATION)
                draw_panel(win, fonts, run, k, scene)
                for _ in range(n):
                    pv.write_frame(out, win)
    out.stdin.close()
    if out.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {out_path}")
    pygame.quit()
    print(f"Saved {out_path}: {len(run.frames)} replay frames, {replans} replans")


def stills(tie_break: str, out_dir: str, frame_times: List[float], timing: str = "speed") -> None:
    """
    A few frames as png to check the drawing: the first replan at its main moments
    """
    run = Run(tie_break, timing)
    pygame.init()
    fonts = Fonts()
    win = pygame.Surface((WIDTH, HEIGHT))
    canvas = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT))
    layer = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT), pygame.SRCALPHA)
    replay = pv.Replay(run.frames, run.polygons)
    os.makedirs(out_dir, exist_ok=True)
    first = min(run.events)
    for k in range(first + 1):
        replay.draw(canvas, k)
    r = Replan(run, run.events[first][0])
    picks = {}
    for scene, _ in scenes_of(r):
        key = (scene.phase, scene.i, scene.show_hit, scene.discs_shown, scene.final)
        picks[key] = scene
    for n, scene in enumerate(picks.values()):
        win.blit(canvas, (0, 0))
        draw_overlay(layer, fonts, scene)
        win.blit(layer, (0, 0))
        win.blit(fonts.time.render(f"Time: {(first + 1) * DT:.1f} s", True, (0, 0, 0)), pv.FONT_LOCATION)
        draw_panel(win, fonts, run, first, scene)
        pygame.image.save(win, os.path.join(out_dir, f"{n:02d}.png"))
    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tie_break", type=str, default="distance", choices=("order", "distance"))
    parser.add_argument("--timing", type=str, default="speed", choices=("speed", "tracker"),
                        help="the run of token_replan --timing (outputs/token_replan/4robot[_tie<rule>]_timing<T>)")
    parser.add_argument("--stills", type=str, default=None, help="only save the frames of the first replan here")
    args = parser.parse_args()
    if args.stills:
        stills(args.tie_break, args.stills, [], args.timing)
        return
    suffix = run_suffix(args.tie_break, args.timing)
    os.makedirs(OUT_DIR, exist_ok=True)
    make(args.tie_break, str(OUT_DIR / f"repair_replay_{VARIANT}_seed0{suffix}.mp4"), args.timing)


if __name__ == "__main__":
    main()
