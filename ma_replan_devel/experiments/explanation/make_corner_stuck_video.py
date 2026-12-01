"""
    Why robot 3 of merit_shared with --timing tracker --positions visible (6 robots, seed 3) never reaches its goal.
    The same happens in seeds 3, 4, 5, 8 and 9 (robot 3 travels 13.2 m in each and stops at the same place).

    1. At 6.9 s robot 3 replans (its path is blocked). Robot 3 has not seen robot 5 for a while, so it predicts
       robot 5 along robot 5's path by its timetable, 2-5 m south of where robot 5 really waits. TimedDijkstra keeps
       finding a conflict with robot 5 (and once with robot 2) and adds red discs; they make a wall along x = 12.6 m,
       and the 4th path, the one taken, goes back south around the bottom of the map.
    2. DWA has no reverse: robot 3 brakes from 2 m/s to turn back and stops at the north east corner of a pillar,
       1.07 m from it (DWA keeps 1.1 m).
    3. The replans at 9.9 s and 11.9 s give good paths north west, around that corner. DWA cannot leave: at v = 0 it
       can reach 0.25 m/s in its 1 s candidates, and the candidates that move toward the sub goal (behind the corner)
       come closer than 1.1 m to the pillar: collision, cost inf. The candidates that turn on the spot are free, and the
       only term that depends on the heading (sub goal angle, weight 1e-4) keeps the robot facing the sub goal, into
       the corner. Its bid stays 0 (the path is not blocked, a new path is the same), so it waits until the timeout.

    Uses the replay (outputs/token_replan/6robot_timingtracker_positionsvisible/replay/) and the recorded repairs
    (video/explanation/cache/merit_shared_seed3_6robot_timingtracker_positionsvisible.pkl), and makes them first if
    they are not there (about 3 min).

    python3 -m experiments.explanation.make_corner_stuck_video
    -> video/explanation/stuck_merit_shared_seed3_6robot_timingtracker_positionsvisible_robot3.mp4
"""

from __future__ import annotations

import argparse
import os
import pickle
from typing import List, Optional

import numpy as np
import yaml

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

from ma_replan import pygame_visualizer as pv  # noqa: E402
from ma_replan import shared_plans as shared  # noqa: E402
from ma_replan.paths import OUTPUT_DIR  # noqa: E402
from experiments.explanation.make_repair_replay import (  # noqa: E402
    DISC_RED, DT, FPS, HEIGHT, INK, MUTED, OUT_DIR, PANEL_BG, PANEL_W, WIDTH, Fonts, color_of, cross, label, m,
    polyline, px)
from experiments.explanation.make_stuck_video import CLEARANCE, panel_lines  # noqa: E402

NUM_ROBOTS, SEED, ROBOT = 6, 3, 3
RUN_DIR = OUTPUT_DIR / "token_replan" / "6robot_timingtracker_positionsvisible"
CACHE = OUT_DIR / "cache" / "merit_shared_seed3_6robot_timingtracker_positionsvisible.pkl"
ZOOM_HALF = 4.0  # [m]
HOLD = 4 * FPS  # video frames per still scene
PHASES = ["1. 재생", "2. 6.9 s 재계획: 빨간 원이 길을 막음", "3. 되돌아가는 경로 → 기둥 모서리에서 정지 (느리게)",
          "4. 왜 다시 못 움직이나 (DWA 후보)", "5. 50 s timeout까지 빨리 감기"]


class Run:
    def __init__(self) -> None:
        import navigation_stack_py.gym_env  # noqa: F401, the pickled frames refer to navigation_stack_py.common

        with open(RUN_DIR / "replay" / f"merit_shared_seed{SEED}_data.pkl", "rb") as f:
            self.frames = pickle.load(f)
        with open(RUN_DIR / "replay" / f"merit_shared_seed{SEED}_map.pkl", "rb") as f:
            self.polygons = pickle.load(f)
        results = yaml.safe_load((RUN_DIR / "results" / f"merit_shared_seed{SEED}.yaml").read_text())
        self.result = results[ROBOT]
        self.cycles = {c["cycle"]: c for c in self.result["cycles"]}
        self.holders = {c["cycle"]: c["holder"] for r in results for c in r["cycles"]}
        with open(CACHE, "rb") as f:
            rec = pickle.load(f)
        assert rec["same_as_token_replan"], "the recorded run differs from the replay"
        self.repair = next(r for r in rec["repairs"] if r["robot"] == ROBOT and not r.get("bid") and len(r["tried"]) > 1)
        self.replan_frame = self.repair["step"] - 1  # frame k shows the state after step k + 1
        self.robot = ROBOT
        self.boxes = [(np.asarray(p).min(0), np.asarray(p).max(0)) for p in self.polygons]
        speeds = [abs(self.data(k)["robot_state"].linear_vel[0]) for k in range(len(self.frames))]
        self.stop = next(k for k in range(len(speeds)) if all(v < 0.1 for v in speeds[k:]))  # never moves again
        # the discs of each try belong to the robot of its conflict
        # discs_per_try[i]: all the discs so far, used for tried[i + 1] (the 5th try failed, it is not in tried)
        counts = [0] + [len(d) for d in self.repair["discs_per_try"]]
        self.discs = [(self.repair["conflicts"][i][0], np.asarray(self.repair["discs"][counts[i]:counts[i + 1]]))
                      for i in range(len(self.repair["tried"]))]
        final = np.asarray(self.repair["tried"][-1])
        self.final_length = float(np.linalg.norm(np.diff(final, axis=0), axis=1).sum())

    def data(self, k: int) -> dict:
        frame = self.frames[k]
        if self.robot == 0:
            return frame
        return next(o for o in frame["other_robots"] if o["robot_id"] == self.robot)

    def pos_of(self, k: int, robot: int) -> np.ndarray:
        frame = self.frames[k]
        if robot == 0:
            return np.asarray(frame["robot_state"].pos[:2])
        return np.asarray(next(o for o in frame["other_robots"] if o["robot_id"] == robot)["robot_state"].pos[:2])

    def pillar_dist(self, points) -> np.ndarray:
        points = np.atleast_2d(points)
        d = np.full(len(points), np.inf)
        for lo, hi in self.boxes:
            d = np.minimum(d, np.linalg.norm(np.maximum(np.maximum(lo - points, points - hi), 0.0), axis=1))
        return d

    def ahead(self, k: int, dist: float = 0.25) -> np.ndarray:
        """
        Where the robot gets in 1 s straight ahead from v = 0 (DWA's window: 0.25 m/s at most)
        """
        st = self.data(k)["robot_state"]
        return np.asarray(st.pos[:2]) + dist * np.array([np.cos(st.yaw), np.sin(st.yaw)])

    def sub_goal(self, k: int) -> Optional[np.ndarray]:
        """
        DWA's sub goal: 3 v + 2 m along the path from the point nearest to the robot (dwa_planner._search_sub_goal)
        """
        d = self.data(k)
        path = d["global_path"]
        if path is None:
            return None
        path = np.asarray(path)[0, :, :2] if np.asarray(path).ndim == 3 else np.asarray(path)[:, :2]
        pos = np.asarray(d["robot_state"].pos[:2])
        i = int(np.argmin(np.linalg.norm(path - pos, axis=1)))
        ahead = 3.0 * d["robot_state"].linear_vel[0] + 2.0
        acc = 0.0
        while i < len(path) - 1 and acc <= ahead:
            acc += float(np.linalg.norm(path[i + 1] - path[i]))
            i += 1
        return path[i]


def draw_map_overlay(layer: pygame.Surface, fonts: Fonts, run: Run, k: int, phase: int, try_index: int) -> None:
    layer.fill((0, 0, 0, 0))
    d = run.data(k)
    pos = np.asarray(d["robot_state"].pos[:2])
    me = color_of(ROBOT)
    if phase >= 2:  # the distance DWA keeps from the pillars near the robot
        for lo, hi in run.boxes:
            if np.linalg.norm(np.maximum(np.maximum(lo - pos, pos - hi), 0.0)) > 6.0:
                continue
            rect = pygame.Rect(px(lo - CLEARANCE), (m(hi[0] - lo[0] + 2 * CLEARANCE), m(hi[1] - lo[1] + 2 * CLEARANCE)))
            pygame.draw.rect(layer, DISC_RED + (40,), rect, border_radius=m(CLEARANCE))
            pygame.draw.rect(layer, DISC_RED + (200,), rect, 2, border_radius=m(CLEARANCE))
    if phase == 1:
        tried = run.repair["tried"]
        for other, discs in run.discs[:try_index]:
            for c in discs:
                pygame.draw.circle(layer, DISC_RED + (80,), px(c), m(shared.DISC_RADIUS))
        path = np.asarray(tried[min(try_index, len(tried) - 1)])
        polyline(layer, me + (255,), path, 6)
        if try_index < len(tried):
            other, t_conflict, point = run.repair["conflicts"][try_index]
            cross(layer, DISC_RED + (255,), px(point), 18, 6)
            label(layer, fonts.map, f"robot {other}와 겹침 ({t_conflict:.1f} s)", (px(point)[0] + 24, px(point)[1]),
                  DISC_RED)
        for r in (5, 2):  # where the robots of the conflicts really are
            p = run.pos_of(k, r)
            pygame.draw.circle(layer, color_of(r) + (255,), px(p), m(1.0) + 6, 5)
            label(layer, fonts.map, f"robot {r} 실제 위치", (px(p)[0] + m(1.2), px(p)[1] - m(0.9)), color_of(r))
    elif d["global_path"] is not None:
        path = np.asarray(d["global_path"])
        path = path[0, :, :2] if path.ndim == 3 else path[:, :2]
        polyline(layer, me + (230,), path, 5)
    pygame.draw.circle(layer, tuple(pv.AMBER) + (255,), px(pos), m(1.0) + 6, 6)
    if phase == 3:
        # the candidates move 0.25 m at most from v = 0: the farthest one straight ahead, toward the sub goal
        heading = d["robot_state"].yaw
        tip = pos + 1.6 * np.array([np.cos(heading), np.sin(heading)])
        pygame.draw.line(layer, (20, 20, 20, 255), px(pos), px(tip), 4)
        ahead = run.ahead(k)
        pygame.draw.line(layer, DISC_RED + (255,), px(pos), px(ahead), 7)
        pygame.draw.circle(layer, DISC_RED + (255,), px(ahead), 7)
        pygame.draw.circle(layer, (20, 20, 20, 255), px(pos), 6)
        goal = run.sub_goal(k)
        if goal is not None:
            pygame.draw.circle(layer, (255, 255, 255, 255), px(goal), 14)
            pygame.draw.circle(layer, (20, 20, 20, 255), px(goal), 14, 4)
            label(layer, fonts.map, "sub goal", (px(goal)[0] - 20, px(goal)[1] - 30), INK, anchor="midright")
    label(layer, fonts.map, f"robot {ROBOT}", (px(pos)[0] + m(1.3), px(pos)[1] + m(1.2)), me)


def zoom(win: pygame.Surface, scene: pygame.Surface, run: Run, k: int, x: int, y: int, size: int, fonts: Fonts,
         half_m: float = ZOOM_HALF) -> None:
    c = px(run.data(k)["robot_state"].pos[:2])
    half = m(half_m)
    src = pygame.Rect(c[0] - half, c[1] - half, 2 * half, 2 * half).clip(scene.get_rect())
    win.blit(pygame.transform.smoothscale(scene.subsurface(src), (size, size)), (x, y))
    pygame.draw.rect(win, (190, 194, 204), (x, y, size, size), 2)
    win.blit(fonts.small.render(f"확대: robot {ROBOT} 주변 {2 * half_m:.0f} m × {2 * half_m:.0f} m", True, MUTED),
             (x, y - 30))


def phase_text(run: Run, phase: int, try_index: int, k: int) -> List[tuple]:
    tried = run.repair["tried"]
    t_replan = run.repair["step"] * DT
    if phase == 0:
        return [(f"robot {ROBOT}: 오른쪽 위 (24, 1) → 왼쪽 아래 (1, 24), 2 m/s", INK),
                ("다른 로봇 위치는 자기 lidar에 보일 때만 업데이트", INK),
                ("(--positions visible, 시각은 tracker 시각표)", MUTED),
                (f"{t_replan:.1f} s에 경로가 막혀서 토큰으로 재계획", INK)]
    if phase == 1:
        lines = [(f"{t_replan:.1f} s 재계획: TimedDijkstra", INK),
                 ("경로 → 다른 로봇 예측과 겹치면 그 위치에 빨간 원 → 다시", MUTED)]
        if try_index < len(tried):
            other, t_conflict, _ = run.repair["conflicts"][try_index]
            lines.append((f"{try_index + 1}번째 경로: {t_conflict:.1f} s에 robot {other}와 겹침", DISC_RED))
        else:
            lines.append(("5번째: 원이 길을 다 막아 계획 실패 → 4번째 경로 채택", DISC_RED))
            lines.append((f"위쪽 가장자리로 되돌아가 맵을 크게 도는 {run.final_length:.0f} m 경로", INK))
        lines += [(None, None),
                  ("robot 5의 원이 x = 12.6 m를 따라 벽이 됨 (가운데 세로줄)", INK),
                  ("robot 3은 robot 5를 한동안 못 봄 → 시각표로 예측", INK),
                  ("예측: 경로를 따라 위쪽으로 계속 이동 (y 8–12 m)", INK),
                  ("실제: (12.5, 13.5) 근처에서 거의 멈춰 있음", INK),
                  ("→ 실제보다 2–5 m 앞에 원이 생김", DISC_RED),
                  ("오른쪽 아래(x = 17.7 m)는 robot 2의 원이 막음", MUTED)]
        return lines
    if phase == 2:
        return [("채택된 경로: 왔던 쪽(위)으로 되돌아감", INK),
                ("DWA는 후진이 없음 → 2 m/s에서 감속하며 방향 전환", INK),
                (f"{(run.stop + 1) * DT:.1f} s: 기둥 모서리 옆에서 정지", DISC_RED),
                (f"기둥까지 {run.pillar_dist(run.data(run.stop)['robot_state'].pos[:2])[0]:.2f} m "
                 f"(DWA가 지킬 거리 {CLEARANCE} m)", INK),
                ("9.9 s, 11.9 s 재계획: 모서리를 돌아 목표로 가는 좋은 경로", INK)]
    if phase == 3:
        here = run.pillar_dist(run.data(k)["robot_state"].pos[:2])[0]
        there = run.pillar_dist(run.ahead(k))[0]
        return [("정지 상태(v = 0)의 1 s 후보 120개", INK),
                ("· 앞으로 가는 후보: 최대 0.25 m/s, 회전 ±0.4 rad/s", INK),
                ("  sub goal은 기둥 모서리 너머 → 1.1 m 안으로 들어감", INK),
                (f"  (빨간 선: 0.25 m 앞 = 기둥 {there:.2f} m, 지금 {here:.2f} m)", MUTED),
                ("  → 충돌, 비용 ∞ (96개 중 93–94개)", DISC_RED),
                ("· 제자리 회전 후보: 충돌 없음 (DWA 격자 거리 1.12 m), 비용 같음", INK),
                ("  방향에 걸린 항은 sub goal 각도(가중치 1e-4)뿐", MUTED),
                ("  → sub goal 쪽, 즉 모서리를 계속 바라봄 (검은 선 = 방향)", INK),
                ("· 돌아서 비켜 가는 후보는 DWA에 없음 (1 s 등속)", INK),
                (None, None),
                ("bid 0: 경로가 막히지 않았고 새 경로도 같음 → 재계획 안 함", INK)]
    return [("이후 50 s까지 제자리 (주행 13.2 m)", INK),
            ("seed 3, 4, 5, 8, 9에서 똑같이 일어남", INK),
            (None, None),
            ("원인 1: 안 보이는 robot 5의 예측이 실제보다 앞서감", DISC_RED),
            ("  → 빨간 원이 벽을 만들어 경로가 되돌아감", MUTED),
            ("원인 2: DWA가 기둥 모서리 정지 상태를 벗어나지 못함", DISC_RED),
            ("  (회전해서 비켜 가는 동작이 없음, 위치 공유 O의 4대 rr과 같은 계열)", MUTED)]


def draw_panel(win, fonts: Fonts, run: Run, k: int, phase: int, try_index: int, scene: pygame.Surface) -> None:
    x0 = pv.WINDOW_WIDTH
    pygame.draw.rect(win, PANEL_BG, (x0, 0, PANEL_W, HEIGHT))
    pygame.draw.line(win, (210, 214, 222), (x0, 0), (x0, HEIGHT), 2)
    x, y = x0 + 36, 28
    win.blit(fonts.title.render(f"6대 · 보일 때만 · tracker · seed {SEED}", True, INK), (x, y))
    y += 46
    win.blit(fonts.text.render(f"merit_shared · robot {ROBOT} timeout (seed 3, 4, 5, 8, 9 같음)", True, DISC_RED), (x, y))
    y += 46
    for i, text in enumerate(PHASES):
        active = i == phase
        img = (fonts.bold if active else fonts.small).render(text, True, INK if active else (165, 170, 182))
        if active:
            pygame.draw.rect(win, (255, 236, 179), (x - 10, y - 4, img.get_width() + 20, 38), border_radius=8)
        win.blit(img, (x, y))
        y += 38
    y += 8
    st = run.data(k)["robot_state"]
    cycle = (k + 1) // 10
    log = run.cycles.get(cycle)
    lines = [(f"v = {st.linear_vel[0]:.2f} m/s   ω = {st.angular_vel:+.2f} rad/s   "
              f"기둥 {run.pillar_dist(st.pos[:2])[0]:.2f} m", color_of(ROBOT), True)]
    if log is not None:
        lines.append((f"{cycle} s bid {log['bid']:.1f} (토큰: robot {run.holders.get(cycle)})", MUTED, False))
    y = panel_lines(win, fonts, x, y, lines) + 8
    y = panel_lines(win, fonts, x, y, [(t, c, False) for t, c in phase_text(run, phase, try_index, k)])
    if phase in (2, 3):
        size = min(PANEL_W - 72, HEIGHT - y - 60)
        if size > 200:
            zoom(win, scene, run, k, x, HEIGHT - size - 24, size, fonts, ZOOM_HALF if phase == 2 else 2.0)


def frames_plan(run: Run) -> List[tuple]:
    """
    (frame index, phase, try index, number of video frames)
    """
    r = run.replan_frame
    plan = [(k, 0, 0, 1) for k in range(r)]
    plan += [(r, 1, i, HOLD) for i in range(len(run.repair["tried"]) + 1)]
    plan += [(k, 2, 0, 4) for k in range(r, min(run.stop + 15, len(run.frames)))]
    still = min(run.stop + 52, len(run.frames) - 1)  # after the replan at 11.9 s
    plan += [(k, 2, 0, 1) for k in range(run.stop + 15, still)]
    plan += [(still, 3, 0, 3 * HOLD)]
    plan += [(k, 4, 0, 1) for k in range(still, len(run.frames), 4)]
    plan.append((len(run.frames) - 1, 4, 0, 6 * FPS))
    return plan


def render(run: Run, out_path: Optional[str], stills_dir: Optional[str] = None) -> None:
    pygame.init()
    fonts = Fonts()
    win = pygame.Surface((WIDTH, HEIGHT))
    canvas = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT))
    scene = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT))
    layer = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT), pygame.SRCALPHA)
    replay = pv.Replay(run.frames, run.polygons)
    out = pv.open_video_writer(out_path, WIDTH, HEIGHT, FPS) if out_path else None
    drawn, last_key = -1, None
    for i, (k, phase, try_index, n) in enumerate(frames_plan(run)):
        while drawn < k:
            drawn += 1
            replay.draw(canvas, drawn)
        key = (phase, try_index if phase == 1 else 0)
        if stills_dir and (key == last_key and phase != 0 or (phase == 0 and k % 30)):
            continue
        last_key = key
        scene.blit(canvas, (0, 0))
        draw_map_overlay(layer, fonts, run, k, phase, try_index)
        scene.blit(layer, (0, 0))
        scene.blit(fonts.time.render(f"Time: {(k + 1) * DT:.1f} s", True, (0, 0, 0)), pv.FONT_LOCATION)
        win.blit(scene, (0, 0))
        draw_panel(win, fonts, run, k, phase, try_index, scene)
        if stills_dir:
            pygame.image.save(win, os.path.join(stills_dir, f"{i:04d}_p{phase}_t{try_index}_k{k:03d}.png"))
            continue
        for _ in range(n):
            pv.write_frame(out, win)
    if out is not None:
        out.stdin.close()
        if out.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {out_path}")
    pygame.quit()


def prepare() -> None:
    """
    The replay and the recorded repairs of the run, if they are not there yet (a few minutes)
    """
    if not (RUN_DIR / "replay" / f"merit_shared_seed{SEED}_data.pkl").exists():
        from experiments.token_replan import run_variant

        run_variant("merit_shared", SEED, str(RUN_DIR), NUM_ROBOTS, video=True, timing="tracker", positions="visible")
    if not CACHE.exists():
        from experiments.explanation.record import record

        data = record("merit_shared", SEED, NUM_ROBOTS, None, "tracker", "visible")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE, "wb") as f:
            pickle.dump(data, f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stills", type=str, default=None, help="only save a few frames as png here")
    args = parser.parse_args()
    prepare()
    run = Run()
    print(f"replan at {run.repair['step'] * DT:.1f} s, {len(run.repair['tried'])} tries, "
          f"stops for good at {(run.stop + 1) * DT:.1f} s")
    if args.stills:
        os.makedirs(args.stills, exist_ok=True)
        render(run, None, args.stills)
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = str(OUT_DIR / f"stuck_merit_shared_seed{SEED}_6robot_timingtracker_positionsvisible_robot{ROBOT}.mp4")
    render(run, out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
