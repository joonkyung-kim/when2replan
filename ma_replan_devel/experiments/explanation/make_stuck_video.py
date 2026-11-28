"""
    Why a robot of a token_replan run never reaches its goal: the replay, slowed down where DWA gets stuck, with DWA's
    120 candidate trajectories and the distance it keeps from the pillars, then fast forward to the timeout with the
    bids of the robot.

    In rr_shared with --timing tracker (4 robots, seed 0) robot 2 runs along a pillar at about 1.2 m at 2 m/s and comes
    to the corner of the pillar: every candidate of DWA comes closer than robot radius + inflation (1.1 m) and costs
    inf. DWA takes np.argmin of the costs, which is candidate 0 when all are inf: the slowest speed and the largest
    right turn. The robot stops 0.96 m from the pillar, inside the inflation, so from then on every candidate is in
    collision, and it turns on the spot until the timeout. Its bid stays 0 (the path is not blocked and a new path is as
    long), so the token does not make it replan either.

    The stuck step is found from the replay: the first frame from which DWA chose candidate 0 until the end.

    python3 -m experiments.explanation.make_stuck_video
    -> video/explanation/stuck_rr_shared_seed0_timingtracker_robot2.mp4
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
from ma_replan.paths import OUTPUT_DIR  # noqa: E402
from experiments.explanation.make_repair_replay import (  # noqa: E402
    DISC_RED, DT, FPS, HEIGHT, INK, MUTED, OUT_DIR, PANEL_BG, PANEL_W, WIDTH, Fonts, color_of, label, m, polyline, px)

NUM_ROBOTS = 4
CLEARANCE = 1.1  # [m] robot radius + inflation_radius (config/run/multi_robot.yaml): DWA's candidates must keep this
SLOW = 6  # frames per step in the slow part
FAST = 4  # steps per frame in the fast part
ZOOM_HALF = 4.0  # [m] half size of the zoomed square
GOOD = (30, 140, 60)


class Run:
    def __init__(self, variant: str, timing: str, robot: int) -> None:
        import navigation_stack_py.gym_env  # noqa: F401, the pickled frames refer to navigation_stack_py.common

        suffix = "" if timing == "speed" else f"_timing{timing}"
        out = OUTPUT_DIR / "token_replan" / f"{NUM_ROBOTS}robot{suffix}"
        with open(out / "replay" / f"{variant}_seed0_data.pkl", "rb") as f:
            self.frames = pickle.load(f)
        with open(out / "replay" / f"{variant}_seed0_map.pkl", "rb") as f:
            self.polygons = pickle.load(f)
        self.results = {r["robot"]: r for r in yaml.safe_load((out / "results" / f"{variant}_seed0.yaml").read_text())}
        self.variant, self.timing, self.robot = variant, timing, robot
        self.holders = {}
        for r in self.results.values():
            for c in r["cycles"]:
                self.holders[c["cycle"]] = c["holder"]
        self.cycles = {c["cycle"]: c for c in self.results[robot]["cycles"]}
        self.boxes = [(np.asarray(p).min(0), np.asarray(p).max(0)) for p in self.polygons]
        best = [self.data(k)["local_path_best_index"] for k in range(len(self.frames))]
        self.stuck = next(k for k in range(len(best)) if all(b == 0 for b in best[k:]))  # frame index

    def data(self, k: int) -> dict:
        frame = self.frames[k]
        if self.robot == 0:
            return dict(robot_state=frame["robot_state"], global_path=frame["global_path"],
                        local_path_list=frame["local_path_list"], local_path_best_index=frame["local_path_best_index"])
        return next(o for o in frame["other_robots"] if o["robot_id"] == self.robot)

    def pillar_dist(self, points) -> np.ndarray:
        points = np.atleast_2d(points)
        d = np.full(len(points), np.inf)
        for lo, hi in self.boxes:
            d = np.minimum(d, np.linalg.norm(np.maximum(np.maximum(lo - points, points - hi), 0.0), axis=1))
        return d

    def others_dist(self, k: int) -> float:
        frame = self.frames[k]
        pos = {0: np.asarray(frame["robot_state"].pos[:2])}
        for o in frame["other_robots"]:
            pos[o["robot_id"]] = np.asarray(o["robot_state"].pos[:2])
        me = pos.pop(self.robot)
        return min(float(np.linalg.norm(me - p)) for p in pos.values())


def draw_overlay(layer: pygame.Surface, fonts: Fonts, run: Run, k: int, detail: bool) -> None:
    layer.fill((0, 0, 0, 0))
    d = run.data(k)
    me = color_of(run.robot)
    pos = np.asarray(d["robot_state"].pos[:2])
    # the distance DWA keeps from the pillars near the robot
    for lo, hi in run.boxes:
        if np.linalg.norm(np.maximum(np.maximum(lo - pos, pos - hi), 0.0)) > 6.0:
            continue
        rect = pygame.Rect(px(lo - CLEARANCE), (m(hi[0] - lo[0] + 2 * CLEARANCE), m(hi[1] - lo[1] + 2 * CLEARANCE)))
        pygame.draw.rect(layer, DISC_RED + (40,), rect, border_radius=m(CLEARANCE))
        pygame.draw.rect(layer, DISC_RED + (200,), rect, 2, border_radius=m(CLEARANCE))
    pygame.draw.circle(layer, tuple(pv.AMBER) + (255,), px(pos), m(1.0) + 6, 6)
    if detail and d["local_path_list"] is not None:
        trajs = np.asarray(d["local_path_list"])
        clear = np.array([run.pillar_dist(t).min() for t in trajs])
        for t, c in zip(trajs, clear):
            col = (150, 150, 150, 170) if c >= CLEARANCE else DISC_RED + (150,)
            polyline(layer, col, np.vstack((pos[None], t)), 2)
        best = d["local_path_best_index"]
        polyline(layer, (20, 20, 20, 255), np.vstack((pos[None], trajs[best])), 5)
    if detail:
        label(layer, fonts.map, f"robot {run.robot}", (px(pos)[0] + m(1.3), px(pos)[1] - m(1.3)), me)


def zoom(win: pygame.Surface, scene: pygame.Surface, run: Run, k: int, x: int, y: int, size: int, fonts: Fonts) -> None:
    pos = np.asarray(run.data(k)["robot_state"].pos[:2])
    c = px(pos)
    half = m(ZOOM_HALF)
    src = pygame.Rect(c[0] - half, c[1] - half, 2 * half, 2 * half).clip(scene.get_rect())
    img = pygame.transform.smoothscale(scene.subsurface(src), (size, size))
    win.blit(img, (x, y))
    pygame.draw.rect(win, (190, 194, 204), (x, y, size, size), 2)
    win.blit(fonts.small.render(f"확대: robot {run.robot} 주변 {2 * ZOOM_HALF:.0f} m × {2 * ZOOM_HALF:.0f} m", True, MUTED),
             (x, y - 30))


def draw_panel(win, fonts: Fonts, run: Run, k: int, phase: int, scene: pygame.Surface) -> None:
    x0 = pv.WINDOW_WIDTH
    pygame.draw.rect(win, PANEL_BG, (x0, 0, PANEL_W, HEIGHT))
    pygame.draw.line(win, (210, 214, 222), (x0, 0), (x0, HEIGHT), 2)
    x, y = x0 + 36, 28
    win.blit(fonts.title.render(f"{run.variant} · tracker 시각 · robot {run.robot} timeout", True, INK), (x, y))
    y += 52
    steps = ["1. 재생", "2. 멈추는 순간 (느리게)", "3. 제자리 회전 → 50 s timeout"]
    for i, text in enumerate(steps):
        active = i == phase
        img = (fonts.bold if active else fonts.text).render(text, True, INK if active else (165, 170, 182))
        if active:
            pygame.draw.rect(win, (255, 236, 179), (x - 10, y - 4, img.get_width() + 20, 38), border_radius=8)
        win.blit(img, (x, y))
        y += 40
    y += 10
    d = run.data(k)
    st = d["robot_state"]
    pos = np.asarray(st.pos[:2])
    clock = k + 1
    cycle = clock // 10
    holder = run.holders.get(cycle)
    log = run.cycles.get(cycle)
    best = d["local_path_best_index"]
    lines = [(f"robot {run.robot}:  v = {st.linear_vel[0]:.2f} m/s   ω = {st.angular_vel:+.2f} rad/s", color_of(run.robot), True),
             (f"기둥까지 {run.pillar_dist(pos)[0]:.2f} m  (DWA가 지킬 거리 {CLEARANCE} m)", INK, False),
             (f"DWA 선택: 후보 #{best}" + ("  ← 모든 후보가 충돌 판정" if k >= run.stuck else ""),
              DISC_RED if k >= run.stuck else INK, False),
             (f"가장 가까운 다른 로봇 {run.others_dist(k):.1f} m", MUTED, False)]
    if holder is not None:
        lines.append((f"토큰: robot {holder}", color_of(holder), False))
    if log is not None:
        cost_new = "∞ (계획 실패)" if not np.isfinite(log["cost_new"]) else f"{log['cost_new']:.1f} m"
        lines.append((f"{cycle} s의 bid {log['bid']:.1f}: 지금 경로 {log['cost_current']:.1f} m, 새 경로 {cost_new}", INK, False))
    y = panel_lines(win, fonts, x, y, lines)
    y += 12
    if phase == 0:
        text = [("기둥 옆을 약 1.2 m 거리로 2 m/s로 달림", INK),
                ("경로는 기둥 모서리를 1.0 m 거리로 돌아감", INK),
                ("(DWA가 지킬 거리 1.1 m보다 가까움)", MUTED),
                ("다른 로봇 예측과 3.9 m 이상: 공유 경로 벌점(2.2 m) 안 걸림", MUTED)]
    elif phase == 1:
        text = [("DWA: 1 s 후보 궤적 120개 중 비용 최소 선택", INK),
                ("기둥 1.1 m 안에 들어가는 후보는 충돌 → 비용 ∞", INK),
                ("빨간 선 = 충돌 판정 후보 (근사), 검은 선 = 선택", MUTED),
                (f"{(run.stuck + 1) * DT:.1f} s: 모든 후보가 ∞ → argmin이 0번 반환", DISC_RED),
                ("0번 = 가장 느린 속도 + 최대 우회전", INK),
                ("감속하며 돌다가 기둥 0.96 m에서 멈춤 (1.1 m 안)", INK)]
    else:
        text = [("이후 매 step 모든 후보가 충돌 → 계속 0번", INK),
                ("= v = 0, ω = −2.0: 제자리 회전", INK),
                ("재계획도 안 됨: 막힘·겹침 아님, 새 경로 길이 같음 → bid 0", INK),
                ("새 경로 계획이 실패(∞)하는 주기도 있음: 출발점이 1.1 m 안", MUTED),
                (None, None),
                ("원인: 모든 후보가 충돌일 때 DWA의 복구 동작이 없음", DISC_RED),
                ("(when2replan DWA. 같은 seed의 1.6 m/s 실행에서는 안 생김)", MUTED)]
    y = panel_lines(win, fonts, x, y, [(t, c, False) for t, c in text])
    if phase >= 1:
        size = min(PANEL_W - 72, HEIGHT - y - 60)
        zoom(win, scene, run, k, x, HEIGHT - size - 24, size, fonts)


def panel_lines(win, fonts: Fonts, x: int, y: int, lines) -> int:
    for text, col, bold in lines:
        if text is None:
            y += 16
            continue
        win.blit((fonts.bold if bold else fonts.text).render(text, True, col), (x, y))
        y += 36
    return y


def frames_plan(run: Run) -> List[tuple]:
    """
    (frame index, phase, number of video frames)
    """
    start, end = max(run.stuck - 15, 0), min(run.stuck + 12, len(run.frames) - 1)
    plan = [(k, 0, 1) for k in range(start)]
    plan += [(k, 1, SLOW) for k in range(start, end + 1)]
    plan += [(k, 2, 1) for k in range(end + 1, len(run.frames), FAST)]
    plan.append((len(run.frames) - 1, 2, 60))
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
    plan = frames_plan(run)
    picks = {plan[0][0], run.stuck - 3, run.stuck + 1, run.stuck + 10, len(run.frames) - 1} if stills_dir else set()
    drawn = -1
    for k, phase, n in plan:
        while drawn < k:
            drawn += 1
            replay.draw(canvas, drawn)
        if stills_dir and k not in picks:
            continue
        scene.blit(canvas, (0, 0))
        draw_overlay(layer, fonts, run, k, detail=phase >= 1)
        scene.blit(layer, (0, 0))
        scene.blit(fonts.time.render(f"Time: {(k + 1) * DT:.1f} s", True, (0, 0, 0)), pv.FONT_LOCATION)
        win.blit(scene, (0, 0))
        draw_panel(win, fonts, run, k, phase, scene)
        if stills_dir:
            pygame.image.save(win, os.path.join(stills_dir, f"{k:03d}.png"))
            continue
        for _ in range(n):
            pv.write_frame(out, win)
    if out is not None:
        out.stdin.close()
        if out.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {out_path}")
    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, default="rr_shared")
    parser.add_argument("--timing", type=str, default="tracker", choices=("speed", "tracker"))
    parser.add_argument("--robot", type=int, default=2)
    parser.add_argument("--stills", type=str, default=None, help="only save a few frames as png here")
    args = parser.parse_args()
    run = Run(args.variant, args.timing, args.robot)
    print(f"robot {args.robot} stuck from t = {(run.stuck + 1) * DT:.1f} s (DWA candidate 0 until the end)")
    if args.stills:
        os.makedirs(args.stills, exist_ok=True)
        render(run, None, args.stills)
        return
    suffix = "" if args.timing == "speed" else f"_timing{args.timing}"
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = str(OUT_DIR / f"stuck_{args.variant}_seed0{suffix}_robot{args.robot}.mp4")
    render(run, out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
