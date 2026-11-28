"""
    merit_shared (4 robots by default, seed 0) with the times of the shared paths at SPEED (1.6 m/s, before) and with
    --timing tracker, side by side: the replays of experiments/token_replan.py with, for every robot,
    - its +1 s / +2 s / +3 s positions as the others predict them from its shared path
    - the position predicted 1 s ago for now, joined to where the robot is: the length of the line is the error
    and under each replay the token, the replans so far, the mean prediction errors so far and the arrival times.

    The predictions are those of PlanBoard.predict, computed from the recorded shared paths
    (experiments/explanation/make_timing_video.py checks them against the errors of the log).

    python3 -m experiments.explanation.make_compare_video
    -> video/explanation/compare_speed_vs_tracker_merit_shared_seed0.mp4
    python3 -m experiments.explanation.make_compare_video --robots 8
    -> video/explanation/compare_speed_vs_tracker_merit_shared_seed0_8robot.mp4
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

from ma_replan import pygame_visualizer as pv  # noqa: E402
from experiments.explanation.make_repair_replay import (  # noqa: E402
    DT, FPS, INK, MUTED, OUT_DIR, PANEL_BG, Fonts, color_of, polyline, px)
from experiments.explanation.make_timing_video import ERROR_HORIZONS, HORIZONS, Run  # noqa: E402

MAP = 1000  # [px] each replay is scaled to MAP x MAP
PANEL_H = 420
WIDTH, HEIGHT = 2 * MAP, MAP + PANEL_H
TITLES = {"speed": "이전: 공유 경로를 1.6 m/s로 가정", "tracker": "tracker 시각표 (앞보기 1.0 m)"}
TAGS = {"speed": (130, 130, 130), "tracker": (31, 119, 180)}


def error_timeline(run: Run) -> Dict[float, List[Tuple[int, float]]]:
    """
    Run.prediction_errors with the clock each error is known at
    """
    out = {h: [] for h in ERROR_HORIZONS}
    for receiver in range(run.num_robots):
        last = run.done_step[receiver]
        for clock in range(1, last + 1):
            for other in range(run.num_robots):
                if other == receiver or run.done_step[other] < clock:
                    continue
                for h in ERROR_HORIZONS:
                    due = clock + int(round(h / DT))
                    if due <= last:
                        out[h].append((due, float(np.linalg.norm(run.pos(other, due) - run.predict(other, clock, h)))))
    return {h: sorted(v) for h, v in out.items()}


def mean_until(timeline: List[Tuple[int, float]], clock: int) -> float:
    errors = [e for due, e in timeline if due <= clock]
    return float(np.mean(errors)) if errors else float("nan")


def draw_predictions(layer: pygame.Surface, run: Run, clock: int) -> None:
    layer.fill((0, 0, 0, 0))
    lag = int(round(1.0 / DT))
    for r in range(run.num_robots):
        if run.done_step[r] < clock or run.visible_post(r, clock) is None:
            continue
        me = color_of(r)
        now = run.pos(r, clock)
        points = [now] + [run.predict(r, clock, h) for h in HORIZONS]
        polyline(layer, me + (200,), points, 3)
        for k, p in enumerate(points[1:]):
            pygame.draw.circle(layer, (255, 255, 255, 255), px(p), 13 - 2 * k)
            pygame.draw.circle(layer, me + (255 - 50 * k,), px(p), 10 - 2 * k)
        if clock - lag >= 1 and run.visible_post(r, clock - lag) is not None:
            then = run.predict(r, clock - lag, 1.0)
            pygame.draw.line(layer, (214, 39, 40, 255), px(then), px(now), 4)
            pygame.draw.circle(layer, (255, 255, 255, 255), px(then), 12)
            pygame.draw.circle(layer, (20, 20, 20, 255), px(then), 12, 3)


def draw_panel(win: pygame.Surface, fonts: Fonts, run: Run, timeline, clock: int, x0: int) -> None:
    pygame.draw.rect(win, PANEL_BG, (x0, MAP, MAP, PANEL_H))
    pygame.draw.line(win, (210, 214, 222), (x0, MAP), (x0 + MAP, MAP), 2)
    if x0 > 0:
        pygame.draw.line(win, (210, 214, 222), (x0, 0), (x0, HEIGHT), 3)
    x, y = x0 + 30, MAP + 18
    pygame.draw.rect(win, TAGS[run.timing], (x, y + 6, 18, 18))
    win.blit(fonts.title.render(TITLES[run.timing], True, INK), (x + 30, y - 4))
    y += 50
    holder = run.holders.get(clock // 10)
    replans = sum(1 for r in run.rec["replans"] if r["step"] <= clock)
    total = len(run.rec["replans"])
    left = [(f"토큰: robot {holder}" if holder is not None else "토큰: -", color_of(holder) if holder is not None else MUTED),
            (f"재계획 {replans}번 (전체 {total}번)", INK),
            ("예측 오차 평균 (지금까지)", INK),
            (f"  1 s 뒤 {mean_until(timeline[1.0], clock):.2f} m · 3 s 뒤 {mean_until(timeline[3.0], clock):.2f} m", INK)]
    yy = y
    for text, col in left:
        win.blit(fonts.text.render(text, True, col), (x, yy))
        yy += 40
    xr = x0 + MAP // 2 + 20
    win.blit(fonts.bold.render("도착 시각", True, INK), (xr, y))
    yy = y + 40
    per_column = 4
    for r in range(run.num_robots):
        if r and r % per_column == 0:
            xr, yy = xr + 230, y + 40
        t = run.results[r]["time"]
        outcome = run.results[r]["outcome"]
        if clock * DT >= t - 1e-9 or clock >= len(run.frames):  # the replay ends with the last step before the end
            text = f"robot {r}: {t:.1f} s" if outcome == "goal" else f"robot {r}: {outcome}"
        else:
            text = f"robot {r}: 주행 중"
        win.blit((fonts.small if run.num_robots > 4 else fonts.text).render(text, True, color_of(r)), (xr, yy))
        yy += 40


def make(out_path: str, stills_dir: str = None, num_robots: int = 4, variant: str = "merit_shared") -> None:
    runs = [Run("speed", num_robots, variant), Run("tracker", num_robots, variant)]
    timelines = [error_timeline(r) for r in runs]
    for run, tl in zip(runs, timelines):
        print(f"{run.timing}: mean prediction error 1 s {np.mean([e for _, e in tl[1.0]]):.2f} m, "
              f"3 s {np.mean([e for _, e in tl[3.0]]):.2f} m, replans {len(run.rec['replans'])}")
    pygame.init()
    fonts = Fonts()
    win = pygame.Surface((WIDTH, HEIGHT))
    canvases = [pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT)) for _ in runs]
    layer = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT), pygame.SRCALPHA)
    scene = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT))
    replays = [pv.Replay(r.frames, r.polygons) for r in runs]
    n = max(len(r.frames) for r in runs)
    out = None if stills_dir else pv.open_video_writer(out_path, WIDTH, HEIGHT, FPS)
    picks = {60, 120, 200, n - 1}
    for k in range(n):
        clock = k + 1
        for i, (run, replay, canvas) in enumerate(zip(runs, replays, canvases)):
            kk = min(k, len(run.frames) - 1)
            if kk == k:
                replay.draw(canvas, kk)
            if stills_dir and k not in picks:
                continue
            c = min(clock, len(run.frames))
            scene.blit(canvas, (0, 0))
            draw_predictions(layer, run, c)
            scene.blit(layer, (0, 0))
            ended = "  (end)" if clock > len(run.frames) else ""
            scene.blit(fonts.time.render(f"Time: {c * DT:.1f} s{ended}", True, (0, 0, 0)), pv.FONT_LOCATION)
            win.blit(pygame.transform.smoothscale(scene, (MAP, MAP)), (i * MAP, 0))
            draw_panel(win, fonts, run, timelines[i], c, i * MAP)
        legend(win, fonts)
        if stills_dir:
            if k in picks:
                pygame.image.save(win, os.path.join(stills_dir, f"{k:03d}.png"))
            continue
        pv.write_frame(out, win)
    if out is not None:
        for _ in range(3 * FPS):
            pv.write_frame(out, win)
        out.stdin.close()
        if out.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {out_path}")
    pygame.quit()


def legend(win: pygame.Surface, fonts: Fonts) -> None:
    y = HEIGHT - 52
    x = 30
    pygame.draw.line(win, (120, 120, 120), (x, y + 14), (x + 70, y + 14), 3)
    for k, cx in enumerate((x + 18, x + 40, x + 60)):
        pygame.draw.circle(win, (120, 120, 120), (cx, y + 14), 10 - 2 * k)
    win.blit(fonts.small.render("공유 경로로 예측한 +1 / +2 / +3 s 위치 (색 = 로봇)", True, INK), (x + 86, y))
    x = MAP + 30
    pygame.draw.line(win, (214, 39, 40), (x, y + 14), (x + 50, y + 14), 4)
    pygame.draw.circle(win, (255, 255, 255), (x, y + 14), 11)
    pygame.draw.circle(win, (20, 20, 20), (x, y + 14), 11, 3)
    win.blit(fonts.small.render("1 s 전에 예측한 지금 위치 → 실제 위치 (선 길이 = 1 s 예측 오차)", True, INK), (x + 66, y))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stills", type=str, default=None, help="only save a few frames as png here")
    parser.add_argument("--robots", type=int, default=4)
    parser.add_argument("--variant", type=str, default="merit_shared")
    args = parser.parse_args()
    if args.stills:
        os.makedirs(args.stills, exist_ok=True)
        make(None, args.stills, args.robots, args.variant)
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    robots = "" if args.robots == 4 else f"_{args.robots}robot"
    out_path = str(OUT_DIR / f"compare_speed_vs_tracker_{args.variant}_seed0{robots}.mp4")
    make(out_path, None, args.robots, args.variant)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
