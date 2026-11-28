"""
    Explanation video: how TimedDijkstra (ma_replan/shared_plans.py) adds the red discs and plans again, step by step,
    drawn from the real merit_shared run (4 robots, seed 0) that make_video.py also uses:
    - the shared plans on the PlanBoard and how a receiver turns them into predicted positions
    - robot 0's replan at t = 1.9 s: 3 Dijkstra paths, 2 conflicts, 18 discs
    - the repair loop (at most 8 repairs) and how it ends, with robot 1 at t = 3.9 s (4 repairs) and
      robot 3 at t = 10.9 s (the discs close the way, the last path is kept)

    python3 -m experiments.explanation.make_repair_video   # -> video/explanation/red_discs_explained.mp4
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from multiprocessing import Pool
from typing import List, Optional, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

from ma_replan import shared_plans as shared
from experiments.explanation import make_video as mv
from experiments.explanation.record import point_at_time

V = "merit_shared"
DT = mv.DT
ZONE_COLOR = "#555555"


# ---------------------------------------------------------------- the data of one replan

class Replan:
    """
    One recorded replan of TimedDijkstra: the paths it tried, the conflicts and the discs, with the predictions
    the robot used (the same as shared.first_conflict: the others seen at this step, their shared plans, SPEED)
    """

    def __init__(self, index: int) -> None:
        d = mv.DATA[V]
        self.rec = d["rec"]
        rep = self.rec["repairs"][index]
        self.robot = rep["robot"]
        self.step = rep["step"]  # simulator steps since the reset when Dijkstra runs, after 0.9 s on the old path
        self.t0 = self.step * DT
        self.states = d["robots"][self.step - 1]
        self.seen = {r: self.states[r]["pos"] for r in range(4) if r != self.robot}
        self.tried = rep["tried"]
        self.conflicts = rep["conflicts"]  # per try: None or (other, time, point)
        self.discs = [[]] + [list(x) for x in rep["discs_per_try"]]  # discs used for try i (cumulative)
        self.blocked = len(self.discs) > len(self.tried)  # the last discs closed the way
        self.final = rep["final"]

    def predict(self, robot: int, t: float) -> np.ndarray:
        p = mv.predict(self.rec, robot, self.seen[robot], self.step, [max(t, self.t0) - self.t0])
        return self.seen[robot] if p is None else p[0]

    def on_path(self, i: int, t: float) -> np.ndarray:
        return point_at_time(self.tried[i], self.t0, t)

    def end_time(self, i: int) -> float:
        return self.t0 + shared.arc_length(self.tried[i])[-1] / shared.SPEED

    def new_discs(self, i: int) -> Tuple[List[Tuple[float, np.ndarray, bool]], int]:
        """
        The discs added after try i: (time, center, kept) for each of the 9 times around the conflict
        """
        other, t_c, _ = self.conflicts[i]
        times = np.arange(t_c - shared.TIME_WINDOW, t_c + shared.TIME_WINDOW + 1e-9, 0.25)
        added = self.discs[i + 1][len(self.discs[i]):] if i + 1 < len(self.discs) else []
        out = []
        for t in times:
            c = self.predict(other, t)
            kept = any(np.linalg.norm(c - a) < 1e-3 for a in added)
            out.append((float(t), c, kept))
        return out, other


REPLANS = {}


def replan(index: int) -> Replan:
    if index not in REPLANS:
        REPLANS[index] = Replan(index)
    return REPLANS[index]


# ---------------------------------------------------------------- drawing

def base_map(fig, r: Replan, rect=(0.025, 0.045, 0.465, 0.83), others=True, shared_paths=True, robots=True):
    ax = mv.map_axes(fig, rect)
    d = mv.DATA[V]
    mv.draw_map(ax, d["polygons"])
    for k in range(4):
        mv.draw_goal(ax, r.states[k]["goal"], k)
        if k != r.robot and shared_paths:
            post = mv.visible_post(r.rec, k, r.step)
            mv.draw_path(ax, post["path"], k, lw=1.8, alpha=0.55, ls="--")
    if robots:
        for k in range(4):
            if k == r.robot or others:
                mv.draw_robot(ax, r.states[k], k, alpha=0.35 if k != r.robot else 0.6, holder=(k == r.robot))
    return ax


def draw_try_path(ax, r: Replan, i: int, accepted: bool = False, faded: bool = False) -> None:
    path = r.tried[i]
    if accepted:
        mv.draw_path(ax, path, r.robot, lw=5, alpha=1.0, zorder=5)
    elif faded:
        mv.draw_path(ax, path, r.robot, lw=2, alpha=0.3, ls="--", color=mv.CONFLICT_COLOR, zorder=4)
    else:
        mv.draw_path(ax, path, r.robot, lw=3.5, alpha=1.0, ls="--", color=mv.CONFLICT_COLOR, zorder=5)


def time_ticks(ax, r: Replan, i: int, every: float = 2.0) -> None:
    """
    The time this robot is expected at along its path, at SPEED from t0
    """
    t = np.ceil(r.t0 / every) * every
    while t < min(r.end_time(i), r.t0 + shared.HORIZON + 1e-9):
        p = r.on_path(i, t)
        ax.plot(*p, "o", color="black", ms=5, zorder=8)
        ax.text(p[0] + 0.35, p[1] + 0.35, f"{t:.0f}s", fontsize=11, zorder=8,
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.5))
        t += every


def draw_check(ax, r: Replan, i: int, tau: float, hit: Optional[int] = None) -> None:
    """
    The check of first_conflict at time tau: this robot on its path, the others at tau - 1, tau, tau + 1
    """
    me = r.on_path(i, tau)
    ax.add_patch(Circle(me, 1.0, fc=mv.COLORS[r.robot], ec="black", lw=1.5, alpha=0.8, zorder=7))
    ax.add_patch(Circle(me, shared.CONFLICT_DIST, fill=False, ec=ZONE_COLOR, lw=1.5, ls=(0, (4, 3)), zorder=7))
    for k in r.seen:
        ts = np.linspace(tau - shared.TIME_WINDOW, tau + shared.TIME_WINDOW, 9)
        band = np.array([r.predict(k, t) for t in ts])
        ax.plot(band[:, 0], band[:, 1], color=mv.COLORS[k], lw=9, alpha=0.25, solid_capstyle="round", zorder=6)
        p = r.predict(k, tau)
        ax.add_patch(Circle(p, 1.0, fill=False, ec=mv.COLORS[k], lw=2.5 if k == hit else 1.8, ls=(0, (3, 2)),
                            zorder=7))


def side(fig, items, width: int = 38, y: float = 0.86) -> float:
    return mv.bullets(fig, 0.53, y, items, width=width)


def clock_box(fig, text: str, color: str = "#1f2a44") -> None:
    fig.text(0.985, 0.06, text, fontsize=24, ha="right", va="bottom", color=color, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.4", fc="#f2f4f8", ec=color, lw=2))


# ---------------------------------------------------------------- scenes

def scene_title(path: str) -> None:
    fig = mv.new_figure()
    from matplotlib.patches import Rectangle

    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, color="#1f2a44", zorder=-2))
    fig.text(0.5, 0.64, "빨간 원은 어떻게 생기나", fontsize=60, color="white", ha="center", fontweight="bold")
    fig.text(0.5, 0.52, "shared: TimedDijkstra가 공유된 경로를 피해 다시 계획하는 과정", fontsize=30, color="#dfe6f3",
             ha="center")
    fig.text(0.5, 0.40, "merit_shared · 4대 · 16 pillar · seed 0 · 실제 실행 기록", fontsize=22, color="#aab6cc",
             ha="center")
    fig.text(0.5, 0.30, "ma_replan/shared_plans.py: PlanBoard, first_conflict, TimedDijkstra", fontsize=17,
             color="#8a97b0", ha="center", family="monospace")
    mv.finish(fig, path)


def scene_board(path: str, phase: int) -> None:
    """
    What is on the PlanBoard when robot 0 replans: one message per robot
    """
    r = replan(0)
    fig = mv.new_figure()
    mv.header(fig, "① 공유되는 데이터: PlanBoard (게시판)", f"t = {r.t0:.1f} s, robot {r.robot}가 계획하는 순간")
    ax = base_map(fig, r, shared_paths=False)
    for k in range(4):
        post = mv.visible_post(r.rec, k, r.step)
        pts = post["path"]
        mv.draw_path(ax, pts, k, lw=1.5, alpha=0.5)
        if phase >= 1:
            ax.plot(pts[::12, 0], pts[::12, 1], "o", color=mv.COLORS[k], ms=4.5, mec="black", mew=0.4, zorder=5)
    if phase == 0:
        items = ["#경로를 바꾼 로봇은 메시지 1개를 게시판에 올립니다",
                 "  메시지 = (보낸 시각, 경로 점들)",
                 "  처음 출발할 때 계획한 경로도 올립니다",
                 "#게시판 = 로봇별 메시지 목록 (PlanBoard.posts)",
                 "  읽을 때는 로봇마다 가장 최근 메시지 1개만 씁니다",
                 "  올린 다음 스텝(0.1 s 뒤)부터 다른 로봇에게 보입니다",
                 "#요청·응답이 아닙니다",
                 "  토큰과 상관없이 모든 로봇이 언제든 읽습니다"]
        side(fig, items)
    else:
        fig.text(0.53, 0.86, "지금 게시판에 있는 최신 메시지 (실제 값)", fontsize=21, fontweight="bold", va="top")
        y = 0.79
        for k in range(4):
            post = mv.visible_post(r.rec, k, r.step)
            pts = post["path"]
            fig.text(0.53, y, f"robot {k}", fontsize=18, color=mv.COLORS[k], fontweight="bold", va="top")
            fig.text(0.61, y, f"보낸 시각 step {post['step']} (t = {post['step'] * DT:.1f} s),  점 {len(pts)}개",
                     fontsize=17, va="top")
            first = ", ".join(f"({p[0]:.2f}, {p[1]:.2f})" for p in pts[:3])
            fig.text(0.61, y - 0.04, f"[{first}, …]", fontsize=14, va="top", family="monospace", color="#444444")
            y -= 0.105
        mv.bullets(fig, 0.53, y - 0.01, [
            "점마다 시각·속도는 없습니다. 위치 (x, y) [m]만 있습니다",
            "  점 간격 0.1 m (Dijkstra 격자) · 메시지 크기 = 1 + 2 × 점 개수 (float)",
            "  지도의 작은 점 = 메시지의 점 12개마다 하나",
        ], width=44, size=18)
    mv.finish(fig, path)


def scene_predict(path: str, tau: float) -> None:
    """
    How a receiver turns a message into a predicted position: nearest point + SPEED * time
    """
    r = replan(0)
    fig = mv.new_figure()
    mv.header(fig, "② 받은 경로로 미래 위치를 예측하는 법", f"t = {r.t0:.1f} s 기준  +{tau:.1f} s")
    ax = base_map(fig, r, others=False)
    for k in r.seen:
        mv.draw_robot(ax, r.states[k], k, alpha=0.75)
        post = mv.visible_post(r.rec, k, r.step)["path"]
        nearest = post[int(np.argmin(np.linalg.norm(post - r.seen[k], axis=1)))]
        ax.plot(*nearest, "s", color="black", ms=7, zorder=9)
        p = r.predict(k, r.t0 + tau)
        ts = np.linspace(r.t0, r.t0 + tau, 30)
        trace = np.array([r.predict(k, t) for t in ts])
        ax.plot(trace[:, 0], trace[:, 1], color=mv.COLORS[k], lw=5, alpha=0.8, zorder=6)
        ax.add_patch(Circle(p, 1.0, fill=False, ec=mv.COLORS[k], lw=2.5, ls=(0, (3, 2)), zorder=7))
        ax.text(p[0], p[1] + 1.25, f"+{tau:.0f}s", ha="center", fontsize=12, color=mv.COLORS[k], fontweight="bold",
                zorder=9, bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.5))
    items = ["#받은 로봇이 직접 계산합니다 (PlanBoard.predict)",
             "  1. 상대가 지금 보이는 위치에서 가장 가까운 경로 점 (■)",
             "  2. 그 점부터 경로를 따라 1.6 m/s × 시간만큼 이동",
             "  3. 경로 끝에 닿으면 끝에 멈춘다고 봅니다",
             "#1.6 m/s = 이 실행들에서 DWA의 평균 속도 (최대 2.0 m/s)",
             "  고정값이라 상대가 멈추거나 느려지면 틀립니다",
             "  measured 변형은 지난 1초 동안 실제로 움직인 속도를 씁니다",
             f"!지금 +{tau:.0f}초: 굵은 선만큼 이동했다고 예측 ({shared.SPEED * tau:.1f} m)"]
    side(fig, items)
    mv.finish(fig, path)


def scene_try(path: str, index: int, i: int, phase: int) -> None:
    """
    phase 0: the path Dijkstra returned, 1: with the times along it
    """
    r = replan(index)
    fig = mv.new_figure()
    mv.header(fig, f"③ {i + 1}번째 계획: Dijkstra가 경로를 냄 (robot {r.robot})",
              f"t = {r.t0:.1f} s · 원 {len(r.discs[i])}개")
    ax = base_map(fig, r)
    mv.draw_discs(ax, r.discs[i], alpha=0.3)
    for j in range(i):
        draw_try_path(ax, r, j, faded=True)
    draw_try_path(ax, r, i)
    if phase >= 1:
        time_ticks(ax, r, i)
    if i == 0:
        items = [f"#robot {r.robot}가 토큰을 받아 경로를 바꿉니다",
                 "  지금까지 배운 when2replan의 Dijkstra 그대로 (빨간 점선)",
                 "  시작점 = committed start의 $\\hat{p}$ (0.9초 뒤 예상 위치)"]
    else:
        items = [f"#빨간 원 {len(r.discs[i])}개를 장애물로 넣은 지도에서 다시 계획",
                 "  원을 피하는 새 경로 (빨간 점선)",
                 "  흐린 점선 = 이전에 시도한 경로"]
    if phase >= 1:
        items += ["#경로에 시각을 붙입니다",
                  f"  이 로봇도 1.6 m/s로 간다고 보고, t = {r.t0:.1f} s에 출발",
                  "  검은 점 = 그 곳에 도착할 예상 시각 (2초마다)",
                  "#이제 15초 앞까지 다른 로봇과 겹치는지 검사 →"]
    side(fig, items)
    mv.finish(fig, path)


def scene_check(path: str, index: int, i: int, tau: float, hit: bool) -> None:
    r = replan(index)
    conflict = r.conflicts[i]
    fig = mv.new_figure()
    mv.header(fig, f"④ {i + 1}번째 경로 검사: 같은 시각에 2.3 m 안으로 오는 로봇이 있나?",
              f"robot {r.robot}, 계획 t = {r.t0:.1f} s")
    ax = base_map(fig, r, others=False)
    mv.draw_discs(ax, r.discs[i], alpha=0.25)
    for j in range(i):
        draw_try_path(ax, r, j, faded=True)
    draw_try_path(ax, r, i)
    draw_check(ax, r, i, tau, hit=conflict[0] if hit and conflict else None)
    if hit and conflict is not None:
        other, t_c, point = conflict
        mv.draw_x(ax, point, size=0.8)
        ax.text(point[0], point[1] - 1.6, f"robot {other}와 겹침", ha="center", va="top", fontsize=16,
                color=mv.CONFLICT_COLOR, fontweight="bold", zorder=10, bbox=dict(fc="white", ec="none", alpha=0.85))
    items = ["#검사 방법 (first_conflict)",
             "  시각 τ를 앞으로 돌려 가며:",
             "  내 위치 = 내 경로 위의 τ 위치 (색칠한 원)",
             "  상대 위치 = 공유 경로로 예측한 τ 위치 (점선 원)",
             "  상대의 τ−1 ~ τ+1초 구간 (흐린 굵은 선)도 함께 봅니다",
             "    1.6 m/s가 추측이라 ±1초 여유를 둡니다",
             "  회색 점선 원(2.3 m) 안에 상대가 들어오면 '겹침'",
             "    2.3 m = 로봇 반경 1 m × 2 + 여유 0.3 m",
             "  15초 뒤까지만 검사합니다"]
    if hit and conflict is not None:
        items += [f"!t ≈ {conflict[1]:.1f} s에 robot {conflict[0]}와 겹침 → 원을 넣으러 →"]
    elif hit:
        items += ["#15초 동안 겹침 없음 → 이 경로로 결정"]
    side(fig, items, width=40)
    clock_box(fig, f"τ = {tau:5.2f} s", mv.CONFLICT_COLOR if hit and conflict else "#1f2a44")
    mv.finish(fig, path)


def scene_discs(path: str, index: int, i: int, n_shown: int) -> None:
    """
    The 9 discs after try i appear one by one (n_shown of them), then n_shown = 10 shows them as obstacles
    """
    r = replan(index)
    other, t_c, point = r.conflicts[i]
    new, _ = r.new_discs(i)
    fig = mv.new_figure()
    mv.header(fig, f"⑤ 빨간 원 넣기: robot {other}의 t ≈ {t_c:.1f} s ± 1초 예측 위치",
              f"robot {r.robot}, {i + 1}번째 경로의 겹침")
    ax = base_map(fig, r, others=False)
    mv.draw_robot(ax, r.states[other], other, alpha=0.35)
    mv.draw_discs(ax, r.discs[i], alpha=0.2)
    draw_try_path(ax, r, i, faded=True)
    mv.draw_x(ax, point, size=0.6)
    for j, (t, c, kept) in enumerate(new[:min(n_shown, len(new))]):
        if n_shown > len(new) and kept:
            ax.add_patch(Circle(c, shared.DISC_RADIUS, fc=mv.CONFLICT_COLOR, ec="none", alpha=0.35, zorder=3))
            if j == len(new) // 2:
                ax.add_patch(Circle(c, shared.DISC_RADIUS + 1.1, fill=False, ec=mv.CONFLICT_COLOR, lw=1.5, ls=":",
                                    zorder=3))
        ax.plot(*c, "o" if kept else "x", color=mv.CONFLICT_COLOR if kept else "#777777", ms=8, mew=2, zorder=8)
        if j % 2 == 0 or j == len(new) - 1:
            off = np.array([0.0, 0.55]) if j % 4 == 0 else np.array([0.0, -0.9])
            ax.text(c[0] + off[0], c[1] + off[1], f"{t:.2f}s", ha="center", fontsize=10.5, zorder=9,
                    color="#222222" if kept else "#777777", bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.4))
    removed = sum(1 for _, _, k in new if not k)
    items = [f"#겹친 시각 t ≈ {t_c:.1f} s의 앞뒤 1초를 0.25 s 간격으로",
             f"  {t_c - 1:.2f}, {t_c - 0.75:.2f}, …, {t_c + 1:.2f} s → 시각 9개",
             f"  각 시각의 robot {other} 예측 위치 = 원의 중심 (●)",
             "#왜 여러 개인가: 상대가 정확히 언제 올지 모르기 때문",
             "  1.6 m/s는 추측 → ±1초 동안 있을 수 있는 곳을 모두 막음",
             "  원 9개가 상대 경로를 따라 줄지어 '막대'처럼 됩니다"]
    if n_shown > len(new):
        items += ["#원 반경 1.3 m (빨강), Dijkstra는 여기에 1.1 m를 더 부풀림",
                  "  로봇 반경 1.0 + inflation 0.1 → 가운데 원의 바깥 점선",
                  "  → 내 경로가 원 중심에서 2.4 m 이상 떨어짐 (> 2.3 m)"]
        if removed:
            items += [f"  ×: 출발점이나 목표 근처라 뺀 원 {removed}개 (넣으면 출발·도착이 막힘)"]
        items += ["#원은 이번 계획에만 쓰는 임시 장애물, 지도는 그대로"]
    side(fig, items, width=40)
    mv.finish(fig, path)


def scene_accept(path: str, index: int) -> None:
    r = replan(index)
    fig = mv.new_figure()
    mv.header(fig, f"⑥ 결정: {len(r.tried)}번째 경로 (robot {r.robot})", f"t = {r.t0:.1f} s")
    ax = base_map(fig, r)
    mv.draw_discs(ax, r.discs[len(r.tried) - 1], alpha=0.3)
    for j in range(len(r.tried) - 1):
        draw_try_path(ax, r, j, faded=True)
    draw_try_path(ax, r, len(r.tried) - 1, accepted=True)
    items = [f"#계획 {len(r.tried)}번, 고치기 {len(r.tried) - 1}번, 원 {len(r.discs[len(r.tried) - 1])}개"]
    for j, c in enumerate(r.conflicts):
        items += [f"  {j + 1}번째: " + ("겹침 없음 → 결정" if c is None else f"robot {c[0]}와 t ≈ {c[1]:.1f} s에 겹침")]
    items += ["#결과: 처음부터 중앙을 비켜 가는 경로 (굵은 선)",
              "  이 경로를 게시판에 올림 → 다른 로봇의 예측도 바뀜",
              "  원은 버림 (다음 계획은 원 없이 다시 시작)"]
    side(fig, items)
    mv.finish(fig, path)


def scene_loop(path: str, phase: int) -> None:
    """
    The repair loop of TimedDijkstra.make_plan as a flow chart
    """
    fig = mv.new_figure()
    mv.header(fig, "⑦ '최대 8번 반복'의 뜻: 원을 넣고 다시 계획하기를 최대 8번", "TimedDijkstra.make_plan")
    ax = fig.add_axes((0.02, 0.04, 0.58, 0.85))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef1f7", ec="#1f2a44", size=16, bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.12", fc=fc, ec=ec, lw=2))
        ax.text(x, y, text, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal")

    def arrow(a, b, text=None, color="#1f2a44", off=(0.15, 0.0)):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=2.2, color=color, mutation_scale=22))
        if text:
            ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, fontsize=14, color=color,
                    fontweight="bold")

    box(3.2, 9.1, 4.6, 0.9, "Dijkstra로 계획\n(지금까지의 원을 장애물로)", bold=True)
    box(3.2, 7.1, 4.6, 0.9, "15초 앞까지 겹침 검사\n(같은 시각 2.3 m 안?)")
    box(9.2, 7.1, 3.4, 0.9, "그 경로로 결정", fc="#e3f3e3", ec="#2c962c", bold=True)
    box(3.2, 5.0, 4.6, 0.9, "겹친 시각 ±1초의 상대 예측 위치에\n원 9개 추가 (누적)")
    box(3.2, 3.0, 4.6, 0.9, "고친 횟수 < 8 ?")
    arrow((3.2, 8.6), (3.2, 7.6))
    arrow((5.5, 7.1), (7.5, 7.1), "겹침 없음", color="#2c962c", off=(-0.9, 0.25))
    arrow((3.2, 6.6), (3.2, 5.5), "겹침 있음", color=mv.CONFLICT_COLOR)
    arrow((3.2, 4.5), (3.2, 3.5))
    # "yes": back to Dijkstra, along the left side
    ax.plot([0.9, 0.45, 0.45], [3.0, 3.0, 9.1], color="#1f2a44", lw=2.2)
    ax.annotate("", xy=(0.9, 9.1), xytext=(0.45, 9.1),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#1f2a44", mutation_scale=22))
    ax.text(0.3, 6.0, "예: 다시 계획", rotation=90, fontsize=14, fontweight="bold", va="center", ha="right")
    arrow((5.5, 3.0), (7.5, 3.0), "아니오 (8번 고침)", color=mv.BLOCKED_COLOR, off=(-1.3, 0.25))
    box(9.2, 3.0, 3.4, 1.3, "겹침이 남은\n마지막 경로를 씀", fc="#fdf0e0", ec=mv.BLOCKED_COLOR, bold=True)
    if phase >= 1:
        box(3.2, 1.0, 4.6, 0.9, "원 때문에 길이 없음\n또는 원이 모두 출발·목표 근처", fc="#fdf0e0",
            ec=mv.BLOCKED_COLOR, size=14)
        arrow((5.5, 1.0), (7.5, 2.4), "중단", color=mv.BLOCKED_COLOR, off=(-0.6, -0.5))
    reps = mv.DATA[V]["rec"]["repairs"]
    counts = {}
    for x in reps:
        counts[len(x["tried"])] = counts.get(len(x["tried"]), 0) + 1
    blocked = sum(len(x.get("discs_per_try", [])) >= len(x["tried"]) and x["conflicts"][-1] is not None for x in reps)
    items = ["#한 번 = 원 9개 넣고 Dijkstra 다시",
             "  처음 계획 1번 + 고치기 최대 8번 = 최대 9번 계획",
             "  원은 누적: 2번째 계획 9개, 3번째 18개, …",
             "  8은 계산 시간을 제한하려고 정한 값 (논문 값 아님)"]
    if phase >= 1:
        items += ["#못 찾으면: 마지막으로 찾은 경로를 그래도 씀",
                  "  겹침이 남은 경로 (last_conflict = True)",
                  "  bid 계산에서는 이런 새 경로에 +50 → bid가 작아짐",
                  "  남은 위험은 다음 사이클의 bid와 DWA가 맡음",
                  f"#이 실행 (경로를 바꾼 {len(reps)}번)",
                  "  계획 횟수: " + " · ".join(f"{n}번 {counts[n]}회" for n in sorted(counts)),
                  f"  고치기 8번까지 간 적 {sum(len(x['tried']) > shared.MAX_REPAIRS for x in reps)}번 · "
                  f"길이 막혀 중단 {blocked}번 (뒤에서)"]
    mv.bullets(fig, 0.62, 0.86, items, width=34, size=18.5)
    mv.finish(fig, path)


def scene_example(path: str, index: int, i: int, title: str) -> None:
    """
    One try of a longer repair, as a still: the discs it used, the path, its conflict
    """
    r = replan(index)
    fig = mv.new_figure()
    n = len(r.tried)
    last = i >= n
    mv.header(fig, title, f"robot {r.robot}, t = {r.t0:.1f} s")
    ax = base_map(fig, r)
    mv.draw_discs(ax, r.discs[min(i, len(r.discs) - 1)], alpha=0.3)
    for j in range(min(i, n)):
        draw_try_path(ax, r, j, faded=True)
    if not last:
        accepted = r.conflicts[i] is None
        draw_try_path(ax, r, i, accepted=accepted)
        if not accepted:
            other, t_c, point = r.conflicts[i]
            mv.draw_x(ax, point, size=0.7)
            ax.text(point[0], point[1] + 1.2, f"robot {other}, {t_c:.1f} s", ha="center", fontsize=14,
                    color=mv.CONFLICT_COLOR, fontweight="bold", zorder=10,
                    bbox=dict(fc="white", ec="none", alpha=0.85))
    else:
        mv.draw_path(ax, r.final, r.robot, lw=5, alpha=1.0, zorder=5)
        other, t_c, point = r.conflicts[n - 1]
        mv.draw_x(ax, point, size=0.7)
    items = []
    for j in range(min(i + 1, n)):
        c = r.conflicts[j]
        items += [f"{j + 1}번째 (원 {len(r.discs[j])}개): " +
                  ("겹침 없음 → 결정" if c is None else f"robot {c[0]}와 t ≈ {c[1]:.1f} s에 겹침")]
    if last:
        items += [f"!{n + 1}번째 (원 {len(r.discs[n])}개): 원이 길을 막아 경로가 없음 → 중단",
                  f"#{n}번째 경로를 그대로 씀 (굵은 선)",
                  f"  t ≈ {t_c:.1f} s에 robot {other}와의 겹침이 남음",
                  f"  robot {other}는 그때 목표에 도착해 서 있다고 예측됨 → 그 옆을 지나는 경로는 계속 겹침",
                  "  14초 넘게 남은 먼 미래 → 예측도 부정확",
                  "  2초 뒤(t = 12.9 s) robot 3이 다시 경로를 바꿀 때는 겹침 없음"]
    elif index == 2 and i == n - 1:
        items += ["#같은 robot 3과 계속 겹침: 10.1 → 12.5 → 12.7 → 12.9 s",
                  "  원을 피해 돌아가면 도착이 늦어져 겹치는 시각도 뒤로 밀림",
                  "  고치기 4번 만에 겹침 없는 경로"]
    side(fig, items, width=40)
    mv.finish(fig, path)


def scene_summary(path: str) -> None:
    fig = mv.new_figure()
    mv.header(fig, "⑧ 정리: 빨간 원")
    items = [
        "#게시판에는 로봇마다 (보낸 시각, 경로 점들)",
        "  받은 로봇이 '보이는 위치 → 가장 가까운 경로 점 → 1.6 m/s로 이동'으로 미래 위치를 예측",
        "#TimedDijkstra = when2replan의 Dijkstra + 겹침 검사 + 원 넣기",
        "  내 경로에도 1.6 m/s로 시각을 붙이고, 15초 앞까지 같은 시각에 2.3 m 안인지 검사 (상대는 ±1초)",
        "#빨간 원 = 겹친 시각 ±1초의 상대 예측 위치 9곳 (0.25 s 간격, 반경 1.3 m)",
        "  여러 개인 이유: 상대가 언제 올지 정확히 모르므로 있을 수 있는 구간을 통째로 막음",
        "  이번 계획에만 쓰는 임시 장애물",
        "#최대 8번 고치고, 못 찾으면 겹침이 남은 마지막 경로를 씀 (보장 아님)",
        "#Dijkstra에는 시간 축이 없음: '기다렸다 가기'는 못 만들고 돌아가는 경로만 만듦",
    ]
    mv.bullets(fig, 0.06, 0.85, items, width=86, size=21, line=0.047, gap=0.016)
    mv.finish(fig, path)


# ---------------------------------------------------------------- timeline

def check_times(r: Replan, i: int, step: float = 0.5) -> List[float]:
    c = r.conflicts[i]
    end = c[1] if c is not None else min(r.t0 + shared.HORIZON, r.end_time(i) + 0.5)
    taus = list(np.arange(r.t0, end, step)) + [end]
    return [round(float(t), 3) for t in taus]


def build_plan() -> List[Tuple[tuple, float]]:
    plan: List[Tuple[tuple, float]] = [(("title",), 4.0), (("board", 0), 9.0), (("board", 1), 9.0)]
    for tau in np.arange(0.0, 12.01, 0.5):
        plan.append((("predict", round(float(tau), 2)), 0.18))
    plan.append((("predict", 12.0), 6.0))

    r = replan(0)
    for i in range(len(r.tried)):
        plan.append((("try", 0, i, 0), 4.0))
        plan.append((("try", 0, i, 1), 5.0 if i == 0 else 3.0))
        taus = check_times(r, i)
        if i == 0:
            plan.append((("check", 0, i, taus[0], False), 7.0))
        for tau in taus[:-1]:
            plan.append((("check", 0, i, tau, False), 0.2))
        plan.append((("check", 0, i, taus[-1], True), 5.0))
        if r.conflicts[i] is not None:
            for n in range(1, 10):
                plan.append((("discs", 0, i, n), 0.45 if i == 0 else 0.25))
            plan.append((("discs", 0, i, 10), 8.0 if i == 0 else 4.0))
    plan.append((("accept", 0), 7.0))
    plan.append((("loop", 0), 8.0))
    plan.append((("loop", 1), 12.0))

    r2 = replan(2)
    for i in range(len(r2.tried)):
        plan.append((("example", 2, i, "⑦-1 예: 고치기 4번 (robot 1)"), 3.0 if i < len(r2.tried) - 1 else 7.0))
    r8 = replan(8)
    for i in range(len(r8.tried) + 1):
        plan.append((("example", 8, i, "⑦-2 예: 원 때문에 길이 막혀 중단 (robot 3)"),
                     3.0 if i < len(r8.tried) else 10.0))
    plan.append((("summary",), 12.0))
    return plan


def render(job) -> str:
    scene, path = job
    kind = scene[0]
    if kind == "title":
        scene_title(path)
    elif kind == "board":
        scene_board(path, scene[1])
    elif kind == "predict":
        scene_predict(path, scene[1])
    elif kind == "try":
        scene_try(path, *scene[1:])
    elif kind == "check":
        scene_check(path, *scene[1:])
    elif kind == "discs":
        scene_discs(path, *scene[1:])
    elif kind == "accept":
        scene_accept(path, scene[1])
    elif kind == "loop":
        scene_loop(path, scene[1])
    elif kind == "example":
        scene_example(path, *scene[1:])
    elif kind == "summary":
        scene_summary(path)
    return path


def make(plan, out: str, workers: int, stills_dir=None, render_fn=None, init_fn=None) -> None:
    scenes = list(dict.fromkeys(scene for scene, _ in plan))
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("no ffmpeg in PATH, run with scripts/make_explanation_video.sh")
    with tempfile.TemporaryDirectory() as tmp:
        files = {scene: os.path.join(tmp, f"{i:05d}.png") for i, scene in enumerate(scenes)}
        print(f"Rendering {len(scenes)} images for {sum(s for _, s in plan):.0f} s of video...")
        with Pool(workers, initializer=init_fn or mv.init_worker) as pool:
            for _ in pool.imap_unordered(render_fn or render, [(s, files[s]) for s in scenes], chunksize=2):
                pass
        concat = os.path.join(tmp, "list.txt")
        with open(concat, "w") as f:
            for scene, sec in plan:
                f.write(f"file '{files[scene]}'\nduration {sec:.3f}\n")
            f.write(f"file '{files[plan[-1][0]]}'\n")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", concat,
                        "-vf", f"fps={mv.FPS},format=yuv420p", "-c:v", "libx264", "-crf", "20", out], check=True)
        if stills_dir is not None:
            shutil.rmtree(stills_dir, ignore_errors=True)
            os.makedirs(stills_dir)
            seen = set()
            for scene, sec in plan:
                if sec >= 2.0 and scene not in seen:
                    seen.add(scene)
                    name = "_".join(str(x) for x in scene if not (isinstance(x, str) and x != scene[0]))
                    shutil.copy(files[scene], os.path.join(stills_dir, f"{len(seen):02d}_{name}.png"))
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(mv.OUT_DIR / "red_discs_explained.mp4"))
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--stills", action="store_true", help="also save one png per scene in video/explanation/stills_red_discs")
    args = parser.parse_args()
    if not all((mv.CACHE_DIR / f"{v}_seed0.pkl").exists() for v in mv.VARIANTS):
        from experiments.explanation import record

        record.main()
    mv.init_worker()
    make(build_plan(), args.out, args.workers, mv.OUT_DIR / "stills_red_discs" if args.stills else None)


if __name__ == "__main__":
    main()
