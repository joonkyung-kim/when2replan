"""
    Explanation video: how a robot computes its bid (merit_token.compute_bid) and how the bids pass the token,
    drawn from the real merit_shared run (4 robots, seed 0) of the other explanation videos:
    - cost_current: the remaining path, +100 if it is blocked now, +50 if it conflicts with the shared plans
    - cost_new: from p_hat, the path TimedDijkstra plans for the bid, +50 if a conflict is left
    - bid = cost_current - cost_new, 0 below 0.5 m; the cases of the run; the token passed by the bids

    The bids are recorded by experiments/explanation/record_bids.py (video/explanation/cache/merit_shared_seed0_bids.pkl)

    python3 -m experiments.explanation.make_bid_video   # -> video/explanation/bid_explained.mp4
"""

from __future__ import annotations

import argparse
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from ma_replan import shared_plans as shared
from ma_replan.merit_token import BLOCKED_PENALTY, MIN_IMPROVEMENT, path_length
from experiments.explanation import make_video as mv
from experiments.explanation import record_bids
from experiments.explanation.make_repair_video import make
from experiments.explanation.record import point_at_time

V = "merit_shared"
DT = mv.DT
ZONE_COLOR = "#555555"
NEW_COLOR = "#1f5fbf"
BIDS: Dict[Tuple[int, int], dict] = {}  # (cycle, robot) -> recorded bid
REC: dict = {}  # the recording: posts, results, ...

MAIN = (1, 0)  # the bid explained step by step: robot 0 at t = 1 s
BLOCKED = (6, 2)  # robot 2 at t = 6 s, its path runs into robot 1, seen by the lidar
CASES = [  # (cycle, robot, title, notes)
    ((4, 3), "작은 지름길: 막힘도 충돌도 없음", [
        "#지금 경로에 문제가 없고, 새 경로가 조금 짧음",
        "  두 벌점 모두 0 → 순수한 길이 차이",
        "  bid 1.0 m > 0.5 m → 1.0",
        "  이번 사이클 토큰 보유자라서 실제로 경로를 바꿈 (★)",
    ]),
    ((3, 0), "개선이 0.5 m 이하 → 0", [
        "#새 경로가 0.1 m 짧을 뿐",
        "  Dijkstra 격자 경로의 길이는 0.1 m 단위로 흔들림",
        "  0.5 m 이하는 잡음으로 보고 bid = 0",
        "  새 경로는 6번 계획(고치기 5번) 끝에 충돌 없이 나옴",
    ]),
    ((3, 2), "새 경로만 충돌이 남음 → 음수 → 0", [
        "#지금 경로는 충돌 예측 없음",
        "#새 경로는 8번 고쳐도 충돌이 남음 → +50",
        "  42.4 − 90.7 < 0 → bid = 0",
        "  바꾸면 오히려 나빠지므로 지금 경로를 유지",
        "  bid 계산에도 TimedDijkstra를 실제로 돌려서 알 수 있음",
    ]),
    ((11, 1), "둘 다 충돌 → +50끼리 상쇄", [
        "#지금 경로도, 새 경로도 robot 3과 충돌 예측",
        "  새 경로: 9번 계획 모두 t ≈ 24.8 s, 같은 곳에서 겹침",
        "  겹치는 곳 = robot 1 자신의 목표 바로 앞, robot 3이 그때 그 옆을 지나간다고 예측됨",
        "  목표 근처에는 원을 넣지 않으므로 고칠 수 없음",
        "  두 +50이 빠지고 길이 차이 1.4 m만 남음",
        "  → 충돌을 피하지 못하는 재계획은 우선순위가 낮음",
    ]),
    ((9, 3), "막힘 + 새 경로 충돌", [
        "#지금 경로가 lidar에 보이는 robot 1에 막힘 → +100",
        "#새 경로는 robot 1을 비켜 가지만 충돌이 남음 → +50",
        "  우회해서 길이도 14 m 더 김",
        "  124.7 − 90.3 = 34.3 → 그래도 큰 bid",
        "  다음 사이클(c10)에 토큰을 받아 경로를 바꿈",
    ]),
]


# ---------------------------------------------------------------- data

def init_worker() -> None:
    mv.init_worker()
    with open(record_bids.cache_path(V), "rb") as f:
        d = pickle.load(f)
    REC.update(d)
    for b in d["bids"]:
        BIDS[(b["step"] // 10, b["robot"])] = b


def bid(key: Tuple[int, int]) -> dict:
    return BIDS[key]


def states(b: dict) -> dict:
    """
    The robots at the bid: replay frame k is the state after step k + 1
    """
    s = mv.DATA[V]["robots"][b["step"] - 1]
    assert np.allclose(s[b["robot"]]["pos"], b["pos"], atol=1e-6)
    return s


def t_now(b: dict) -> float:
    return b["clock"] * DT


def predict(b: dict, robot: int, t: float) -> np.ndarray:
    """
    Where the bidding robot predicts robot at time t (PlanBoard.predict with SPEED, as first_conflict)
    """
    p = mv.predict(REC, robot, b["seen"][robot], b["clock"], [max(t, t_now(b)) - t_now(b)])
    return b["seen"][robot] if p is None else p[0]


def parts(b: dict) -> dict:
    """
    The terms of cost_current and cost_new
    """
    blocked = bool(np.any(b["obs_dist"] < b["threshold"]))
    out = dict(to_path=float(np.linalg.norm(b["remaining"][0] - b["pos"])), remaining=path_length(b["remaining"]),
               blocked=BLOCKED_PENALTY if blocked else 0.0,
               conflict=shared.CONFLICT_PENALTY if b["current_conflict"] is not None else 0.0)
    if np.isfinite(b["cost_new"]):
        out.update(to_start=float(np.linalg.norm(b["start"] - b["pos"])), new=path_length(b["tried"][-1]),
                   left=shared.CONFLICT_PENALTY if b["last_conflict"] else 0.0)
    return out


# ---------------------------------------------------------------- drawing

def base_map(fig, b: dict, rect=(0.025, 0.045, 0.465, 0.83), shared_paths: bool = True, others: bool = True,
             holder: bool = False):
    ax = mv.map_axes(fig, rect)
    mv.draw_map(ax, mv.DATA[V]["polygons"])
    s = states(b)
    for k in range(4):
        mv.draw_goal(ax, s[k]["goal"], k)
        if k != b["robot"] and shared_paths:
            post = mv.visible_post(REC, k, b["clock"])
            if post is not None:
                mv.draw_path(ax, post["path"], k, lw=1.6, alpha=0.45, ls="--")
    for k in range(4):
        if k == b["robot"] or others:
            mv.draw_robot(ax, s[k], k, alpha=0.75 if k == b["robot"] else 0.35,
                          holder=holder and k == b["robot"])
    return ax


def draw_scan(ax, b: dict) -> None:
    scan = b["scan"]
    cells = np.argwhere(record_bids.unpack(scan))
    xy = scan["origin"][:2] + (cells + 0.5) * scan["resolution"]
    ax.plot(xy[:, 0], xy[:, 1], "s", ms=2.2, color="#ff3b3b", alpha=0.8, zorder=3, mec="none")


def draw_remaining(ax, b: dict, lw: float = 4.0, faded_rest: bool = True) -> None:
    r = b["robot"]
    if faded_rest:
        mv.draw_path(ax, b["current"][: b["nearest"] + 1], r, lw=2.0, alpha=0.3)
    mv.draw_path(ax, b["remaining"], r, lw=lw, alpha=0.95, zorder=5)


def draw_blocked(ax, b: dict) -> None:
    idx = np.flatnonzero(b["obs_dist"] < b["threshold"])
    if len(idx):
        pts = b["remaining"][idx]
        ax.plot(pts[:, 0], pts[:, 1], "o", ms=6, color=mv.BLOCKED_COLOR, mec="black", mew=0.5, zorder=8)


def draw_current_conflict(ax, b: dict, label: bool = True) -> None:
    c = b["current_conflict"]
    if c is None:
        return
    mv.draw_x(ax, c["point"], size=0.7)
    if label:
        x, ha = label_x(c["point"][0])
        ax.text(x, c["point"][1] + 1.1, f"robot {c['other']}, {c['time']:.1f}s", ha=ha,
                fontsize=13, color=mv.CONFLICT_COLOR, fontweight="bold", zorder=10,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))


def draw_p_hat(ax, b: dict, label: bool = True) -> None:
    if b["predicted"] is not None:
        pts = np.vstack((b["pos"][None], b["predicted"]))
        ax.plot(pts[:, 0], pts[:, 1], "-", color="black", lw=2.5, zorder=9)
    ax.plot(*b["start"], "D", color="white", mec="black", mew=2, ms=9, zorder=10)
    if label:
        ax.text(b["start"][0] + 0.5, b["start"][1] - 0.9, "$\\hat{p}$", fontsize=17, fontweight="bold", zorder=10,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.3))


def draw_new(ax, b: dict, tries: bool = True, final: bool = True) -> None:
    if not b["tried"]:
        return
    n = len(b["tried"])
    discs = b["discs_per_try"][n - 2] if n >= 2 and len(b["discs_per_try"]) >= n - 1 else []
    if tries:
        mv.draw_discs(ax, discs, alpha=0.22)
        for path in b["tried"][:-1]:
            mv.draw_path(ax, path, b["robot"], lw=1.8, alpha=0.35, ls="--", color=mv.CONFLICT_COLOR)
    if final:
        ax.plot(b["tried"][-1][:, 0], b["tried"][-1][:, 1], "--", color=NEW_COLOR, lw=4, zorder=6, dashes=(4, 2))
        c = b["conflicts"][-1]
        if b["last_conflict"] and c is not None:
            mv.draw_x(ax, c["point"], size=0.6, color="#7a1fa2")
            x, ha = label_x(c["point"][0])
            ax.text(x, c["point"][1] - 1.1, f"남은 충돌: robot {c['other']}, {c['time']:.1f}s",
                    ha=ha, va="top", fontsize=12, color="#7a1fa2", fontweight="bold", zorder=10,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5))


def label_x(x: float) -> Tuple[float, str]:
    """
    Where a label of a point at x goes, so that it stays inside the map (0 - 25 m)
    """
    if x < 6.0:
        return x - 0.6, "left"
    if x > 19.0:
        return x + 0.6, "right"
    return x, "center"


def side(fig, items, width: int = 38, y: float = 0.86, size: float = 19.5) -> float:
    return mv.bullets(fig, 0.53, y, items, width=width, size=size)


def cost_rows(fig, b: dict, x: float = 0.53, y: float = 0.40, show_new: bool = True, show_bid: bool = True,
              size: float = 18.0, highlight: Optional[str] = None) -> float:
    """
    The terms of the bid as a small table, from the recording
    """
    p = parts(b)
    line = 0.043

    def row(label, value, color="#222222", bold=False, indent=0.0):
        nonlocal y
        fig.text(x + indent, y, label, fontsize=size, color=color, va="top", fontweight="bold" if bold else "normal")
        fig.text(x + 0.43, y, value, fontsize=size, color=color, va="top", ha="right",
                 fontweight="bold" if bold else "normal")
        y -= line

    row("cost_current", f"{b['cost_current']:.2f}", bold=True)
    row("|p − $R_0$| + 남은 경로 길이", f"{p['to_path']:.2f} + {p['remaining']:.2f}", indent=0.015)
    row("막힘 (+100)", f"{p['blocked']:.0f}", mv.BLOCKED_COLOR if p["blocked"] else "#999999",
        bold=highlight == "blocked", indent=0.015)
    row("공유 경로와 충돌 (+50)", f"{p['conflict']:.0f}", mv.CONFLICT_COLOR if p["conflict"] else "#999999",
        bold=highlight == "conflict", indent=0.015)
    if show_new:
        y -= 0.01
        if np.isfinite(b["cost_new"]):
            row("cost_new", f"{b['cost_new']:.2f}", NEW_COLOR, bold=True)
            row("|p − $\\hat{p}$| + 새 경로 길이", f"{p['to_start']:.2f} + {p['new']:.2f}", indent=0.015)
            row("고쳐도 남은 충돌 (+50)", f"{p['left']:.0f}", "#7a1fa2" if p["left"] else "#999999",
                bold=highlight == "left", indent=0.015)
        else:
            row("cost_new", "∞ (경로 없음)", NEW_COLOR, bold=True)
    if show_bid:
        y -= 0.01
        diff = b["cost_current"] - b["cost_new"]
        rule = f"> {MIN_IMPROVEMENT}" if b["bid"] > 0 else f"≤ {MIN_IMPROVEMENT}"
        row("bid", f"{diff:.2f} ({rule}) → {b['bid']:.1f}", "#1f2a44", bold=True)
    return y


# ---------------------------------------------------------------- scenes

def scene_title(path: str) -> None:
    fig = mv.new_figure()
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, color="#1f2a44", zorder=-2))
    fig.text(0.5, 0.64, "bid는 어떻게 계산하나", fontsize=60, color="white", ha="center", fontweight="bold")
    fig.text(0.5, 0.52, "bid = cost_current − cost_new  [m]   ·   그리고 bid로 토큰이 넘어가는 방법", fontsize=30,
             color="#dfe6f3", ha="center")
    fig.text(0.5, 0.40, "merit_shared · 4대 · 16 pillar · seed 0 · 실제 실행 기록", fontsize=22, color="#aab6cc",
             ha="center")
    fig.text(0.5, 0.30, "ma_replan/merit_token.py: compute_bid, MeritToken", fontsize=17, color="#8a97b0",
             ha="center", family="monospace")
    mv.finish(fig, path)


def scene_overview(path: str, phase: int) -> None:
    b = bid(MAIN)
    fig = mv.new_figure()
    mv.header(fig, "① bid는 언제, 왜 계산하나", "t = 1.0 s, 사이클 1의 시작")
    ax = base_map(fig, b, shared_paths=False)
    s = states(b)
    for k in range(4):
        mv.draw_path(ax, s[k]["path"], k, lw=2.4)
    mv.draw_robot(ax, s[0], 0, alpha=0.75, holder=True)
    items = ["#1초(10 step)마다 모든 로봇이 bid를 계산합니다",
             "  1초 = 전역 계획에 걸린다고 가정한 시간",
             "#bid = 지금 다시 계획하면 경로 비용이 몇 m 줄어드나",
             "  bid = cost_current − cost_new",
             "  cost_current: 지금 경로를 계속 따라갈 때",
             "  cost_new: 지금 새로 계획할 때",
             "#bid의 두 가지 쓰임",
             "  토큰 보유자: 자기 bid > 0이면 경로를 바꿈",
             "  다음 토큰: bid가 가장 큰 로봇에게"]
    y = side(fig, items)
    if phase >= 1:
        fig.text(0.53, y - 0.01, "이 순간 네 로봇의 bid (실제 값)", fontsize=19, fontweight="bold", va="top")
        y -= 0.06
        for k in range(4):
            bk = bid((1, k))
            fig.text(0.55, y, f"robot {k}", fontsize=18, color=mv.COLORS[k], fontweight="bold", va="top")
            fig.text(0.64, y, f"{bk['cost_current']:.1f} − {bk['cost_new']:.1f} = {bk['bid']:.1f}", fontsize=18,
                     va="top")
            y -= 0.042
        fig.text(0.53, y - 0.005, "모두 약 50: 지금 경로가 다 중앙에서 만나기 때문 → 차례로 풀어 봅니다",
                 fontsize=16, color="#555555", va="top")
    mv.finish(fig, path)


def scene_remaining(path: str, phase: int) -> None:
    b = bid(MAIN)
    p = parts(b)
    fig = mv.new_figure()
    mv.header(fig, "② cost_current (1) 남은 경로의 길이", f"robot {b['robot']}, t = {t_now(b):.1f} s")
    ax = base_map(fig, b, shared_paths=False)
    draw_remaining(ax, b, lw=4.5 if phase >= 1 else 2.5)
    nearest = b["remaining"][0]
    ax.plot(*nearest, "s", color="black", ms=9, zorder=10)
    ax.annotate("$R_0$ (가장 가까운 점)", nearest, nearest + np.array([1.5, 2.5]), fontsize=14, zorder=10,
                arrowprops=dict(arrowstyle="->", lw=1.5), bbox=dict(fc="white", ec="none", alpha=0.8))
    items = ["#지금 따라가는 경로에서 '남은 부분' R을 잡습니다",
             "  로봇 위치 p와 가장 가까운 경로 점 $R_0$ (■)",
             "  $R_0$부터 목표까지 = 남은 경로 R (굵은 선)",
             "  이미 지나온 부분(흐린 선)은 보지 않음",
             "#길이 = |p − $R_0$| + R을 따라간 길이"]
    y = side(fig, items)
    if phase >= 1:
        fig.text(0.53, y - 0.03, f"= {p['to_path']:.2f} + {p['remaining']:.2f} = {p['to_path'] + p['remaining']:.2f} m",
                 fontsize=24, fontweight="bold", va="top")
        side(fig, ["#여기에 벌점 두 가지가 더해질 수 있습니다",
                   "  지금 막혀 있으면 +100 (다음 장면)",
                   "  다른 로봇과 앞으로 만날 예정이면 +50 (그다음 장면)"], y=y - 0.12)
    mv.finish(fig, path)


def scene_blocked(path: str, phase: int) -> None:
    b = bid(BLOCKED)
    fig = mv.new_figure()
    mv.header(fig, "③ cost_current (2) 지금 막혀 있나? → +100", f"robot {b['robot']}, t = {t_now(b):.1f} s")
    ax = base_map(fig, b, shared_paths=False)
    draw_scan(ax, b)
    draw_remaining(ax, b, lw=3.5)
    if phase >= 1:
        draw_blocked(ax, b)
        idx = np.flatnonzero(b["obs_dist"] < b["threshold"])
        mid = b["remaining"][idx[len(idx) // 2]]
        ax.add_patch(Circle(mid, 1.0, fill=False, ec=mv.BLOCKED_COLOR, lw=2, ls=(0, (3, 2)), zorder=9))
    items = ["#지도 = 알려진 기둥 + 지금 lidar가 찍은 점 (빨간 점)",
             "  lidar: 360°, 10 m, 다른 로봇도 점으로 찍힘",
             "  여기서는 경로 앞쪽의 robot 1이 보임",
             f"  robot 3도 경로 위에 있지만 {np.linalg.norm(b['seen'][3] - b['pos']):.0f} m 떨어져 안 보임",
             "#남은 경로의 모든 점에서 가장 가까운 장애물까지 거리",
             f"  하나라도 {b['threshold']:.1f} m 미만이면 '막힘' → +100",
             "  1.0 = 반지름 1.0 + inflation 0.1 − 격자 0.1",
             "  격자를 빼는 이유: 반올림으로 생기는 오판 방지"]
    y = side(fig, items, width=42, size=18.5)
    if phase >= 1:
        idx = np.flatnonzero(b["obs_dist"] < b["threshold"])
        y = side(fig, [f"!주황 점 {len(idx)}개가 1.0 m 미만 (최소 {b['obs_dist'].min():.2f} m)",
                       "  '지금' 지도만 봄: 곧 비켜 줄지는 모름"], y=y, width=42, size=18.5)
        cost_rows(fig, b, y=y - 0.02, show_new=False, show_bid=False, highlight="blocked", size=17)
    mv.finish(fig, path)


def scene_conflict_intro(path: str) -> None:
    b = bid(MAIN)
    fig = mv.new_figure()
    mv.header(fig, "④ cost_current (3) 다른 로봇과 앞으로 만나나? → +50", f"robot {b['robot']}, t = {t_now(b):.1f} s")
    ax = base_map(fig, b)
    draw_remaining(ax, b, lw=3.5)
    t0 = t_now(b)
    cum = shared.arc_length(b["remaining"])
    for t in np.arange(np.ceil(t0 / 2) * 2, t0 + min(shared.HORIZON, cum[-1] / shared.SPEED) + 1e-9, 2.0):
        q = point_at_time(b["remaining"], t0, t)
        ax.plot(*q, "o", color="black", ms=5, zorder=8)
        ax.text(q[0] + 0.35, q[1] + 0.35, f"{t:.0f}s", fontsize=11, zorder=8,
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.5))
    items = ["#막힘은 '지금 보이는 것'만 봅니다",
             "  멀리서 다가오는 로봇은 아직 안 보임",
             "#그래서 공유받은 경로로 '앞으로'를 봅니다",
             "  점선 = 다른 로봇이 게시한 경로",
             "  상대 위치 = 보이는 위치에서 가장 가까운 경로 점부터 1.6 m/s로 이동",
             "#내 남은 경로에도 시각을 붙임",
             "  지금(t = 1.0 s)부터 1.6 m/s, 검은 점 = 2초마다",
             "  15초 앞까지만 검사, 경로 점 3개마다 하나",
             "#같은 시각에 2.3 m 안이면 '충돌 예측' (first_conflict)",
             "  상대는 ±1초 어긋난 시각도 봄 (1.6 m/s는 추측)"]
    side(fig, items, width=40)
    mv.finish(fig, path)


def scene_conflict(path: str, tau: float, hit: bool) -> None:
    b = bid(MAIN)
    c = b["current_conflict"]
    fig = mv.new_figure()
    mv.header(fig, "④ cost_current (3) 같은 시각에 2.3 m 안으로 오는 로봇?", f"robot {b['robot']}, t = {t_now(b):.1f} s")
    ax = base_map(fig, b, others=False)
    draw_remaining(ax, b, lw=3.0)
    me = point_at_time(b["remaining"], t_now(b), tau)
    ax.add_patch(Circle(me, 1.0, fc=mv.COLORS[b["robot"]], ec="black", lw=1.5, alpha=0.8, zorder=7))
    ax.add_patch(Circle(me, shared.CONFLICT_DIST, fill=False, ec=ZONE_COLOR, lw=1.5, ls=(0, (4, 3)), zorder=7))
    s = states(b)
    shift = None  # the shift of the other's time that found the conflict (first_conflict tries -1, 0, +1 s)
    if hit:
        shift = next(x for x in (-shared.TIME_WINDOW, 0.0, shared.TIME_WINDOW)
                     if np.linalg.norm(predict(b, c["other"], tau + x) - me) < shared.CONFLICT_DIST)
    for k in b["seen"]:
        mv.draw_robot(ax, s[k], k, alpha=0.25)
        ts = np.linspace(tau - shared.TIME_WINDOW, tau + shared.TIME_WINDOW, 9)
        band = np.array([predict(b, k, t) for t in ts])
        ax.plot(band[:, 0], band[:, 1], color=mv.COLORS[k], lw=9, alpha=0.25, solid_capstyle="round", zorder=6)
        q = predict(b, k, tau)
        ax.add_patch(Circle(q, 1.0, fill=False, ec=mv.COLORS[k], lw=1.8, ls=(0, (3, 2)), zorder=7))
    if hit:
        q = predict(b, c["other"], tau + shift)
        ax.add_patch(Circle(q, 1.0, fc=mv.COLORS[c["other"]], ec=mv.CONFLICT_COLOR, lw=3, alpha=0.6, zorder=8))
        ax.plot([me[0], q[0]], [me[1], q[1]], color=mv.CONFLICT_COLOR, lw=2.5, zorder=9)
        mid = (me + q) / 2
        ax.text(mid[0] + 0.3, mid[1] - 1.3, f"{np.linalg.norm(q - me):.2f} m", fontsize=14, fontweight="bold",
                color=mv.CONFLICT_COLOR, zorder=10, bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.4))
        draw_current_conflict(ax, b)
    items = ["#시각 τ를 앞으로 돌려 가며 검사",
             "  내 위치 = 남은 경로 위의 τ 위치 (색칠한 원)",
             "  상대 = 공유 경로로 예측한 τ 위치 (점선 원)",
             "  흐린 굵은 선 = 상대의 τ−1 ~ τ+1초 구간",
             "  회색 점선 원 = 2.3 m (반지름 1 m × 2 + 여유 0.3 m)"]
    y = side(fig, items)
    if hit:
        when = {-1.0: "1초 늦게", 0.0: "예측대로", 1.0: "1초 빨리"}[float(shift)]
        y = side(fig, [f"!t ≈ {c['time']:.1f} s에 robot {c['other']}와 충돌 예측 → +50",
                       f"  robot {c['other']}이 {when} 오면 (색칠한 원) {np.linalg.norm(predict(b, c['other'], tau + shift) - me):.2f} m < 2.3 m",
                       f"  지금으로부터 {c['time'] - t_now(b):.1f}초 뒤, 아직 lidar엔 안 보임"], y=y)
        cost_rows(fig, b, y=y - 0.02, show_new=False, show_bid=False, highlight="conflict", size=17)
    fig.text(0.985, 0.06, f"τ = {tau:5.2f} s", fontsize=24, ha="right", va="bottom",
             color=mv.CONFLICT_COLOR if hit else "#1f2a44", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.4", fc="#f2f4f8", ec=mv.CONFLICT_COLOR if hit else "#1f2a44", lw=2))
    mv.finish(fig, path)


def scene_new(path: str, phase: int) -> None:
    b = bid(MAIN)
    p = parts(b)
    fig = mv.new_figure()
    mv.header(fig, "⑤ cost_new: 지금 새로 계획하면?", f"robot {b['robot']}, t = {t_now(b):.1f} s")
    ax = base_map(fig, b)
    draw_remaining(ax, b, lw=2.0, faded_rest=False)
    draw_current_conflict(ax, b, label=False)
    draw_p_hat(ax, b)
    if phase >= 1:
        draw_new(ax, b, tries=True, final=phase >= 2)
    items = ["#출발점 = $\\hat{p}$ (흰 마름모)",
             "  새 경로는 1초 뒤에 도착 → 그때 있을 곳에서 출발",
             "  $\\hat{p}$ = DWA가 예측한 1초 궤적(검은 선)의 끝",
             f"  |p − $\\hat{{p}}$| = {p['to_start']:.2f} m (그 1초 동안 가는 거리)"]
    if phase >= 1:
        n = len(b["tried"])
        items += ["#TimedDijkstra로 $\\hat{p}$ → 목표를 계획",
                  "  공유 경로와 충돌하면 빨간 원을 넣고 다시 (최대 8번)",
                  f"  이번: 계획 {n}번 = 고치기 {n - 1}번, 원 "
                  f"{len(b['discs_per_try'][-1]) if b['discs_per_try'] else 0}개 (빨간 원 영상 참고)",
                  "  흐린 빨간 점선 = 충돌해서 버린 시도"]
    if phase >= 2:
        items += ["#파란 점선 = 최종 새 경로: 충돌 없음 → +50 없음",
                  "  이 경로는 bid 계산에만 쓰고 버림",
                  "  실제로 바꿀 때 다시 계획"]
    y = side(fig, items, width=44, size=18.5)
    if phase >= 2:
        fig.text(0.53, y - 0.02, f"cost_new = {p['to_start']:.2f} + {p['new']:.2f} + 0 = {b['cost_new']:.2f} m",
                 fontsize=21, fontweight="bold", color=NEW_COLOR, va="top")
    mv.finish(fig, path)


def scene_result(path: str) -> None:
    b = bid(MAIN)
    fig = mv.new_figure()
    mv.header(fig, "⑥ bid = cost_current − cost_new", f"robot {b['robot']}, t = {t_now(b):.1f} s")
    ax = base_map(fig, b, holder=True)
    draw_remaining(ax, b, lw=3.5, faded_rest=False)
    draw_current_conflict(ax, b)
    draw_p_hat(ax, b, label=False)
    draw_new(ax, b, tries=False)
    y = cost_rows(fig, b, y=0.86, size=20)
    side(fig, ["#0.5 m 이하는 0 (격자 경로 길이의 잡음)",
               "#robot 0은 이번 사이클 토큰 보유자 → bid > 0이라 경로를 바꿈",
               "  비용 대부분이 +50: '충돌을 피하는 경로가 있다'는 뜻"], y=y - 0.03)
    mv.finish(fig, path)


def scene_case(path: str, index: int) -> None:
    key, title, notes = CASES[index]
    b = bid(key)
    log = mv.DATA[V]["logs"][b["robot"]][key[0]]
    fig = mv.new_figure()
    mv.header(fig, f"⑦ 사례 {index + 1}/{len(CASES)}: {title}",
              f"사이클 {key[0]}, robot {b['robot']}, t = {t_now(b):.1f} s" + ("  ★ 경로 바꿈" if log["replan"] else ""))
    ax = base_map(fig, b, holder=mv.DATA[V]["holders"].get(key[0]) == b["robot"])
    if b["blocked"]:
        draw_scan(ax, b)
    draw_remaining(ax, b, lw=3.5)
    draw_blocked(ax, b)
    draw_current_conflict(ax, b)
    draw_p_hat(ax, b, label=False)
    draw_new(ax, b, tries=False)
    y = side(fig, notes, width=42, size=18.5)
    cost_rows(fig, b, y=min(y - 0.02, 0.45), size=17.5)
    fig.text(0.53, 0.012, "굵은 선 = 지금 남은 경로 · 파란 점선 = bid용 새 경로 · ◇ = $\\hat{p}$ · × = 충돌 예측 · 주황 점 = 막힘",
             fontsize=13, color="#555555")
    mv.finish(fig, path)


def scene_priority(path: str) -> None:
    fig = mv.new_figure()
    mv.header(fig, "⑧ 벌점이 bid의 크기를 나눕니다 → merit의 우선순위")
    ax = fig.add_axes((0.04, 0.12, 0.92, 0.72))
    ax.axis("off")
    rows = [("상황", "bid", "이 실행의 예", None),
            ("지금 경로가 막힘, 새 경로는 뚫림", "약 100 이상", "사이클 6 robot 2: 136.4 − 37.4 = 99.1", mv.BLOCKED_COLOR),
            ("지금 경로가 공유 경로와 충돌, 새 경로는 피함", "약 50 이상", "사이클 1 robot 0: 85.9 − 39.0 = 46.9",
             mv.CONFLICT_COLOR),
            ("문제없음, 더 짧은 경로", "0.5 – 몇 m", "사이클 4 robot 3: 38.6 − 37.6 = 1.0", "#222222"),
            ("개선 ≤ 0.5 m, 새 경로가 더 나쁨, 경로 없음", "0", "사이클 3 robot 0: 0.1 → 0, robot 2: 음수 → 0", "#888888")]
    for i, (a, bb, c, color) in enumerate(rows):
        y = 0.92 - i * 0.18
        weight = "bold" if i == 0 else "normal"
        ax.add_patch(Rectangle((0.0, y - 0.075), 1.0, 0.15, color="#eef1f7" if i == 0 else "white", ec="#cccccc"))
        ax.text(0.01, y, a, fontsize=21, va="center", fontweight=weight, color=color or "#1f2a44")
        ax.text(0.47, y, bb, fontsize=21, va="center", fontweight="bold", color=color or "#1f2a44")
        ax.text(0.60, y, c, fontsize=18, va="center", fontweight=weight, color="#333333")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    mv.bullets(fig, 0.04, 0.13, ["벌점(100, 50)이 길이 차이(보통 몇 m)보다 훨씬 커서, 막힌 로봇 > 충돌 예상 로봇 > 지름길만 생긴 로봇 "
                                 "순으로 토큰을 먼저 받습니다",
                                 "비용은 길이와 벌점뿐입니다: 걸리는 시간, 기다림, 회전은 들어가지 않습니다"],
               width=100, size=18, line=0.04, gap=0.006)
    mv.finish(fig, path)


def scene_token(path: str, phase: int) -> None:
    """
    phase 0: cycles 1-2, 1: cycles 1-3, 2: up to cycle 9 (a tie of zeros, the holder's bid 0)
    """
    shown = (2, 3, 9)[phase]
    fig = mv.new_figure()
    mv.header(fig, "⑨ bid로 토큰이 넘어가는 방법 (MeritToken)", f"사이클 1 – {shown}")
    mv.timeline(fig, V, shown * 10 - 1, rect=(0.05, 0.12, 0.42, 0.7), max_cycle=10)  # cycles 1 .. shown
    holders = mv.DATA[V]["holders"]
    logs = mv.DATA[V]["logs"]

    def bids_of(c):
        return {r: logs[r][c]["bid"] for r in range(4) if c in logs.get(r, {})}

    items = ["#규칙",
             "  사이클 c의 보유자 = 사이클 c−1의 bid가 가장 큰 로봇",
             "  직전 보유자는 빼고 (DMA-RRT와 같음), 동률이면 seed 난수",
             "  보유자는 사이클 c의 자기 bid > 0일 때만 경로를 바꿈 (★)"]
    b1 = bids_of(1)
    items += ["#사이클 1: 보유자 robot 0, bid 46.9 > 0 → 바꿈",
              f"  다음 보유자: robot 0을 빼고 최대 → robot {holders[2]} ({b1[holders[2]]:.2f})",
              f"  robot 1 {b1[1]:.2f}, robot 3 {b1[3]:.2f}보다 조금 큼"]
    if phase >= 1:
        b2 = bids_of(2)
        items += [f"#사이클 2: 보유자 robot {holders[2]}, bid {b2[holders[2]]:.1f} → 바꿈",
                  f"  다음: robot {holders[2]}를 빼고 최대 → robot {holders[3]} ({b2[holders[3]]:.2f})",
                  f"  robot 3 {b2[3]:.2f}보다 조금 큼"]
    if phase >= 2:
        b8 = bids_of(8)
        zero = [r for r in range(4) if r != holders[8] and b8.get(r, 0.0) == 0.0]
        items += [f"#사이클 8 → 9: robot {holders[8]}을 빼면 bid가 모두 0",
                  f"  robot {', '.join(map(str, zero))}의 동률 → 난수로 robot {holders[9]}",
                  f"  사이클 9의 robot {holders[9]} bid = {bids_of(9)[holders[9]]:.0f} → 바꾸지 않음",
                  "  같은 사이클 robot 3은 bid 34.3인데 토큰이 없어 기다림",
                  "  토큰은 지난 사이클 bid로 정하므로 1초씩 늦음"]
    mv.bullets(fig, 0.52, 0.86, items, width=44, size=17.5, line=0.039, gap=0.009)
    mv.finish(fig, path)


def scene_summary(path: str) -> None:
    fig = mv.new_figure()
    mv.header(fig, "⑩ 정리: bid")
    items = [
        "#bid = cost_current − cost_new [m], 1초마다 모든 로봇이 계산, 0.5 m 이하는 0",
        "#cost_current = |p − $R_0$| + 남은 경로 길이 + 100 (지금 막힘) + 50 (공유 경로와 충돌 예측)",
        "  막힘: 기둥 + lidar 점까지 1.0 m 미만인 경로 점이 하나라도 있으면 (지금만 봄)",
        "  충돌 예측: 15초 앞까지 같은 시각(상대 ±1초)에 2.3 m 안 (공유 경로 + 1.6 m/s)",
        "#cost_new = |p − $\\hat{p}$| + 새 경로 길이 + 50 (8번 고쳐도 충돌이 남으면)",
        "  $\\hat{p}$ = 1초 뒤 예상 위치, TimedDijkstra를 실제로 한 번 돌림 → 경로는 bid에만 쓰고 버림",
        "#토큰: 다음 보유자 = 지난 사이클 최대 bid (직전 보유자 제외), 보유자는 bid > 0일 때 바꿈",
        "#DMA-RRT와 차이: DMA-RRT는 이미 자란 tree에서 bid를 바로 읽음 (추가 계획 없음)",
        "  여기서는 매 사이클 모든 로봇이 Dijkstra(+고치기)를 풀어야 함 → 연산 시간의 큰 부분",
        "#한계: 비용은 길이뿐 (시간·기다림 없음), 막힘은 '지금'만, 충돌은 1.6 m/s 추측",
    ]
    mv.bullets(fig, 0.05, 0.85, items, width=90, size=20, line=0.045, gap=0.014)
    mv.finish(fig, path)


# ---------------------------------------------------------------- timeline

def build_plan() -> List[Tuple[tuple, float]]:
    plan: List[Tuple[tuple, float]] = [(("title",), 5.0), (("overview", 0), 9.0), (("overview", 1), 8.0),
                                       (("remaining", 0), 6.0), (("remaining", 1), 8.0),
                                       (("blocked", 0), 8.0), (("blocked", 1), 11.0),
                                       (("conflict_intro",), 12.0)]
    b = bid(MAIN)
    t0, t_c = t_now(b), b["current_conflict"]["time"]
    for tau in np.arange(t0, t_c, 0.5):
        plan.append((("conflict", round(float(tau), 2), False), 0.25))
    plan.append((("conflict", round(float(t_c), 2), True), 9.0))
    plan += [(("new", 0), 7.0), (("new", 1), 8.0), (("new", 2), 8.0), (("result",), 10.0)]
    for i in range(len(CASES)):
        plan.append((("case", i), 10.0))
    plan += [(("priority",), 11.0), (("token", 0), 10.0), (("token", 1), 7.0), (("token", 2), 12.0),
             (("summary",), 14.0)]
    return plan


def render(job) -> str:
    scene, path = job
    kind = scene[0]
    if kind == "title":
        scene_title(path)
    elif kind == "overview":
        scene_overview(path, scene[1])
    elif kind == "remaining":
        scene_remaining(path, scene[1])
    elif kind == "blocked":
        scene_blocked(path, scene[1])
    elif kind == "conflict_intro":
        scene_conflict_intro(path)
    elif kind == "conflict":
        scene_conflict(path, scene[1], scene[2])
    elif kind == "new":
        scene_new(path, scene[1])
    elif kind == "result":
        scene_result(path)
    elif kind == "case":
        scene_case(path, scene[1])
    elif kind == "priority":
        scene_priority(path)
    elif kind == "token":
        scene_token(path, scene[1])
    elif kind == "summary":
        scene_summary(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(mv.OUT_DIR / "bid_explained.mp4"))
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--stills", action="store_true", help="also save one png per scene in video/explanation/stills_bid")
    args = parser.parse_args()
    if not all((mv.CACHE_DIR / f"{v}_seed0.pkl").exists() for v in mv.VARIANTS):
        from experiments.explanation import record

        record.main()
    if not record_bids.cache_path(V).exists():
        record_bids.main()
    init_worker()
    make(build_plan(), args.out, args.workers, mv.OUT_DIR / "stills_bid" if args.stills else None,
         render_fn=render, init_fn=init_worker)


if __name__ == "__main__":
    main()
