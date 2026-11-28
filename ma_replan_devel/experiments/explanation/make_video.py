"""
    Explanation video: what merit_committed and merit_shared of experiments/token_replan.py do, step by step,
    drawn from the real runs (4 robots, seed 0):
    - the replay frames of outputs/token_replan/4robot/replay/
    - the token, bids and replans of outputs/token_replan/4robot/results/
    - what the videos do not show, recorded by experiments/explanation/record.py: p(t), the committed part and p_hat
      of each new path, the shared plans, the predicted conflicts and Dijkstra's obstacle discs

    python3 -m experiments.explanation.make_video            # records first if video/explanation/cache/ is empty
    -> video/explanation/committed_vs_shared_explained.mp4
"""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
import subprocess
import tempfile
import textwrap
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

from ma_replan import shared_plans as shared
from ma_replan.paths import DEVEL_DIR, OUTPUT_DIR

OUT_DIR = DEVEL_DIR / "video" / "explanation"
CACHE_DIR = OUT_DIR / "cache"
REPLAY_DIR = OUTPUT_DIR / "token_replan" / "4robot" / "replay"
VARIANTS = ("merit_committed", "merit_shared")
COLORS = ["#2c962c", "#8c564b", "#e377c2", "#17becf"]  # when2replan's visualizer, robot 0-3
TOKEN_COLOR = "#f2a900"
CONFLICT_COLOR = "#d62728"
BLOCKED_COLOR = "#e07b00"
FONT = "Noto Sans CJK JP"  # has the Korean glyphs
W, H, DPI = 19.2, 10.8, 100
FPS = 20
DT = 0.1  # [s] simulator step, replay frame k is the state after step k + 1

plt.rcParams["font.family"] = FONT
plt.rcParams["axes.unicode_minus"] = False

DATA: Dict[str, dict] = {}


# ---------------------------------------------------------------- data

def load_data() -> Dict[str, dict]:
    import navigation_stack_py.gym_env  # noqa: F401, the pickled frames refer to navigation_stack_py.common

    data = {}
    for v in VARIANTS:
        with open(REPLAY_DIR / f"{v}_seed0_data.pkl", "rb") as f:
            frames = pickle.load(f)
        with open(REPLAY_DIR / f"{v}_seed0_map.pkl", "rb") as f:
            polygons = pickle.load(f)
        with open(CACHE_DIR / f"{v}_seed0.pkl", "rb") as f:
            rec = pickle.load(f)
        robots = []  # per frame: robot id -> state
        for frame in frames:
            states = {0: _state(frame)}
            for other in frame["other_robots"]:
                states[other["robot_id"]] = _state(other)
            robots.append(states)
        trail = {r: np.array([s[r]["pos"] for s in robots]) for r in range(4)}
        logs = {r["robot"]: {c["cycle"]: c for c in r["cycles"]} for r in rec["results"]}
        holders = {}
        for log in logs.values():
            for c, e in log.items():
                holders[c] = e["holder"]
        data[v] = dict(frames=frames, polygons=polygons, robots=robots, trail=trail, logs=logs, holders=holders,
                       rec=rec, results={r["robot"]: r for r in rec["results"]},
                       start={r: trail[r][0] for r in range(4)})
    return data


def _state(frame: dict) -> dict:
    state = frame["robot_state"]
    path = frame["global_path"]
    return dict(pos=np.array(state.pos[:2], dtype=float), yaw=float(state.yaw), goal=np.array(frame["goal"]),
                path=None if path is None else np.asarray(path), collision=bool(frame.get("is_collision", False)),
                done=path is None)


def visible_post(rec: dict, robot: int, step: int):
    """
    The shared plan of robot that the others see at this step (PlanBoard.visible)
    """
    best = None
    for post in rec["posts"]:
        if post["robot"] == robot and post["step"] < step:
            best = post
    return best


def predict(rec: dict, robot: int, seen: np.ndarray, step: int, horizons) -> Optional[np.ndarray]:
    """
    Where the others predict robot to be, horizons [s] after this step (PlanBoard.predict with SPEED)
    """
    post = visible_post(rec, robot, step)
    if post is None:
        return None
    path = post["path"]
    cum = shared.arc_length(path)
    nearest = int(np.argmin(np.linalg.norm(path - seen, axis=1)))
    s = np.clip(cum[nearest] + shared.SPEED * np.asarray(horizons), cum[nearest], cum[-1])
    return np.stack((np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])), axis=1)


# ---------------------------------------------------------------- drawing helpers

def new_figure():
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    fig.patch.set_facecolor("white")
    return fig


def header(fig, title: str, subtitle: Optional[str] = None) -> None:
    fig.add_artist(Rectangle((0, 0.915), 1, 0.085, transform=fig.transFigure, color="#1f2a44", zorder=-1))
    fig.text(0.02, 0.957, title, fontsize=27, color="white", va="center", fontweight="bold")
    if subtitle:
        fig.text(0.98, 0.957, subtitle, fontsize=20, color="#dfe6f3", va="center", ha="right")


def bullets(fig, x: float, y: float, items: List[str], width: int = 34, size: float = 19.5, gap: float = 0.012,
            line: float = 0.042) -> float:
    """
    Bullet list from the top at (x, y) in figure coordinates, "  " at the start of an item indents it
    :return: y below the list
    """
    for item in items:
        indent = item.startswith("  ")
        text = item.strip()
        color = "#222222"
        weight = "normal"
        if text.startswith("!"):
            text, color, weight = text[1:].strip(), CONFLICT_COLOR, "bold"
        elif text.startswith("#"):
            text, weight = text[1:].strip(), "bold"
        lines = textwrap.wrap(text, width=width - (3 if indent else 0)) or [""]
        mark = "–" if indent else "●"
        fig.text(x + (0.022 if indent else 0.0), y, mark, fontsize=size * (0.8 if not indent else 1.0),
                 color="#1f2a44" if not indent else "#666666", va="top")
        for i, l in enumerate(lines):
            fig.text(x + (0.022 if indent else 0.0) + 0.018, y - i * line, l, fontsize=size, color=color,
                     fontweight=weight, va="top")
        y -= len(lines) * line + gap
    return y


def map_axes(fig, rect=(0.025, 0.045, 0.465, 0.83)):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 25)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#888888")
    return ax


def draw_map(ax, polygons) -> None:
    for poly in polygons:
        ax.add_patch(Polygon(poly, closed=True, color="#4a4a4a", zorder=1))


def draw_goal(ax, goal, robot: int) -> None:
    ax.plot(goal[0], goal[1], marker="*", ms=26, color=COLORS[robot], mec="black", mew=1.0, zorder=3)
    ax.text(goal[0], goal[1] - 1.25, f"G{robot}", ha="center", va="top", fontsize=13, color=COLORS[robot],
            fontweight="bold", zorder=3)


def draw_robot(ax, state: dict, robot: int, alpha: float = 0.7, holder: bool = False, label: bool = True) -> None:
    pos, yaw = state["pos"], state["yaw"]
    collided = state["collision"]
    ax.add_patch(Circle(pos, 1.0, fc=COLORS[robot], ec=CONFLICT_COLOR if collided else "black",
                        lw=4 if collided else 1.5, alpha=alpha, zorder=6))
    ax.plot([pos[0], pos[0] + np.cos(yaw)], [pos[1], pos[1] + np.sin(yaw)], color="black", lw=2, zorder=7)
    if label:
        ax.text(pos[0], pos[1], str(robot), ha="center", va="center", fontsize=15, color="white",
                fontweight="bold", zorder=8)
    if holder and not state["done"]:
        ax.add_patch(Circle(pos, 1.45, fill=False, ec=TOKEN_COLOR, lw=4, zorder=5))
        ax.text(pos[0], pos[1] + 1.6, "토큰", ha="center", va="bottom", fontsize=13, color="white",
                fontweight="bold", zorder=9,
                bbox=dict(boxstyle="round,pad=0.2", fc=TOKEN_COLOR, ec="none"))
    if collided:
        out = pos - np.array([12.5, 12.5])
        out = out / (np.linalg.norm(out) + 1e-9) * 1.9
        ax.text(pos[0] + out[0], pos[1] + out[1], "충돌", ha="center", va="center", fontsize=16, color="white", fontweight="bold",
                zorder=9, bbox=dict(boxstyle="round,pad=0.2", fc=CONFLICT_COLOR, ec="none"))


def draw_path(ax, path, robot: int, lw: float = 2.2, alpha: float = 0.85, ls: str = "-", zorder: int = 4,
              color: Optional[str] = None) -> None:
    if path is None or len(path) < 2:
        return
    ax.plot(path[:, 0], path[:, 1], ls, color=color or COLORS[robot], lw=lw, alpha=alpha, zorder=zorder,
            solid_capstyle="round")


def draw_ghosts(ax, rec: dict, robot: int, pos: np.ndarray, step: int, horizons=(1.0, 2.0, 3.0)) -> None:
    pred = predict(rec, robot, pos, step, horizons)
    if pred is None:
        return
    for i, p in enumerate(pred):
        ax.add_patch(Circle(p, 1.0, fill=False, ec=COLORS[robot], lw=1.8, ls=(0, (3, 2)),
                            alpha=0.85 - 0.2 * i, zorder=5))


def draw_x(ax, p, size: float = 0.9, color: str = CONFLICT_COLOR, lw: float = 4, zorder: int = 9) -> None:
    ax.plot([p[0] - size, p[0] + size], [p[1] - size, p[1] + size], color=color, lw=lw, zorder=zorder)
    ax.plot([p[0] - size, p[0] + size], [p[1] + size, p[1] - size], color=color, lw=lw, zorder=zorder)


def draw_discs(ax, discs, alpha: float = 0.28) -> None:
    for c in discs:
        ax.add_patch(Circle(c, shared.DISC_RADIUS, fc=CONFLICT_COLOR, ec="none", alpha=alpha, zorder=2))


def scene_state(v: str, k: int, ax, show_paths=True, show_trails=True, ghosts=False, alpha=0.7) -> None:
    d = DATA[v]
    k = min(k, len(d["frames"]) - 1)
    draw_map(ax, d["polygons"])
    states = d["robots"][k]
    cycle = (k + 1) // 10
    holder = d["holders"].get(cycle)
    for r in range(4):
        draw_goal(ax, states[r]["goal"], r)
        ax.add_patch(Circle(d["start"][r], 1.0, fill=False, ec=COLORS[r], lw=1.2, ls=":", zorder=2))
        if show_trails:
            ax.plot(d["trail"][r][: k + 1, 0], d["trail"][r][: k + 1, 1], color=COLORS[r], lw=1.2, alpha=0.5,
                    zorder=3)
        if show_paths:
            draw_path(ax, states[r]["path"], r)
    for r in range(4):
        if ghosts and not states[r]["done"]:
            draw_ghosts(ax, d["rec"], r, states[r]["pos"], k + 1)
        draw_robot(ax, states[r], r, alpha=alpha, holder=(holder == r))


def timeline(fig, v: str, k: int, rect=(0.53, 0.06, 0.45, 0.31), max_cycle: int = 28) -> None:
    """
    The token holder, bids and replans of every 1 s cycle up to the current one
    """
    d = DATA[v]
    cycle_now = (k + 1) // 10
    ax = fig.add_axes(rect)
    ax.set_xlim(0.5, max_cycle + 0.5)
    ax.set_ylim(3.6, -0.6)
    ax.set_yticks(range(4), [f"robot {r}" for r in range(4)], fontsize=13)
    for t, r in zip(ax.get_yticklabels(), range(4)):
        t.set_color(COLORS[r])
        t.set_fontweight("bold")
    ax.set_xticks(range(1, max_cycle + 1, 3))
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel("사이클 = 시간 [s]", fontsize=13)
    for c in range(1, max_cycle + 1):
        if c > cycle_now:
            break
        holder = d["holders"].get(c)
        if holder is not None:
            ax.add_patch(Rectangle((c - 0.48, holder - 0.45), 0.96, 0.9, color=TOKEN_COLOR, alpha=0.35, lw=0))
        for r in range(4):
            e = d["logs"].get(r, {}).get(c)
            if e is None:
                continue
            bid = e["bid"]
            color = CONFLICT_COLOR if e.get("conflict") else BLOCKED_COLOR if e["blocked"] else (
                "#222222" if bid > 0 else "#aaaaaa")
            ax.text(c, r - 0.08, f"{bid:.0f}", ha="center", va="center", fontsize=11.5, color=color,
                    fontweight="bold" if bid > 0 else "normal")
            if e["replan"]:
                ax.text(c, r + 0.3, "★", ha="center", va="center", fontsize=11, color="black")
    ax.axvspan(cycle_now - 0.5, cycle_now + 0.5, color="#1f2a44", alpha=0.08, lw=0)
    ax.grid(axis="x", alpha=0.2)
    ax.set_title("1초마다 bid [m]    ■ 토큰 보유   ★ 재계획   "
                 + ("빨강 = 공유 경로와 충돌 예측(+50)   " if v == "merit_shared" else "")
                 + "주황 = 지금 경로가 막힘(+100)", fontsize=12.5, loc="left")


def finish(fig, path: str) -> None:
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- scenes

def scene_title(path: str) -> None:
    fig = new_figure()
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, color="#1f2a44", zorder=-2))
    fig.text(0.5, 0.64, "committed  vs  shared", fontsize=64, color="white", ha="center", fontweight="bold")
    fig.text(0.5, 0.52, "DMA-RRT의 아이디어로 when2replan 다중 로봇 재계획하기", fontsize=32, color="#dfe6f3",
             ha="center")
    fig.text(0.5, 0.40, "4대 로봇 · 16 pillar 맵 · seed 0 · 실제 실행 기록으로 한 단계씩 설명합니다", fontsize=22,
             color="#aab6cc", ha="center")
    fig.text(0.5, 0.30, "experiments/token_replan.py  --variants merit_committed merit_shared", fontsize=17,
             color="#8a97b0", ha="center", family="monospace")
    finish(fig, path)


def scene_setup(path: str, phase: int) -> None:
    fig = new_figure()
    header(fig, "① 상황: 4대가 서로 대각선 반대편으로 간다", "t = 0 s")
    ax = map_axes(fig)
    d = DATA["merit_committed"]
    draw_map(ax, d["polygons"])
    states = d["robots"][0]
    for r in range(4):
        draw_goal(ax, states[r]["goal"], r)
        if phase >= 1:
            draw_path(ax, states[r]["path"], r, lw=3)
        draw_robot(ax, states[r], r)
    if phase >= 2:
        draw_x(ax, (12.5, 12.5), size=1.4)
        ax.text(12.5, 10.3, "모두 중앙을 지난다", ha="center", fontsize=16, color=CONFLICT_COLOR, fontweight="bold",
                bbox=dict(fc="white", ec="none", alpha=0.8))
    items = [
        "#로봇 0 ↔ 1, 로봇 2 ↔ 3이 서로 자리를 바꿉니다",
        "  ★ = 목표 G0-G3, 원 = 로봇 (반경 1 m)",
        "각 로봇은 when2replan 그대로: Dijkstra(전역) + DWA(지역)",
    ]
    if phase >= 1:
        items += ["처음 계획한 최단 경로는 모두 맵 중앙을 지나갑니다"]
    if phase >= 2:
        items += ["로봇끼리는 lidar로만 서로를 봅니다",
                  "  다른 로봇 = lidar 지도에 찍힌 '움직이는 장애물'",
                  "!그대로 가면 약 8초 뒤 중앙에서 만납니다"]
    bullets(fig, 0.53, 0.86, items)
    finish(fig, path)


def scene_token_rule(path: str, phase: int) -> None:
    fig = new_figure()
    header(fig, "② 공통 규칙 1: 토큰 — 1초에 한 대만 경로를 바꾼다", "committed와 shared 공통")
    # diagram: four robots with bids, the token goes to the best
    ax = fig.add_axes((0.03, 0.08, 0.44, 0.78))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    bids = [0.0, 47.0, 1.5, 12.0]
    xs = [1.3, 3.8, 6.3, 8.8]
    for r in range(4):
        ax.add_patch(Circle((xs[r], 7.0), 0.9, fc=COLORS[r], ec="black", lw=1.5, alpha=0.8))
        ax.text(xs[r], 7.0, str(r), ha="center", va="center", fontsize=22, color="white", fontweight="bold")
        if r == 0:
            ax.add_patch(Circle((xs[r], 7.0), 1.25, fill=False, ec=TOKEN_COLOR, lw=5))
            ax.text(xs[r], 8.55, "토큰", ha="center", fontsize=16, color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc=TOKEN_COLOR, ec="none"))
        if phase >= 1:
            ax.text(xs[r], 5.4, f"bid {bids[r]:.0f}", ha="center", fontsize=20,
                    fontweight="bold" if bids[r] == max(bids) else "normal")
    if phase >= 1:
        ax.text(5.0, 4.2, "bid = 지금 경로 비용 − 새 경로 비용 [m]", ha="center", fontsize=17, color="#333333")
    if phase >= 2:
        ax.annotate("", xy=(xs[1], 2.4), xytext=(xs[0], 2.4),
                    arrowprops=dict(arrowstyle="-|>", lw=4, color=TOKEN_COLOR, mutation_scale=30))
        ax.text((xs[0] + xs[1]) / 2, 1.4, "다음 1초의 토큰은\nbid가 가장 큰 로봇에게", ha="center", fontsize=16,
                color=TOKEN_COLOR, fontweight="bold")
    items = [
        "#1초마다 (= 전역 계획에 걸리는 시간) 모든 로봇이 bid를 계산",
        "  bid = 지금 경로 비용 − 새로 계획한 경로 비용",
        "  = 경로를 바꾸면 얼마나 짧아지나 [m]",
    ]
    if phase >= 1:
        items += ["#토큰을 가진 로봇만, bid > 0이면 경로를 바꿈",
                  "  나머지는 지금 경로 그대로 → 동시에 바뀌는 경로는 1개",
                  "  0.5 m보다 작은 bid는 0 (격자 경로의 잡음)",
                  "  지금 경로가 장애물·로봇에 막히면 비용 +100"]
    if phase >= 2:
        items += ["#다음 토큰은 bid가 가장 큰 로봇에게 (merit)",
                  "  DMA-RRT의 merit 기반 token passing (eq. 5)"]
    bullets(fig, 0.52, 0.86, items, width=36)
    finish(fig, path)


def scene_committed_rule(path: str, phase: int) -> None:
    v = "merit_committed"
    d = DATA[v]
    rep = next(r for r in d["rec"]["replans"] if r["robot"] == 3)
    k_request = rep["step"] - 9 - 1  # the request frame
    k_switch = rep["step"]  # the first frame with the new path
    fig = new_figure()
    header(fig, "③ 공통 규칙 2: committed start — 새 경로를 '받을 때의 위치'에서 계획", "committed와 shared 공통")
    ax = map_axes(fig)
    draw_map(ax, d["polygons"])
    p_t, committed = rep["start"], rep["committed"]
    p_hat = committed[-1]
    old = d["robots"][k_request][3]["path"]
    ax.set_xlim(16.5, 25.5)
    ax.set_ylim(0.0, 9.0)
    draw_path(ax, old, 3, lw=3, alpha=0.5, ls="--", color="#777777")
    ax.text(24.4, 7.6, "옛 경로", fontsize=15, color="#555555", ha="right")
    state_t = dict(d["robots"][k_request][3])
    draw_robot(ax, state_t, 3, alpha=0.35 if phase >= 2 else 0.75, label=phase < 2)
    ax.plot(*p_t, "o", color="black", ms=11, zorder=10)
    ax.text(p_t[0] + 0.25, p_t[1] - 1.4, "p(t): 계획을 요청한 위치", fontsize=15, ha="center", zorder=10,
            bbox=dict(fc="white", ec="none", alpha=0.85))
    if phase >= 1:
        ax.plot(committed[:, 0], committed[:, 1], color="black", lw=6, zorder=9, solid_capstyle="round")
        ax.plot(*p_hat, marker="^", color="black", ms=15, zorder=10)
        ax.text(p_hat[0] - 0.4, p_hat[1] + 0.55, "$\\hat{p}$: 0.9초 뒤 예상 위치", fontsize=15, ha="right", zorder=10,
                bbox=dict(fc="white", ec="none", alpha=0.85))
        ax.text((p_t[0] + p_hat[0]) / 2 + 0.5, (p_t[1] + p_hat[1]) / 2, "DWA 예측\n(committed)", fontsize=13,
                ha="left", va="center", zorder=10)
    if phase >= 2:
        new = rep["path"]
        idx = int(np.argmin(np.linalg.norm(new - p_hat, axis=1)))
        draw_path(ax, new[idx:], 3, lw=4, alpha=0.95)
        ax.text(19.9, 8.3, "새 경로 ($\\hat{p}$에서 시작)", fontsize=15, color=COLORS[3], fontweight="bold")
        draw_robot(ax, d["robots"][k_switch][3], 3, alpha=0.85)
        err = np.linalg.norm(d["robots"][k_switch][3]["pos"] - p_hat)
        ax.text(p_hat[0] - 1.3, p_hat[1] - 1.2, f"새 경로를 받을 때 실제 위치\n($\\hat{{p}}$와 {err:.2f} m 차이)", fontsize=13,
                ha="right", va="top", zorder=10, bbox=dict(fc="white", ec="none", alpha=0.85))
    items = [
        "#전역 계획에 1초가 걸린다고 가정 (when2replan 그대로)",
        "  t에 요청 → 0.9초 동안 옛 경로로 계속 주행 → 새 경로로 교체",
        "when2replan 그대로면 새 경로는 p(t)에서 시작",
        "  → 이미 지나온 곳에서 시작하는 경로",
    ]
    if phase >= 1:
        items += ["#그래서 DWA가 예측한 0.9초 뒤 위치 $\\hat{p}$에서 계획",
                  "  DMA-RRT Algorithm 2: committed 구간의 끝에서 계획",
                  "  새 경로 = p(t) → DWA 예측 구간 → $\\hat{p}$ → 새 경로"]
    if phase >= 2:
        items += [f"실제 실행 (robot 3, t = {(k_request + 1) * DT:.0f} s): $\\hat{{p}}$가 실제 위치와 거의 같음",
                  "#committed와 shared 모두 이 규칙과 토큰을 씁니다",
                  "!다른 점은 단 하나 → 다음 장면"]
    bullets(fig, 0.53, 0.86, items, width=36)
    finish(fig, path)


def scene_difference(path: str, phase: int) -> None:
    fig = new_figure()
    header(fig, "④ 유일한 차이: 다른 로봇에 대해 무엇을 아는가")
    for i, (name, rect) in enumerate([("merit_committed", (0.03, 0.30, 0.44, 0.55)),
                                      ("merit_shared", (0.53, 0.30, 0.44, 0.55))]):
        if i == 1 and phase < 1:
            continue
        ax = fig.add_axes(rect)
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 8)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=24, fontweight="bold", color="#1f2a44")
        a, b = np.array([1.5, 1.5]), np.array([10.5, 1.5])
        path_a = np.array([a, [6, 5.0], [10.5, 6.5]])
        path_b = np.array([b, [6, 4.6], [1.5, 6.5]])
        ax.plot(path_a[:, 0], path_a[:, 1], color=COLORS[0], lw=3)
        ax.add_patch(Circle(a, 0.9, fc=COLORS[0], ec="black", alpha=0.8))
        ax.text(*a, "나", ha="center", va="center", color="white", fontsize=16, fontweight="bold")
        ax.add_patch(Circle(b, 0.9, fc=COLORS[1], ec="black", alpha=0.8))
        ax.text(*b, "B", ha="center", va="center", color="white", fontsize=16, fontweight="bold")
        if i == 0:
            ax.text(10.5, 3.0, "lidar로 보이는\n지금 위치만", ha="center", fontsize=16, color="#333333")
            ax.text(6, 7.2, "B가 어디로 갈지 모름", ha="center", fontsize=16, color="#777777")
        else:
            ax.plot(path_b[:, 0], path_b[:, 1], color=COLORS[1], lw=3, ls="--")
            for j, s in enumerate((0.25, 0.5, 0.75)):
                p = b + s * (path_b[1] - b) / 0.75 if s <= 0.75 else path_b[1]
                ax.add_patch(Circle(p, 0.9, fill=False, ec=COLORS[1], lw=2, ls=(0, (3, 2)), alpha=0.9 - 0.2 * j))
                ax.text(p[0] + 1.0, p[1] - 0.6, f"+{j + 1}s", fontsize=13, color=COLORS[1])
            draw_x(ax, (6, 4.8), size=0.6)
            ax.text(6, 7.2, "B가 공유한 경로 → 미래 위치 예측", ha="center", fontsize=16, color=COLORS[1],
                    fontweight="bold")
    fig.text(0.25, 0.25, "다른 로봇 = 지금 보이는 장애물", ha="center", fontsize=22, fontweight="bold")
    fig.text(0.25, 0.19, "B가 가까이 와서 lidar 지도에 길을 막을 때까지", ha="center", fontsize=17)
    fig.text(0.25, 0.145, "나와 B가 같은 곳으로 간다는 것을 모름", ha="center", fontsize=17)
    if phase >= 1:
        fig.text(0.75, 0.25, "경로를 바꾼 로봇이 '경로 + 시작 시각'을 방송", ha="center", fontsize=22,
                 fontweight="bold", color="#1f2a44")
        lines = ["받은 로봇은 그 경로를 1.6 m/s로 따라간다고 보고 미래 위치를 예측해서 세 곳에 씁니다:"]
        fig.text(0.53, 0.19, lines[0], fontsize=17)
        uses = ["(a) bid: 지금 경로가 예측 위치와 같은 시각에 2.3 m 안 → 비용 +50 (충돌 예측)",
                "(b) Dijkstra: 겹치는 시각 ±1초의 예측 위치에 원(반경 1.3 m) 장애물을 넣고 다시 계획",
                "(c) DWA: 1초 예측 궤적이 예측 위치에서 2.2 m 안 → 그 속도에 큰 penalty"]
        for j, u in enumerate(uses):
            if phase >= 2 + j:
                fig.text(0.55, 0.14 - j * 0.045, u, fontsize=16, color="#333333")
    finish(fig, path)


PLAY_NOTES = {
    "merit_committed": [
        (0, "⑤ committed 실행: 다른 로봇은 '보이는 현재 위치'만 안다", [
            "bid가 거의 0 (0–3 m): 지금 경로가 이미 최단",
            "  → 거의 아무도 경로를 바꾸지 않고 중앙으로 직진",
            "멀리 있는 로봇은 lidar 지도에 '지금 있는 곳'만 찍힘",
            "  → 앞으로 중앙에서 만난다는 것을 모름",
        ]),
        (69, "⑤ committed 실행: 서로 보이기 시작 (t ≈ 7 s)", [
            "서로 가까워져 lidar에 보이기 시작",
            "!지금 경로가 다른 로봇에 막힘 → bid ≈ 100 (주황)",
            "하지만 토큰은 1초에 1대만",
            "  → 이번 사이클엔 토큰을 가진 robot 3만 경로를 바꿈 (★)",
        ]),
        (79, "⑤ committed 실행: 충돌 (t ≈ 8.2 s)", [
            "!robot 1과 robot 3이 충돌",
            "  두 로봇 중심 거리 1.51 m (반경 1 m 두 개가 겹침)",
            "원인: 너무 늦게 알았음",
            "  lidar에 보일 때는 이미 피할 거리와 시간이 부족",
            "  토큰 때문에 1초에 1대씩밖에 못 피함",
        ]),
        (100, "⑤ committed 실행: 나머지 (2.5배속)", [
            "robot 0, 2는 멈춘 두 로봇을 돌아서 감",
            "결과: 2/4 도착 (23.9 s, 26.9 s), 2대 충돌",
            "로봇 간 최소 거리 1.51 m",
        ]),
    ],
    "merit_shared": [
        (0, "⑧ shared 실행: 공유된 경로로 미래를 예측한다", [
            "t = 1 s: 모두 공유 경로로 '중앙 충돌'을 예측",
            "!bid ≈ 50 (빨강) ← committed는 0이었음",
            "토큰을 가진 robot 0부터 비켜 가는 경로로 바꿈",
            "점선 원 = 다른 로봇들이 예측하는 1·2·3초 뒤 위치",
        ]),
        (20, "⑧ shared 실행: 토큰을 받는 순서대로 한 대씩", [
            "토큰이 넘어갈 때마다 한 대씩 경로를 바꿈 (robot 2 → 1 → 3 → 1)",
            "빨간 원 = 경로를 바꿀 때 Dijkstra가 피한 예측 위치",
            "바꾼 경로는 다시 방송 → 다른 로봇의 예측도 갱신",
        ]),
        (60, "⑧ shared 실행: 충돌 예측이 사라짐", [
            "충돌 예측이 사라지면 bid가 0 → 더 이상 바꾸지 않음",
            "DWA의 예측 위치 penalty(2.2 m)는 이 실행에서 한 번도 안 쓰임",
            "로봇들이 중앙을 나눠서 지나감",
        ]),
        (120, "⑧ shared 실행: 나머지 (2.5배속)", [
            "결과: 4/4 도착 (20.2–27.7 s), 충돌 없음",
            "로봇 간 최소 거리 3.93 m (committed: 1.51 m)",
            "재계획 4대 합 19번 (committed: 20번)",
        ]),
    ],
}


def notes(v: str, k: int):
    current = PLAY_NOTES[v][0]
    for note in PLAY_NOTES[v]:
        if k >= note[0]:
            current = note
    return current


def scene_play(path: str, v: str, k: int, flash: Optional[dict] = None) -> None:
    d = DATA[v]
    k = min(k, len(d["frames"]) - 1)
    title, items = notes(v, k)[1], notes(v, k)[2]
    fig = new_figure()
    header(fig, title, f"{v}   t = {(k + 1) * DT:4.1f} s")
    ax = map_axes(fig)
    if flash is not None:
        draw_discs(ax, flash["discs"])
    scene_state(v, k, ax, ghosts=(v == "merit_shared"))
    if flash is not None:
        draw_path(ax, flash["final"], flash["robot"], lw=5, alpha=1.0, zorder=5)
    bullets(fig, 0.53, 0.86, items, width=38)
    timeline(fig, v, k)
    finish(fig, path)


def scene_mechanism(path: str, phase: int) -> None:
    """
    merit_shared at the first cycle: the shared plans, the predictions and the predicted conflicts
    """
    v = "merit_shared"
    d = DATA[v]
    k = 9
    step = k + 1
    fig = new_figure()
    header(fig, "⑥ shared: 1초 만에 '약 11초 뒤 중앙에서 만난다'를 안다", "merit_shared   t = 1.0 s")
    ax = map_axes(fig)
    draw_map(ax, d["polygons"])
    states = d["robots"][k]
    horizons = np.arange(1.0, 13.0, 1.0)
    for r in range(4):
        draw_goal(ax, states[r]["goal"], r)
        post = visible_post(d["rec"], r, step)
        draw_path(ax, post["path"], r, lw=2.5, alpha=0.8, ls="--")
        if phase >= 1:
            pred = predict(d["rec"], r, states[r]["pos"], step, horizons)
            for i, p in enumerate(pred):
                if i % 2 == 1:
                    ax.add_patch(Circle(p, 1.0, fill=False, ec=COLORS[r], lw=1.4, ls=(0, (3, 2)),
                                        alpha=0.9 - 0.05 * i, zorder=5))
                    if r == 3:
                        ax.text(p[0] + 1.1, p[1] - 0.2, f"+{horizons[i]:.0f}s", fontsize=11, color=COLORS[r])
        draw_robot(ax, states[r], r, holder=(r == 0))
    if phase >= 2:
        for c in d["rec"]["conflicts"]:
            if c["step"] == step:
                draw_x(ax, c["point"], size=0.7)
        ax.text(12.5, 7.6, "예측 충돌 (t ≈ 11–14 s)", ha="center", fontsize=16, color=CONFLICT_COLOR,
                fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.85))
    items = ["#시작할 때 계획한 경로를 공유 (점선)",
             "  메시지 = 시작 시각 + 경로 점들"]
    if phase >= 1:
        items += ["#1.6 m/s로 따라간다고 보고 미래 위치 예측",
                  "  점선 원 = 2, 4, 6, … 초 뒤 예측 위치"]
    if phase >= 2:
        items += ["#같은 시각에 2.3 m 안 → 충돌 예측 (×)",
                  "!→ 지금 경로 비용 +50 → bid ≈ 47–50",
                  "  committed는 이때 bid 0 (아무것도 모름)"]
    bullets(fig, 0.53, 0.86, items, width=40)
    timeline(fig, v, k)
    finish(fig, path)


def scene_repair(path: str, phase: int) -> None:
    """
    The Dijkstra of robot 0's first replan in merit_shared: each path tried, its conflict, and the discs added
    """
    v = "merit_shared"
    d = DATA[v]
    rep = d["rec"]["repairs"][0]
    robot = rep["robot"]
    n = len(rep["tried"])
    k = rep["step"] - 1
    request = rep["step"] - 9
    fig = new_figure()
    header(fig, f"⑦ shared: Dijkstra가 예측 위치를 피해 다시 계획 (robot {robot})",
           f"merit_shared   t = {request * DT:.0f} s에 요청")
    ax = map_axes(fig)
    draw_map(ax, d["polygons"])
    states = d["robots"][request - 1]
    try_index = min(phase, n - 1)
    if try_index >= 1:
        draw_discs(ax, rep["discs_per_try"][try_index - 1], alpha=0.3)
    for r in range(4):
        draw_goal(ax, states[r]["goal"], r)
        if r != robot:
            post = visible_post(d["rec"], r, request)
            draw_path(ax, post["path"], r, lw=2, alpha=0.6, ls="--")
    for i in range(try_index):
        draw_path(ax, rep["tried"][i], robot, lw=2, alpha=0.35, ls="--", color=CONFLICT_COLOR)
    final = phase >= n - 1
    tried = rep["tried"][try_index]
    draw_path(ax, tried, robot, lw=5 if final else 3.5, alpha=1.0, ls="-" if final else "--",
              color=None if final else CONFLICT_COLOR)
    conflict = rep["conflicts"][try_index]
    if conflict is not None:
        other, t_conf, point = conflict
        draw_x(ax, point, size=0.8)
        p_other = predict(d["rec"], other, states[other]["pos"], request, [t_conf - request * DT])[0]
        ax.add_patch(Circle(p_other, 1.0, fill=False, ec=COLORS[other], lw=3, ls=(0, (3, 2)), zorder=6))
        ax.text(point[0], point[1] + 1.3, f"robot {other}와 t ≈ {t_conf:.1f} s에 겹침", ha="center", fontsize=15,
                color=CONFLICT_COLOR, fontweight="bold", zorder=10, bbox=dict(fc="white", ec="none", alpha=0.85))
    for r in range(4):
        draw_robot(ax, states[r], r, holder=(r == robot))
    items = [f"#robot {robot}이 토큰을 받아 경로를 바꿈 (TimedDijkstra)"]
    for i in range(try_index + 1):
        c = rep["conflicts"][i]
        if c is None:
            items += [f"{i + 1}번째 경로: 겹침 없음 → 이 경로로 결정"]
        else:
            items += [f"{i + 1}번째 경로: robot {c[0]}의 예측 위치와 t ≈ {c[1]:.1f} s에 겹침",
                      f"  → 그 시각 ±1초의 robot {c[0]} 예측 위치에 원(반경 1.3 m)을 넣고 다시"]
    if final:
        items += ["#결과: 처음부터 중앙을 비켜 가는 경로",
                  "  원은 이번 계획에만 쓰는 임시 장애물 (지도는 그대로)",
                  "  겹침이 없어질 때까지 최대 8번 반복"]
    bullets(fig, 0.53, 0.86, items, width=38)
    finish(fig, path)


def scene_compare(path: str) -> None:
    fig = new_figure()
    header(fig, "⑨ 같은 시각 비교 (t = 8.1 s)", "왼쪽: merit_committed   오른쪽: merit_shared")
    for v, rect in (("merit_committed", (0.02, 0.17, 0.46, 0.72)), ("merit_shared", (0.52, 0.17, 0.46, 0.72))):
        ax = map_axes(fig, rect)
        scene_state(v, 80, ax, ghosts=False)
        ax.set_title(v, fontsize=20, fontweight="bold")
    rows = [("", "도착", "충돌", "로봇 간 최소 거리", "재계획 (4대 합)"),
            ("merit_committed", "2 / 4", "2", "1.51 m", "20"),
            ("merit_shared", "4 / 4", "0", "3.93 m", "19")]
    xs = [0.12, 0.36, 0.48, 0.63, 0.82]
    for i, row in enumerate(rows):
        for x, cell in zip(xs, row):
            fig.text(x, 0.115 - i * 0.042, cell, fontsize=18, ha="center",
                     fontweight="bold" if i == 0 or x == xs[0] else "normal",
                     color=CONFLICT_COLOR if (i == 1 and cell in ("2", "1.51 m")) else "#222222")
    finish(fig, path)


def scene_summary(path: str) -> None:
    fig = new_figure()
    header(fig, "⑩ 정리")
    items = [
        "#공통: 토큰 (1초에 1대만 경로를 바꿈) + committed start ($\\hat{p}$에서 계획)",
        "#committed: 다른 로봇을 '지금 보이는 위치'로만 앎",
        "  bid는 경로가 실제로 막혔을 때(lidar에 보일 때)야 커짐 → 너무 늦음 → 충돌",
        "#shared: 경로를 바꾼 로봇이 경로 + 시작 시각을 방송",
        "  → 다른 로봇의 미래 위치를 예측 → 1초 만에 중앙 충돌을 예측",
        "  → bid +50으로 먼저 바꾸고, Dijkstra는 예측 위치를 피함 (DWA penalty는 이 실행에서 0번)",
        "#한계 (DMA-RRT와 달리 보장은 아님)",
        "  속도 1.6 m/s 가정이 틀리면 예측이 틀림 (8대에서 timeout → measured로 해결)",
        "  Dijkstra는 '기다리는' 경로를 만들 수 없음, DWA는 매 스텝 혼자 판단",
        "#다시 보기: outputs/token_replan/4robot/ (videos/, token/, results/)",
    ]
    bullets(fig, 0.06, 0.85, items, width=80, size=22, line=0.048, gap=0.014)
    finish(fig, path)


# ---------------------------------------------------------------- timeline of the video

def build_plan() -> List[Tuple[tuple, float]]:
    """
    (scene, seconds to show it) in order
    """
    plan: List[Tuple[tuple, float]] = []
    plan.append((("title",), 4.0))
    for phase, sec in ((0, 3.5), (1, 3.5), (2, 5.5)):
        plan.append((("setup", phase), sec))
    for phase, sec in ((0, 4.0), (1, 6.0), (2, 6.0)):
        plan.append((("token_rule", phase), sec))
    for phase, sec in ((0, 5.0), (1, 6.0), (2, 7.0)):
        plan.append((("committed_rule", phase), sec))
    for phase, sec in ((0, 4.0), (1, 4.0), (2, 2.5), (3, 2.5), (4, 4.0)):
        plan.append((("difference", phase), sec))

    # committed: real time until t = 10 s, pauses at the blocked cycle and the collision, then faster
    v = "merit_committed"
    n = len(DATA[v]["frames"])
    for k in range(n):
        if k < 100:
            plan.append((("play", v, k), DT))
        elif k % 2 == 0:
            plan.append((("play", v, k), 2 * DT / 2.5))
        if k == 70:  # cycle 7: the robots see each other, the bids jump to 100
            plan.append((("play", v, k), 4.5))
        if k == 81:  # the collision of robot 1 and 3
            plan.append((("play", v, k), 5.5))
    plan.append((("play", v, n - 1), 3.5))

    # shared: the mechanism at the first cycle, the Dijkstra of robot 0, then the run
    for phase, sec in ((0, 4.0), (1, 5.0), (2, 8.0)):
        plan.append((("mechanism", phase), sec))
    n_tries = len(DATA["merit_shared"]["rec"]["repairs"][0]["tried"])
    for phase in range(n_tries):
        plan.append((("repair", phase), 5.0 if phase < n_tries - 1 else 7.0))
    v = "merit_shared"
    n = len(DATA[v]["frames"])
    pauses = {rep["step"] for rep in DATA[v]["rec"]["repairs"][1:3] if rep["discs"]}
    for k in range(n):
        if k >= 100 and k % 2 == 1:
            continue
        plan.append((("play", v, k), DT if k < 100 else 2 * DT / 2.5))
        if k in pauses:
            plan.append((("play", v, k), 2.5))
    plan.append((("play", v, n - 1), 3.5))

    plan.append((("compare",), 8.0))
    plan.append((("summary",), 10.0))
    return plan


def render(job: Tuple[tuple, str]) -> str:
    scene, path = job
    kind = scene[0]
    if kind == "title":
        scene_title(path)
    elif kind == "setup":
        scene_setup(path, scene[1])
    elif kind == "token_rule":
        scene_token_rule(path, scene[1])
    elif kind == "committed_rule":
        scene_committed_rule(path, scene[1])
    elif kind == "difference":
        scene_difference(path, scene[1])
    elif kind == "mechanism":
        scene_mechanism(path, scene[1])
    elif kind == "repair":
        scene_repair(path, scene[1])
    elif kind == "play":
        _, v, k = scene
        flash = None
        if v == "merit_shared":
            for rep in DATA[v]["rec"]["repairs"]:
                if rep["discs"] and rep["step"] - 1 <= k < rep["step"] + 9:
                    flash = rep
        scene_play(path, v, k, flash)
    elif kind == "compare":
        scene_compare(path)
    elif kind == "summary":
        scene_summary(path)
    return path


def init_worker() -> None:
    DATA.update(load_data())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(OUT_DIR / "committed_vs_shared_explained.mp4"))
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--stills", action="store_true", help="also save one png per scene in video/explanation/stills")
    args = parser.parse_args()

    if not all((CACHE_DIR / f"{v}_seed0.pkl").exists() for v in VARIANTS):
        from experiments.explanation import record

        record.main()
    init_worker()
    plan = build_plan()
    scenes = list(dict.fromkeys(scene for scene, _ in plan))  # unique, in order
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("no ffmpeg in PATH, run with scripts/make_explanation_video.sh")
    with tempfile.TemporaryDirectory() as tmp:
        files = {scene: os.path.join(tmp, f"{i:05d}.png") for i, scene in enumerate(scenes)}
        print(f"Rendering {len(scenes)} images for {sum(s for _, s in plan):.0f} s of video...")
        with Pool(args.workers, initializer=init_worker) as pool:
            for i, _ in enumerate(pool.imap_unordered(render, [(s, files[s]) for s in scenes], chunksize=4)):
                if (i + 1) % 100 == 0:
                    print(f"  {i + 1}/{len(scenes)}")
        concat = os.path.join(tmp, "list.txt")
        with open(concat, "w") as f:
            for scene, sec in plan:
                f.write(f"file '{files[scene]}'\nduration {sec:.3f}\n")
            f.write(f"file '{files[plan[-1][0]]}'\n")
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", concat,
                        "-vf", f"fps={FPS},format=yuv420p", "-c:v", "libx264", "-crf", "20", args.out], check=True)
        if args.stills:
            stills = OUT_DIR / "stills"
            os.makedirs(stills, exist_ok=True)
            seen = set()
            for scene, sec in plan:
                if sec >= 2.0 and scene not in seen:
                    seen.add(scene)
                    shutil.copy(files[scene], stills / f"{len(seen):02d}_{'_'.join(map(str, scene))}.png")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
