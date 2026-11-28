"""
    Explanation video: what DWA (when2replan's local planner) does every 0.1 s, why it looks 1 s ahead, and its role in
    merit_committed and merit_shared, drawn from DWA's real candidates recorded by experiments/explanation/record_dwa.py:
    - 4 robots merit_committed: tracking, the collision check, and the steps before robot 1 and 3 collide
    - 4 robots merit_shared: the penalty of patch_dwa is never used in this run
    - 8 robots merit_measured: the penalty changes DWA's choice
    - 8 robots merit_shared: the penalty stops robots 0, 3 and 6 for good (their timeouts)

    python3 -m experiments.explanation.make_dwa_video   # -> video/explanation/dwa_explained.mp4
"""

from __future__ import annotations

import argparse
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle

from ma_replan import shared_plans as shared
from ma_replan.paths import OUTPUT_DIR
from experiments.explanation import make_video as mv
from experiments.explanation import make_repair_video as mr
from experiments.explanation.record_dwa import cache_path

ROBOT_COLORS = ["#2c962c", "#8c564b", "#e377c2", "#17becf", "#28288c", "#00806e", "#6e6e6e", "#8c1450"]
PENALTY_COLOR = "#f28e00"
OK_COLOR = "#2b6cb0"
DT = 0.1
RES = 0.1  # [m] cell of the cost maps

RUNS: Dict[Tuple[str, int], dict] = {}


def run(variant: str, num_robots: int) -> dict:
    """
    The replay frames (robot states per frame) and DWA's record of a run, frame k is the state after DWA step k + 1
    """
    key = (variant, num_robots)
    if key not in RUNS:
        import navigation_stack_py.gym_env  # noqa: F401, the pickled frames refer to navigation_stack_py.common

        replay = OUTPUT_DIR / "token_replan" / f"{num_robots}robot" / "replay"
        with open(replay / f"{variant}_seed0_data.pkl", "rb") as f:
            frames = pickle.load(f)
        with open(replay / f"{variant}_seed0_map.pkl", "rb") as f:
            polygons = pickle.load(f)
        with open(cache_path(variant, 0, num_robots), "rb") as f:
            dwa = pickle.load(f)["steps"]
        robots = []
        for frame in frames:
            states = {0: mv._state(frame)}
            for other in frame["other_robots"]:
                states[other["robot_id"]] = mv._state(other)
            robots.append(states)
        RUNS[key] = dict(polygons=polygons, robots=robots, dwa=dwa, n=num_robots)
    return RUNS[key]


def frame_of(step: int) -> int:
    return step - 1


# ---------------------------------------------------------------- drawing

def zoom_axes(fig, center, half: float = 5.0, rect=(0.025, 0.045, 0.465, 0.83)):
    ax = fig.add_axes(rect)
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#888888")
    return ax


COLLISION_DIST = 1.1  # [m] a candidate collides when a point is closer to an obstacle cell (robot radius + 1 cell)


def draw_occupancy(ax, record: dict, alpha: float = 0.35) -> None:
    """
    The obstacles of DWA's cost map at this step (static map + this step's scan, dark) and the band around them
    where the robot's center collides (light). DWA's check_collision: distance to an obstacle + 0.1 m < 1.0 m,
    which is 1.1 m from the obstacle cells in these runs (checked on the recorded candidates)
    """
    from scipy.ndimage import distance_transform_edt

    shape = record["occupancy_shape"]
    occ = np.unpackbits(record["occupancy"])[: shape[0] * shape[1]].reshape(shape)
    band = (distance_transform_edt(occ == 0) * RES < COLLISION_DIST) & (occ == 0)
    extent = (0, shape[0] * RES, 0, shape[1] * RES)
    ax.imshow(np.ma.masked_where(~band.T, band.T.astype(float)), origin="lower", extent=extent, cmap="Greys",
              vmin=0, vmax=4, alpha=alpha, zorder=1, interpolation="nearest")
    ax.imshow(np.ma.masked_where(occ.T == 0, occ.T.astype(float)), origin="lower", extent=extent, cmap="Greys",
              vmin=0, vmax=1.4, zorder=1, interpolation="nearest")


def draw_robot(ax, state: dict, robot: int, alpha: float = 0.75, label: bool = True, colors=ROBOT_COLORS,
               ring: Optional[str] = None) -> None:
    pos, yaw = state["pos"], state["yaw"]
    ax.add_patch(Circle(pos, 1.0, fc=colors[robot], ec="black", lw=1.5, alpha=alpha, zorder=6))
    ax.plot([pos[0], pos[0] + np.cos(yaw)], [pos[1], pos[1] + np.sin(yaw)], color="black", lw=2, zorder=7)
    if label:
        ax.text(pos[0], pos[1], str(robot), ha="center", va="center", fontsize=14, color="white", fontweight="bold",
                zorder=8)
    if ring:
        ax.add_patch(Circle(pos, 1.0, fill=False, ec=ring, lw=4, zorder=7))


def candidate_kinds(record: dict) -> np.ndarray:
    """
    0: fine, 1: penalty of the shared plans (patch_dwa), 2: collision (inf)
    """
    base, cost = record["base_cost"], record["cost"]
    kinds = np.zeros(len(base), dtype=int)
    kinds[np.isfinite(base) & (cost > base + 1e-9)] = 1
    kinds[~np.isfinite(base)] = 2
    return kinds


def draw_candidates(ax, record: dict, mode: str = "kind", horizon: int = 10, best: bool = True,
                    show_unpenalized_best: bool = False) -> None:
    """
    mode "grey": all the same, "cost": colored by the cost (red = collision), "kind": fine / penalty / collision
    """
    trajs = record["trajs"][:, :horizon]
    start = np.repeat(record["pos"][np.newaxis, np.newaxis], len(trajs), axis=0)
    lines = np.concatenate((start, trajs), axis=1)
    if mode == "grey":
        colors = ["#666666"] * len(lines)
        lw = [0.9] * len(lines)
    elif mode == "cost":
        base = record["base_cost"]
        finite = np.isfinite(base)
        lo, hi = (base[finite].min(), base[finite].max()) if finite.any() else (0, 1)
        cmap = plt.get_cmap("viridis")
        colors = [cmap(0.85 * (c - lo) / max(hi - lo, 1e-9)) if np.isfinite(c) else mv.CONFLICT_COLOR for c in base]
        lw = [1.3 if np.isfinite(c) else 0.8 for c in base]
    else:
        kinds = candidate_kinds(record)
        colors = [(OK_COLOR, PENALTY_COLOR, mv.CONFLICT_COLOR)[k] for k in kinds]
        lw = [1.2, 1.2, 0.8]
        lw = [lw[k] for k in kinds]
    ax.add_collection(LineCollection(lines, colors=colors, linewidths=lw, alpha=0.85, zorder=7))
    if show_unpenalized_best:
        alt = int(np.argmin(record["base_cost"]))
        if alt != record["best"]:
            t = np.vstack((record["pos"], record["trajs"][alt][:horizon]))
            ax.plot(t[:, 0], t[:, 1], color="black", lw=3, ls=(0, (2, 1.5)), zorder=8)
    if best:
        t = np.vstack((record["pos"], record["trajs"][record["best"]][:horizon]))
        ax.plot(t[:, 0], t[:, 1], color="black", lw=6, zorder=8, solid_capstyle="round")
        ax.plot(t[:, 0], t[:, 1], color="#ffd400", lw=3, zorder=8, solid_capstyle="round")


def draw_predictions(ax, record: dict, colors=ROBOT_COLORS, near: Optional[float] = 6.0) -> None:
    """
    The predicted positions of the others at the 10 steps of the candidates (patch_dwa), with the 2.2 m zone at +1 s
    """
    for other, pts in (record.get("others") or {}).items():
        if near is not None and np.linalg.norm(pts[0] - record["pos"]) > near + 3:
            continue
        ax.plot(pts[:, 0], pts[:, 1], "o", color=colors[other], ms=4, mec="black", mew=0.4, zorder=6)
        ax.add_patch(Circle(pts[-1], shared.DWA_DIST, fill=False, ec=colors[other], lw=1.3, ls=(0, (3, 2)),
                            alpha=0.9, zorder=6))


def counter(fig, lines: List[Tuple[str, str]], y: float = 0.30) -> None:
    for i, (text, color) in enumerate(lines):
        fig.text(0.53, y - i * 0.05, text, fontsize=20, color=color, fontweight="bold", va="top")


def legend_kinds(fig, y: float = 0.12, penalty: bool = True) -> None:
    items = [("━ 고른 후보 (노랑)", "#b38f00"), ("━ 문제 없음", OK_COLOR)]
    if penalty:
        items.append(("━ 예측 위치 2.2 m 안 → penalty", PENALTY_COLOR))
    items.append(("━ 충돌 → ∞", mv.CONFLICT_COLOR))
    for i, (text, color) in enumerate(items):
        fig.text(0.53 + 0.22 * (i % 2), y + 0.04 - 0.04 * (i // 2), text, fontsize=15, color=color,
                 fontweight="bold", va="top")


# ---------------------------------------------------------------- scenes

def scene_title(path: str) -> None:
    fig = mv.new_figure()
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, color="#1f2a44", zorder=-2))
    fig.text(0.5, 0.64, "DWA는 무엇을 하나", fontsize=62, color="white", ha="center", fontweight="bold")
    fig.text(0.5, 0.52, "when2replan의 지역 계획기: 경로 추종 + 충돌 검사 (+ shared의 예측 penalty)", fontsize=29,
             color="#dfe6f3", ha="center")
    fig.text(0.5, 0.40, "실제 실행에서 DWA가 매 스텝 평가한 후보 120개를 그대로 그립니다", fontsize=22, color="#aab6cc",
             ha="center")
    fig.text(0.5, 0.30, "navigation_stack_py/local_planner/dwa_planner.py · ma_replan/shared_plans.py: patch_dwa",
             fontsize=17, color="#8a97b0", ha="center", family="monospace")
    mv.finish(fig, path)


OVERVIEW = ("merit_committed", 4, 0, 31)  # robot 0 at t = 3.1 s


def overview_record():
    v, n, robot, step = OVERVIEW
    d = run(v, n)
    return d, d["dwa"][robot][step], robot, step


def scene_overview(path: str, phase: int) -> None:
    d, rec, robot, step = overview_record()
    k = frame_of(step)
    state = d["robots"][k][robot]
    fig = mv.new_figure()
    mv.header(fig, "① DWA가 0.1초마다 하는 일", f"merit_committed · robot {robot} · t = {step * DT:.1f} s")
    ax = zoom_axes(fig, rec["pos"] + 0.45 * (rec["sub_goal"] - rec["pos"]), half=3.6)
    mv.draw_map(ax, d["polygons"])
    if phase >= 3:
        draw_occupancy(ax, rec)
    mv.draw_path(ax, state["path"], robot, lw=3, alpha=0.6, color=ROBOT_COLORS[robot])
    ax.plot(*rec["sub_goal"], marker="*", ms=24, color="#ffd400", mec="black", zorder=9)
    ax.text(rec["sub_goal"][0] + 0.35, rec["sub_goal"][1] - 0.2, "sub goal", fontsize=14, fontweight="bold", zorder=9)
    if phase >= 2:
        draw_candidates(ax, rec, mode="grey" if phase == 2 else "cost", best=phase >= 3)
    draw_robot(ax, state, robot, alpha=0.3 if phase >= 2 else 0.8)
    if phase >= 4:
        nxt = d["robots"][k + 1][robot]
        ax.plot(*nxt["pos"], "o", color="black", ms=9, zorder=10)
        ax.annotate("0.1초 뒤", xy=nxt["pos"], xytext=nxt["pos"] + np.array([-1.6, 1.2]), fontsize=15, zorder=10,
                    fontweight="bold", arrowprops=dict(arrowstyle="->", lw=2))
        p_hat = rec["trajs"][rec["best"]][8]
        ax.plot(*p_hat, marker="^", color="black", ms=14, zorder=10)
        ax.text(p_hat[0] + 0.3, p_hat[1] - 0.6, "$\\hat{p}$ (0.9초 뒤)", fontsize=14, zorder=10,
                bbox=dict(fc="white", ec="none", alpha=0.8))
    items = ["#할 일: 전역 경로를 따라가면서 부딪히지 않기",
             "  sub goal = 경로 위에서 (속도 × 3 s + 2 m) 앞의 점 (★)"]
    if phase >= 1:
        items += ["#1. 후보 속도 120개 (dynamic window)",
                  "  0.1초 안에 낼 수 있는 속도만: 전진 ±0.25 m/s, 회전 ±0.4 rad/s",
                  "  전진 5 × 옆 3 × 회전 8 = 120개"]
    if phase >= 2:
        items += ["#2. 각 후보로 1초(0.1 s × 10) 달려 보기 (시뮬레이션)"]
    if phase >= 3:
        items += ["#3. 비용을 매겨 가장 싼 후보를 고름 (노랑)",
                  "  색 = 비용 (진할수록 쌈), 빨강 = 충돌 → ∞",
                  "  옅은 회색 = 로봇 중심이 들어가면 충돌로 보는 영역",
                  "    장애물(지도 + 지금의 lidar)에서 1.1 m = 로봇 반경 1 m + 0.1"]
    if phase >= 4:
        items += ["#4. 고른 후보의 첫 0.1초만 실행하고, 다음 스텝에 처음부터 다시",
                  "  1초 계획은 매번 버리고 새로 만듦 → 시간표(약속)가 없음"]
    mv.bullets(fig, 0.53, 0.86, items, width=40, size=18.5)
    if phase == 1:
        inset = fig.add_axes((0.62, 0.08, 0.22, 0.3))
        inset.add_patch(Rectangle((-2, 0), 4, 2, fill=False, ec="#888888", lw=1.5, ls="--"))
        cmd = rec["vel_cmd"]
        inset.plot(cmd[:, 2], cmd[:, 0], "o", color=OK_COLOR, ms=5)
        inset.plot(0.0, np.linalg.norm(rec["vel"]), "x", color="black", ms=12, mew=3)
        inset.set_xlim(-2.3, 2.3)
        inset.set_ylim(-0.2, 2.3)
        inset.set_xlabel("회전 속도 [rad/s]", fontsize=12)
        inset.set_ylabel("전진 속도 [m/s]", fontsize=12)
        inset.set_title("후보 속도 (점), 지금 속도 (×), 한계 (점선)", fontsize=12)
    mv.finish(fig, path)


def cost_parts(rec: dict, path: np.ndarray, i: int) -> Tuple[float, float, np.ndarray]:
    end = rec["trajs"][i][-1]
    to_sub = float(np.linalg.norm(end - rec["sub_goal"]))
    nearest = path[int(np.argmin(np.linalg.norm(path - end, axis=1)))]
    return to_sub, float(np.linalg.norm(end - nearest)), nearest


def scene_cost(path: str) -> None:
    d, rec, robot, step = overview_record()
    k = frame_of(step)
    state = d["robots"][k][robot]
    ref = state["path"]
    base = rec["base_cost"]
    finite = np.flatnonzero(np.isfinite(base))
    order = finite[np.argsort(base[finite])]
    picks = [("A (고름)", rec["best"]), ("B", order[len(order) // 2]), ("C", order[-1])]
    fig = mv.new_figure()
    mv.header(fig, "② 비용: 1초 뒤 끝점이 sub goal과 경로에 얼마나 가까운가", f"robot {robot} · t = {step * DT:.1f} s")
    ax = zoom_axes(fig, rec["pos"] + 0.45 * (rec["sub_goal"] - rec["pos"]), half=3.6)
    mv.draw_map(ax, d["polygons"])
    mv.draw_path(ax, ref, robot, lw=3, alpha=0.6, color=ROBOT_COLORS[robot])
    ax.plot(*rec["sub_goal"], marker="*", ms=24, color="#ffd400", mec="black", zorder=9)
    draw_candidates(ax, rec, mode="cost", best=False)
    draw_robot(ax, state, robot, alpha=0.3)
    rows = []
    for name, i in picks:
        t = np.vstack((rec["pos"], rec["trajs"][i]))
        ax.plot(t[:, 0], t[:, 1], color="black", lw=4, zorder=7)
        end = t[-1]
        to_sub, to_path, nearest = cost_parts(rec, ref, i)
        ax.plot([end[0], rec["sub_goal"][0]], [end[1], rec["sub_goal"][1]], ":", color="#b38f00", lw=2.5, zorder=7)
        ax.plot([end[0], nearest[0]], [end[1], nearest[1]], "-", color=mv.CONFLICT_COLOR, lw=2.5, zorder=7)
        ax.text(end[0] - 0.15, end[1] + 0.25, name.split()[0], fontsize=16, fontweight="bold", zorder=9, ha="right",
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
        rows.append((name, to_sub, to_path, base[i]))
    items = ["#비용 = sub goal까지 거리 + 경로까지 거리 (끝점 기준)",
             "  가중치 1.0, 1.0 (+ 방향 0.0001, 거의 0) · config의 dwa_config",
             "  충돌하는 후보 = ∞ (빨강), 장애물까지 '거리' 항은 없음",
             "#shared만: + 1000 × (1 + 예측 위치 2.2 m 침범량)"]
    mv.bullets(fig, 0.53, 0.86, items, width=42, size=18.5)
    fig.text(0.53, 0.50, "실제 값 [m]", fontsize=19, fontweight="bold")
    header_row = ("후보", "sub goal까지 (···)", "경로까지 (—)", "비용")
    xs = [0.53, 0.62, 0.76, 0.88]
    for x, h in zip(xs, header_row):
        fig.text(x, 0.45, h, fontsize=16, fontweight="bold", color="#444444")
    for j, (name, a, b, c) in enumerate(rows):
        y = 0.40 - j * 0.05
        for x, cell in zip(xs, (name, f"{a:.2f}", f"{b:.2f}", f"{c:.2f}")):
            fig.text(x, y, cell, fontsize=17, fontweight="bold" if j == 0 else "normal")
    fig.text(0.53, 0.20, "가장 싼 A를 고름. 끝점만 보므로 '얼마나 빨리 앞으로 가나'가", fontsize=16)
    fig.text(0.53, 0.165, "sub goal까지 거리로 들어감 (빨리 갈수록 sub goal에 가까움)", fontsize=16)
    mv.finish(fig, path)


def pick_obstacle_step() -> int:
    d = run("merit_committed", 4)
    best, best_step = None, None
    for step in range(30, 70):
        n = int(np.isinf(d["dwa"][0][step]["base_cost"]).sum())
        if best is None or abs(n - 45) < abs(best - 45):
            best, best_step = n, step
    return best_step


def scene_horizon(path: str, phase: int) -> None:
    d = run("merit_committed", 4)
    robot, step = 0, pick_obstacle_step()
    rec = d["dwa"][robot][step]
    state = d["robots"][frame_of(step)][robot]
    fig = mv.new_figure()
    mv.header(fig, "③ 왜 1초를 내다보나", f"merit_committed · robot {robot} · t = {step * DT:.1f} s")
    for j, (horizon, rect, title) in enumerate(((1, (0.02, 0.2, 0.3, 0.64), "0.1초만 보면"),
                                                 (10, (0.34, 0.2, 0.3, 0.64), "1초 보면 (실제)"))):
        if j == 1 and phase < 1:
            continue
        ax = zoom_axes(fig, rec["pos"] + np.array([1.5, 1.5]), half=3.8, rect=rect)
        mv.draw_map(ax, d["polygons"])
        draw_occupancy(ax, rec)
        mv.draw_path(ax, state["path"], robot, lw=3, alpha=0.5, color=ROBOT_COLORS[robot])
        ax.plot(*rec["sub_goal"], marker="*", ms=20, color="#ffd400", mec="black", zorder=9)
        draw_candidates(ax, rec, mode="cost" if horizon == 10 else "grey", horizon=horizon, best=horizon == 10)
        draw_robot(ax, state, robot, alpha=0.45)
        ax.set_title(title, fontsize=21, fontweight="bold")
    n_inf = int(np.isinf(rec["base_cost"]).sum())
    spread = np.ptp(rec["trajs"][:, 0], axis=0).max()
    fig.text(0.17, 0.14, f"120개 끝점이 {spread:.2f} m 안에 모임", ha="center", fontsize=17)
    fig.text(0.17, 0.10, "→ 어느 쪽이 기둥으로 가는지, 앞으로 가는지 구별 못 함", ha="center", fontsize=15)
    if phase >= 1:
        fig.text(0.49, 0.14, f"충돌 후보 {n_inf}/120 (빨강)을 미리 걸러냄", ha="center", fontsize=17,
                 color=mv.CONFLICT_COLOR, fontweight="bold")
        fig.text(0.49, 0.10, "끝점이 퍼져서 sub goal 쪽 후보를 고를 수 있음", ha="center", fontsize=15)
    items = ["#내다보는 시간 = 0.1 s × 10 = 1 s (PREDICTION_STEP)",
             "  속도를 바꿔도 0.1초 동안은 거의 같은 곳 → 비교가 안 됨",
             "  각 후보 = 0.1초 안에 낼 수 있는 속도를 1초 동안 유지",
             "  너무 길면: 한 속도를 계속 유지한다는 가정이 틀어짐"]
    if phase >= 1:
        items += ["#이 1초 예측을 쓰는 곳 3곳",
                  "  ① DWA 자신: 비용과 충돌 검사 (위)",
                  "  ② committed start: 고른 후보의 9번째 점 = $\\hat{p}$",
                  "  ③ shared: 10개 점을 다른 로봇 예측 위치와 같은 시각끼리 비교",
                  "  (전역 계획 지연 1초와 길이가 같은 것은 우연, 둘 다 10 스텝)"]
    mv.bullets(fig, 0.665, 0.86, items, width=30, size=17)
    mv.finish(fig, path)


COLLISION_STEPS = list(range(62, 82))


def scene_collision(path: str, step: int) -> None:
    d = run("merit_committed", 4)
    robot, other = 1, 3
    rec = d["dwa"][robot].get(step) or d["dwa"][robot][max(d["dwa"][robot])]  # no DWA step after the collision
    k = frame_of(step)
    states = d["robots"][min(k, len(d["robots"]) - 1)]
    fig = mv.new_figure()
    n_inf = int(np.isinf(rec["base_cost"]).sum())
    collided = states[robot]["collision"]
    mv.header(fig, "④ committed: DWA는 '지금 보이는' 장애물만 피한다",
              f"merit_committed · robot {robot} · t = {step * DT:.1f} s")
    ax = zoom_axes(fig, np.array([13.0, 12.0]), half=5.5)
    mv.draw_map(ax, d["polygons"])
    draw_occupancy(ax, rec, alpha=0.4)
    mv.draw_path(ax, states[robot]["path"], robot, lw=2.5, alpha=0.5, color=ROBOT_COLORS[robot])
    draw_candidates(ax, rec, mode="kind")
    for r in range(4):
        draw_robot(ax, states[r], r, alpha=0.45 if r != robot else 0.6,
                   ring=mv.CONFLICT_COLOR if states[r]["collision"] else None)
    ax.text(*(states[other]["pos"] + np.array([0.0, -1.5])), f"robot {other}", ha="center", fontsize=14,
            color=ROBOT_COLORS[other], fontweight="bold", zorder=9, bbox=dict(fc="white", ec="none", alpha=0.7))
    items = ["#다른 로봇 = lidar에 찍힌 '지금 위치'의 장애물 (검은 점들)",
             "  DWA는 그것이 1초 동안 그 자리에 있다고 보고 검사",
             "  상대도 마주 오면 실제로는 더 빨리 가까워짐"]
    if n_inf == 120 or collided:
        items += ["!후보 120개 모두 1초 안에 충돌 → 비용이 전부 ∞",
                  "  가장 느린 후보도 (지금 속도 − 0.25) m/s로 1초를 달림",
                  "  → 2 m/s면 1초에 1.7 m, '멈추는' 후보가 없음",
                  "  argmin은 첫 후보(index 0) = 가장 느린 전진 + 가장 오른쪽 회전",
                  "  → 0.1초마다 0.25 m/s씩 감속만 하다가 부딪힘",
                  "  t = 7.8 s부터는 지금 위치가 이미 충돌 영역 안"]
    else:
        items += ["#충돌 후보(빨강)를 빼고 sub goal에 가까운 후보를 고름",
                  "  거리를 두려는 비용은 없어서 장애물 바로 옆도 괜찮음"]
    if collided:
        items += ["!robot 1과 3 충돌 (중심 거리 1.51 m)"]
    mv.bullets(fig, 0.53, 0.86, items, width=40, size=18.5)
    counter(fig, [(f"충돌 후보 {n_inf} / 120", mv.CONFLICT_COLOR if n_inf == 120 else "#222222"),
                  (f"속도 {np.linalg.norm(rec['vel']):.2f} m/s", "#222222")], y=0.26)
    legend_kinds(fig, penalty=False)
    mv.finish(fig, path)


def scene_unused(path: str) -> None:
    """
    4 robots merit_shared: how close any candidate came to a predicted position of another robot
    """
    d = run("merit_shared", 4)
    fig = mv.new_figure()
    mv.header(fig, "⑤ 4대 shared: DWA penalty는 한 번도 쓰이지 않았다", "merit_shared · 4대 · seed 0")
    ax = fig.add_axes((0.06, 0.12, 0.42, 0.7))
    overall = np.inf
    for r in range(4):
        steps = sorted(d["dwa"][r])
        dist = []
        for s in steps:
            rec = d["dwa"][r][s]
            others = rec.get("others") or {}
            m = min((np.min(np.linalg.norm(rec["trajs"] - p[np.newaxis], axis=-1)) for p in others.values()),
                    default=np.nan)
            dist.append(m)
        overall = np.nanmin([overall] + dist)
        ax.plot(np.array(steps) * DT, dist, color=mv.COLORS[r], lw=2, label=f"robot {r}")
    ax.axhline(shared.DWA_DIST, color=PENALTY_COLOR, lw=3, ls="--")
    ax.text(1, shared.DWA_DIST - 0.6, "2.2 m: 이보다 가까우면 penalty", color=PENALTY_COLOR, fontsize=15,
            fontweight="bold")
    ax.set_ylim(0, 16)
    ax.set_xlabel("시간 [s]", fontsize=15)
    ax.set_ylabel("후보 120개 중 다른 로봇 예측 위치에\n가장 가까이 간 거리 [m]", fontsize=14)
    ax.legend(fontsize=13)
    ax.grid(alpha=0.3)
    items = ["#매 스텝, 후보 궤적과 다른 로봇 예측 위치의 최소 거리",
             f"  전체 실행에서 가장 가까운 값: {overall:.2f} m > 2.2 m",
             "  → penalty가 붙은 후보 0개, DWA의 선택은 when2replan 그대로",
             "#이 실행에서 충돌을 막은 것은 Dijkstra(빨간 원)",
             "  경로부터 중앙을 나눠 지나가서 로봇끼리 3.9 m 이상 떨어짐",
             "!설명 영상(committed vs shared)의 'DWA가 2.2 m 이상 떨어지는 속도를 고름'은 이 실행에는 해당하지 않습니다",
             "#penalty가 실제로 작동하는 것은 로봇이 많을 때 → 8대"]
    mv.bullets(fig, 0.53, 0.86, items, width=40, size=18.5)
    mv.finish(fig, path)


PENALTY = ("merit_measured", 8, 1, list(range(106, 123)))


def scene_penalty(path: str, step: int) -> None:
    v, n, robot, _ = PENALTY
    d = run(v, n)
    rec = d["dwa"][robot][step]
    states = d["robots"][frame_of(step)]
    kinds = candidate_kinds(rec)
    alt = int(np.argmin(rec["base_cost"]))
    fig = mv.new_figure()
    mv.header(fig, "⑥ shared의 DWA: 다른 로봇의 '예측 위치'에도 penalty", f"merit_measured · 8대 · robot {robot} · "
              f"t = {step * DT:.1f} s")
    ax = zoom_axes(fig, rec["pos"] + np.array([0.0, 0.0]), half=5.0)
    mv.draw_map(ax, d["polygons"])
    draw_occupancy(ax, rec, alpha=0.3)
    mv.draw_path(ax, states[robot]["path"], robot, lw=2.5, alpha=0.5, color=ROBOT_COLORS[robot])
    draw_candidates(ax, rec, mode="kind", show_unpenalized_best=True)
    for r in range(n):
        if np.linalg.norm(states[r]["pos"] - rec["pos"]) < 9:
            draw_robot(ax, states[r], r, alpha=0.4 if r != robot else 0.6)
    draw_predictions(ax, rec)
    items = ["#patch_dwa: 후보의 10개 점을 같은 시각의 예측 위치와 비교",
             "  점 = 다른 로봇의 0.1 … 1.0초 뒤 예측 위치",
             "  점선 원 = 1초 뒤 예측 위치에서 2.2 m",
             "  한 점이라도 2.2 m 안 → 비용 + 1000 × (1 + 침범량)",
             "  ∞가 아니라 큰 값 → 모두 penalty면 덜 침범하는 후보",
             "#점선(검정) = penalty가 없었다면 고를 후보",
             "  노랑 = 실제로 고른 후보 (예측 위치를 비켜 감)"]
    mv.bullets(fig, 0.53, 0.86, items, width=40, size=18.5)
    counter(fig, [(f"penalty 후보 {int((kinds == 1).sum())} / 120", PENALTY_COLOR),
                  (f"충돌 후보 {int((kinds == 2).sum())} / 120", mv.CONFLICT_COLOR),
                  ("선택이 바뀜" if alt != rec["best"] else "선택 그대로", "#222222")], y=0.31)
    legend_kinds(fig)
    mv.finish(fig, path)


DEADLOCK = ("merit_shared", 8, 0, 450)


def scene_deadlock(path: str, phase: int) -> None:
    v, n, robot, step = DEADLOCK
    d = run(v, n)
    rec = d["dwa"][robot][step]
    states = d["robots"][frame_of(step)]
    fig = mv.new_figure()
    mv.header(fig, "⑦ 부작용: 8대 shared에서 3대가 서로 막혀 멈춤", f"merit_shared · 8대 · t = {step * DT:.1f} s")
    ax = zoom_axes(fig, np.array([22.8, 12.5]), half=4.2, rect=(0.025, 0.045, 0.465, 0.83))
    mv.draw_map(ax, d["polygons"])
    draw_occupancy(ax, rec, alpha=0.3)
    draw_candidates(ax, rec, mode="kind")
    for r in (0, 3, 6):
        draw_robot(ax, states[r], r, alpha=0.55)
    for r in (3, 6):
        pts = rec["others"][r]
        ax.plot(pts[:, 0], pts[:, 1], "o", color=ROBOT_COLORS[r], ms=5, mec="black", mew=0.4, zorder=7)
        ax.annotate("", xy=pts[-1], xytext=states[r]["pos"],
                    arrowprops=dict(arrowstyle="-|>", lw=2.5, color=ROBOT_COLORS[r], mutation_scale=20), zorder=8)
        ax.add_patch(Circle(pts[-1], shared.DWA_DIST, fill=False, ec=ROBOT_COLORS[r], lw=1.3, ls=(0, (3, 2)),
                            zorder=6))
    kinds = candidate_kinds(rec)
    items = ["#robot 0은 t ≈ 17 s, robot 3, 6은 t ≈ 36 s부터 50 s까지 멈춤",
             "  이 3대가 이 실행의 timeout 3대 (나머지 5대는 도착)",
             "#원인 (robot 0의 시점)",
             "  robot 3, 6은 멈춰 있는데 (속도 0)",
             "  예측은 '1.6 m/s로 경로를 따라 움직인다' (화살표 = 1초 뒤)",
             "  → 움직이는 후보 대부분이 그 예측 위치 2.2 m 안 → penalty",
             "  → 나머지는 벽·로봇에 충돌 → 가장 덜 침범하는 '제자리'를 고름",
             "  세 로봇이 서로에게 똑같이 → 아무도 안 움직임"]
    if phase >= 1:
        items += ["#measured(지난 1초의 실제 속도로 예측): 멈춘 로봇은 제자리로 예측",
                  "  → 같은 8대, seed 0에서 8/8 도착"]
    mv.bullets(fig, 0.53, 0.86, items, width=42, size=18)
    counter(fig, [(f"robot 0의 후보: penalty {int((kinds == 1).sum())}, 충돌 {int((kinds == 2).sum())}, "
                   f"나머지 {int((kinds == 0).sum())}", "#222222")], y=0.24)
    inset = fig.add_axes((0.56, 0.06, 0.4, 0.13))
    for r in (0, 3, 6):
        steps = sorted(d["dwa"][r])
        inset.plot(np.array(steps) * DT, [np.linalg.norm(d["dwa"][r][s]["vel"]) for s in steps],
                   color=ROBOT_COLORS[r], lw=1.8, label=f"robot {r}")
    inset.axvline(step * DT, color="black", lw=1, ls=":")
    inset.set_ylabel("속도 [m/s]", fontsize=11)
    inset.set_xlabel("시간 [s]", fontsize=11)
    inset.legend(fontsize=9, ncol=3, loc="upper right")
    inset.tick_params(labelsize=9)
    mv.finish(fig, path)


def scene_summary(path: str) -> None:
    fig = mv.new_figure()
    mv.header(fig, "⑧ 정리: DWA의 역할")
    rows = [("", "committed (= when2replan)", "shared"),
            ("경로 추종", "항상: sub goal · 경로까지 거리", "같음"),
            ("충돌 검사", "항상: 지도 + 지금의 lidar, 충돌 → ∞", "같음"),
            ("다른 로봇", "lidar에 보이는 지금 위치 (멈춰 있다고 봄)", "+ 공유 경로로 예측한 0.1–1초 뒤 위치"),
            ("예측 위치 2.2 m 안", "–", "+1000 × (1 + 침범량), 피할 수 없으면 덜 침범"),
            ("거리 두기 비용", "없음 (부딪히지만 않으면 됨)", "예측 위치에 대해서만")]
    xs = [0.05, 0.25, 0.62]
    for i, row in enumerate(rows):
        y = 0.84 - i * 0.075
        for x, cell in zip(xs, row):
            fig.text(x, y, cell, fontsize=19, va="top", fontweight="bold" if i == 0 or x == xs[0] else "normal")
    items = ["#DWA는 매 0.1초 1초 앞을 시뮬레이션해서 추종과 충돌 방지를 함께 함 (시간표 없음)",
             "#이번 실행들에서",
             "  4대 committed: 서로 보였을 때는 후보 120개가 모두 충돌 → 감속만 하다가 충돌",
             "  4대 shared: penalty 0번, Dijkstra가 이미 떨어뜨려 놓음",
             "  8대 measured: penalty가 선택을 바꿔 예측 위치를 비켜 감",
             "  8대 shared: 멈춘 로봇을 움직인다고 예측 → 3대가 서로 막혀 timeout"]
    mv.bullets(fig, 0.05, 0.36, items, width=90, size=19, line=0.044, gap=0.008)
    mv.finish(fig, path)


# ---------------------------------------------------------------- timeline

def build_plan() -> List[Tuple[tuple, float]]:
    plan: List[Tuple[tuple, float]] = [(("title",), 4.0)]
    for phase, sec in ((0, 5.0), (1, 8.0), (2, 4.0), (3, 8.0), (4, 9.0)):
        plan.append((("overview", phase), sec))
    plan.append((("cost",), 12.0))
    plan.append((("horizon", 0), 7.0))
    plan.append((("horizon", 1), 13.0))
    for s in COLLISION_STEPS:
        plan.append((("collision", s), 0.35))
        if s == 70:
            plan.append((("collision", s), 5.0))
        if s == 77:
            plan.append((("collision", s), 9.0))
    plan.append((("collision", 82), 6.0))
    plan.append((("unused",), 12.0))
    steps = PENALTY[3]
    for s in steps:
        plan.append((("penalty", s), 0.4))
        if s == 111:
            plan.append((("penalty", s), 10.0))
    plan.append((("deadlock", 0), 12.0))
    plan.append((("deadlock", 1), 6.0))
    plan.append((("summary",), 14.0))
    return plan


def render(job) -> str:
    scene, path = job
    kind = scene[0]
    if kind == "title":
        scene_title(path)
    elif kind == "overview":
        scene_overview(path, scene[1])
    elif kind == "cost":
        scene_cost(path)
    elif kind == "horizon":
        scene_horizon(path, scene[1])
    elif kind == "collision":
        scene_collision(path, scene[1])
    elif kind == "unused":
        scene_unused(path)
    elif kind == "penalty":
        scene_penalty(path, scene[1])
    elif kind == "deadlock":
        scene_deadlock(path, scene[1])
    elif kind == "summary":
        scene_summary(path)
    return path


def init_worker() -> None:
    mv.init_worker()
    for key in (("merit_committed", 4), ("merit_shared", 4), (PENALTY[0], PENALTY[1]), (DEADLOCK[0], DEADLOCK[1])):
        run(*key)


def main() -> None:
    from experiments.explanation import record_dwa
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(mv.OUT_DIR / "dwa_explained.mp4"))
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--stills", action="store_true", help="also save one png per scene in video/explanation/stills_dwa")
    args = parser.parse_args()
    needed = {(v, n) for v, n in (("merit_committed", 4), ("merit_shared", 4), (PENALTY[0], 8), (DEADLOCK[0], 8))}
    for v, n in sorted(needed):
        if not cache_path(v, 0, n).exists():
            sys.argv = ["record_dwa", "--robots", str(n), "--variants", v]
            record_dwa.main()
    if not all((mv.CACHE_DIR / f"{v}_seed0.pkl").exists() for v in mv.VARIANTS):
        from experiments.explanation import record

        record.main()
    plan = build_plan()
    mr.make(plan, args.out, args.workers, mv.OUT_DIR / "stills_dwa" if args.stills else None,
            render_fn=render, init_fn=init_worker)


if __name__ == "__main__":
    main()
