"""
3D (x, y, t) figures of a run with --planner spacetime (experiments/token_replan.py, ma_replan/spacetime.py)

- overview: the robots' trajectories in (x, y, t), the pillars on the floor. A wait is a vertical piece, the planned
  waits are thick bars
- one figure per chosen plan: the obstacles the search saw (the red discs of each 1 s bin, as voxels of 0.5 m),
  the other robots' predicted centers, and the planned path with its waits

Run from ma_replan_devel:
python3 -m experiments.explanation.plot_spacetime outputs/token_replan/4robot_plannerspacetime --plans 0:7.9 2:4.9 0:16.9
"""

from __future__ import annotations

import argparse
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ma_replan import shared_plans as shared  # noqa: E402
from ma_replan import spacetime  # noqa: E402
from ma_replan.paths import REPO_DIR, SIXTEEN_PILLAR_MAP  # noqa: E402

ROBOT_COLORS = ["#2c962c", "#8c564b", "#e377c2", "#17becf", "#28288c", "#00806e", "#6e6e6e", "#8c1450"]
VOXEL = 0.5  # [m]
DISC = shared.DISC_RADIUS + shared.ROBOT_RADIUS + 0.1  # red disc as the search sees it (inflation 0.1)


def merged_waits(plan):
    """
    Consecutive waits in one cell (one per 1 s bin) as one: [(n, t_arr, t_dep)] from t0
    """
    out = []
    for n, t_arr, t_dep in plan["waits"]:
        if out and np.array_equal(plan["cells"][out[-1][0]], plan["cells"][n]) and abs(out[-1][2] - t_arr) < 1e-6:
            out[-1] = (n, out[-1][1], t_dep)
        else:
            out.append((n, t_arr, t_dep))
    return out


def pillars():
    from navigation_stack_py.utils import MapHandler

    m = MapHandler()
    m.load_map_from_file(str(REPO_DIR / SIXTEEN_PILLAR_MAP))
    occ = m.get_map_as_np("occupancy") > 0.5
    res = m.get_resolution()
    return occ, res


def draw_floor(ax, occ, res, z=0.0):
    n = occ.shape[0]
    xs = (np.arange(n) + 0.5) * res
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    ax.contourf(X, Y, occ.astype(float), levels=[0.5, 1.5], zdir="z", offset=z, colors=["#7a7a7a"], alpha=0.8)


def setup(ax, zmax, title):
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 25)
    ax.set_zlim(0, zmax)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("t [s]")
    ax.set_title(title, loc="left", fontsize=11)
    ax.view_init(elev=24, azim=-58)


def overview(data, occ, res, save_path):
    dt = data["dt"]
    tmax = max(len(p) for p in data["positions"]) * dt
    fig = plt.figure(figsize=(13, 6.2))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    top = fig.add_subplot(1, 2, 2)
    draw_floor(ax, occ, res)
    n = occ.shape[0]
    top.imshow(occ.T, origin="lower", extent=(0, n * res, 0, n * res), cmap="Greys", alpha=0.6)
    for r, pos in enumerate(data["positions"]):
        pos = np.asarray(pos)
        t = np.arange(len(pos)) * dt
        color = ROBOT_COLORS[r]
        ax.plot(pos[:, 0], pos[:, 1], t, color=color, lw=2, label=f"robot {r} ({data['outcomes'][r]}, {t[-1]:.1f} s)")
        sc = top.scatter(pos[:, 0], pos[:, 1], c=t, cmap="viridis", s=4, vmin=0, vmax=tmax)
        top.plot(pos[0, 0], pos[0, 1], "o", color=color, ms=8)
        top.plot(*data["goals"][r], "*", color=color, ms=12)
        for plan in data["adopted"][r]:
            for w in plan["env_waits"]:
                k0, k1 = int(round(w["arrive"] / dt)), int(round(w["depart"] / dt))
                if k0 < len(pos):
                    k1 = min(k1, len(pos) - 1)
                    ax.plot(pos[k0:k1 + 1, 0], pos[k0:k1 + 1, 1], t[k0:k1 + 1], color=color, lw=6, alpha=0.45)
    setup(ax, tmax, "trajectories in (x, y, t): a wait is a vertical piece (planned waits thick)")
    ax.legend(loc="upper left", fontsize=8)
    top.set_aspect("equal")
    top.set_xlim(0, 25)
    top.set_ylim(0, 25)
    top.set_title("seen from above, colored by time", loc="left", fontsize=11)
    fig.colorbar(sc, ax=top, label="t [s]", shrink=0.8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=110)
    plt.close(fig)


def plan_figure(data, robot, post_time, occ, res, save_path):
    dt = data["dt"]
    plans = data["adopted"][robot]
    plan = min(plans, key=lambda p: abs(p["post_step"] * dt - post_time))
    t0 = plan["t0"]
    t_end = t0 + plan["times"][-1]
    num_bins = len(plan["discs"])
    edges = np.arange(0, 25 + 1e-9, VOXEL)
    centers = edges[:-1] + VOXEL / 2
    X, Y = np.meshgrid(centers, centers, indexing="ij")
    filled = np.zeros((len(centers), len(centers), num_bins), dtype=bool)
    owner = np.full(filled.shape, -1)
    tracks = {}
    for b, discs in enumerate(plan["discs"]):
        for other, t, c in discs:
            near = (X - c[0]) ** 2 + (Y - c[1]) ** 2 <= DISC ** 2
            filled[:, :, b] |= near
            owner[:, :, b][near] = other
            tracks.setdefault(other, {})[round(t, 3)] = c
    fig = plt.figure(figsize=(13, 6.4))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    zedges = t0 + np.arange(num_bins + 1) * spacetime.BIN
    VX, VY, VZ = np.meshgrid(edges, edges, zedges, indexing="ij")
    colors = np.empty(filled.shape, dtype=object)
    for other in np.unique(owner[owner >= 0]):
        colors[owner == other] = matplotlib.colors.to_hex(ROBOT_COLORS[other]) + "55"
    colors[filled & (owner < 0)] = "#d6275555"
    ax.voxels(VX, VY, VZ, filled, facecolors=colors, edgecolor="#d6275522", linewidth=0.2)
    draw_floor(ax, occ, res, z=t0)
    for other, pts in tracks.items():
        ts = np.array(sorted(pts))
        cs = np.array([pts[t] for t in ts])
        ax.plot(cs[:, 0], cs[:, 1], ts, color=ROBOT_COLORS[other], lw=1.5, ls="--")
    path, times = plan["path"], t0 + plan["times"]
    ax.plot(path[:, 0], path[:, 1], times, color=ROBOT_COLORS[robot], lw=3, label=f"robot {robot}'s plan")
    for n, t_arr, t_dep in merged_waits(plan):
        ax.plot([path[n, 0]] * 2, [path[n, 1]] * 2, [t0 + t_arr, t0 + t_dep], color="black", lw=5)
    ax.scatter(*plan["start"], t0, color=ROBOT_COLORS[robot], s=40)
    ax.scatter(*plan["goal"], t_end, marker="*", color=ROBOT_COLORS[robot], s=120)
    waits = sum(t_dep - t_arr for _, t_arr, t_dep in plan["waits"])
    setup(ax, max(t_end, t0 + num_bins) + 1, f"robot {robot}, plan at {post_time:.1f} s: red discs of each 1 s bin "
                                             f"(colored by robot), the plan in (x, y, t)")
    ax.set_zlim(t0, max(t_end, t0 + num_bins) + 1)
    # seen from above: the plan and the discs at the time of the wait (or of the first bin)
    top = fig.add_subplot(1, 2, 2)
    n_cells = occ.shape[0]
    top.imshow(occ.T, origin="lower", extent=(0, n_cells * res, 0, n_cells * res), cmap="Greys", alpha=0.6)
    sc = top.scatter(path[:, 0], path[:, 1], c=times, cmap="viridis", s=6)
    for other, pts in tracks.items():
        ts = np.array(sorted(pts))
        cs = np.array([pts[t] for t in ts])
        top.plot(cs[:, 0], cs[:, 1], color=ROBOT_COLORS[other], ls="--", lw=1.2, label=f"robot {other} predicted")
    for n, t_arr, t_dep in merged_waits(plan):
        top.plot(*path[n], "s", color="black", ms=8)
        top.annotate(f"wait {t0 + t_arr:.1f}-{t0 + t_dep:.1f} s", path[n], xytext=(6, 6), textcoords="offset points",
                     fontsize=9)
    for other, pos in plan["others_now"].items():
        top.add_patch(plt.Circle(pos, 1.0, color=ROBOT_COLORS[other], alpha=0.6))
    top.add_patch(plt.Circle(plan["start"], 1.0, color=ROBOT_COLORS[robot], alpha=0.8))
    top.set_aspect("equal")
    top.set_xlim(0, 25)
    top.set_ylim(0, 25)
    top.legend(loc="lower right", fontsize=8)
    top.set_title(f"from above: planned arrival {t_end:.1f} s, waits {waits:.1f} s, "
                  f"{plan['expansions']} expansions, {plan['seconds'] * 1000:.0f} ms", loc="left", fontsize=10)
    fig.colorbar(sc, ax=top, label="planned t [s]", shrink=0.8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", help="outputs/token_replan/<N>robot_plannerspacetime")
    parser.add_argument("--variant", default="merit_shared")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plans", nargs="*", default=[], help="robot:time of the plans to draw, e.g. 0:7.9")
    args = parser.parse_args()
    with open(os.path.join(args.run_dir, "spacetime", f"{args.variant}_seed{args.seed}_plans.pkl"), "rb") as f:
        data = pickle.load(f)
    occ, res = pillars()
    out = os.path.join(args.run_dir, "spacetime")
    path = os.path.join(out, f"{args.variant}_seed{args.seed}_overview.png")
    overview(data, occ, res, path)
    print(f"Saved {path}")
    for item in args.plans:
        robot, t = item.split(":")
        path = os.path.join(out, f"{args.variant}_seed{args.seed}_robot{robot}_plan{float(t):.1f}s.png")
        plan_figure(data, int(robot), float(t), occ, res, path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
