"""
Random start/goal scenarios on the sixteen pillar map for 4, 6 and 8 robots, 20 sets each:
config/scenario/sixteen_pillar/multi_robot_random_t<T>/n<N>/set<KK>/robot<i>.yaml (the format of
multi_robot/robot<i>.yaml), T the minimum travel [m]
and an index.yaml per robot count with all positions.

In the fixed scenarios (multi_robot/) a seed only changes the tie-breaking of Dijkstra and the random numbers of the
token, so with ST-A* some methods give the same run for every seed. Here every set is a different situation.

Each set is drawn with its own generator (SEED + 1000 N + K), so a set does not change when another is added:
- start and goal in [MIN_XY, MAX_XY]^2 (the range of the fixed scenarios), at least PILLAR_CLEARANCE from a pillar
  (robot radius 1.0 + inflation 0.1 + 0.4)
- every two points of different robots (start-start, goal-goal, start-goal) at least SEPARATION apart, so no robot
  starts in another one's way at its goal and no two goals overlap
- the start and goal of a robot at least --min_travel apart (straight line, 15 or 20 m)
- yaw: facing the goal
- reachable: start and goal in the same connected free region of the map inflated by the robot (checked on the grid)

    python -m experiments.make_random_scenarios --min_travel 15 [--preview out.png]
    python -m experiments.make_random_scenarios --min_travel 20
"""
import argparse
import os

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

from ma_replan.paths import DEVEL_DIR, REPO_DIR, SIXTEEN_PILLAR_MAP

ROBOT_COUNTS = (4, 6, 8)
NUM_SETS = 20
SEED = 2026
MIN_XY, MAX_XY = 1.0, 24.0  # [m]
PILLAR_CLEARANCE = 1.5  # [m] from the robot center to the nearest occupied cell
SEPARATION = 3.0  # [m]
INFLATED = 1.1  # [m] robot radius + inflation, for the reachability check
MAX_TRIES = 10_000
OUT_DIR = "config/scenario/sixteen_pillar/multi_robot_random_t{:g}"  # .format(min_travel)


def load_map():
    with open(REPO_DIR / SIXTEEN_PILLAR_MAP) as f:
        meta = yaml.safe_load(f)
    image = np.array(Image.open(REPO_DIR / os.path.dirname(SIXTEEN_PILLAR_MAP) / meta["image"]))
    occupied = image < 128
    res = float(meta["resolution"])
    dist = ndimage.distance_transform_edt(~occupied) * res  # [m] to the nearest occupied cell
    regions, _ = ndimage.label(dist >= INFLATED)
    return dist, regions, res, image.shape[0]


def cell(p, res, height):
    """map (x, y) [m] -> (row, col) of the image, whose row 0 is the top (max y)"""
    return height - 1 - int(p[1] / res), int(p[0] / res)


def draw_set(rng, n, min_travel, dist, regions, res, height):
    for _ in range(MAX_TRIES):
        points = []  # (start, goal) per robot
        ok = True
        for _ in range(n):
            for _ in range(MAX_TRIES):
                s, g = rng.uniform(MIN_XY, MAX_XY, 2), rng.uniform(MIN_XY, MAX_XY, 2)
                cs, cg = cell(s, res, height), cell(g, res, height)
                if min(dist[cs], dist[cg]) < PILLAR_CLEARANCE or np.linalg.norm(g - s) < min_travel:
                    continue
                if regions[cs] == 0 or regions[cs] != regions[cg]:
                    continue
                others = [q for pair in points for q in pair]
                if all(np.linalg.norm(p - q) >= SEPARATION for p in (s, g) for q in others):
                    points.append((s, g))
                    break
            else:
                ok = False
                break
        if ok:
            return points
    raise RuntimeError(f"no set of {n} robots after {MAX_TRIES} tries")


def scenario(n, k, i, s, g) -> dict:
    yaw = float(np.arctan2(g[1] - s[1], g[0] - s[0]))
    pose = lambda p: dict(x=round(float(p[0]), 2), y=round(float(p[1]), 2), yaw=round(yaw, 3))
    return dict(
        name=f"sixteen_pillar_multi_robot_random_n{n}_set{k:02d}_{i}",
        known_static_map="maps/sixteen_pillar",
        random_map_mode=True,
        min_path_length_ratio=0.0,
        start_pose_type="specified",
        start_pose=pose(s),
        goal_pose_type="specified",
        goal_pose=pose(g),
        moving_obstacles=dict(type="all", candidates=[]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min_travel", type=float, required=True, help="[m] start to goal, straight line")
    parser.add_argument("--preview", help="png with all sets")
    args = parser.parse_args()
    dist, regions, res, height = load_map()
    out_dir = DEVEL_DIR / OUT_DIR.format(args.min_travel)
    sets = {}
    for n in ROBOT_COUNTS:
        index = {}
        for k in range(NUM_SETS):
            rng = np.random.default_rng(SEED + 1000 * n + k)
            points = draw_set(rng, n, args.min_travel, dist, regions, res, height)
            sets[n, k] = points
            folder = out_dir / f"n{n}" / f"set{k:02d}"
            os.makedirs(folder, exist_ok=True)
            entries = []
            for i, (s, g) in enumerate(points):
                sc = scenario(n, k, i, s, g)
                with open(folder / f"robot{i}.yaml", "w") as f:
                    f.write(f"# random start/goal set {k} of {n} robots, robot {i} (experiments/make_random_scenarios.py, "
                            f"min travel {args.min_travel:g} m, seed {SEED + 1000 * n + k})\n")
                    yaml.safe_dump(sc, f, sort_keys=False)
                entries.append(dict(robot=i, start=[sc["start_pose"]["x"], sc["start_pose"]["y"]],
                                    goal=[sc["goal_pose"]["x"], sc["goal_pose"]["y"]],
                                    travel=round(float(np.linalg.norm(g - s)), 2)))
            index[f"set{k:02d}"] = entries
        with open(out_dir / f"n{n}" / "index.yaml", "w") as f:
            f.write(f"# {n} robots, {NUM_SETS} random start/goal sets, min travel {args.min_travel:g} m "
                    f"(experiments/make_random_scenarios.py)\n")
            yaml.safe_dump(index, f, sort_keys=False, default_flow_style=None)
        travel = [np.linalg.norm(g - s) for k in range(NUM_SETS) for s, g in sets[n, k]]
        print(f"n{n}: {NUM_SETS} sets, travel {min(travel):.1f}-{max(travel):.1f} m (mean {np.mean(travel):.1f})")
    if args.preview:
        preview(sets, dist, args.preview)


def preview(sets, dist, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(ROBOT_COUNTS) * 2, 10, figsize=(30, 3.2 * len(ROBOT_COUNTS) * 2))
    extent = (0, dist.shape[1] * 0.1, 0, dist.shape[0] * 0.1)
    for r, n in enumerate(ROBOT_COUNTS):
        for k in range(NUM_SETS):
            ax = axes[2 * r + k // 10, k % 10]
            ax.imshow(dist == 0, cmap="Greys", extent=extent, origin="upper")
            for i, (s, g) in enumerate(sets[n, k]):
                c = plt.cm.tab10(i)
                ax.annotate("", g, s, arrowprops=dict(arrowstyle="->", color=c, lw=1.2))
                ax.add_patch(plt.Circle(s, 1.0, color=c, fill=False, lw=1))
                ax.plot(*g, "x", color=c, ms=6)
            ax.set_title(f"{n} robots, set{k:02d}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=60)


if __name__ == "__main__":
    main()
