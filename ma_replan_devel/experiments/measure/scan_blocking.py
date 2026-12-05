"""
How often the other robots in the lidar scan change the space-time plans (--planner spacetime).

The planners plan on the static map merged with the scan of the request (static_map_with_scan), inflated by
robot_radius + inflation_radius. A robot the lidar sees is then blocked at every time of the space-time search, on top
of the predicted discs of its bins (ma_replan/spacetime.py). For every search of a run (the bids and the adopted
plans) this records:
- S: the cells blocked only by the scan of other robots (blocked on the inflated map with the scan, free on the
  inflated static map), and how many of them the discs leave free at bin 0, at bin 2, and at every bin
- a second search with the same start, goal, t0, speed and discs on the inflated static map (no robots of the scan):
  whether it finds a plan, its arrival time, its waits, and whether it goes through S
The second search changes nothing of the run (its stats and the numpy global random state are put back), and the
results YAML is compared with the stored one of the same setting, line by line except the search times.

Run from ma_replan_devel:
python3 -m experiments.measure.scan_blocking run <name> <robots> <seed> <reference results dir> [token_replan options]
python3 -m experiments.measure.scan_blocking summary
e.g. python3 -m experiments.measure.scan_blocking run st_speed_length 4 0 outputs/token_replan/st_sweep5/st_speed_length
Outputs: outputs/token_replan/scan_blocking/<name>_<robots>robot/seed<seed>.json
"""
from __future__ import annotations

import copy
import glob
import json
import os
import sys
import tempfile

import numpy as np

from ma_replan.paths import OUTPUT_DIR

OUT_DIR = os.path.join(OUTPUT_DIR, "token_replan", "scan_blocking")
SEEN_DIST = 1.0 + 0.3  # [m] a scan point this close to another robot's center is a point of that robot
LATENCY = 9  # [steps] global_planner_calculation_interval - 1


def install(records: list) -> None:
    from ma_replan import shared_plans as shared
    from ma_replan import spacetime

    original_set_costmap = shared.TimedDijkstra.set_costmap
    original_search = spacetime.SpaceTimeDijkstra._search

    def set_costmap(self, cost_map):
        original_set_costmap(self, cost_map)
        # the scan of this map: the points of the robots are the occupied cells the static map does not have
        sim = self._env._simulator
        static = sim._static_map
        robot_cells = (cost_map.get_map_as_np("occupancy") != 0) & (static.get_map_as_np("occupancy") == 0)
        points = cost_map.index_array2pose_array(np.argwhere(robot_cells))[0] if robot_cells.any() else np.empty((0, 2))
        # the env sets the map of a replan after its rollout on the old path, with the observation from before it:
        # the positions of the others at that step are the ones of LATENCY steps ago (kept from the bid of that step)
        step = int(self._clock[0])
        history = self.__dict__.setdefault("_positions", {})
        history[step] = shared.seen_robots(self._env, self._robot_id, self._num_robots)
        best = None
        for map_step in (step, step - LATENCY):
            if map_step not in history:
                continue
            near, stray = {}, 0
            for p in points:
                dists = {r: float(np.linalg.norm(p - pos)) for r, pos in history[map_step].items()}
                r = min(dists, key=dists.get) if dists else None
                if r is not None and dists[r] < SEEN_DIST:
                    near[r] = near.get(r, 0) + 1
                else:
                    stray += 1
            if best is None or stray < best[2]:
                best = (map_step, near, stray)
        map_step, near, stray = best
        self.__dict__["_scan_info"] = dict(map_step=map_step, robots=sorted(int(r) for r in near),
                                           points=int(len(points)), stray_points=int(stray))

    def search(self, start, goal, t0, step, speed, state=None):
        plan = original_search(self, start, goal, t0, step, speed, state)
        saved_stats = copy.deepcopy(self.stats)
        saved_random = np.random.get_state()
        try:
            record = measure(self, start, goal, t0, step, speed, state, plan)
        finally:
            self.stats = saved_stats
            np.random.set_state(saved_random)
        records.append(record)
        return plan

    def measure(self, start, goal, t0, step, speed, state, plan):
        cost_map = self._planner.get_costmap()
        if "_static_inflated" not in self.__dict__:
            self.__dict__["_static_inflated"] = self._env._simulator._static_map.get_inflated_map(
                inflation_radius=self._planner.INFLATION_RADIUS)
        static_inflated = self.__dict__["_static_inflated"]
        occupancy = cost_map.get_map_as_np("occupancy")
        s_mask = (occupancy != 0) & (static_inflated.get_map_as_np("occupancy") == 0)
        blocked, _ = self._obstacles(np.asarray(start, float), np.asarray(goal, float), t0, step, occupancy.shape,
                                     float(cost_map.get_resolution()))
        n_s = int(s_mask.sum())
        free_b0 = free_b2 = free_all = 0
        if n_s:
            covered = blocked[:, s_mask]  # (bins, n_s)
            free_b0 = int((~covered[0]).sum())
            free_b2 = int((~covered[min(2, len(covered) - 1)]).sum())
            free_all = int((~covered.any(axis=0)).sum())
        # the same search without the robots of the scan
        get_costmap = self._planner.get_costmap
        self._planner.get_costmap = lambda: static_inflated
        try:
            alt = original_search(self, start, goal, t0, step, speed, state)
        finally:
            self._planner.get_costmap = get_costmap
        info = self.__dict__.get("_scan_info", {})

        def summary(p):
            if p is None:
                return None
            return dict(arrive=round(float(p["times"][-1]), 3), waits=len(p["waits"]),
                        wait_time=round(float(sum(d - a for _, a, d in p["waits"])), 3), cells=len(p["cells"]))

        uses_s = None
        same = None
        if alt is not None:
            uses_s = bool(s_mask[alt["cells"][:, 0], alt["cells"][:, 1]].any())
            if plan is not None:
                same = bool(len(alt["cells"]) == len(plan["cells"]) and np.array_equal(alt["cells"], plan["cells"]))
        return dict(robot=int(self._robot_id), step=int(step), t0=round(float(t0), 2),
                    bid=bool(t0 > step * self._board.dt + 1e-9), map_step=info.get("map_step"),
                    scan_robots=info.get("robots", []), scan_points=info.get("points", 0),
                    stray_points=info.get("stray_points", 0), s_cells=n_s, s_free_b0=free_b0, s_free_b2=free_b2,
                    s_free_all=free_all, plan=summary(plan), alt=summary(alt), alt_uses_s=uses_s, same=same)

    shared.TimedDijkstra.set_costmap = set_costmap
    spacetime.SpaceTimeDijkstra._search = search


def same_results(a: str, b: str) -> bool:
    """
    The two results YAML files are the same except for the search times (mean_search_ms, max_search_ms), which are
    wall-clock times and differ from run to run
    """
    def lines(path):
        with open(path) as f:
            return [line for line in f if "_search_ms:" not in line]

    return lines(a) == lines(b)


def run(name: str, robots: int, seed: int, reference: str, options: list) -> None:
    import experiments.token_replan as tr

    kwargs = dict(planner="spacetime")
    for key, value in zip(options[::2], options[1::2]):
        kwargs[key.lstrip("-")] = float(value) if key == "--speed" else value
    variant = kwargs.pop("variants", "merit_shared")
    records: list = []
    install(records)
    with tempfile.TemporaryDirectory() as d:
        tr.run_variant(variant, seed, d, robots, video=False, **kwargs)
        mine = os.path.join(d, "results", f"{variant}_seed{seed}.yaml")
        theirs = os.path.join(reference, "results", f"{variant}_seed{seed}.yaml")
        identical = os.path.exists(theirs) and same_results(mine, theirs)
    os.makedirs(os.path.join(OUT_DIR, f"{name}_{robots}robot"), exist_ok=True)
    with open(os.path.join(OUT_DIR, f"{name}_{robots}robot", f"seed{seed}.json"), "w") as f:
        json.dump(dict(name=name, robots=robots, seed=seed, options=options, identical_to_reference=identical,
                       records=records), f)
    print(f"{name} {robots} robots seed {seed}: {len(records)} searches, results identical: {identical}")


def summary() -> None:
    for folder in sorted(glob.glob(os.path.join(OUT_DIR, "*"))):
        runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(folder, "seed*.json")))]
        if not runs:
            continue
        print(f"== {os.path.basename(folder)}: {len(runs)} seeds, results identical: "
              f"{sum(r['identical_to_reference'] for r in runs)}/{len(runs)}")
        for kind in ("bid", "adopted"):
            recs = [x for r in runs for x in r["records"] if x["bid"] == (kind == "bid")]
            n = len(recs)
            with_s = [x for x in recs if x["s_cells"] > 0]
            s = np.array([x["s_cells"] for x in with_s]) if with_s else np.zeros(1)
            free0 = sum(x["s_free_b0"] for x in with_s) / max(s.sum(), 1)
            free2 = sum(x["s_free_b2"] for x in with_s) / max(s.sum(), 1)
            free_all = sum(x["s_free_all"] for x in with_s) / max(s.sum(), 1)
            fail_only_real = [x for x in recs if x["plan"] is None and x["alt"] is not None]
            both = [x for x in recs if x["plan"] is not None and x["alt"] is not None]
            changed = [x for x in both if x["alt_uses_s"]]
            later = [x["plan"]["arrive"] - x["alt"]["arrive"] for x in changed]
            waits_lost = [x for x in changed if x["alt"]["waits"] > x["plan"]["waits"]]
            stray = sum(x["stray_points"] for x in recs) / max(sum(x["scan_points"] for x in recs), 1)
            print(f"  {kind:8s} searches {n:5d} | robots in the scan {len(with_s):5d} ({100 * len(with_s) / max(n, 1):4.1f} %),"
                  f" S median {np.median(s):.0f} cells, free of discs at bin 0 {100 * free0:4.1f} %, bin 2"
                  f" {100 * free2:4.1f} %, every bin {100 * free_all:4.1f} % | stray points {100 * stray:.2f} %")
            print(f"  {'':8s} plan only without the scan robots {len(fail_only_real):4d} ({100 * len(fail_only_real) / max(n, 1):4.1f} %),"
                  f" both plan {len(both):5d}: the plan without goes through S {len(changed):4d}"
                  f" ({100 * len(changed) / max(len(both), 1):4.1f} %)"
                  + (f", arrives earlier by median {np.median(later):.2f} s (mean {np.mean(later):.2f}, max {np.max(later):.2f}),"
                     f" more waits {len(waits_lost)}" if changed else ""))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6:])
    else:
        summary()
