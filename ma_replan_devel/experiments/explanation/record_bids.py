"""
    Run merit_shared of experiments/token_replan.py again and record what each bid (merit_token.compute_bid) looks at,
    for experiments/explanation/make_bid_video.py:
    - the robot's position, the remaining part of its current path and the distance of each of its points to the
      obstacles of the map with the scan (the "blocked" check), the map with the scan and the scan alone (packed bits)
    - the conflict of the remaining path with the shared plans (shared.first_conflict, the +50 of cost_current)
    - the start of the new path (the end of DWA's last prediction, p_hat) and DWA's prediction itself
    - the paths TimedDijkstra tried for the bid, their conflicts and discs, and whether a conflict was left
    - what compute_bid returned (bid, cost_current, cost_new, blocked, conflict)
    plus everything experiments/explanation/record.py records (shared plans, replans, repairs).

    The wrappers only record, they do not call np.random, so the run is the same as token_replan's. This is checked
    against outputs/token_replan/4robot/results/merit_shared_seed0.yaml, and each recorded cost is checked against the
    one compute_bid returned.

    python3 -m experiments.explanation.record_bids   # -> video/explanation/cache/merit_shared_seed0_bids.pkl
"""

from __future__ import annotations

import os
import pickle
import tempfile
from typing import List, Optional

import numpy as np
import yaml

from ma_replan import shared_plans as shared
from ma_replan.paths import DEVEL_DIR, OUTPUT_DIR
from experiments.explanation import record as base

CACHE_DIR = base.CACHE_DIR


def cache_path(variant: str = "merit_shared", seed: int = 0):
    return CACHE_DIR / f"{variant}_seed{seed}_bids.pkl"


def _pack(map_handler) -> dict:
    occupancy = map_handler.get_map_as_np("occupancy") > 0.5
    return dict(bits=np.packbits(occupancy), shape=occupancy.shape, resolution=float(map_handler.get_resolution()),
                origin=np.asarray(map_handler.get_origin(), dtype=float))


def unpack(packed: dict) -> np.ndarray:
    n = int(np.prod(packed["shape"]))
    return np.unpackbits(packed["bits"])[:n].reshape(packed["shape"]).astype(bool)


def install(bids: List[dict]) -> None:
    """
    Wrap compute_bid, and TimedDijkstra / first_conflict / add_discs while a bid runs.
    To be called after record.install and record.install_bid_robot (it wraps their wrappers)
    """
    from ma_replan import merit_token
    import experiments.token_replan as token_replan

    active: List[Optional[dict]] = [None]  # the bid being computed (one thread computes at a time)
    inner_compute_bid = token_replan.compute_bid
    inner_timed = shared.TimedDijkstra.make_plan
    inner_first_conflict = shared.first_conflict
    inner_add_discs = shared.add_discs

    def compute_bid(env, recorder, planner, committed, safe_dist, board=None, robot_id=0, num_robots=0, clock=None):
        # the same inputs as compute_bid, read before it runs (none of this changes the state of the run)
        obs = env._simulator.get_observation()
        pos = np.asarray(obs.state.pos, dtype=float)
        cost_map = obs.static_map_with_scan
        current = np.array(env._previous_global_path[0])
        nearest = int(np.argmin(np.linalg.norm(current - pos, axis=1)))
        remaining = current[nearest:]
        start, predicted = pos, None
        if committed and len(recorder.history) > 0 and recorder.history[-1][1] is not None:
            predicted = np.array(recorder.history[-1][1][:, :2])
            start = predicted[-1]
        seen = shared.seen_robots(env, robot_id, num_robots)
        rec = dict(robot=robot_id, step=env._step_count, clock=None if clock is None else clock[0], pos=pos,
                   yaw=float(obs.state.yaw), current=current, nearest=nearest, remaining=remaining,
                   obs_dist=np.array(cost_map.get_obs_dist_array(remaining)),
                   threshold=safe_dist - cost_map.get_resolution(), start=np.array(start), predicted=predicted,
                   seen={r: np.array(p) for r, p in seen.items()}, map_with_scan=_pack(cost_map),
                   scan=_pack(obs.scan_points), phase="current", current_conflict=None, new_t0=None, tried=[],
                   conflicts=[], discs_per_try=[])
        active[0] = rec
        try:
            out = inner_compute_bid(env, recorder, planner, committed, safe_dist, board, robot_id, num_robots, clock)
        finally:
            active[0] = None
        rec["bid"], rec["cost_current"], rec["cost_new"], rec["blocked"], rec["conflict"] = out
        rec["last_conflict"] = bool(getattr(planner._planner, "last_conflict", False))
        bids.append(rec)
        return out

    def timed_make_plan(self, start_pos, goal_pos, t0=None):
        rec = active[0]
        if rec is not None and rec["robot"] == self._robot_id:
            rec["phase"] = "new"
            rec["new_t0"] = t0 if t0 is not None else self._clock[0] * self._board.dt
        return inner_timed(self, start_pos, goal_pos, t0)

    def first_conflict(board, path, t0, seen, step, speeds=None, path_times=None):
        result = inner_first_conflict(board, path, t0, seen, step, speeds, path_times)
        rec = active[0]
        if rec is not None:
            if rec["phase"] == "current":
                rec["current_conflict"] = None if result is None else dict(
                    time=result[0], other=result[1], t0=t0, point=base.point_at_time(path, t0, result[0]))
            else:
                rec["tried"].append(np.array(path))
                rec["conflicts"].append(None if result is None else dict(
                    time=result[0], other=result[1], point=base.point_at_time(path, t0, result[0])))
        return result

    def add_discs(cost_map, centers, radius):
        rec = active[0]
        if rec is not None and rec["phase"] == "new":
            rec["discs_per_try"].append([np.array(c) for c in centers])  # cumulative, used for tried[i + 1]
        return inner_add_discs(cost_map, centers, radius)

    merit_token.compute_bid = compute_bid
    token_replan.compute_bid = compute_bid
    shared.TimedDijkstra.make_plan = timed_make_plan
    shared.first_conflict = first_conflict
    shared.add_discs = add_discs


def check(bids: List[dict]) -> int:
    """
    The costs recomputed from what was recorded, against what compute_bid returned
    :return: number of bids checked
    """
    from ma_replan.merit_token import path_length

    for b in bids:
        cost_current = (np.linalg.norm(b["remaining"][0] - b["pos"]) + path_length(b["remaining"])
                        + (100.0 if bool(np.any(b["obs_dist"] < b["threshold"])) else 0.0)
                        + (50.0 if b["current_conflict"] is not None else 0.0))
        assert abs(cost_current - b["cost_current"]) < 1e-6, (b["robot"], b["step"], cost_current, b["cost_current"])
        if np.isfinite(b["cost_new"]):
            final = b["tried"][-1]
            cost_new = np.linalg.norm(b["start"] - b["pos"]) + path_length(final) + (50.0 if b["last_conflict"] else 0.0)
            assert abs(cost_new - b["cost_new"]) < 1e-6, (b["robot"], b["step"], cost_new, b["cost_new"])
    return len(bids)


def record(variant: str = "merit_shared", seed: int = 0, num_robots: int = 4) -> dict:
    import experiments.token_replan as token_replan

    rec = base.Recorder()
    rec._bid_robot = None
    base.install(rec)
    base.install_bid_robot(rec)
    bids: List[dict] = []
    install(bids)
    with tempfile.TemporaryDirectory() as out_dir:
        token_replan.run_variant(variant, seed, out_dir, num_robots, video=False)
        with open(os.path.join(out_dir, "results", f"{variant}_seed{seed}.yaml")) as f:
            results = yaml.safe_load(f)
    reference = OUTPUT_DIR / "token_replan" / f"{num_robots}robot" / "results" / f"{variant}_seed{seed}.yaml"
    same = reference.exists() and base._strip(yaml.safe_load(reference.read_text())) == base._strip(results)
    print(f"{variant}: same run as {reference.relative_to(DEVEL_DIR)}: {same}")
    print(f"{variant}: {check(bids)} bids, recorded costs = compute_bid's")
    return dict(variant=variant, seed=seed, results=results, bids=bids, replans=rec.replans, posts=rec.posts,
                conflicts=rec.conflicts, repairs=rec.repairs, same_as_token_replan=same)


def main() -> None:
    import multiprocessing

    os.makedirs(CACHE_DIR, exist_ok=True)
    # a process of its own, as in token_replan (the wrappers are installed in the process)
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        d = pool.apply(record)
    path = cache_path(d["variant"], d["seed"])
    with open(path, "wb") as f:
        pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {path}: {len(d['bids'])} bids, same as token_replan: {d['same_as_token_replan']}")


if __name__ == "__main__":
    main()
