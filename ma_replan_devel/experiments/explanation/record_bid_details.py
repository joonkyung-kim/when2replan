"""
    Record what every bid of a run looks at (merit_token.compute_bid), for make_bid_explained_video.py:
    - the robot's position and heading, the remaining part of its current path and which of its points are blocked
      (closer to an obstacle of the map with the scan than safe_dist - resolution: the +100)
    - the first conflict of the remaining path with the shared plans (time, other robot, where this robot and the
      other one are predicted then: the +50)
    - the start of the new path (p_hat, the end of DWA's last prediction) and the new path the planner made for the
      bid, and whether a conflict was left in it (its +50)
    - what compute_bid returned (bid, cost_current, cost_new, blocked, conflict), the token holder of the cycle

    The run itself is record_penalty_switch.py's (the same arguments), which writes the run file (positions, plans,
    cycles, predictions) as before; the wrappers only read (no np.random), checked by comparing the run file with
    the one of the run without them.

    Run (a) of the mutual-wait videos (conflict 50 + blocked 100 for the whole run), from ma_replan_devel:
    MA_REPLAN_ST_JUDGE=0 PENALTY_AFTER=50 PYTHONPATH=. python3 -m experiments.explanation.record_bid_details \\
        ../plots/bid/data/seed6_conflict50_bids.json 50 <out_dir> <run.json> 6 4 tracker
    args: <bids.json> then record_penalty_switch.py's: <penalty> <out_dir> <run.json> [seed] [num_robots] [timing]
"""

from __future__ import annotations

import json
import os
import runpy
import sys
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def r3(a):
    return np.round(np.asarray(a, dtype=float), 3).tolist()


def install(bids: List[dict]) -> None:
    import experiments.token_replan as tr
    from ma_replan import merit_token
    from ma_replan import shared_plans as shared
    from ma_replan.merit_token import recorder_latency

    inner_bid = tr.compute_bid

    def compute_bid(env, recorder, planner, committed, safe_dist, board=None, robot_id=0, num_robots=0, clock=None,
                    coordinator=None):
        obs = env._simulator.get_observation()
        pos = np.asarray(obs.state.pos, dtype=float)
        cost_map = obs.static_map_with_scan
        current = np.asarray(env._previous_global_path[0], dtype=float)
        nearest = int(np.argmin(np.linalg.norm(current - pos, axis=1)))
        remaining = current[nearest:]
        threshold = safe_dist - cost_map.get_resolution()
        blocked = np.asarray(cost_map.get_obs_dist_array(remaining)) < threshold
        start = pos
        if committed and recorder_latency(planner) > 0 and len(recorder.history) > 0 \
                and recorder.history[-1][1] is not None:
            start = np.asarray(recorder.history[-1][1][-1, :2], dtype=float)
        step = clock[0] if clock is not None else None
        seen = shared.known_robots(env, robot_id, num_robots) if board is not None else {}
        own = shared.own_timed_remaining(env, pos, step * board.dt) if board is not None else None

        inner = planner._planner
        captured: Dict[str, object] = {}
        had = "make_plan" in inner.__dict__
        before = inner.__dict__.get("make_plan")
        bound = inner.make_plan

        def make_plan(*a, **k):
            out = bound(*a, **k)
            captured["path"] = out[1]
            return out

        inner.make_plan = make_plan
        try:
            out = inner_bid(env, recorder, planner, committed, safe_dist, board, robot_id, num_robots, clock,
                            coordinator)
        finally:
            if had:
                inner.make_plan = before
            else:
                del inner.__dict__["make_plan"]
        bid, cost_current, cost_new, is_blocked, is_conflict = out
        rec = dict(robot=robot_id, step=step, cycle=None if step is None else step // 10, pos=r3(pos),
                   yaw=round(float(obs.state.yaw), 3), remaining=r3(remaining), blocked_points=np.nonzero(blocked)[0].tolist(),
                   start=r3(start), seen={str(r): r3(p) for r, p in seen.items()}, bid=round(float(bid), 2),
                   cost_current=round(float(cost_current), 2), cost_new=round(float(cost_new), 2),
                   is_blocked=bool(is_blocked), is_conflict=bool(is_conflict), penalty=shared.CONFLICT_PENALTY,
                   new_conflict=bool(getattr(inner, "last_conflict", False)), conflict=None, new_path=None)
        path = captured.get("path")
        if path is not None and len(path[0]) > 1:
            rec["new_path"] = r3(np.asarray(path[0])[:, :2])
        conflict = env.__dict__.get("_last_conflict")
        if is_conflict and conflict is not None:
            t_c, other = float(conflict[0]), int(conflict[1])
            now = step * board.dt
            if own is not None:
                own_path, own_times = own
            else:  # no schedule yet (the first plan): first_conflict times the remaining path at SPEED from now
                own_path = remaining
                cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(remaining, axis=0), axis=1))]
                own_times = cum / shared.SPEED
            own_pt = np.array([np.interp(t_c - now, own_times, own_path[:, 0]),
                               np.interp(t_c - now, own_times, own_path[:, 1])])
            # first_conflict compares with the other robot at t_c - TIME_WINDOW, t_c, t_c + TIME_WINDOW: the closest
            shifts = np.array([-shared.TIME_WINDOW, 0.0, shared.TIME_WINDOW])
            others = board.predict(other, seen[other], step, np.maximum(t_c + shifts, now))
            j = int(np.argmin(np.linalg.norm(others - own_pt, axis=1)))
            rec["conflict"] = dict(time=round(t_c, 3), other=other, own_pt=r3(own_pt), other_pt=r3(others[j]),
                                   other_time=round(float(max(t_c + shifts[j], now)), 3),
                                   dist=round(float(np.linalg.norm(others[j] - own_pt)), 3))
        bids.append(rec)
        return out

    tr.compute_bid = merit_token.compute_bid = compute_bid


def main() -> None:
    out_json = sys.argv[1]
    args = sys.argv[2:]
    bids: List[dict] = []
    install(bids)
    os.environ.setdefault("AFTER", os.environ.get("PENALTY_AFTER", args[0]))
    sys.argv = [os.path.join(HERE, "record_penalty_switch.py")] + args
    runpy.run_path(sys.argv[0], run_name="__main__")
    with open(args[2]) as f:
        run = json.load(f)
    holders = {}
    for r, cycles in run["cycles"].items():
        for c in cycles:
            holders[(int(r), c["cycle"])] = (c["holder"], c["replan"])
    for b in bids:
        b["holder"], b["replan"] = holders.get((b["robot"], b["cycle"]), (None, None))
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(dict(seed=run["seed"], num_robots=run["num_robots"], dt=run["dt"], bids=bids), f)
    print(f"{len(bids)} bids -> {out_json}")


if __name__ == "__main__":
    main()
