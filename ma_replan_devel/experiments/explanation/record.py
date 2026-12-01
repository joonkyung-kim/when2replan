"""
    Run merit_committed and merit_shared of experiments/token_replan.py again and record what the videos do not show:
    - every new path with p(t), DWA's committed part and p_hat (CommittedStartPlanner.make_plan)
    - the shared plans (PlanBoard.post)
    - the conflicts found with the shared plans, in the bids and in Dijkstra (shared.first_conflict)
    - the obstacle discs Dijkstra adds around the predicted positions of the others (shared.add_discs)

    The wrappers only record, they do not call np.random, so the runs are the same as token_replan's. This is checked
    against the result YAMLs in outputs/token_replan/4robot/results/.

    python3 -m experiments.explanation.record   # -> video/explanation/cache/<variant>_seed0.pkl
"""

from __future__ import annotations

import os
import pickle
import tempfile
from typing import Dict, List, Optional

import numpy as np
import yaml

from ma_replan import shared_plans as shared
from ma_replan.committed_start import CommittedStartPlanner
from ma_replan.merit_token import PostingPlanner
from ma_replan.paths import DEVEL_DIR, OUTPUT_DIR

CACHE_DIR = DEVEL_DIR / "video" / "explanation" / "cache"


class Recorder:
    def __init__(self) -> None:
        self.replans: List[dict] = []  # new paths taken: robot, step, p(t), committed part, p_hat, path
        self.posts: List[dict] = []  # shared plans: robot, step, path
        self.conflicts: List[dict] = []  # robot, step, where ("bid" or "dijkstra"), other, time, point
        self.repairs: List[dict] = []  # Dijkstra of a replan: robot, step, tried paths, discs, final path
        self._next_id = 0
        self._context: Dict[int, Optional[dict]] = {}  # robot -> repair record of the running Dijkstra

    def new_id(self) -> int:
        robot_id = self._next_id
        self._next_id += 1
        return robot_id


def point_at_time(path: np.ndarray, t0: float, t: float) -> np.ndarray:
    cum = shared.arc_length(path)
    s = np.clip((t - t0) * shared.SPEED, 0.0, cum[-1])
    return np.array([np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])])


def install(rec: Recorder) -> None:
    """
    Wrap the planners of ma_replan to record into rec
    """
    original_init = CommittedStartPlanner.__init__
    original_make_plan = CommittedStartPlanner.make_plan
    original_post = shared.PlanBoard.post
    original_first_conflict = shared.first_conflict
    original_add_discs = shared.add_discs
    original_timed = shared.TimedDijkstra.make_plan

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._explain_id = rec.new_id()  # the planners are made in the order of the robots

    def make_plan(self, start_pos, goal_pos):
        robot_id = self._explain_id
        step = len(self._recorder.positions)  # simulator steps since the reset
        predicted = self._prediction_at_request(start_pos)
        rec._context[robot_id] = {"robot": robot_id, "step": step, "tried": [], "discs": [], "conflicts": []}
        indices, path = original_make_plan(self, start_pos, goal_pos)
        context = rec._context.pop(robot_id)
        if path is not None and len(indices) > 1 and step > 0:
            committed = predicted[: self._latency_steps] if predicted is not None else None
            rec.replans.append(dict(
                robot=robot_id, step=step, start=np.array(start_pos, dtype=float),
                committed=None if committed is None or self._mode != "committed" else committed.copy(),
                path=np.array(path[0]),
            ))
            if context["tried"]:
                context["final"] = np.array(path[0])
                rec.repairs.append(context)
        return indices, path

    def post(self, robot_id, step, path, times=None, start_step=None):
        rec.posts.append(dict(robot=robot_id, step=step, path=np.array(path), times=times, start_step=start_step))
        return original_post(self, robot_id, step, path, times, start_step)

    def timed_make_plan(self, start_pos, goal_pos, t0=None):
        context = rec._context.get(self._robot_id)
        if context is None:  # a bid: the new path of the bid is planned, but not taken
            rec._context[self._robot_id] = {"bid": True, "robot": self._robot_id, "step": self._clock[0],
                                            "tried": [], "discs": [], "conflicts": []}
        rec._current = (self._robot_id, self._clock[0], t0 if t0 is not None else self._clock[0] * self._board.dt)
        try:
            return original_timed(self, start_pos, goal_pos, t0)
        finally:
            if context is None:
                rec._context.pop(self._robot_id)

    def first_conflict(board, path, t0, seen, step, speeds=None, path_times=None):
        result = original_first_conflict(board, path, t0, seen, step, speeds, path_times)
        current = getattr(rec, "_current", None)
        context = rec._context.get(current[0]) if current else None
        if context is None:
            # compute_bid checks the current path of the bidding robot against the shared plans
            if result is not None:
                rec.conflicts.append(dict(robot=rec._bid_robot, step=step, other=result[1], time=result[0],
                                          point=point_at_time(path, t0, result[0]), t0=t0))
        elif not context.get("bid"):
            # the Dijkstra of a replan: each path it tries, and the conflict that made it try again
            context["tried"].append(np.array(path))
            context["conflicts"].append(
                None if result is None else (result[1], result[0], point_at_time(path, t0, result[0])))
        return result

    def add_discs(cost_map, centers, radius):
        current = getattr(rec, "_current", None)
        context = rec._context.get(current[0]) if current else None
        if context is not None and not context.get("bid"):
            # called with all the discs so far before each new try: discs_per_try[i] is used for tried[i + 1]
            context["discs"] = [np.array(c) for c in centers]
            context.setdefault("discs_per_try", []).append([np.array(c) for c in centers])
        return original_add_discs(cost_map, centers, radius)

    CommittedStartPlanner.__init__ = init
    CommittedStartPlanner.make_plan = make_plan
    shared.PlanBoard.post = post
    shared.TimedDijkstra.make_plan = timed_make_plan
    shared.first_conflict = first_conflict
    shared.add_discs = add_discs


def install_bid_robot(rec: Recorder) -> None:
    """
    compute_bid checks the current path before any Dijkstra: remember whose bid it is
    """
    from ma_replan import merit_token

    original = merit_token.compute_bid

    def compute_bid(env, recorder, planner, committed, safe_dist, board=None, robot_id=0, num_robots=0, clock=None):
        rec._bid_robot = robot_id
        rec._current = None
        return original(env, recorder, planner, committed, safe_dist, board, robot_id, num_robots, clock)

    merit_token.compute_bid = compute_bid
    import experiments.token_replan as token_replan

    token_replan.compute_bid = compute_bid


def record(variant: str, seed: int = 0, num_robots: int = 4, tie_break: Optional[str] = None,
           timing: Optional[str] = None, positions: Optional[str] = None) -> dict:
    """
    :param tie_break: shared.TIE_BREAK of the run, compared with outputs/token_replan/<N>robot_tie<tie_break>/
    :param timing: shared.TIMING of the run, compared with outputs/token_replan/<N>robot_timing<timing>/
    :param positions: shared.POSITIONS of the run, compared with outputs/token_replan/<N>robot..._positions<P>/
    """
    import experiments.token_replan as token_replan

    if tie_break is not None:
        shared.TIE_BREAK = tie_break
    if timing is not None:
        shared.TIMING = timing
    suffix = f"_tie{tie_break}" if tie_break not in (None, "order") else ""
    suffix += f"_timing{timing}" if timing not in (None, "speed") else ""
    suffix += f"_positions{positions}" if positions not in (None, "exact") else ""
    rec = Recorder()
    rec._bid_robot = None
    install(rec)
    install_bid_robot(rec)
    with tempfile.TemporaryDirectory() as out_dir:
        token_replan.run_variant(variant, seed, out_dir, num_robots, video=False, tie_break=tie_break, timing=timing,
                                 positions=positions)
        with open(os.path.join(out_dir, "results", f"{variant}_seed{seed}.yaml")) as f:
            text = f.read()
    reference = OUTPUT_DIR / "token_replan" / f"{num_robots}robot{suffix}" / "results" / f"{variant}_seed{seed}.yaml"
    results = yaml.safe_load(text)
    same = reference.exists() and _strip(yaml.safe_load(reference.read_text())) == _strip(results)
    print(f"{variant}: same run as {reference.relative_to(DEVEL_DIR)}: {same}")
    return dict(variant=variant, seed=seed, results=results, replans=rec.replans, posts=rec.posts,
                conflicts=rec.conflicts, repairs=rec.repairs, same_as_token_replan=same, tie_break=tie_break,
                timing=timing, positions=positions)


def _strip(results):
    return [{k: v for k, v in r.items() if k != "prediction_errors"} for r in results]


def main() -> None:
    import multiprocessing

    os.makedirs(CACHE_DIR, exist_ok=True)
    variants = ["merit_committed", "merit_shared"]
    # one process per variant, as in token_replan (the wrappers are installed in the process)
    with multiprocessing.get_context("spawn").Pool(len(variants)) as pool:
        data = pool.map(record, variants)
    for d in data:
        path = CACHE_DIR / f"{d['variant']}_seed{d['seed']}.pkl"
        with open(path, "wb") as f:
            pickle.dump(d, f)
        print(f"Saved {path}: {len(d['replans'])} replans, {len(d['posts'])} posts, {len(d['conflicts'])} bid conflicts, "
              f"{len(d['repairs'])} Dijkstra repairs")


if __name__ == "__main__":
    main()
