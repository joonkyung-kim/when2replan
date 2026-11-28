"""
    Run merit_committed and merit_shared of experiments/token_replan.py again and record what DWA does at every step
    of every robot, which the replay frames do not keep:
    - the 120 candidate trajectories (1 s each) and the sub goal
    - the cost of each candidate without the shared plans (when2replan's DWA, inf = collision) and with them
      (patch_dwa of ma_replan/shared_plans.py, the same in merit_committed)
    - the predicted positions of the others that patch_dwa compares with (merit_shared)
    - the inflated cost map DWA checks the collisions on (packed bits)

    The wrappers only record, they do not call np.random, so the runs are the same as token_replan's. This is checked
    against the result YAMLs in outputs/token_replan/4robot/results/.

    python3 -m experiments.explanation.record_dwa   # -> video/explanation/cache/<variant>_seed0_dwa.pkl
    python3 -m experiments.explanation.record_dwa --robots 8 --variants merit_shared   # -> ..._seed0_8robot_dwa.pkl
"""

from __future__ import annotations

import os
import pickle
import tempfile
from typing import Dict, List

import numpy as np
import yaml

from ma_replan import shared_plans as shared
from ma_replan.committed_start import LocalPlannerRecorder
from ma_replan.paths import DEVEL_DIR, OUTPUT_DIR
from experiments.explanation.record import CACHE_DIR, _strip


def install(steps: List[dict]) -> None:
    from navigation_stack_py.local_planner.dwa_planner import DWAPlanner

    robot_of: Dict[int, int] = {}  # id of the DWA planner -> robot id, the recorders are made in the order of the robots
    original_init = LocalPlannerRecorder.__init__
    original_compute = LocalPlannerRecorder.compute_velocity_command
    original_eval_all = DWAPlanner._eval_all_trajectories
    original_patch = shared.patch_dwa
    context: Dict[int, dict] = {}  # robot -> record of the running step
    predictions: Dict[int, callable] = {}  # robot -> the predicted positions patch_dwa uses at this step

    def init(self, planner):
        original_init(self, planner)
        robot_of[id(planner)] = len(robot_of)

    def compute(self, robot_obs, goal_state, reference_path):
        robot = robot_of[id(self._planner)]
        context[robot] = dict(robot=robot, step=len(self.positions), pos=np.array(robot_obs.state.pos, dtype=float),
                              yaw=float(robot_obs.state.yaw), vel=np.array(robot_obs.state.linear_vel, dtype=float))
        try:
            output = original_compute(self, robot_obs, goal_state, reference_path)
        finally:
            record = context.pop(robot)
        if "trajs" in record:
            record["best"] = int(output.best_index)
            record["sub_goal"] = np.array(reference_path[0, output.sub_goal_index], dtype=float)
            steps.append(record)
        return output

    def eval_all(self, trajs, goal_state, reference_path, sub_goal_index):
        costs, obs_costs = original_eval_all(self, trajs, goal_state, reference_path, sub_goal_index)
        robot = robot_of.get(id(self))
        record = context.get(robot)
        if record is not None:
            base = np.array([DWAPlanner._eval_trajectory(self, t, goal_state, reference_path, sub_goal_index)
                             for t in trajs])
            record["trajs"] = trajs[:, :, :2].astype(np.float32)
            record["vel_cmd"] = trajs[:, 0, 3:6].astype(np.float32)
            record["base_cost"] = base
            record["cost"] = np.array(costs)
            occupancy = self._local_cost_map.get_map_as_np("occupancy")
            record["occupancy"] = np.packbits(occupancy > 0.5)
            record["occupancy_shape"] = occupancy.shape
            if robot in predictions:
                record["others"] = predictions[robot]()
        return costs, obs_costs

    def patch_dwa(dwa, robot_id, num_robots, board, env, clock, tracker=None):
        original_patch(dwa, robot_id, num_robots, board, env, clock, tracker)

        def others():
            # the same predictions as patch_dwa's: where the others are at the 10 steps of the candidates
            step = clock[0]
            seen = shared.seen_robots(env, robot_id, num_robots)
            times = step * board.dt + board.dt * np.arange(1, dwa.PREDICTION_STEP + 1)
            speeds = tracker.speeds(seen) if tracker is not None else {}
            return {r: board.predict(r, pos, step, times, speeds.get(r)) for r, pos in seen.items()}

        predictions[robot_id] = others

    LocalPlannerRecorder.__init__ = init
    LocalPlannerRecorder.compute_velocity_command = compute
    DWAPlanner._eval_all_trajectories = eval_all
    shared.patch_dwa = patch_dwa


def record(variant: str, seed: int = 0, num_robots: int = 4) -> dict:
    import experiments.token_replan as token_replan

    steps: List[dict] = []
    install(steps)
    with tempfile.TemporaryDirectory() as out_dir:
        token_replan.run_variant(variant, seed, out_dir, num_robots, video=False)
        with open(os.path.join(out_dir, "results", f"{variant}_seed{seed}.yaml")) as f:
            results = yaml.safe_load(f)
    reference = OUTPUT_DIR / "token_replan" / f"{num_robots}robot" / "results" / f"{variant}_seed{seed}.yaml"
    same = reference.exists() and _strip(yaml.safe_load(reference.read_text())) == _strip(results)
    print(f"{variant}: same run as {reference.relative_to(DEVEL_DIR)}: {same}")
    by_robot: Dict[int, Dict[int, dict]] = {}
    for s in steps:
        by_robot.setdefault(s["robot"], {})[s["step"]] = s
    return dict(variant=variant, seed=seed, steps=by_robot, same_as_token_replan=same)


def cache_path(variant: str, seed: int = 0, num_robots: int = 4):
    return CACHE_DIR / (f"{variant}_seed{seed}_dwa.pkl" if num_robots == 4 else f"{variant}_seed{seed}_{num_robots}robot_dwa.pkl")


def main() -> None:
    import argparse
    import multiprocessing

    parser = argparse.ArgumentParser()
    parser.add_argument("--robots", type=int, default=4)
    parser.add_argument("--variants", nargs="+", default=["merit_committed", "merit_shared"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(CACHE_DIR, exist_ok=True)
    jobs = [(v, args.seed, args.robots) for v in args.variants]
    with multiprocessing.get_context("spawn").Pool(len(jobs)) as pool:
        data = pool.starmap(record, jobs)
    for d in data:
        path = cache_path(d["variant"], d["seed"], args.robots)
        with open(path, "wb") as f:
            pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved {path}: {sum(len(s) for s in d['steps'].values())} DWA steps")


if __name__ == "__main__":
    main()
