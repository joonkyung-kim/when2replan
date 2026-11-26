"""
    One when2replan robot replanning from where DWA predicts it to be when the new path arrives (DMA-RRT's committed
    start), against when2replan as it is (formerly DMA-RRT/implementation/experiments/when2replan_committed_start.py)
    The planners are in ma_replan/committed_start.py.

    Measured for each mode: goal, collision, goal time, replans, and at every switch to a new path
    the distance from the robot to the new path, and the error of p_hat.

    Outputs: outputs/committed_start/{results.yaml, videos/, comparison/, replay/}

    Run from ma_replan_devel (or scripts/run_committed_start.sh):
    python3 -m experiments.committed_start --seeds 50
    python3 -m experiments.committed_start --video time_based_replan 1   # both modes side by side
"""

from __future__ import annotations

import argparse
import os
import random
from multiprocessing import Pool
from typing import Dict, List, Optional

import numpy as np
import yaml

from ma_replan.committed_start import CommittedStartPlanner, LocalPlannerRecorder
from ma_replan.paths import MODEL, OUTPUT_DIR, RANDOM_SCENARIO, REPO_DIR, RL_CONFIG, SINGLE_ROBOT_CONFIG, load_yaml, output_file

METHODS = ["rl_based_replan", "time_based_replan", "stuck_based_replan", "distance_based_replan"]
MODES = ["current", "committed"]


def run_episode(job, frames: Optional[list] = None, env_out: Optional[list] = None) -> Dict:
    """
    :param frames: if given, the visualized frames of the run are added to it
    :param env_out: if given, the env is added to it
    """
    method, mode, seed = job
    import torch
    from navigation_stack_py.gym_env import NavigationStackEnv
    from navigation_stack_py.rl_modules.dqn.dqn import DQN

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    navigation_config = load_yaml(SINGLE_ROBOT_CONFIG)["navigation"]
    env = NavigationStackEnv(
        navigation_config=navigation_config,
        scenario_list=[load_yaml(RANDOM_SCENARIO)],
        rl_config=load_yaml(RL_CONFIG),
        seed=seed,
        visualize_mode="none",
        save_visualized_data=frames is not None,
    )
    recorder = LocalPlannerRecorder(env._local_planner)
    env._local_planner = recorder
    planner = CommittedStartPlanner(
        env._global_planner, recorder, mode, navigation_config["common"]["global_planner_calculation_interval"] - 1
    )
    env._global_planner = planner
    model = DQN.load(str(REPO_DIR / MODEL), seed=seed) if method == "rl_based_replan" else None

    recorder.clear()
    obs = env.reset()
    for _ in range(env.get_max_steps()):
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = getattr(env, method)()
        obs, _, done, info = env.step(action)
        if frames is not None:
            frames.extend(info["visualized_data_list"])
        if done:
            break
    if env_out is not None:
        env_out.append(env)
    data = info["data"]
    return dict(
        method=method, mode=mode, seed=seed,
        reach_goal=data["reach_goal"], collision=data["collision"], goal_time=data["goal_time"],
        time=data["time"], replans=data["num_update_global_planner"], travel=data["travel_distance"],
        SGT=data["SGT"], SPL=data["SPL"],
        switch_offsets=recorder.switch_offsets, prediction_errors=recorder.prediction_errors,
        num_committed=planner.num_committed, num_fallbacks=planner.num_fallbacks,
    )


def summarize(results: List[Dict], seeds: List[int]) -> None:
    print(f"\n{len(seeds)} seeds, sixteen pillar with 10 random moving obstacles, Dijkstra x DWA")
    header = (
        f"{'method':22s}{'mode':11s}{'goal':>6s}{'coll':>6s}{'timeout':>8s}{'goal time [s]':>14s}{'SGT':>7s}"
        f"{'SPL':>7s}{'replans':>8s}{'offset at switch [m]':>22s}{'p_hat err [m]':>15s}{'fallback':>9s}"
    )
    print(header)
    for method in METHODS:
        for mode in MODES:
            rows = [r for r in results if r["method"] == method and r["mode"] == mode]
            goals = [r["goal_time"] for r in rows if r["reach_goal"]]
            offsets = np.concatenate([r["switch_offsets"] for r in rows] + [np.empty(0)])
            errors = np.concatenate([r["prediction_errors"] for r in rows] + [np.empty(0)])
            committed = sum(r["num_committed"] for r in rows)
            fallbacks = sum(r["num_fallbacks"] for r in rows)
            timeout = sum(not r["reach_goal"] and not r["collision"] for r in rows)
            offset_text = f"{np.mean(offsets):.2f} / {np.percentile(offsets, 95):.2f}" if len(offsets) else "-"
            error_text = f"{np.mean(errors):.2f} / {np.max(errors):.2f}" if len(errors) else "-"
            fallback_text = f"{fallbacks}/{committed + fallbacks}" if mode == "committed" else "-"
            print(
                f"{method:22s}{mode:11s}{sum(r['reach_goal'] for r in rows):6d}{sum(r['collision'] for r in rows):6d}"
                f"{timeout:8d}{np.mean(goals) if goals else float('nan'):14.2f}{np.mean([r['SGT'] for r in rows]):7.3f}"
                f"{np.mean([r['SPL'] for r in rows]):7.3f}{np.mean([r['replans'] for r in rows]):8.1f}"
                f"{offset_text:>22s}{error_text:>15s}{fallback_text:>9s}"
            )
    print("offset at switch: distance from the robot to the new path when it is first used, mean / 95th percentile")
    print("p_hat err: distance from the robot to the predicted position at that time, mean / max")
    print("goal time: mean over the runs that reached the goal")

    # paired by seed: runs that ended differently
    print("\nSeeds whose outcome differs between the modes (goal / collision / timeout):")
    for method in METHODS:
        diffs = []
        for seed in seeds:
            a = next(r for r in results if r["method"] == method and r["mode"] == "current" and r["seed"] == seed)
            b = next(r for r in results if r["method"] == method and r["mode"] == "committed" and r["seed"] == seed)
            outcome = lambda r: "goal" if r["reach_goal"] else "collision" if r["collision"] else "timeout"
            if outcome(a) != outcome(b):
                diffs.append(f"{seed}: {outcome(a)} -> {outcome(b)}")
        print(f"  {method}: {', '.join(diffs) if diffs else 'none'}")


def render(method: str, seed: int, out_dir: str) -> None:
    """
    Videos of one seed in both modes, rendered with when2replan's visualizer, and side by side
    (left: current, right: committed)
    """
    import pickle

    from ma_replan import pygame_visualizer
    from ma_replan.video import side_by_side

    def subfolder(kind: str, name: str) -> str:
        return output_file(out_dir, kind, name)

    videos = []
    for mode in MODES:
        frames, envs = [], []
        result = run_episode((method, mode, seed), frames=frames, env_out=envs)
        outcome = "goal" if result["reach_goal"] else "collision" if result["collision"] else "timeout"
        print(f"{method} seed {seed} {mode:9s}: {outcome}, time {result['time']:.1f} s, replans {result['replans']}")
        name = f"{method}_seed{seed}_{mode}"
        pkl_path = subfolder("replay", f"{name}_data.pkl")
        map_path = subfolder("replay", f"{name}_map.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(frames, f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(map_path, "wb") as f:
            pickle.dump(envs[0].get_static_map_polygons(), f, protocol=pickle.HIGHEST_PROTOCOL)
        video_path = subfolder("videos", f"{name}.mp4")
        pygame_visualizer.main(pkl_path, map_pkl=map_path, save_path=video_path, headless=True)
        videos.append(video_path)
    save_path = subfolder("comparison", f"{method}_seed{seed}_current_vs_committed.mp4")
    side_by_side(videos[0], videos[1], save_path)
    print(f"Saved {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--save", type=str, default=str(OUTPUT_DIR / "committed_start" / "results.yaml"))
    parser.add_argument("--video", nargs=2, metavar=("METHOD", "SEED"), default=None,
                        help="render one seed in both modes instead of the comparison")
    args = parser.parse_args()

    if args.video is not None:
        render(args.video[0], int(args.video[1]), os.path.dirname(args.save))
        return

    METHODS[:] = args.methods
    seeds = list(range(args.seeds))
    jobs = [(method, mode, seed) for method in METHODS for mode in MODES for seed in seeds]
    with Pool(args.workers) as pool:
        results = pool.map(run_episode, jobs, chunksize=1)
    summarize(results, seeds)

    os.makedirs(os.path.dirname(args.save), exist_ok=True)
    with open(args.save, "w") as f:
        def plain(value):
            if isinstance(value, list):
                return [round(float(x), 3) for x in value]
            return value.item() if isinstance(value, np.generic) else value

        rows = [{k: plain(v) for k, v in r.items()} for r in results]
        yaml.safe_dump(rows, f, sort_keys=False)
    print(f"\nSaved {args.save}")


if __name__ == "__main__":
    main()
