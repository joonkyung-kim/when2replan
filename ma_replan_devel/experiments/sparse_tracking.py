"""
    One robot of when2replan (simulator + DWA) tracking the Dijkstra path, dense as planned or as a sparse waypoint graph
    (formerly DMA-RRT/implementation/demos/demo_sparse_tracking.py)

    The sparse version reduces each Dijkstra path to a line-of-sight waypoint graph (ma_replan/sparse_path.py),
    with the edges checked on the same map the global planner uses (static map + scan).
    DWA searches its sub-goal along the points of the reference path, so the waypoints are resampled to the grid
    spacing before tracking. The videos are rendered with when2replan's pygame visualizer,
    and the two runs are put side by side (left: dense, right: sparse).

    Outputs: outputs/sparse_path/{videos,replay}/

    Run from ma_replan_devel (or scripts/run_sparse_path.sh):
    python3 -m experiments.sparse_tracking
    python3 -m experiments.sparse_tracking --method time_based_replan --max_edge 3.0
"""

from __future__ import annotations

import argparse
import os
import pickle

import numpy as np

from ma_replan import pygame_visualizer
from ma_replan.paths import MULTI_ROBOT_CONFIG, MULTI_ROBOT_SCENARIOS, OUTPUT_DIR, RL_CONFIG, load_yaml, output_file
from ma_replan.sparse_path import SparseGlobalPlanner, path_length
from ma_replan.video import side_by_side
from navigation_stack_py.gym_env import NavigationStackEnv

SCENARIO = MULTI_ROBOT_SCENARIOS[0]  # (1, 1) -> (24, 24), no moving obstacles


def run(sparse: bool, method: str, max_edge: float, seed: int, out_dir: str) -> str:
    navigation_config = load_yaml(MULTI_ROBOT_CONFIG)["navigation"]
    env = NavigationStackEnv(
        navigation_config=navigation_config,
        scenario_list=[load_yaml(SCENARIO)],
        rl_config=load_yaml(RL_CONFIG),
        seed=seed,
        visualize_mode="none",
        save_visualized_data=True,
    )
    if sparse:
        common = navigation_config["common"]
        env._global_planner = SparseGlobalPlanner(
            env._global_planner, common["robot_radius"] + common["inflation_radius"], max_edge
        )
    np.random.seed(seed)  # the same Dijkstra ties in both runs

    frames = []
    env.reset()
    for _ in range(env.get_max_steps()):
        _, _, done, info = env.step(getattr(env, method)())
        frames.extend(info["visualized_data_list"])
        if done:
            break

    data = info["data"]
    traj = np.array([frame["robot_state"].pos for frame in frames])
    name = "sparse" if sparse else "dense"
    print(
        f"{name:6s}: reach goal {data['reach_goal']}, collision {data['collision']}, goal time {data['goal_time']} s, "
        f"traveled {path_length(traj):.2f} m, replans {data['num_update_global_planner']}, "
        f"reference path points {len(frames[0]['global_path'])}"
        + (f", waypoints per plan {env._global_planner.num_waypoints}" if sparse else "")
    )

    pkl_path = output_file(out_dir, "replay", f"{method}_{name}_data.pkl")
    map_path = output_file(out_dir, "replay", "map.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(frames, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(map_path, "wb") as f:
        pickle.dump(env.get_static_map_polygons(), f, protocol=pickle.HIGHEST_PROTOCOL)
    video_path = output_file(out_dir, "videos", f"{method}_{name}.mp4")
    pygame_visualizer.main(pkl_path, map_pkl=map_path, save_path=video_path, headless=True)
    return video_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, default="no_replan", help="replanning method of when2replan's env")
    parser.add_argument("--max_edge", type=float, default=5.0, help="maximum edge length of the waypoint graph [m]")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default=str(OUTPUT_DIR / "sparse_path"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dense_video = run(False, args.method, args.max_edge, args.seed, args.out_dir)
    sparse_video = run(True, args.method, args.max_edge, args.seed, args.out_dir)
    save_path = output_file(args.out_dir, "videos", f"{args.method}_dense_vs_sparse.mp4")
    side_by_side(dense_video, sparse_video, save_path)
    print(f"Saved {dense_video}, {sparse_video}, {save_path}")


if __name__ == "__main__":
    main()
