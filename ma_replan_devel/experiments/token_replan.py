"""
    Who replans: the merit token of DMA-RRT in when2replan's multi robot run
    (formerly DMA-RRT/implementation/experiments/when2replan_merit_multi_robot.py)

    Four robots on the sixteen pillar map swap corners (ma_replan/multi_robot.py, no moving obstacles, the other
    robots are seen by lidar), or 2 to 8 robots with --robots: robots 4-7 start in the middle of the edges.
    Instead of RL or a rule deciding when each robot replans, a token decides who (ma_replan/merit_token.py).

    The variants combine the replanning method and the start of the new path:
      time_current:     when2replan's time_based_replan, every robot replans every 1 s from its position (baseline)
      time_committed:   the same, from the predicted position
      merit_current:    the token, from the position
      merit_committed:  the token, from the predicted position (DMA-RRT like)
      merit_shared:     merit_committed, and the robot that replans broadcasts its path with its start time, which the
                        others keep out of in Dijkstra and DWA (ma_replan/shared_plans.py). A path in
                        conflict with a shared plan costs CONFLICT_PENALTY more in the bids
      merit_measured, rr_measured: *_shared with the speed of each other robot measured over the last second,
                        instead of SPEED for all
      rr_committed, rr_shared: the same with a round-robin token (the baseline of Sec. 7.2.1 of DMA-RRT): the token
                        goes to the next active robot in a fixed order, whatever the bids. The holder still replans only
                        if its bid is above 0

    --timing tracker: the times along the shared paths and the own paths come from a rollout of a unicycle
    tracker (ma_replan/unicycle_tracker.py) instead of SPEED

    --positions none: the predictions along the shared paths start at the start time of the path (sent with it), not
    at the exact position of the robot read every step, as in DMA-RRT (shared_plans.POSITIONS). Not with *_measured
    --positions visible: from the exact position only while the lidar sees the robot, out of sight from where and
    when it was last seen (or from the start of a newer path). Not with *_measured

    --planner hybrid_astar: Hybrid A* (ma_replan/hybrid_astar.py) instead of the Dijkstra global planner, forward
    arcs with a minimum turning radius, for every variant

    --dwa unicycle|recovery|unicycle_recovery: options of DWA (ma_replan/dwa_options.py), no lateral motion and/or
    turning in place towards the path when no forward candidate is chosen. The results then have dwa_recovery_steps

    Outputs: outputs/token_replan/<N>robot[_speed<S>][_tie<rule>][_timing<T>][_positions<P>][_planner<G>][_dwa<D>]/{results,videos,token,grid,replay}/

    Run from ma_replan_devel (or scripts/run_token_replan.sh):
    python3 -m experiments.token_replan
    python3 -m experiments.token_replan --variants merit_committed --seed 1
    python3 -m experiments.token_replan --variants time_current merit_committed merit_shared
    python3 -m experiments.token_replan --robots 8 --variants time_current merit_shared rr_shared
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import pickle
import threading
from typing import Optional

import numpy as np
import yaml

from ma_replan import shared_plans as shared
from ma_replan.committed_start import CommittedStartPlanner, LocalPlannerRecorder
from ma_replan.merit_token import (BLOCKED_PENALTY, MIN_IMPROVEMENT, TOKEN_METHODS, MeritToken, PostingPlanner,
                                   compute_bid)
from ma_replan.paths import (MULTI_ROBOT_CONFIG, MULTI_ROBOT_SCENARIOS, OUTPUT_DIR, RL_CONFIG, load_yaml,
                             output_file)
from ma_replan.video import grid_video

# robot 0 and the others in robot 0's video, the colors of when2replan's visualizer
ROBOT_COLORS = ["#2c962c", "#8c564b", "#e377c2", "#17becf", "#28288c", "#00806e", "#6e6e6e", "#8c1450"]
VARIANTS = ["time_current", "time_committed", "merit_current", "merit_committed", "merit_shared", "rr_committed",
            "rr_shared", "merit_measured", "rr_measured"]


def run_robot(robot_id, method, committed, env, recorder, planner, token, exchanger, results, cycle_steps, safe_dist,
              board=None, clock=None, num_robots=0):
    """
    run_multi_robot.run_robot with the replanning method of the variant
    """
    exchanger.acquire(robot_id)
    try:
        frames, log = [], []
        min_dist = np.inf
        recorder.clear()
        if clock is not None:
            clock[0] = 0
        env.reset()
        done = False
        while not done and env._step_count < env.get_max_steps():
            step = env._step_count
            if method in TOKEN_METHODS:
                action = 0
                if step % cycle_steps == 0:
                    cycle = step // cycle_steps
                    holder = token.holder(cycle)
                    bid, cost_current, cost_new, is_blocked, is_conflict = compute_bid(
                        env, recorder, planner, committed, safe_dist, board, robot_id, num_robots, clock
                    )
                    token.post_bid(cycle, robot_id, bid)
                    if holder == robot_id and bid > 0.0:
                        action = 1
                        token.replans.setdefault(cycle, []).append(robot_id)
                    log.append(dict(cycle=cycle, holder=holder, bid=round(float(bid), 2), replan=action,
                                    blocked=is_blocked, conflict=is_conflict, cost_current=round(float(cost_current), 2),
                                    cost_new=round(float(cost_new), 2)))
            else:
                action = env.time_based_replan()
            _, _, done, info = env.step(action)
            frames.extend(info["visualized_data_list"])
            min_dist = min(min_dist, env.get_dist_to_other_robots())
        token.done_step[robot_id] = env._step_count
        if board is not None:
            board.done_step[robot_id] = clock[0]

        final_state = env.get_robot_state()
        all_done = False
        while not all_done:
            _, all_done = exchanger.exchange(robot_id, final_state, is_done=True)
        data = dict(info["data"])
        data["min_dist_to_other_robots"] = min_dist
        results[robot_id] = (data, frames, final_state, log)
    except Exception as e:
        exchanger.abort()
        results[robot_id] = e
    finally:
        exchanger.release(robot_id)


def run_variant(variant: str, seed: int, out_dir: str, num_robots: int = 4, video: bool = True,
                speed: Optional[float] = None, tie_break: Optional[str] = None,
                timing: Optional[str] = None, positions: Optional[str] = None,
                planner: Optional[str] = None, dwa: Optional[str] = None) -> Optional[str]:
    """
    :param speed: assumed speed along the shared paths instead of shared.SPEED, for this robot's own path too
    :param tie_break: shared.TIE_BREAK instead of the default
    :param timing: shared.TIMING instead of the default ("tracker": times from ma_replan/unicycle_tracker.py)
    :param positions: shared.POSITIONS instead of the default ("none": the predictions do not use the positions)
    :param planner: "hybrid_astar": ma_replan/hybrid_astar.py instead of the global planner of the config (Dijkstra)
    :param dwa: an option of ma_replan/dwa_options.py for DWA, None: DWA as it is
    """
    if planner not in (None, "dijkstra", "hybrid_astar"):
        raise ValueError(f"unknown planner {planner}")
    use_hybrid_astar = planner == "hybrid_astar"  # the loop below reuses the name planner
    if dwa is not None:
        from ma_replan.dwa_options import OPTIONS as DWA_OPTIONS
        if dwa not in DWA_OPTIONS:
            raise ValueError(f"unknown dwa option {dwa}")
    dwa_stats = []
    if positions is not None:
        if positions != "exact" and variant.endswith("_measured"):
            raise ValueError(f"a measured speed needs the exact positions, not with positions {positions}")
        shared.POSITIONS = positions
    if timing is not None:
        shared.TIMING = timing
    if speed is not None:
        shared.SPEED = speed
    if tie_break is not None:
        shared.TIE_BREAK = tie_break
    from ma_replan import multi_robot as mr
    from ma_replan import pygame_visualizer
    from stable_baselines3.common.utils import set_random_seed

    method, start = variant.split("_")
    is_shared = start in ("shared", "measured")
    committed = start in ("committed", "shared", "measured")
    navigation_config = load_yaml(MULTI_ROBOT_CONFIG)["navigation"]
    common = navigation_config["common"]
    cycle_steps = common["global_planner_calculation_interval"]
    safe_dist = common["robot_radius"] + common["inflation_radius"]

    set_random_seed(seed)
    exchanger = mr.RobotStateExchanger(num_robots, seed)
    token = MeritToken(num_robots, seed, cycle_steps, round_robin=method == "rr")
    board = shared.PlanBoard(num_robots, common["control_interval_time"]) if is_shared else None
    clocks = [[0] for _ in range(num_robots)]
    envs, recorders, planners, trackers = [], [], [], []
    for robot_id, scenario in enumerate(MULTI_ROBOT_SCENARIOS[:num_robots]):
        env = mr.MultiRobotNavigationStackEnv(
            robot_id=robot_id, exchanger=exchanger, strict_robot_collision=False,
            navigation_config=navigation_config, scenario_list=[load_yaml(scenario)], seed=seed,
            visualize_mode="none", rl_config=load_yaml(RL_CONFIG), save_visualized_data=True,
        )
        env.seed(seed)
        heading = None
        if use_hybrid_astar:
            from ma_replan.hybrid_astar import HeadingProvider, HybridAStarPlanner

            heading = HeadingProvider(env)
            env._global_planner = HybridAStarPlanner(navigation_config, heading_fn=heading)
        if dwa is not None:
            from ma_replan.dwa_options import apply_dwa_option

            dwa_stats.append(apply_dwa_option(env._local_planner, dwa))
        mode = "committed" if committed else "current"
        if is_shared:
            clock = clocks[robot_id]
            tracker = shared.SpeedTracker(robot_id, num_robots, board, env, clock, measured=start == "measured")
            trackers.append(tracker)
            shared.count_steps(env._simulator, clock, tracker)
            shared.patch_dwa(env._local_planner, robot_id, num_robots, board, env, clock, tracker)
            recorder = LocalPlannerRecorder(env._local_planner)
            timed = shared.TimedDijkstra(env._global_planner, robot_id, num_robots, board, env, clock, tracker)
            planner = PostingPlanner(timed, recorder, mode, cycle_steps - 1, robot_id=robot_id, board=board, clock=clock)
        else:
            recorder = LocalPlannerRecorder(env._local_planner)
            planner = CommittedStartPlanner(env._global_planner, recorder, mode, cycle_steps - 1)
        if heading is not None:
            heading.recorder = recorder
        env._local_planner = recorder
        env._global_planner = planner
        envs.append(env)
        recorders.append(recorder)
        planners.append(planner)

    results = [None] * num_robots
    threads = [
        threading.Thread(
            target=run_robot,
            args=(i, method, committed, envs[i], recorders[i], planners[i], token, exchanger, results, cycle_steps,
                  safe_dist, board, clocks[i] if is_shared else None, num_robots),
        )
        for i in range(num_robots)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for result in results:
        if isinstance(result, Exception):
            raise result

    # same frame handling as run_multi_robot.run: park the robots that are done, add the others to every frame
    num_frames = max(len(frames) for _, frames, _, _ in results)
    for _, frames, final_state, _ in results:
        frames.extend([mr.get_parked_frame(frames[-1], final_state) for _ in range(num_frames - len(frames))])
    frames = results[0][1]
    for k, frame in enumerate(frames):
        frame["other_robots"] = [mr.get_robot_frame(j, results[j][1][k]) for j in range(1, num_robots)]

    video_path = None
    if video:
        pkl_path = output_file(out_dir, "replay", f"{variant}_seed{seed}_data.pkl")
        map_path = output_file(out_dir, "replay", f"{variant}_seed{seed}_map.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(frames, f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(map_path, "wb") as f:
            pickle.dump(envs[0].get_static_map_polygons(), f, protocol=pickle.HIGHEST_PROTOCOL)
        video_path = output_file(out_dir, "videos", f"{variant}_seed{seed}.mp4")
        pygame_visualizer.main(pkl_path, map_pkl=map_path, save_path=video_path, headless=True)

    lines = [f"== {variant} ({num_robots} robots, seed {seed})"]
    summary = []
    for robot_id, (data, _, _, log) in enumerate(results):
        outcome = "goal" if data["reach_goal"] else "collision" if data["collision"] else "timeout"
        lines.append(
            f"robot {robot_id}: {outcome:9s} time {data['time']:5.1f} s, replans {data['num_update_global_planner']:3d}, "
            f"travel {data['travel_distance']:5.1f} m, min distance to other robots {data['min_dist_to_other_robots']:.2f} m"
        )
        summary.append(dict(robot=robot_id, outcome=outcome, time=float(data["time"]),
                            replans=int(data["num_update_global_planner"]), travel=float(data["travel_distance"]),
                            min_dist=float(data["min_dist_to_other_robots"]), cycles=log))
        if trackers:
            summary[-1]["prediction_errors"] = {
                float(h): [round(e, 3) for e in trackers[robot_id].errors[h]] for h in shared.ERROR_HORIZONS
            }
        if dwa_stats:
            stats = dwa_stats[robot_id]
            summary[-1]["dwa_recovery_steps"] = 0 if stats is None else int(stats.steps)
    if method in TOKEN_METHODS:
        holders = [token.holder(c) for c in sorted(token.bids)]
        counts = {r: holders.count(r) for r in range(num_robots)}
        replans = {r: sum(r in v for v in token.replans.values()) for r in range(num_robots)}
        lines.append(f"token held (cycles): {counts}, replanned with it: {replans}, cycles: {len(holders)}")
    if board is not None:
        repairs = [p._planner.num_repairs for p in planners]
        lines.append(f"messages: {board.num_messages} plans, {board.num_floats * 4 / 1000:.1f} kB as float32, "
                     f"Dijkstra repairs around shared plans per robot: {repairs}")
        errors = {h: np.concatenate([t.errors[h] for t in trackers]) for h in shared.ERROR_HORIZONS}
        lines.append("prediction error of the other robots: " + ", ".join(
            f"{h:.0f} s ahead mean {np.mean(e):.2f} m, 90% {np.percentile(e, 90):.2f} m" for h, e in errors.items()))
        if video:
            plot_token(token, results, num_robots, output_file(out_dir, "token", f"{variant}_seed{seed}_token.png"))
    with open(output_file(out_dir, "results", f"{variant}_seed{seed}.yaml"), "w") as f:
        yaml.safe_dump(summary, f, sort_keys=False)
    print("\n".join(lines), flush=True)
    return video_path


def plot_token(token: MeritToken, results, num_robots: int, save_path: str) -> None:
    """
    Timeline of the token: holder, bids and replans of every cycle
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ROBOT_COLORS
    cycles = sorted(token.bids)
    fig, (ax, ax_bid) = plt.subplots(2, 1, figsize=(14, 6.5 + 0.4 * max(num_robots - 4, 0)), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1, 1.3]))
    for c in cycles:
        holder = token.holder(c)
        if holder is not None:
            ax.add_patch(plt.Rectangle((c - 0.45, holder - 0.4), 0.9, 0.8, color=colors[holder], alpha=0.35))
        for r in token.replans.get(c, []):
            ax.plot(c, r, "*", color="black", ms=11)
    for r in range(num_robots):
        log = results[r][3]
        xs = [e["cycle"] for e in log]
        ax_bid.plot(xs, [e["bid"] for e in log], "-o", ms=3, color=colors[r], label=f"robot {r}")
        blocked = [e["cycle"] for e in log if e["blocked"]]
        ax_bid.plot(blocked, [-3] * len(blocked), "|", ms=10, color=colors[r])
        if log:
            ax.plot([log[-1]["cycle"] + 0.6], [r], ">", color=colors[r], ms=8)
    ax.set_yticks(range(num_robots), [f"robot {r}" for r in range(num_robots)])
    ax.set_ylim(-0.6, num_robots - 0.4)
    ax.set_title("token holder of each 1 s cycle (shaded), replans (*), end of the robot's run (>)", loc="left")
    ax_bid.set_ylabel("bid = improvement [m]")
    ax_bid.set_xlabel("cycle = time [s]")
    ax_bid.set_yscale("symlog", linthresh=5)
    ax_bid.set_title(f"bids (0 below {MIN_IMPROVEMENT} m, about {BLOCKED_PENALTY:.0f} when the current path is blocked), "
                     "| at the bottom: current path blocked", loc="left")
    ax_bid.legend(loc="upper right", fontsize=8)
    ax_bid.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=100)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=VARIANTS[:4], choices=VARIANTS)
    parser.add_argument("--robots", type=int, default=4, choices=range(2, 9), help="robots 0 to N - 1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default=None,
                        help="default: outputs/token_replan/<N>robot, <N>robot_speed<S> with --speed")
    parser.add_argument("--no_video", action="store_true", help="only the results, faster")
    parser.add_argument("--speed", type=float, default=None,
                        help=f"assumed speed along the shared paths [m/s], default {shared.SPEED}")
    parser.add_argument("--tie_break", type=str, default=None, choices=("order", "distance"),
                        help=f"conflicts at the same time in TimedDijkstra, default {shared.TIE_BREAK}")
    parser.add_argument("--timing", type=str, default=None, choices=("speed", "tracker"),
                        help=f"times along the shared and own paths, default {shared.TIMING}")
    parser.add_argument("--positions", type=str, default=None, choices=("exact", "none", "visible"),
                        help=f"where the predictions along the shared paths start, default {shared.POSITIONS}")
    parser.add_argument("--planner", type=str, default=None, choices=("dijkstra", "hybrid_astar"),
                        help="global planner, default the config's (Dijkstra)")
    parser.add_argument("--dwa", type=str, default=None, choices=("unicycle", "recovery", "unicycle_recovery"),
                        help="option of DWA (ma_replan/dwa_options.py), default DWA as it is")
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = os.path.join(OUTPUT_DIR, "token_replan", f"{args.robots}robot")
        if args.speed is not None:
            args.out_dir += f"_speed{args.speed:g}"
        if args.tie_break is not None and args.tie_break != "order":
            args.out_dir += f"_tie{args.tie_break}"
        if args.timing is not None and args.timing != "speed":
            args.out_dir += f"_timing{args.timing}"
        if args.positions is not None and args.positions != "exact":
            args.out_dir += f"_positions{args.positions}"
        if args.planner is not None and args.planner != "dijkstra":
            args.out_dir += f"_planner{args.planner}"
        if args.dwa is not None:
            args.out_dir += f"_dwa{args.dwa}"

    # one process per variant: the robots of a run share threads and the numpy global random state
    with multiprocessing.get_context("spawn").Pool(len(args.variants)) as pool:
        videos = pool.starmap(
            run_variant,
            [(v, args.seed, args.out_dir, args.robots, not args.no_video, args.speed, args.tie_break, args.timing,
              args.positions, args.planner, args.dwa) for v in args.variants],
        )
    if not args.no_video and len(videos) in (3, 4):
        save_path = output_file(args.out_dir, "grid", f"grid_{'_'.join(args.variants)}_seed{args.seed}.mp4"
                                 if len(videos) == 3 else f"grid_seed{args.seed}.mp4")
        grid_video(videos, args.variants, save_path)
        print(f"Saved {save_path}")


if __name__ == "__main__":
    main()
