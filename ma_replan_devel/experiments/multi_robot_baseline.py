"""
    when2replan's replanning methods (rl_based_replan, time_based_replan, ...) on every robot of a multi robot run
    (formerly scripts/run_multi_robot.py). The baseline the DMA-RRT variants of experiments/token_replan.py are
    compared with. The env classes are in ma_replan/multi_robot.py.

    Outputs: outputs/multi_robot_baseline/<N>robot/<seed>/<method>/{csv,pkl,video}/

    Run from ma_replan_devel (or scripts/run_multi_robot_baseline.sh), Hydra overrides as in when2replan:
    python3 -m experiments.multi_robot_baseline run.num_robots=4
    python3 -m experiments.multi_robot_baseline run.num_robots=4 run.seeds=[0,1] \
        run.method_list=[rl_based_replan,time_based_replan]
"""
from typing import List, Tuple

import os
import pickle
import threading
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import yaml

from navigation_stack_py.utils import DataLogger

from stable_baselines3 import PPO, A2C
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.monitor import Monitor
from navigation_stack_py.rl_modules.dqn.dqn import DQN

from ma_replan import pygame_visualizer
from ma_replan.multi_robot import (MAX_NUM_ROBOTS, MultiRobotNavigationStackEnv, RobotStateExchanger, get_parked_frame,
                                   get_robot_frame)
from ma_replan.paths import DEVEL_DIR, REPO_DIR

from omegaconf import OmegaConf, DictConfig
import hydra


class RunParameters:
    """
    The run parameters of when2replan's HyperParameters (scripts/utils.py, mode "run"), with the paths of
    ma_replan_devel: log_dir, rl_config and the scenarios relative to ma_replan_devel, model_path to the repo
    """

    def __init__(self, config: dict):
        run = config["run"]
        self.log_dir = str(DEVEL_DIR / run["log_dir"])
        os.makedirs(self.log_dir, exist_ok=True)
        self.saved_model_path = str(REPO_DIR / run["model_path"])
        self.rl_algorithm = run["rl_algorithm"]
        with open(DEVEL_DIR / run["rl_config"], "r") as f:
            self.rl_config = yaml.safe_load(f)
        self.navigation_scenario_list = []
        for path in run["navigation_scenarios"]:
            with open(DEVEL_DIR / path, "r") as f:
                self.navigation_scenario_list.append(yaml.safe_load(f))
        self.navigation_config = config["navigation"]
        self.method_list = run["method_list"]
        self.seeds = run["seeds"]
        self.save_animation = run["save_animation"]
        self.save_figure = run["save_figure"]
        self.view_animation = run["view_animation"]
        self.visualize_mode = run["visualize_mode"]
        self.movie_type = run["movie_type"]
        self.strict_robot_collision = run["strict_robot_collision"]


def load_model(method_name: str, params: RunParameters, env, seed: int):
    if method_name != "rl_based_replan":
        return None

    model_path = params.saved_model_path
    # check existence of model
    if not os.path.exists(model_path):
        raise Exception("Model does not exist: {}".format(model_path))
    if params.rl_algorithm == "DQN":
        model = DQN.load(model_path, env=env, seed=seed)
    elif params.rl_algorithm == "PPO":
        model = PPO.load(model_path)
    elif params.rl_algorithm == "A2C":
        model = A2C.load(model_path)
    else:
        raise Exception("Unknown model: {}".format(params.rl_algorithm))
    return model


def run_robot(
    robot_id: int,
    method_name: str,
    env,
    model,
    params: RunParameters,
    csv_logger: DataLogger,
    exchanger: RobotStateExchanger,
    results: List,
):
    """
    Run one robot until done, then keep it at the final pose as an obstacle until all robots are done
    """
    exchanger.acquire(robot_id)
    try:
        traj_data_list = []
        min_dist_to_other_robots = np.inf

        obs = env.reset()
        for i in range(env.get_max_steps()):
            if method_name == "rl_based_replan":
                action, _ = model.predict(obs, deterministic=True)
            else:
                action = getattr(env, method_name)()

            obs, reward, done, info = env.step(action)

            # data log
            data = info["data"]
            data["robot_id"] = robot_id
            data["dist_to_other_robots"] = env.get_dist_to_other_robots()
            data["robot_collision"] = int(env.is_robot_collision())
            min_dist_to_other_robots = min(
                min_dist_to_other_robots, data["dist_to_other_robots"]
            )

            # log q_values
            if method_name == "rl_based_replan":
                if params.rl_algorithm == "DQN":
                    q_value = model.get_q_value(obs)
                    for j in range(len(q_value[0])):
                        data["q_value_{}".format(j)] = q_value[0][j].item()

            csv_logger.log(data)

            # visualize data
            traj_data_list.extend(info["visualized_data_list"])

            if done:
                break

        # stay at the final pose until all robots are done
        final_state = env.get_robot_state()
        all_done = False
        while not all_done:
            _, all_done = exchanger.exchange(robot_id, final_state, is_done=True)

        data["min_dist_to_other_robots"] = min_dist_to_other_robots
        results[robot_id] = (data, traj_data_list, final_state)
    except Exception as e:
        exchanger.abort()
        results[robot_id] = e
    finally:
        exchanger.release(robot_id)


def run(method_name: str, params: RunParameters, seed: int):
    print("Running {}...".format(method_name))
    print("Seed: {}".format(seed))
    # robots run in threads, so online rendering is not supported; the mp4 is rendered offline from the logged data
    if params.view_animation or params.save_figure or params.visualize_mode != "none":
        raise ValueError(
            "Multi robot run supports only run.visualize_mode=none, view_animation=False, and save_figure=False"
        )
    if params.save_animation and params.movie_type != "mp4":
        raise ValueError("Only movie_type=mp4 is supported, use mp4_to_gif.sh for gif")

    # one robot per scenario
    num_robots = len(params.navigation_scenario_list)
    if num_robots < 2 or num_robots > MAX_NUM_ROBOTS:
        raise ValueError(
            "Multi robot run supports 2 to {} robots, got {}".format(
                MAX_NUM_ROBOTS, num_robots
            )
        )
    set_random_seed(seed)
    exchanger = RobotStateExchanger(num_robots, seed)

    # log files are organized as <seed>/<method>/csv, <seed>/<method>/pkl, and <seed>/<method>/video
    save_dir = os.path.join(params.log_dir, str(seed), method_name)
    csv_dir = os.path.join(save_dir, "csv")
    pkl_dir = os.path.join(save_dir, "pkl")
    video_dir = os.path.join(save_dir, "video")
    for log_dir in [csv_dir, pkl_dir, video_dir]:
        os.makedirs(log_dir, exist_ok=True)

    env_list = []
    model_list = []
    csv_logger_list = []
    for robot_id, scenario in enumerate(params.navigation_scenario_list):
        env = MultiRobotNavigationStackEnv(
            robot_id=robot_id,
            exchanger=exchanger,
            strict_robot_collision=params.strict_robot_collision,
            navigation_config=params.navigation_config,
            scenario_list=[scenario],
            seed=seed,
            visualize_mode=params.visualize_mode,
            rl_config=params.rl_config,
            save_visualized_data=True,
        )
        env.seed(seed)
        env.action_space.seed(seed)
        env = Monitor(env, allow_early_resets=True)
        env_list.append(env)
        model_list.append(load_model(method_name, params, env, seed))

        csv_name = method_name + "_robot" + str(robot_id) + ".csv"
        csv_logger_list.append(DataLogger(os.path.join(csv_dir, csv_name)))

    # run all robots at the same time
    results = [None] * num_robots
    threads = [
        threading.Thread(
            target=run_robot,
            args=(
                robot_id,
                method_name,
                env_list[robot_id],
                model_list[robot_id],
                params,
                csv_logger_list[robot_id],
                exchanger,
                results,
            ),
        )
        for robot_id in range(num_robots)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    # raise the original error, not the broken barrier error of the other robots
    errors = [r for r in results if isinstance(r, Exception)]
    for error in errors:
        if not isinstance(error, threading.BrokenBarrierError):
            raise error
    if len(errors) > 0:
        raise errors[0]

    # frame k of every robot is the same simulator step,
    # robots that are done stay at the final pose until the last robot is done, so all videos have the same length
    num_frames = max(len(traj_data_list) for _, traj_data_list, _ in results)
    for _, traj_data_list, final_state in results:
        last_frame = traj_data_list[-1]
        traj_data_list.extend(
            [
                get_parked_frame(last_frame, final_state)
                for _ in range(num_frames - len(traj_data_list))
            ]
        )

    # save map with pickle
    static_map_polygons = getattr(env_list[0], "get_static_map_polygons")()
    map_poligon_path = os.path.join(pkl_dir, "map.pkl")
    f = open(map_poligon_path, "wb")
    pickle.dump(static_map_polygons, f, protocol=pickle.HIGHEST_PROTOCOL)
    f.close()

    render_jobs = []
    for robot_id, (data, traj_data_list, _) in enumerate(results):
        csv_logger_list[robot_id].save()

        # add the other robots to every frame to render them as robots with their paths
        for k, visualized_data in enumerate(traj_data_list):
            visualized_data["other_robots"] = [
                get_robot_frame(other_id, other_traj[k])
                for other_id, (_, other_traj, _) in enumerate(results)
                if other_id != robot_id
            ]

        # save traj data with pickle for visualization
        traj_data_name = method_name + "_robot" + str(robot_id) + "_data.pkl"
        traj_data_path = os.path.join(pkl_dir, traj_data_name)
        f = open(traj_data_path, "wb")
        pickle.dump(traj_data_list, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.close()

        # the movie is rendered offline from the logged data after all robots are saved
        movie_name = (
            method_name + "_robot" + str(robot_id) + "_" + str(seed) + "." + params.movie_type
        )
        render_jobs.append((traj_data_path, os.path.join(video_dir, movie_name)))

        print(
            "Robot {}: reach goal: {}, collision: {} (with robot: {}), goal time [s]: {}, SGT: {:.3f}, replan count: {}, min distance to other robots [m]: {:.2f}".format(
                robot_id,
                data["reach_goal"],
                data["collision"],
                data["robot_collision"],
                data["goal_time"],
                data["SGT"],
                data["num_update_global_planner"],
                data["min_dist_to_other_robots"],
            )
        )

    if params.save_animation:
        render_movies(render_jobs, map_poligon_path)


def render_movie(traj_data_path: str, map_pkl: str, save_path: str):
    pygame_visualizer.main(
        traj_data_path, map_pkl=map_pkl, save_path=save_path, headless=True
    )


def render_movies(render_jobs: List[Tuple[str, str]], map_pkl: str):
    """
    Render the movies of all robots in parallel, one process per movie
    """
    print("Rendering {} movies...".format(len(render_jobs)))
    # spawn, not fork, because the parent process has torch and threads
    with ProcessPoolExecutor(
        max_workers=min(len(render_jobs), os.cpu_count()),
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        futures = [
            executor.submit(render_movie, traj_data_path, map_pkl, save_path)
            for traj_data_path, save_path in render_jobs
        ]
        # raise the error of a failed rendering
        for future in futures:
            future.result()


def run_all(params: RunParameters):
    for seed in params.seeds:
        for method_name in params.method_list:
            run(method_name, params, seed)


@hydra.main(
    config_name="multi_robot.yaml", config_path="../config/run", version_base=None
)
def main(cfg: DictConfig):
    config = OmegaConf.to_container(cfg, resolve=True)
    params = RunParameters(config)
    num_robots = config["run"]["num_robots"]
    if num_robots > len(params.navigation_scenario_list):
        raise ValueError(
            "num_robots={} but only {} navigation_scenarios are given".format(
                num_robots, len(params.navigation_scenario_list)
            )
        )
    params.navigation_scenario_list = params.navigation_scenario_list[:num_robots]
    run_all(params)


if __name__ == "__main__":
    main()
