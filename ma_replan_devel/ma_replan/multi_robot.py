"""
    when2replan with several robots in the same map (from scripts/run_multi_robot.py)

    Each robot has its own navigation stack (global planner, local planner, and replanning method)
    and only knows the other robots through its lidar, i.e., they are drawn as moving obstacles in its simulator.
    The robots run in separate threads and are synchronized at every simulator step,
    so a replanning action (which rolls out several steps inside env.step) is handled the same as in the single robot env.
    Only one robot computes at a time (the others wait at the synchronization) and each robot has its own numpy global
    random state, because the Dijkstra path extraction of pymap2d breaks ties with the numpy global random generator,
    so sharing it between robots makes the paths depend on the thread timing.

    Used by experiments/multi_robot_baseline.py (when2replan's replanning methods on every robot) and
    experiments/token_replan.py (a DMA-RRT token decides who replans).
"""
from typing import List, Tuple

import threading
import numpy as np

from navigation_stack_py.gym_env import NavigationStackEnv
from navigation_stack_py.simulator import Simulator
from navigation_stack_py.common import AgentState, MovingObstacle, MotionModel, Shape

# the visualizer has a distinct color for up to this number of robots
MAX_NUM_ROBOTS = 8


class RobotStateExchanger:
    """
    Exchange robot states between the robot threads at every simulator step
    A robot thread computes only while holding the compute lock, which is released while waiting for the other robots.
    The numpy global random state of the robot is swapped in while holding the lock.
    """

    def __init__(self, num_robots: int, seed: int):
        self._states: List[AgentState] = [None] * num_robots
        self._dones: List[bool] = [False] * num_robots
        self._barrier = threading.Barrier(num_robots)
        self._compute_lock = threading.Lock()

        # independent numpy global random state per robot
        self._random_states = []
        for robot_id in range(num_robots):
            np.random.seed([seed, robot_id])
            self._random_states.append(np.random.get_state())

    def acquire(self, robot_id: int):
        self._compute_lock.acquire()
        np.random.set_state(self._random_states[robot_id])

    def release(self, robot_id: int):
        self._random_states[robot_id] = np.random.get_state()
        self._compute_lock.release()

    def exchange(
        self, robot_id: int, state: AgentState, is_done: bool = False
    ) -> Tuple[List[AgentState], bool]:
        """
        Publish own state and get the states of the other robots at the same simulator step
        return: states of the other robots, whether all robots are done
        """
        self._states[robot_id] = state
        self._dones[robot_id] = is_done

        # let the other robots compute while waiting
        self.release(robot_id)
        try:
            # wait until all robots have moved
            self._barrier.wait()
            other_states = [s for i, s in enumerate(self._states) if i != robot_id]
            all_done = all(self._dones)

            # wait until all robots have read before the next write
            self._barrier.wait()
        finally:
            self.acquire(robot_id)

        return other_states, all_done

    def abort(self):
        # release the other threads if a robot fails
        self._barrier.abort()


class MultiRobotSimulator(Simulator):
    """
    Simulator of one robot, the other robots are added as moving obstacles
    If strict_robot_collision, robots collide when the distance between their centers is less than 2 * robot_radius.
    Otherwise only the collision check on the grid map is used, which detects it only below about 1.6-1.7 m for 1.0 m radius.
    """

    def __init__(
        self,
        robot_id: int,
        exchanger: RobotStateExchanger,
        strict_robot_collision: bool,
    ) -> None:
        super().__init__()
        self._robot_id = robot_id
        self._exchanger = exchanger
        self._strict_robot_collision = strict_robot_collision
        self._other_robots: List[MovingObstacle] = []
        self._is_robot_collision = False
        self._prev_is_robot_collision = False

    def reset(self, params):
        # the other robots are unknown until the first step, start poses should be far from each other
        self._other_robots = []
        self._is_robot_collision = False
        self._prev_is_robot_collision = False
        return super().reset(params)

    def step(self, control_cmd) -> Tuple:
        # the env checks collision on the observation from before this step, so keep its robot collision flag
        self._prev_is_robot_collision = self._is_robot_collision
        return super().step(control_cmd)

    def is_robot_collision(self) -> bool:
        """
        Robot collision flag of the observation the env used in its last step
        """
        return self._prev_is_robot_collision

    def get_dist_to_other_robots(self) -> float:
        if len(self._other_robots) == 0:
            return np.inf
        return min(
            np.linalg.norm(robot.pos - self._robot_state.pos)
            for robot in self._other_robots
        )

    def _update_moving_obstacles(self, obs_list: List) -> List:
        # Simulator.step calls this after the robot has moved and before the obstacle map is generated,
        # so the other robots are updated here to the same time step as this robot
        other_states, _ = self._exchanger.exchange(self._robot_id, self._robot_state)
        self._other_robots = [self._state_to_obstacle(s) for s in other_states]

        return super()._update_moving_obstacles(obs_list)

    def _observe(self, robot_state: AgentState, min_dist_to_moving_obs: float):
        observation = super()._observe(robot_state, min_dist_to_moving_obs)

        # strict robot collision check by the distance between the robot centers
        self._is_robot_collision = (
            self._strict_robot_collision
            and self.get_dist_to_other_robots() < 2.0 * self.ROBOT_RADIUS
        )
        if self._is_robot_collision:
            observation = observation._replace(is_collision=True)

        return observation

    def _generate_obstacle_map(self, static_obstacle_map, moving_obstacles: List):
        return super()._generate_obstacle_map(
            static_obstacle_map, moving_obstacles + self._other_robots
        )

    def _state_to_obstacle(self, state: AgentState) -> MovingObstacle:
        return MovingObstacle(
            pos=state.pos,
            yaw=state.yaw,
            linear_vel=state.linear_vel,
            target_vel=state.linear_vel,
            angular_vel=state.angular_vel,
            shape=Shape.CIRCLE,
            size=np.array([self.ROBOT_RADIUS, 0.0]),
            motion_model=MotionModel.POINT_MASS_MODEL,
        )


class MultiRobotNavigationStackEnv(NavigationStackEnv):
    """
    NavigationStackEnv of one robot among multiple robots
    """

    def __init__(
        self,
        robot_id: int,
        exchanger: RobotStateExchanger,
        strict_robot_collision: bool,
        **kwargs
    ):
        super().__init__(**kwargs)
        # replace the single robot simulator
        self._simulator = MultiRobotSimulator(
            robot_id, exchanger, strict_robot_collision
        )

    def get_robot_state(self) -> AgentState:
        return self._simulator.get_observation().state

    def get_dist_to_other_robots(self) -> float:
        return self._simulator.get_dist_to_other_robots()

    def is_robot_collision(self) -> bool:
        return self._simulator.is_robot_collision()

def get_parked_frame(last_frame: dict, final_state: AgentState) -> dict:
    """
    Frame of a robot that is already done: it stays at its final state without scan and paths
    """
    frame = dict(last_frame)
    frame["robot_state"] = final_state
    frame["scan"] = np.empty((0, 2))
    frame["is_replan"] = False
    frame["global_path"] = None
    frame["local_path_list"] = None
    frame["local_path_best_index"] = None
    return frame


def get_robot_frame(robot_id: int, frame: dict) -> dict:
    """
    Get the state, goal, and paths of a robot in a frame to render it in the videos of the other robots
    """
    return {
        "robot_id": robot_id,
        "robot_state": frame["robot_state"],
        "is_replan": frame["is_replan"],
        "is_collision": frame.get("is_collision", False),
        "goal": frame["goal"],
        "global_path": frame["global_path"],
        "local_path_list": frame["local_path_list"],
        "local_path_best_index": frame["local_path_best_index"],
    }

