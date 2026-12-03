"""
    Replanning from where the robot will be when the new path arrives, like the root of DMA-RRT

    when2replan emulates a global planner that takes 1 s: at time t the robot asks for a path from its position p(t),
    keeps driving on the old path for 0.9 s, and then switches to the new path, which still starts at p(t), behind it.
    DMA-RRT plans from the state at the end of the committed part instead (Algorithm 2), so a new plan starts where
    the robot is when it gets it.

    "committed" mode does the same in when2replan, without changing the env:
    - at time t, DWA has predicted its next second (10 steps). Its state after 9 steps, p_hat, is where the robot
      is expected to be when the new path is used.
    - the global planner plans from p_hat on the map of time t, and the path is
      p(t) + DWA's predicted states up to p_hat (the committed part) + the new path from p_hat.
    - if planning from p_hat fails, it plans from p(t) as before.
    "current" mode is when2replan as it is.

    Both wrappers replace env._local_planner / env._global_planner, see experiments/committed_start.py.
"""

from __future__ import annotations

from collections import deque
from typing import List, Optional

import numpy as np

class LocalPlannerRecorder:
    """
    Wraps the local planner: keeps DWA's prediction of each step, and measures the robot at the first step
    with a new path
    """

    def __init__(self, planner) -> None:
        self._planner = planner
        self.history = deque(maxlen=32)  # (robot position, predicted positions (10, 2) or None)
        self.positions: List[np.ndarray] = []
        self._expected: Optional[dict] = None
        self.switch_offsets: List[float] = []  # distance from the robot to the new path when it is used [m]
        self.prediction_errors: List[float] = []  # distance from the robot to p_hat at that time [m]

    def __getattr__(self, name):
        return getattr(self._planner, name)

    def clear(self) -> None:
        self.history.clear()
        self.positions = []
        self._expected = None

    def expect_switch(self, p_hat: Optional[np.ndarray]) -> None:
        self._expected = {"p_hat": p_hat}

    def compute_velocity_command(self, robot_obs, goal_state, reference_path):
        pos = np.array(robot_obs.state.pos, dtype=float)
        if self._expected is not None and reference_path is not None:
            self.switch_offsets.append(float(np.min(np.linalg.norm(reference_path[0] - pos, axis=1))))
            if self._expected["p_hat"] is not None:
                self.prediction_errors.append(float(np.linalg.norm(pos - self._expected["p_hat"])))
            self._expected = None
        output = self._planner.compute_velocity_command(robot_obs, goal_state, reference_path)
        predicted = None
        if output.best_index is not None and output.best_index >= 0 and output.predict_path_list is not None:
            predicted = np.array(output.predict_path_list[output.best_index])
        self.history.append((pos, predicted))
        self.positions.append(pos)
        return output


class CommittedStartPlanner:
    """
    Wraps the global planner: in "committed" mode, plans from DWA's predicted position at the time of the switch
    """

    def __init__(self, planner, recorder: LocalPlannerRecorder, mode: str, latency_steps: int) -> None:
        self._planner = planner
        self._recorder = recorder
        self._mode = mode
        self._latency_steps = latency_steps  # steps on the old path before the switch, 9
        self._map = None
        self.num_committed = 0
        self.num_fallbacks = 0

    def __getattr__(self, name):
        return getattr(self._planner, name)

    def set_costmap(self, cost_map) -> None:
        self._map = cost_map
        self._planner.set_costmap(cost_map)

    def get_costmap(self):
        return self._planner.get_costmap()

    def _prediction_at_request(self, start: np.ndarray) -> Optional[np.ndarray]:
        """
        DWA's prediction made at the request time t, i.e. at the first of the steps on the old path
        :return: predicted positions at t + 0.1 ... t + 1.0 size: (10, 2), None for a replan without latency
        """
        history = self._recorder.history
        if self._latency_steps <= 0 or len(history) < self._latency_steps:
            return None
        pos, predicted = history[-self._latency_steps]
        if predicted is None or not np.allclose(pos, start, atol=1e-9):
            return None
        return predicted[:, :2]

    def make_plan(self, start_pos: np.ndarray, goal_pos: np.ndarray):
        predicted = self._prediction_at_request(start_pos)
        if predicted is None:  # at reset, or the first step: no latency, nothing to commit
            return self._planner.make_plan(start_pos, goal_pos)
        if self._mode == "committed":
            committed = predicted[: self._latency_steps]
            p_hat = committed[-1]
            indices, path = self._planner.make_plan(p_hat, goal_pos)
            if path is not None and len(indices) > 1:
                self.num_committed += 1
                self._recorder.expect_switch(p_hat)
                full = np.vstack((np.asarray(start_pos, dtype=float)[np.newaxis], committed, path[0]))
                return self._map.pose_array2index_array(full), full[np.newaxis]
            self.num_fallbacks += 1
        self._recorder.expect_switch(None)
        return self._planner.make_plan(start_pos, goal_pos)

