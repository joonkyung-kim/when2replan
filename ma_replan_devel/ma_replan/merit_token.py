"""
    Who replans: the token of DMA-RRT for when2replan's robots

    - The cycle is 1 s, the time when2replan's global planner takes (global_planner_calculation_interval = 10 steps).
    - At the start of every cycle each robot computes its bid, the potential improvement of eq. 5 of DMA-RRT:
        cost of the current path - cost of a new Dijkstra path, from the robot's position, in meters
      The current path costs its remaining length, plus BLOCKED_PENALTY if it now runs into an obstacle or another
      robot seen by lidar. The new path starts where DWA predicts the robot to be when the path arrives
      (ma_replan/committed_start.py). Bids below MIN_IMPROVEMENT are 0.
    - Only the token holder may replan, and only if its bid is above 0. The others keep their paths.
    - "merit": the token then goes to the active robot with the best bid of this cycle, at random for a tie,
      excluding the holder (DMA-RRT). "rr": round robin, the next active robot in a fixed order (Sec. 7.2.1 of DMA-RRT).
      A robot that is done leaves the team.

    The run loop is in experiments/token_replan.py.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ma_replan import shared_plans as shared
from ma_replan.committed_start import CommittedStartPlanner, LocalPlannerRecorder

TOKEN_METHODS = ("merit", "rr")
MIN_IMPROVEMENT = 0.5  # [m] smaller improvements are noise of the grid path
BLOCKED_PENALTY = 100.0  # [m] cost added to a path that runs into an obstacle now


class MeritToken:
    """
    The token and the bids, shared by the robot threads. Only one thread computes at a time (compute lock of
    RobotStateExchanger), so no lock is needed here. It uses its own random generator, not the numpy global one,
    which the robots' Dijkstra planners use
    """

    def __init__(self, num_robots: int, seed: int, cycle_steps: int, round_robin: bool = False) -> None:
        self._num_robots = num_robots
        self._round_robin = round_robin
        self._rng = np.random.default_rng(seed)
        self._cycle_steps = cycle_steps
        self._holders: Dict[int, int] = {0: 0}  # cycle -> token holder, robot 0 starts as in DMA-RRT's Team
        self.bids: Dict[int, Dict[int, float]] = {}  # cycle -> robot -> bid
        self.replans: Dict[int, List[int]] = {}  # cycle -> robots that replanned
        self.done_step: Dict[int, int] = {}  # robot -> env step it was done at

    def holder(self, cycle: int) -> Optional[int]:
        """
        Token holder of the cycle, selected from the bids of the previous cycle by the previous holder
        """
        if cycle not in self._holders:
            previous = self.holder(cycle - 1) if cycle - 1 in self._holders else None
            bids = {r: b for r, b in self.bids.get(cycle - 1, {}).items() if not self.is_done(r, cycle)}
            candidates = {r: b for r, b in bids.items() if r != previous} or bids
            if self._round_robin and candidates:
                # the next active robot after the previous holder, the bids only decide if the holder replans
                last = previous if previous is not None else -1
                order = [(last + k) % self._num_robots for k in range(1, self._num_robots + 1)]
                self._holders[cycle] = next(r for r in order if r in bids)
            elif not candidates:
                # no bids yet (the first cycle starts after the reset step) or no other robot left: keep the token
                self._holders[cycle] = previous if previous is not None and not self.is_done(previous, cycle) else None
            else:
                best = max(candidates.values())
                # sorted: the bids are posted in the order the threads happen to compute in
                ties = sorted(r for r, b in candidates.items() if b == best)
                self._holders[cycle] = int(self._rng.choice(ties))
        return self._holders[cycle]

    def is_done(self, robot_id: int, cycle: int) -> bool:
        """
        Done before this cycle started. A robot done in the same step is seen as active by every thread
        """
        return self.done_step.get(robot_id, np.inf) < cycle * self._cycle_steps

    def post_bid(self, cycle: int, robot_id: int, bid: float) -> None:
        self.bids.setdefault(cycle, {})[robot_id] = bid


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) > 1 else 0.0


class PostingPlanner(CommittedStartPlanner):
    """
    Broadcasts every path the robot takes, with the simulator step it is planned at
    """

    def __init__(self, *args, robot_id: int, board, clock: List[int], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._robot_id = robot_id
        self._board = board
        self._clock = clock

    def make_plan(self, start_pos: np.ndarray, goal_pos: np.ndarray):
        num_committed = self.num_committed
        indices, path = super().make_plan(start_pos, goal_pos)
        if path is not None and len(indices) > 1:
            shared_path = np.array(path[0])
            committed_steps = self._latency_steps if self.num_committed > num_committed else 0
            times = shared.shared_times(self._planner._env, shared_path, committed_steps)  # None with TIMING = "speed"
            # a committed path starts with the position at the request, committed_steps before now
            self._board.post(self._robot_id, self._clock[0], shared_path, times,
                             start_step=self._clock[0] - committed_steps)
        return indices, path


def compute_bid(env, recorder: LocalPlannerRecorder, planner: CommittedStartPlanner, committed: bool, safe_dist: float,
                board=None, robot_id: int = 0, num_robots: int = 0, clock: Optional[List[int]] = None):
    """
    Potential improvement of replanning now [m], and the parts used for it
    With a board, a path in conflict with the shared plans of the others costs CONFLICT_PENALTY more
    """
    obs = env._simulator.get_observation()
    pos = np.asarray(obs.state.pos, dtype=float)
    cost_map = obs.static_map_with_scan

    current = env._previous_global_path[0]
    nearest = int(np.argmin(np.linalg.norm(current - pos, axis=1)))
    remaining = current[nearest:]
    is_blocked = bool(np.any(cost_map.get_obs_dist_array(remaining) < safe_dist - cost_map.get_resolution()))
    cost_current = np.linalg.norm(remaining[0] - pos) + path_length(remaining) + (BLOCKED_PENALTY if is_blocked else 0.0)
    is_conflict = False
    if board is not None:
        step = clock[0]
        seen = shared.known_robots(env, robot_id, num_robots)
        tracker = planner._planner.tracker
        speeds = tracker.speeds(seen) if tracker is not None else None
        is_conflict = shared.first_conflict(board, remaining, step * board.dt, seen, step, speeds,
                                            shared.own_times(env, remaining)) is not None
        cost_current += shared.CONFLICT_PENALTY if is_conflict else 0.0

    start = pos
    if committed and len(recorder.history) > 0 and recorder.history[-1][1] is not None:
        start = recorder.history[-1][1][-1, :2]  # DWA's prediction of the last step ends at the end of this step + 0.9 s
    inner = planner._planner
    inner.set_costmap(cost_map)
    if board is not None:
        # the new path is used from the end of this cycle on
        _, path = inner.make_plan(start, env._goal_state.pos, t0=(clock[0] + recorder_latency(planner)) * board.dt)
    else:
        _, path = inner.make_plan(start, env._goal_state.pos)
    if path is None or len(path[0]) <= 1:
        return 0.0, cost_current, np.inf, is_blocked, is_conflict
    cost_new = np.linalg.norm(start - pos) + path_length(path[0])
    if board is not None and inner.last_conflict:
        cost_new += shared.CONFLICT_PENALTY
    bid = cost_current - cost_new
    return (bid if bid > MIN_IMPROVEMENT else 0.0), cost_current, cost_new, is_blocked, is_conflict


def recorder_latency(planner: CommittedStartPlanner) -> int:
    return planner._latency_steps

