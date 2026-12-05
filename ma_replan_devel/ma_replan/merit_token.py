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
# "length": the bid is the improvement of the remaining path length [m] (DMA-RRT's eq. 5 with length as the cost)
# "time" (with ma_replan/spacetime.py): the improvement of the arrival time [s]. The current path's time is its own
# schedule (waits included) from where the robot is, or its remaining length / the plan speed without a schedule;
# the new plan's time is its arrival, from now (the committed part and the waits included). The penalties above
# count as their length / the plan speed. Bids below MIN_IMPROVEMENT_TIME are 0
# "time_now": as "time", but the current path's drive is its remaining length / the plan speed now, not the times of
# its schedule (planned with the speed of then, which TIME_MODEL = "measured" changes); its waits are kept
BID = "length"
TIME_BIDS = ("time", "time_now")
MIN_IMPROVEMENT_TIME = 0.5  # [s]
# the conflict penalty of a time bid. "length": CONFLICT_PENALTY / the plan speed. "wait": the shortest wait on the
# current path that clears its conflicts with the shared plans (conflict_wait), CONFLICT_PENALTY / the plan speed if
# no wait up to MAX_WAIT does (head-on). The blocked penalty stays BLOCKED_PENALTY / the plan speed: waiting does not
# clear an obstacle
PENALTY = "length"
WAIT_STEP = 0.5  # [s] the waits tried
MAX_WAIT = 10.0  # [s]
WAIT_BACKOFFS = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)  # [m] the wait points tried, before the first conflict along the path
HOLD_DT = 0.25  # [s] the points of a wait in the conflict check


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
                board=None, robot_id: int = 0, num_robots: int = 0, clock: Optional[List[int]] = None,
                coordinator=None):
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
    wait = None
    if board is not None:
        step = clock[0]
        seen = shared.known_robots(env, robot_id, num_robots)
        tracker = planner._planner.tracker
        speeds = tracker.speeds(seen) if tracker is not None else None
        own = shared.own_timed_remaining(env, pos, step * board.dt)  # None unless TIMING = "spacetime"
        own_path, own_times = own if own is not None else (remaining, shared.own_times(env, remaining))
        conflict = shared.first_conflict(board, own_path, step * board.dt, seen, step, speeds, own_times)
        env.__dict__["_last_conflict"] = conflict  # (time, robot id) or None, for the hold of experiments/token_replan.py
        is_conflict = conflict is not None
        cost_current += shared.CONFLICT_PENALTY if is_conflict else 0.0
        if is_conflict and PENALTY == "wait" and BID in TIME_BIDS:
            wait = conflict_wait(board, own_path, step * board.dt, seen, step, speeds, own_times, conflict[0])

    start = pos
    if committed and recorder_latency(planner) > 0 and len(recorder.history) > 0 and recorder.history[-1][1] is not None:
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
    if BID == "cells" and coordinator is not None:
        # times with the congestion delay D of ma_replan/cell_coordination.py, no penalties: the reservations keep
        # the robots apart, the bid only asks whether another path arrives earlier
        from ma_replan.cell_coordination import congestion_delay

        speed = shared.SPEED
        delay_current = congestion_delay(coordinator, robot_id, remaining, pos)
        delay_new = congestion_delay(coordinator, robot_id, path[0], np.asarray(path[0][0]))
        time_current = (float(np.linalg.norm(remaining[0] - pos)) + path_length(remaining)) / speed + delay_current
        time_new = recorder_latency(planner) * 0.1 + path_length(path[0]) / speed + delay_new
        env.__dict__["_bid_parts"] = dict(delay_current=round(delay_current, 2), delay_new=round(delay_new, 2))
        bid = time_current - time_new
        return (bid if bid > MIN_IMPROVEMENT_TIME else 0.0), time_current, time_new, is_blocked, is_conflict
    if BID in TIME_BIDS and board is not None:
        return time_bid(env, pos, remaining, path[0], inner, clock[0], recorder_latency(planner), board.dt,
                        is_blocked, is_conflict, wait)
    cost_new = np.linalg.norm(start - pos) + path_length(path[0])
    if board is not None and inner.last_conflict:
        cost_new += shared.CONFLICT_PENALTY
    bid = cost_current - cost_new
    return (bid if bid > MIN_IMPROVEMENT else 0.0), cost_current, cost_new, is_blocked, is_conflict


def conflict_wait(board, path: np.ndarray, t0: float, seen, step: int, speeds, path_times, conflict_time: float):
    """
    Shortest wait [s] that clears the conflicts of a path with the shared plans (PENALTY = "wait"): the robot follows
    the path as timed, stops at one point for the wait, then goes on with its times shifted by the wait. The points
    tried are WAIT_BACKOFFS [m] before the first conflict, latest first, then the start (where the robot is now).
    The waits tried are WAIT_STEP, 2 WAIT_STEP, ... MAX_WAIT; the check looks the wait further ahead than HORIZON
    :return: the wait, None if none up to MAX_WAIT clears them
    """
    cum = shared.arc_length(path)
    times = cum / shared.SPEED if path_times is None else np.asarray(path_times, dtype=float)
    first = min(int(np.searchsorted(times, conflict_time - t0)), len(path) - 1)
    points = []
    for backoff in WAIT_BACKOFFS:
        if cum[first] - backoff >= 0.0:
            points.append(int(np.searchsorted(cum, cum[first] - backoff, side="right")) - 1)
    points = sorted(set(points + [0]), reverse=True)
    for wait in np.arange(WAIT_STEP, MAX_WAIT + 1e-9, WAIT_STEP):
        hold = times[0] + np.append(np.arange(HOLD_DT, wait, HOLD_DT), wait)
        for n in points:
            waited_path = np.concatenate((path[:n + 1], np.repeat(path[n:n + 1], len(hold), axis=0), path[n + 1:]))
            waited_times = np.concatenate((times[:n + 1], times[n] - times[0] + hold, times[n + 1:] + wait))
            if shared.first_conflict(board, waited_path, t0, seen, step, speeds, waited_times,
                                     horizon=shared.HORIZON + wait) is None:
                return float(wait)
    return None


def time_bid(env, pos: np.ndarray, remaining: np.ndarray, new_path: np.ndarray, inner, step: int, latency: int,
             dt: float, is_blocked: bool, is_conflict: bool, wait: Optional[float] = None):
    """
    The bid of BID = "time" or "time_now" [s], see BID. Its parts are left in env.__dict__["_bid_parts"] for the log
    :param wait: conflict_wait of the current path (PENALTY = "wait"), None: CONFLICT_PENALTY / the plan speed
    """
    from ma_replan import spacetime

    now = step * dt
    speed = spacetime.plan_speed(env)
    own = shared.own_timed_remaining(env, pos, now)
    if own is not None:
        own_path, own_times = own
        moves = np.linalg.norm(np.diff(own_path, axis=0), axis=1)
        wait_current = float(np.diff(own_times)[moves < 1e-9].sum())  # the waits left, the passed ones clip to 0
        if BID == "time_now":
            drive_current = path_length(own_path) / speed
        else:
            drive_current = float(own_times[-1]) - wait_current
    else:
        wait_current = 0.0
        drive_current = (float(np.linalg.norm(remaining[0] - pos)) + path_length(remaining)) / speed
    conflict_penalty = 0.0
    if is_conflict:
        conflict_penalty = wait if wait is not None else shared.CONFLICT_PENALTY / speed
    penalty_current = (BLOCKED_PENALTY if is_blocked else 0.0) / speed + conflict_penalty
    time_current = drive_current + wait_current + penalty_current
    plan = getattr(inner, "last_plan", None)
    penalty_new = 0.0
    if plan is not None:
        commit = float(plan["t0"] - now)
        wait_new = float(sum(t_dep - t_arr for _, t_arr, t_dep in plan["waits"]))
        drive_new = float(plan["times"][-1]) - wait_new
    else:  # TimedDijkstra: from the start of the new path, used after the latency
        commit, wait_new, drive_new = latency * dt, 0.0, path_length(new_path) / speed
        if inner.last_conflict:
            penalty_new = shared.CONFLICT_PENALTY / speed
    time_new = commit + drive_new + wait_new + penalty_new
    env.__dict__["_bid_parts"] = dict(
        speed=round(speed, 3), drive_current=round(drive_current, 3), wait_current=round(wait_current, 3),
        penalty_current=round(penalty_current, 3), commit=round(commit, 3), drive_new=round(drive_new, 3),
        wait_new=round(wait_new, 3), penalty_new=round(penalty_new, 3),
        conflict_wait=None if wait is None else round(wait, 3))
    bid = time_current - time_new
    return (bid if bid > MIN_IMPROVEMENT_TIME else 0.0), time_current, time_new, is_blocked, is_conflict


def recorder_latency(planner: CommittedStartPlanner) -> int:
    return planner._latency_steps

