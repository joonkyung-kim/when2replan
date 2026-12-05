"""
    Shared timed plans for when2replan's multi robot run, the part of DMA-RRT that keeps robots apart
    (formerly DMA-RRT/implementation/experiments/when2replan_shared_plans.py, used by experiments/token_replan.py)

    A robot that changes its path broadcasts it with its start time (PlanBoard.post). The others predict where it is
    at any time by moving along that path at SPEED. DWA does not keep a schedule, so the prediction starts from where
    the robot is seen now (lidar, the other robots of the simulator), not from the start time. A message is visible
    from the next simulator step on, so the threads see the same messages whatever order they compute in.

    The receivers use the predictions in both planners:
    - TimedDijkstra (global): times along a new path at SPEED, and if another robot is predicted within CONFLICT_DIST
      around the time this robot passes, its positions around that time become obstacle discs and the path is planned
      again (at most MAX_REPAIRS times)
    - patch_dwa (local): each DWA candidate is compared step by step with the predicted positions of the others over
      its 1 s horizon, and pays DWA_PENALTY for coming closer than DWA_DIST

    The speed of the others is SPEED, or with a SpeedTracker in "measured" mode, the speed each robot sees for each
    other robot over the last second. The tracker also measures the error of the predictions 1 s and 3 s ahead.

    With TIMING = "tracker", the times along the paths come from a rollout of a unicycle tracking the path
    (ma_replan/unicycle_tracker.py) instead of SPEED: the sender attaches the times to its shared path (the committed
    part keeps DWA's 0.1 s steps), the receivers move along it by those times from the point nearest to where the
    robot is seen, and each robot times its own paths the same way in the conflict checks. A measured speed is then
    not used for the shared paths.

    Unlike DMA-RRT this is no guarantee: the speed is a guess, Dijkstra cannot plan to wait, and DWA still decides
    every step on its own.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

SPEED = 1.6  # [m/s] assumed speed along a shared path, about the mean speed of DWA in these runs
MAX_SPEED = 2.0  # [m/s] DWA's limit, a measured speed is clipped to [0, MAX_SPEED]
SPEED_WINDOW = 1.0  # [s] a measured speed is the distance moved over this time
ERROR_HORIZONS = (1.0, 3.0)  # [s] the error of the predictions is measured this far ahead
ROBOT_RADIUS = 1.0
CONFLICT_DIST = 2.3  # [m] centers closer than this at the same time are a conflict of the global paths
TIME_WINDOW = 1.0  # [s] a conflict is checked at t - TIME_WINDOW, t, t + TIME_WINDOW, the speed is only a guess
HORIZON = 15.0  # [s] conflicts further in the future are not checked
# timed paths: a prediction goes along the path at the rate the robot kept to its times over the last PROGRESS_WINDOW
# (progress rate rho = schedule time gained / real time, 1 while the path is newer than that), not at rate 1
PROGRESS = False
PROGRESS_WINDOW = 1.0  # [s] one token cycle
DISC_RADIUS = 1.3  # [m] obstacle disc for another robot, Dijkstra adds this robot's radius and inflation
MAX_REPAIRS = 8
DWA_DIST = 2.2  # [m]
DWA_PENALTY = 1000.0
CONFLICT_PENALTY = 50.0  # [m] cost of a path in conflict with a shared plan, used in the bids
# which conflict first_conflict returns when several robots conflict at the same (earliest) time:
# "order": the first robot in the order of the robot ids, "distance": the robot that comes closest at that time
TIE_BREAK = "order"
# times along the paths: "speed": at SPEED (or the measured speed), "tracker": from the rollout of a unicycle tracker
TIMING = "speed"
# where a prediction along another robot's shared path starts:
# "exact": at the point nearest to where the robot is now (its exact position, read every step from the simulator)
# "none":  at the time the path started (sent with the message), without the position, as in DMA-RRT: the robot is
#          where the times of its path put it, elapsed time after the start. Not with measured speeds
# "visible": each robot updates where another robot is only while its lidar sees it (a scan point within
#          VISIBLE_DIST of that robot), and knows which robot it is. Out of sight, the prediction goes on from where
#          and when it last saw it, or from the start of the path if that path was sent after. Not with measured speeds
POSITIONS = "exact"
VISIBLE_DIST = ROBOT_RADIUS + 0.3  # [m] a scan point this close to another robot's center: the robot is seen
# the other robots in the lidar scan of a global plan's map (static map + scan): "keep": obstacles at every time of
# the plan; "drop": their scan points are taken out of the map (TimedDijkstra.set_costmap), the other robots are then
# only their predicted discs (space-time search) and the conflict repairs (TimedDijkstra, the fallback)
SCAN_ROBOTS = "keep"
MAP_LAG = 9  # [steps] the map of an adopted plan is from the request, this many steps before set_costmap


def arc_length(path: np.ndarray) -> np.ndarray:
    return np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))))


class PlanBoard:
    """
    The messages of all robots
    """

    def __init__(self, num_robots: int, dt: float) -> None:
        self.dt = dt
        # robot -> (step, path, arc length, times from path[0] or None, step of path[0])
        self.posts: Dict[int, List[Tuple[int, np.ndarray, np.ndarray, Optional[np.ndarray], int]]] = {
            r: [] for r in range(num_robots)}
        self.done_step: Dict[int, int] = {}
        self.track: Dict[int, Dict[int, np.ndarray]] = {r: {} for r in range(num_robots)}  # robot -> step -> position
        self.num_messages = 0
        self.num_floats = 0  # size of the messages: start time + path points

    def post(self, robot_id: int, step: int, path: np.ndarray, times: Optional[np.ndarray] = None,
             start_step: Optional[int] = None) -> None:
        """
        :param step: simulator step of the sender, the start time is step * dt
        :param times: time [s] at each point of the path from path[0], with TIMING = "tracker"
        :param start_step: step at which the sender is at path[0], step if None (a committed path starts with the
                           position at the request, before the steps on the old path), used with POSITIONS = "none"
        """
        start_step = step if start_step is None else start_step
        self.posts[robot_id].append((step, path, arc_length(path), times, start_step))
        self.num_messages += 1
        self.num_floats += 1 + path.size + (0 if times is None else times.size)

    def visible(self, robot_id: int, step: int):
        """
        The latest message sent before this step: path, arc length, times, step of path[0]
        """
        for post_step, path, cum, times, start_step in reversed(self.posts[robot_id]):
            if post_step < step:
                return path, cum, times, start_step
        return None

    def record(self, robot_id: int, step: int, pos) -> None:
        """
        Where the robot is after a simulator step (record_track), for progress_rate
        """
        self.track[robot_id][step] = np.array(pos, dtype=float)

    def _anchor(self, path, path_times, start_step: int, pos, step: int) -> float:
        """
        Time along a timed path (from path[0]) of a robot at pos at this step, as predict anchors it
        """
        nearest = int(np.argmin(np.linalg.norm(path - np.asarray(pos, dtype=float), axis=1)))
        if TIMING == "spacetime":
            return wait_anchor(path, path_times, nearest, step * self.dt - start_step * self.dt)
        return float(path_times[nearest])

    def progress_rate(self, robot_id: int, step: int, pos, path: Optional[np.ndarray] = None) -> float:
        """
        PROGRESS: rho = (anchor now - anchor PROGRESS_WINDOW ago) / PROGRESS_WINDOW on the robot's latest timed path,
        at least 0. 1 without PROGRESS, without times, or if the path changed (or started) within the window
        :param path: the path the caller means (its own schedule), 1 if the latest message has another one
        """
        post = self.visible(robot_id, step)
        if not PROGRESS or post is None or post[2] is None or (path is not None and post[0] is not path):
            return 1.0
        back = step - int(round(PROGRESS_WINDOW / self.dt))
        before = self.visible(robot_id, back)
        if before is None or before[0] is not post[0] or post[3] > back or back not in self.track[robot_id]:
            return 1.0
        path, _, path_times, start_step = post
        now = self._anchor(path, path_times, start_step, pos, step)
        then = self._anchor(path, path_times, start_step, self.track[robot_id][back], back)
        return max((now - then) / ((step - back) * self.dt), 0.0)

    def predict(
        self, robot_id: int, seen_pos: np.ndarray, step: int, times: np.ndarray, speed: Optional[float] = None
    ) -> np.ndarray:
        """
        Where robot_id is at the given times, as known at this step
        :param seen_pos: where the robot is now, not used with POSITIONS = "none" while it has a message and is not done.
                         With POSITIONS = "visible" a Sighting: where and when the robot was last seen
        :param speed: speed along the path, SPEED if None, not used for a path with times
        :return: positions size: (len(times), 2)
        """
        speed = SPEED if speed is None else speed
        times = np.atleast_1d(times)
        post = self.visible(robot_id, step)
        if post is None or self.done_step.get(robot_id, np.inf) < step:
            # no message yet (only the step of the reset), or done: the robot stays where it is (with "none" and
            # "visible", as if a robot sent where it stopped once, when it is done)
            now = getattr(seen_pos, "truth", seen_pos)
            return np.repeat(np.asarray(now, dtype=float)[np.newaxis], len(times), axis=0)
        path, cum, path_times, start_step = post
        anchor_step = getattr(seen_pos, "step", step)  # the step the position is from: now, or the last sighting
        if POSITIONS == "none" or anchor_step < start_step:
            # along the path from its start, by the time since then
            elapsed = times - start_step * self.dt
            if path_times is not None:
                t = np.clip(elapsed, 0.0, path_times[-1])
                return np.stack((np.interp(t, path_times, path[:, 0]), np.interp(t, path_times, path[:, 1])), axis=1)
            s = np.clip(speed * elapsed, 0.0, cum[-1])
            return np.stack((np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])), axis=1)
        nearest = int(np.argmin(np.linalg.norm(path - np.asarray(seen_pos, dtype=float), axis=1)))
        if path_times is not None:
            # the time along the path of the nearest point is the time of the position (now with "exact")
            anchor = path_times[nearest]
            if TIMING == "spacetime":
                # a wait is a point repeated with its arrival and departure times: the time of the position is
                # the time since the start of the path, within the wait
                anchor = wait_anchor(path, path_times, nearest, anchor_step * self.dt - start_step * self.dt)
            # PROGRESS (exact positions): on at the rate the robot kept to its times over the last window
            rate = self.progress_rate(robot_id, step, seen_pos) if PROGRESS and anchor_step == step else 1.0
            t = np.clip(anchor + rate * (times - anchor_step * self.dt), anchor, path_times[-1])
            return np.stack((np.interp(t, path_times, path[:, 0]), np.interp(t, path_times, path[:, 1])), axis=1)
        s = np.clip(cum[nearest] + speed * (times - anchor_step * self.dt), cum[nearest], cum[-1])
        return np.stack((np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])), axis=1)


def wait_anchor(path: np.ndarray, path_times: np.ndarray, nearest: int, elapsed: float) -> float:
    """
    Time along a path with waits (TIMING = "spacetime") of a robot at path[nearest]: path[nearest] may be repeated
    (a wait), then the time is elapsed (since path[0]) clipped to the times of the repeated points
    """
    first = last = nearest
    while first > 0 and np.array_equal(path[first - 1], path[nearest]):
        first -= 1
    while last + 1 < len(path) and np.array_equal(path[last + 1], path[nearest]):
        last += 1
    return float(np.clip(elapsed, path_times[first], path_times[last]))


def own_timed_remaining(env, pos: np.ndarray, now: float):
    """
    The rest of this robot's own schedule (TIMING = "spacetime", set by spacetime.SpaceTimePostingPlanner), anchored
    at its position now as the others anchor it (PlanBoard.predict), with PROGRESS at its progress rate as the
    others predict it (env._progress = (board, robot id), set by experiments/token_replan.py)
    :return: (path, times from now) or None without a schedule
    """
    schedule = env.__dict__.get("_own_schedule")
    if TIMING != "spacetime" or schedule is None:
        return None
    path, abs_times = schedule
    nearest = int(np.argmin(np.linalg.norm(path - np.asarray(pos, dtype=float), axis=1)))
    first = nearest
    while first > 0 and np.array_equal(path[first - 1], path[nearest]):
        first -= 1
    anchor = wait_anchor(path, abs_times, nearest, now)
    times = np.maximum(abs_times[first:] - anchor, 0.0)
    progress = env.__dict__.get("_progress")
    if PROGRESS and progress is not None:
        board, robot_id = progress
        rate = board.progress_rate(robot_id, int(round(now / board.dt)), pos, path=path)
        if rate <= 0.0:  # predicted to stay where it is
            return np.repeat(path[first:first + 1], 2, axis=0), np.array([0.0, HORIZON + TIME_WINDOW])
        times = times / rate
    return path[first:], times


def seen_robots(env, robot_id: int, num_robots: int) -> Dict[int, np.ndarray]:
    """
    Exact positions of all the other robots at this step (from the simulator, whether the lidar sees them or not)
    """
    others = [r for r in range(num_robots) if r != robot_id]
    return {r: np.asarray(o.pos, dtype=float) for r, o in zip(others, env._simulator._other_robots)}


class Sighting(np.ndarray):
    """
    Where an observer last saw another robot (the array, x y), the step it saw it at (-1: never), and where the robot
    really is now (truth, only for a robot that is done or before the first message)
    """

    def __new__(cls, pos, step: int, truth):
        obj = np.asarray(pos, dtype=float).view(cls)
        obj.step = step
        obj.truth = np.asarray(truth, dtype=float)
        return obj

    def __array_finalize__(self, obj):
        if obj is not None:
            self.step = getattr(obj, "step", None)
            self.truth = getattr(obj, "truth", None)


def update_sightings(env, robot_id: int, num_robots: int, step: int) -> None:
    """
    POSITIONS = "visible": remember where the robot of env sees the others now, after a simulator step
    """
    sightings = env.__dict__.setdefault("_shared_sightings", {})
    scan = env._simulator.get_observation().scan_points.get_points()
    if len(scan) == 0:
        return
    for other_id, pos in seen_robots(env, robot_id, num_robots).items():
        if np.min(np.linalg.norm(scan - pos, axis=1)) < VISIBLE_DIST:
            sightings[other_id] = (pos, step)


def known_robots(env, robot_id: int, num_robots: int) -> Dict[int, np.ndarray]:
    """
    The positions the predictions start from: seen_robots with POSITIONS = "exact" (and "none", which does not use
    them), with "visible" a Sighting for each other robot
    """
    seen = seen_robots(env, robot_id, num_robots)
    if POSITIONS != "visible":
        return seen
    sightings = env.__dict__.get("_shared_sightings", {})
    out = {}
    for other_id, truth in seen.items():
        pos, step = sightings.get(other_id, (truth, -1))
        out[other_id] = Sighting(pos, step, truth)
    return out


class SpeedTracker:
    """
    What one robot sees of the others at every simulator step: their speeds, and the error of its predictions
    """

    def __init__(self, robot_id: int, num_robots: int, board: PlanBoard, env, clock: List[int], measured: bool):
        self._robot_id = robot_id
        self._num_robots = num_robots
        self._board = board
        self._env = env
        self._clock = clock
        self._measured = measured
        self._history = deque(maxlen=int(round(SPEED_WINDOW / board.dt)) + 1)  # (step, seen positions)
        self._pending = {h: deque() for h in ERROR_HORIZONS}  # (due step, robot id, predicted position)
        self.errors = {h: [] for h in ERROR_HORIZONS}

    def speed(self, other_id: int) -> float:
        if not self._measured or len(self._history) < self._history.maxlen:
            return SPEED
        (step0, seen0), (step1, seen1) = self._history[0], self._history[-1]
        if other_id not in seen0 or other_id not in seen1:
            return SPEED
        moved = np.linalg.norm(seen1[other_id] - seen0[other_id])
        return float(np.clip(moved / ((step1 - step0) * self._board.dt), 0.0, MAX_SPEED))

    def speeds(self, other_ids) -> Dict[int, float]:
        return {r: self.speed(r) for r in other_ids}

    def update(self) -> None:
        """
        After each simulator step: check the predictions due now, and predict ahead from what is seen now
        """
        step = self._clock[0]
        if POSITIONS == "visible":
            update_sightings(self._env, self._robot_id, self._num_robots, step)
        seen = seen_robots(self._env, self._robot_id, self._num_robots)  # the truth, for the errors
        known = known_robots(self._env, self._robot_id, self._num_robots)
        self._history.append((step, seen))
        for horizon, pending in self._pending.items():
            while pending and pending[0][0] <= step:
                _, other_id, predicted = pending.popleft()
                if other_id in seen:
                    self.errors[horizon].append(float(np.linalg.norm(seen[other_id] - predicted)))
        for other_id, pos in known.items():
            if self._board.done_step.get(other_id, np.inf) < step:
                continue  # a robot that is done stays where it is
            for horizon, pending in self._pending.items():
                time = step * self._board.dt + horizon
                predicted = self._board.predict(other_id, pos, step, np.array([time]), self.speed(other_id))[0]
                pending.append((step + int(round(horizon / self._board.dt)), other_id, predicted))


def tracker_state(env):
    """
    Heading, forward speed and turn rate of the robot of env now
    """
    state = env._simulator._robot_state
    return float(state.yaw), float(max(state.linear_vel[0], 0.0)), float(state.angular_vel)


def own_times(env, path: np.ndarray) -> Optional[np.ndarray]:
    """
    Times along this robot's own path from path[0], from the tracker started with the robot's state now
    (only an estimate for a path that starts ahead of the robot, at p_hat); None with TIMING = "speed"
    """
    if TIMING != "tracker":
        return None
    from ma_replan.unicycle_tracker import track_times

    yaw, speed, turn_rate = tracker_state(env)
    return track_times(path, yaw, speed, turn_rate, max_time=HORIZON + TIME_WINDOW, fallback_speed=SPEED)


def shared_times(env, path: np.ndarray, committed_steps: int) -> Optional[np.ndarray]:
    """
    Times the sender attaches to its shared path, None with TIMING = "speed"
    :param committed_steps: the path starts with p(t) and DWA's prediction for this many steps (0 if not committed),
                            which keep DWA's 0.1 s steps; the tracker times the rest from the last of them with the
                            robot's state now, at the switch
    """
    if TIMING != "tracker":
        return None
    from ma_replan.unicycle_tracker import DT, track_times

    yaw, speed, turn_rate = tracker_state(env)
    rest = track_times(path[committed_steps:], yaw, speed, turn_rate, fallback_speed=SPEED)
    return np.concatenate((DT * np.arange(committed_steps), committed_steps * DT + rest))


def first_conflict(board: PlanBoard, path: np.ndarray, t0: float, seen: Dict[int, np.ndarray], step: int,
                   speeds: Optional[Dict[int, float]] = None, path_times: Optional[np.ndarray] = None,
                   horizon: Optional[float] = None):
    """
    First time a path followed from t0 comes within CONFLICT_DIST of another robot's shared plan
    Robots in conflict at the same earliest time are told apart by TIE_BREAK
    :param speeds: speed of each other robot, SPEED if None
    :param path_times: times along the path from path[0] (own_times), at SPEED if None
    :param horizon: conflicts later than t0 + horizon are not checked, HORIZON (as it is now) if None
    :return: (time, robot id) or None
    """
    horizon = HORIZON if horizon is None else horizon
    cum = arc_length(path)
    times = t0 + (cum / SPEED if path_times is None else path_times)
    mask = times <= t0 + horizon
    points, times = path[mask][::3], times[mask][::3]
    best = None  # (time, distance, robot id)
    for other_id, pos in seen.items():
        for shift in (-TIME_WINDOW, 0.0, TIME_WINDOW):
            speed = None if speeds is None else speeds.get(other_id)
            other = board.predict(other_id, pos, step, np.maximum(times + shift, step * board.dt), speed)
            dists = np.linalg.norm(points - other, axis=1)
            hits = np.flatnonzero(dists < CONFLICT_DIST)
            if len(hits) == 0:
                continue
            hit = (float(times[hits[0]]), float(dists[hits[0]]), other_id)
            if best is None or hit[0] < best[0] or (TIE_BREAK == "distance" and hit[0] == best[0] and hit[1] < best[1]):
                best = hit
    return None if best is None else (best[0], best[2])


def add_discs(cost_map, centers: List[np.ndarray], radius: float):
    """
    The map with obstacle discs added, the occupancy index of (x, y) is (x / resolution, y / resolution)
    """
    from navigation_stack_py.utils import MapHandler

    occupancy = cost_map.get_map_as_np("occupancy").copy()
    res = cost_map.get_resolution()
    ii, jj = np.ogrid[: occupancy.shape[0], : occupancy.shape[1]]
    for ij in cost_map.pose_array2index_array(np.asarray(centers)):
        occupancy[(ii - ij[0]) ** 2 + (jj - ij[1]) ** 2 <= (radius / res) ** 2] = 1.0
    new_map = MapHandler()
    new_map.load_map_from_occupancy_map(occupancy, cost_map.get_origin(), res)
    return new_map


class TimedDijkstra:
    """
    when2replan's Dijkstra planner that keeps out of the shared plans of the other robots
    """

    def __init__(self, planner, robot_id: int, num_robots: int, board: PlanBoard, env, clock: List[int],
                 tracker: Optional[SpeedTracker] = None) -> None:
        self._planner = planner
        self.tracker = tracker
        self._robot_id = robot_id
        self._num_robots = num_robots
        self._board = board
        self._env = env
        self._clock = clock
        self._base = None
        self.last_conflict = False
        self.num_repairs = 0
        # SCAN_ROBOTS = "drop": the positions of the others at the last steps, the scan cells taken out of the maps
        # and the scan cells left in them (not within VISIBLE_DIST of another robot)
        self._seen_history: Dict[int, Dict[int, np.ndarray]] = {}
        self.scan_stats = dict(maps=0, dropped=0, kept=0)

    def __getattr__(self, name):
        return getattr(self._planner, name)

    def set_costmap(self, cost_map) -> None:
        if SCAN_ROBOTS == "drop":
            cost_map = self._drop_scan_robots(cost_map)
        self._base = cost_map
        self._planner.set_costmap(cost_map)

    def _drop_scan_robots(self, cost_map):
        """
        The map without the scan points of the other robots: the cells occupied in the map but free in the static map
        within VISIBLE_DIST of another robot. The map is from the scan of now (a bid) or of MAP_LAG steps ago (the env
        sets the map of a replan after its rollout on the old path, with the observation from before it), so the
        positions of both steps are used. The robot that sees another robot knows where it is (as POSITIONS =
        "visible"), the positions are read from the simulator
        """
        from navigation_stack_py.utils import MapHandler

        step = self._clock[0]
        history = self._seen_history
        history[step] = seen_robots(self._env, self._robot_id, self._num_robots)
        for old in [s for s in history if s < step - MAP_LAG]:
            del history[old]
        occupancy = cost_map.get_map_as_np("occupancy")
        static = self._env._simulator._static_map.get_map_as_np("occupancy")
        scan_only = (occupancy != 0) & (static == 0)
        self.scan_stats["maps"] += 1
        if not scan_only.any():
            return cost_map
        cells = np.argwhere(scan_only)
        points = cost_map.index_array2pose_array(cells)[0]
        centers = [p for s in (step, step - MAP_LAG) if s in history for p in history[s].values()]
        near = np.zeros(len(cells), dtype=bool)
        for c in centers:
            near |= np.linalg.norm(points - c, axis=1) < VISIBLE_DIST
        self.scan_stats["dropped"] += int(near.sum())
        self.scan_stats["kept"] += int((~near).sum())
        if not near.any():
            return cost_map
        occupancy = occupancy.copy()
        occupancy[cells[near, 0], cells[near, 1]] = 0.0
        new_map = MapHandler()
        new_map.load_map_from_occupancy_map(occupancy, cost_map.get_origin(), cost_map.get_resolution())
        return new_map

    def get_costmap(self):
        return self._planner.get_costmap()

    def make_plan(self, start_pos: np.ndarray, goal_pos: np.ndarray, t0: Optional[float] = None):
        step = self._clock[0]
        self.last_conflict = False
        if step == 0:  # the first plans at the reset are made at the same time, without messages
            return self._planner.make_plan(start_pos, goal_pos)
        t0 = step * self._board.dt if t0 is None else t0
        seen = known_robots(self._env, self._robot_id, self._num_robots)
        speeds = self.tracker.speeds(seen) if self.tracker is not None else None
        start, goal = np.asarray(start_pos, dtype=float), np.asarray(goal_pos, dtype=float)
        keep_out = DISC_RADIUS + ROBOT_RADIUS + 0.2  # discs this close to the start or the goal would block them
        discs: List[np.ndarray] = []
        last = None
        for _ in range(MAX_REPAIRS + 1):
            self._planner.set_costmap(self._base if not discs else add_discs(self._base, discs, DISC_RADIUS))
            indices, path = self._planner.make_plan(start, goal)
            if path is None or len(indices) <= 1:
                break  # the discs closed the way, keep the last path
            last = (indices, path)
            conflict = first_conflict(self._board, path[0], t0, seen, step, speeds, own_times(self._env, path[0]))
            if conflict is None:
                return last
            t_conflict, other_id = conflict
            times = np.arange(t_conflict - TIME_WINDOW, t_conflict + TIME_WINDOW + 1e-9, 0.25)
            centers = self._board.predict(other_id, seen[other_id], step, np.maximum(times, step * self._board.dt),
                                          None if speeds is None else speeds[other_id])
            centers = [c for c in centers
                       if np.linalg.norm(c - start) > keep_out and np.linalg.norm(c - goal) > keep_out]
            if not centers:
                break
            discs += centers
            self.num_repairs += 1
        if last is None:
            self._planner.set_costmap(self._base)
            return self._planner.make_plan(start, goal)
        self.last_conflict = True
        return last


def patch_dwa(dwa, robot_id: int, num_robots: int, board: PlanBoard, env, clock: List[int],
              tracker: Optional[SpeedTracker] = None) -> None:
    """
    Add the shared plans to the cost of DWA's candidates
    """
    original = dwa._eval_trajectory
    dt = board.dt
    cache = {}

    def predictions():
        step = clock[0]
        if cache.get("step") != step:
            seen = known_robots(env, robot_id, num_robots)
            times = step * dt + dt * np.arange(1, dwa.PREDICTION_STEP + 1)
            cache["step"] = step
            speeds = tracker.speeds(seen) if tracker is not None else {}
            cache["others"] = (
                np.array([board.predict(r, pos, step, times, speeds.get(r)) for r, pos in seen.items()]) if seen else None
            )
        return cache["others"]

    def eval_trajectory(traj, goal_state, reference_path, sub_goal_index):
        cost = original(traj, goal_state, reference_path, sub_goal_index)
        others = predictions()
        if not np.isfinite(cost) or others is None:
            return cost
        dists = np.linalg.norm(traj[np.newaxis, :, :2] - others, axis=2)
        violation = np.clip(DWA_DIST - dists, 0.0, None).sum()
        return cost + DWA_PENALTY * (1.0 + violation) if violation > 0 else cost

    dwa._eval_trajectory = eval_trajectory


def record_track(simulator, board: PlanBoard, robot_id: int, clock: List[int]) -> None:
    """
    PROGRESS: the board keeps where the robot is after each simulator step (wrap after count_steps, so clock[0] is
    the step just made)
    """
    original = simulator.step

    def step(control_cmd):
        result = original(control_cmd)
        board.record(robot_id, clock[0], simulator._robot_state.pos)
        return result

    simulator.step = step


def count_steps(simulator, clock: List[int], tracker: Optional[SpeedTracker] = None) -> None:
    """
    clock[0] = simulator steps since the reset, the env's step count is not updated during its rollouts
    The tracker is updated after every step
    """
    original = simulator.step

    def step(control_cmd):
        clock[0] += 1
        result = original(control_cmd)
        if tracker is not None:
            tracker.update()
        return result

    simulator.step = step
