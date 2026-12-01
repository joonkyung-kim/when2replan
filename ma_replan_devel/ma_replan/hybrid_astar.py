"""
    Hybrid A* global planner, an alternative to the Dijkstra planner of navigation_stack_py
    (experiments/token_replan.py --planner hybrid_astar; the default stays Dijkstra)

    The Dijkstra paths are 8-connected grid paths with sharp corners, which DWA cannot follow as they are. This plans
    paths a unicycle can drive: arcs forward with a minimum turning radius, like the dynamically feasible plans of
    CL-RRT/DMA-RRT.

    Same interface as DijkstraPlanner (navigation_stack_py/global_planner/djikstra_planner.py), so that the wrappers of
    ma_replan (CommittedStartPlanner, PostingPlanner, shared_plans.TimedDijkstra) work with it as they are:
      set_costmap(cost_map): inflates the map by robot_radius + inflation_radius, as Dijkstra does
      make_plan(start, goal) -> (indices (N, 2), path (1, N, 2)), (empty (0, 2), None) if no path is found
    make_plan gets no heading: heading_fn(start) gives it (HeadingProvider), None for any heading.

    Search:
    - state (x, y, yaw), continuous; a state is closed per cell of XY_CELL x XY_CELL m and 360 / YAW_BINS deg
    - motion primitives: arcs of STEP m forward with the curvatures CURVATURES / R_MIN; no reverse (DWA's vx >= 0).
      R_MIN = 1.0 m is DWA's max speed / max turn rate (2.0 m/s / 2.0 rad/s, config/run/multi_robot.yaml)
    - turning in place only at the start, and only if needed: the search starts with heading_fn's heading, and only
      if no path is found from it (the open list runs out: the forward arcs are boxed in), again from every heading,
      at ROTATION_COST m per rad of turning (turning at 2 rad/s takes the time of driving 1 m per rad at 2 m/s).
      Without a heading (heading_fn None or returning None), every heading at no cost
    - cost: length + W_TURN * |curvature| * length + W_SWITCH * |change of curvature| [m]
    - heuristic: the Dijkstra distance field to the goal on the inflated map (pymap2d, the field Dijkstra plans with),
      the straight distance where the field has no value (inflated cells, next to the start or the goal)
    - collision: the samples of each arc (every SAMPLE m) on the free cells of the inflated map, inside the map. Within
      the inflation radius of the start (the goal) a sample may be in the inflation, if it is not closer to the
      obstacles than the start (the goal) is: a robot can be closer than that to a pillar or a scanned robot
    - end: a straight shot to the goal from within SHOT_DIST when the heading is within SHOT_ANGLE of the goal, or
      the goal joined by a straight line from within GOAL_TOL
    - ties of the open list are broken by the numpy global random state, as Dijkstra's path extraction of pymap2d
      does, so the seed of a run (the random state of each robot, multi_robot.RobotStateExchanger) still matters
"""

from __future__ import annotations

import heapq
import math
import time
from typing import Callable, Optional, Tuple

import numpy as np

R_MIN = 1.0  # [m] minimum turning radius
STEP = 0.4  # [m] length of a motion primitive
CURVATURES = (-1.0, -0.5, 0.0, 0.5, 1.0)  # times 1 / R_MIN
SAMPLE = 0.1  # [m] spacing of the collision checks and of the path points (the map resolution)
XY_CELL = 0.2  # [m] closed set cell
YAW_BINS = 72  # closed set heading bins, 5 deg
W_TURN = 0.1  # extra cost per m of arc, times |curvature| [m]
W_SWITCH = 0.1  # cost of a change of curvature [m * m]
ROTATION_COST = 1.0  # [m / rad] turning in place at the start
GOAL_TOL = 0.3  # [m] the goal is joined by a straight line from this close
SHOT_DIST = 3.0  # [m] straight shots to the goal from this close
SHOT_ANGLE = math.radians(10.0)  # [rad] max heading change of a straight shot
MAX_EXPANSIONS = 30000
NO_VALUE = 1e6  # Dijkstra field values above this: not reachable / an inflated cell


def wrap(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class HybridAStarPlanner:
    def __init__(self, navigation_config: dict, heading_fn: Optional[Callable] = None, **overrides) -> None:
        """
        :param navigation_config: the "navigation" section of the config (robot_radius, inflation_radius of common)
        :param heading_fn: start position -> yaw at the start [rad] or None (any heading)
        :param overrides: values of the module constants for this planner, by lower case name (r_min=1.5, ...)
        """
        common = navigation_config["common"]
        self.INFLATION_RADIUS = common["robot_radius"] + common["inflation_radius"]
        self.heading_fn = heading_fn
        self.r_min, self.step, self.sample = R_MIN, STEP, SAMPLE
        self.curvatures = CURVATURES
        self.xy_cell, self.yaw_bins = XY_CELL, YAW_BINS
        self.w_turn, self.w_switch, self.rotation_cost = W_TURN, W_SWITCH, ROTATION_COST
        self.goal_tol, self.shot_dist, self.shot_angle = GOAL_TOL, SHOT_DIST, SHOT_ANGLE
        self.max_expansions = MAX_EXPANSIONS
        for name, value in overrides.items():
            if not hasattr(self, name):
                raise ValueError(f"unknown parameter {name}")
            setattr(self, name, value)
        self._base = None
        self._cost_map = None
        self.last_stats: dict = {}

    def set_costmap(self, cost_map) -> None:
        self._base = cost_map
        self._cost_map = cost_map.get_inflated_map(inflation_radius=self.INFLATION_RADIUS)

    def get_costmap(self):
        return self._cost_map

    # --- the map as arrays, indexed [i, j] with i along x, as MapHandler / CMap2D
    def _prepare(self, goal: np.ndarray) -> None:
        self._res = float(self._cost_map.get_resolution())
        self._origin = np.asarray(self._cost_map.get_origin(), dtype=float)
        self._free = self._cost_map.get_map_as_np("occupancy") == 0
        self._occupied = self._base.get_map_as_np("occupancy") > 0.5
        self._sdf = self._base.get_map_as_np("sdf")  # computed (and cached) by get_inflated_map already
        self._shape = np.array(self._free.shape)
        self._field = self._cost_map.construct_dijkstra_map(goal_pose=np.asarray(goal, dtype=float))

    def _cells(self, xy: np.ndarray):
        """
        :return: cell indices (N, 2), inside the map (N,)
        """
        ij = np.floor((xy - self._origin) / self._res).astype(int)
        inside = np.all((ij >= 0) & (ij < self._shape), axis=-1)
        return np.where(inside[..., None], ij, 0), inside

    def _sdf_at(self, xy: np.ndarray) -> np.ndarray:
        ij, inside = self._cells(np.atleast_2d(xy))
        return np.where(inside, self._sdf[ij[:, 0], ij[:, 1]], -np.inf)

    def _valid(self, xy: np.ndarray) -> np.ndarray:
        """
        Whether each sample (..., 2) may be driven through
        """
        ij, inside = self._cells(xy)
        free = inside & self._free[ij[..., 0], ij[..., 1]]
        # next to the start or the goal: in the inflation, not closer to the obstacles than the start / the goal is
        for center, clearance in ((self._start, self._start_sdf), (self._goal, self._goal_sdf)):
            if clearance >= self.INFLATION_RADIUS:
                continue
            near = np.linalg.norm(xy - center, axis=-1) <= self.INFLATION_RADIUS
            loose = (inside & near & ~self._occupied[ij[..., 0], ij[..., 1]]
                     & (self._sdf[ij[..., 0], ij[..., 1]] >= clearance - self._res))
            free = free | loose
        return free

    def _heuristic(self, xy: np.ndarray) -> np.ndarray:
        ij, inside = self._cells(np.atleast_2d(xy))
        field = np.where(inside, self._field[ij[:, 0], ij[:, 1]], np.inf)
        straight = np.linalg.norm(np.atleast_2d(xy) - self._goal, axis=1)
        return np.where(field < NO_VALUE, field, straight)

    def _key(self, x: float, y: float, yaw: float):
        return (int(math.floor(x / self.xy_cell)), int(math.floor(y / self.xy_cell)),
                int(math.floor(wrap(yaw) / (2.0 * math.pi) * self.yaw_bins + 0.5)) % self.yaw_bins)

    def _arcs(self, x: float, y: float, yaw: float):
        """
        Samples of the motion primitives from (x, y, yaw)
        :return: samples (K, M, 2), end headings (K,), curvatures (K,)
        """
        kappa = np.asarray(self.curvatures, dtype=float) / self.r_min
        n = int(round(self.step / self.sample))
        s = self.step * np.arange(1, n + 1) / n
        theta = yaw + kappa[:, None] * s[None, :]
        safe = np.where(kappa == 0.0, 1.0, kappa)[:, None]
        dx = np.where(kappa[:, None] == 0.0, s * math.cos(yaw), (np.sin(theta) - math.sin(yaw)) / safe)
        dy = np.where(kappa[:, None] == 0.0, s * math.sin(yaw), (math.cos(yaw) - np.cos(theta)) / safe)
        return np.stack((x + dx, y + dy), axis=-1), theta[:, -1], kappa

    def _line(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        Samples from a (excluded) to b (included)
        """
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / self.sample)))
        return a + (b - a) * (np.arange(1, n + 1) / n)[:, None]

    def _all_headings(self, yaw0: float):
        return [float(wrap(yaw0 + 2.0 * math.pi * b / self.yaw_bins)) for b in range(self.yaw_bins)]

    def _search(self, start: np.ndarray, goal: np.ndarray, start_headings, stats: dict):
        """
        :param start_headings: (yaw, cost of turning to it) of the start nodes
        :return: (nodes, (index of the last node, samples of the line to the goal)), or None with stats["reason"]
        """
        # nodes: x, y, yaw, g, parent, curvature
        nodes = []
        best = {}
        open_list = []
        counter = 0
        h0 = float(self._heuristic(start)[0])
        for yaw, g in start_headings:
            nodes.append((start[0], start[1], yaw, g, -1, 0.0))
            heapq.heappush(open_list, (g + h0, np.random.random(), counter, len(nodes) - 1))
            counter += 1
        closed = set()
        while open_list:
            _, _, _, index = heapq.heappop(open_list)
            x, y, yaw, g, _, kappa_prev = nodes[index]
            key = self._key(x, y, yaw)
            if key in closed:
                continue
            closed.add(key)
            stats["expansions"] += 1
            if stats["expansions"] > self.max_expansions:
                stats["reason"] = "max expansions"
                return None
            here = np.array([x, y])
            dist = float(np.linalg.norm(goal - here))
            if dist <= self.shot_dist:
                bearing = math.atan2(goal[1] - y, goal[0] - x)
                if dist <= self.goal_tol or abs(wrap(bearing - yaw)) <= self.shot_angle:
                    line = self._line(here, goal)
                    if np.all(self._valid(line)):
                        return nodes, (index, line)
            samples, yaws, kappas = self._arcs(x, y, yaw)
            ok = np.all(self._valid(samples), axis=1)
            if not np.any(ok):
                continue
            h = self._heuristic(samples[:, -1])
            for k in np.flatnonzero(ok):
                nx, ny, nyaw = float(samples[k, -1, 0]), float(samples[k, -1, 1]), float(wrap(yaws[k]))
                nkey = self._key(nx, ny, nyaw)
                if nkey in closed:
                    continue
                ng = g + self.step * (1.0 + self.w_turn * abs(kappas[k])) + self.w_switch * abs(kappas[k] - kappa_prev)
                if ng >= best.get(nkey, np.inf):
                    continue
                best[nkey] = ng
                nodes.append((nx, ny, nyaw, ng, index, float(kappas[k])))
                heapq.heappush(open_list, (ng + float(h[k]), np.random.random(), counter, len(nodes) - 1))
                counter += 1
        stats["reason"] = "no path"
        return None

    def make_plan(self, start_pos: np.ndarray, goal_pos: np.ndarray) -> Tuple:
        """
        :return: indices of the path (N, 2), path (1, N, 2); (empty (0, 2), None) if not found
        """
        t_start = time.perf_counter()
        start = np.asarray(start_pos, dtype=float)
        goal = np.asarray(goal_pos, dtype=float)
        self._start, self._goal = start, goal
        self._prepare(goal)
        self._start_sdf = float(self._sdf_at(start)[0])
        self._goal_sdf = float(self._sdf_at(goal)[0])
        yaw0 = self.heading_fn(start) if self.heading_fn is not None else None
        stats = dict(expansions=0, start_yaw=yaw0, start_rotation=0.0, rotated_search=False, reason="", time=0.0)
        self.last_stats = stats

        def fail(reason: str):
            stats["reason"] = reason
            stats["time"] = time.perf_counter() - t_start
            return np.empty((0, 2), dtype=int), None

        if not self._valid(start[None])[0] or not self._valid(goal[None])[0]:
            return fail("start or goal in an obstacle")
        start_cell, inside = self._cells(start[None])
        if self._free[start_cell[0, 0], start_cell[0, 1]] and not self._field[start_cell[0, 0], start_cell[0, 1]] < NO_VALUE:
            return fail("goal not reachable")

        if yaw0 is None:
            found = self._search(start, goal, [(yaw, 0.0) for yaw in self._all_headings(0.0)], stats)
        else:
            found = self._search(start, goal, [(yaw0, 0.0)], stats)
            if found is None and stats["reason"] == "no path":  # boxed in: turn in place at the start
                stats["rotated_search"] = True
                found = self._search(start, goal, [(yaw, self.rotation_cost * abs(wrap(yaw - yaw0)))
                                                   for yaw in self._all_headings(yaw0)], stats)
        if found is None:
            return fail(stats["reason"])
        nodes, end = found

        # the path: the arcs from the start, then the line to the goal
        chain = []
        index = end[0]
        while index >= 0:
            chain.append(nodes[index])
            index = nodes[index][4]
        chain.reverse()
        points = [start[None]]
        for parent, child in zip(chain[:-1], chain[1:]):
            samples, _, kappas = self._arcs(parent[0], parent[1], parent[2])
            points.append(samples[int(np.argmin(np.abs(kappas - child[5])))])
        points.append(end[1])
        path = np.vstack(points)
        stats["start_rotation"] = 0.0 if yaw0 is None else float(abs(wrap(chain[0][2] - yaw0)))
        stats["time"] = time.perf_counter() - t_start
        stats["length"] = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        return self._cost_map.pose_array2index_array(path), path[np.newaxis]


class HeadingProvider:
    """
    The heading of the robot of env at the start of a plan. A plan starts where the robot is now, where it was at the
    request of a replan (p(t), committed_start.py), or on DWA's prediction (p_hat, and the start of compute_bid):
    - the robot's position now: its yaw now
    - a position in the recent history of the recorder (LocalPlannerRecorder.history): the direction of DWA's
      predicted motion from there
    - otherwise, or with too little motion (< MIN_MOTION m): the robot's yaw now
    """

    MIN_MOTION = 0.01  # [m]
    HISTORY = 12  # entries of the recorder's history searched, newest first

    def __init__(self, env, recorder=None) -> None:
        self._env = env
        self.recorder = recorder

    def _yaw_now(self) -> Optional[float]:
        state = getattr(self._env._simulator, "_robot_state", None)
        return None if state is None else float(state.yaw)

    def __call__(self, start: np.ndarray) -> Optional[float]:
        start = np.asarray(start, dtype=float)
        state = getattr(self._env._simulator, "_robot_state", None)
        if state is not None and np.allclose(np.asarray(state.pos, dtype=float), start, atol=1e-9):
            return float(state.yaw)
        history = list(self.recorder.history)[-self.HISTORY:] if self.recorder is not None else []
        for pos, predicted in reversed(history):
            if predicted is None:
                continue
            points = np.vstack((np.asarray(pos, dtype=float)[None], np.asarray(predicted, dtype=float)[:, :2]))
            match = np.flatnonzero(np.all(np.abs(points - start) <= 1e-9, axis=1))
            if len(match) == 0:
                continue
            k = int(match[0])
            motion = points[k + 1] - points[k] if k + 1 < len(points) else points[k] - points[k - 1]
            if np.linalg.norm(motion) >= self.MIN_MOTION:
                return float(math.atan2(motion[1], motion[0]))
            break
        return self._yaw_now()
