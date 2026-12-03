"""
Space-time planning for the shared variants (--planner spacetime of experiments/token_replan.py)

TimedDijkstra (shared_plans.py) only changes the shape of a path: around a conflict it adds the other robot's
predicted positions as obstacle discs to the 2D map and plans again, so a robot can go around another one but never
wait for it. Here the discs live in (x, y, t) and the search is over (x, y, t):

- state: a map cell and a time bin of BIN seconds after t0 (the time the new path is used, k + 9 with the committed
  start). The time itself is continuous, the bin is only the key of the closed set, as Hybrid A* bins its states
- actions: the 8 neighbours at shared.SPEED (0.0625 s or 0.088 s per move), or wait in the cell until the next bin
- obstacles: for each bin and each other robot, its positions predicted by the PlanBoard (as TimedDijkstra and
  DWA use them) at times sampled every SAMPLE_DT over the bin +- TIME_MARGIN, each a disc of shared.DISC_RADIUS plus
  this robot's radius and inflation (what Dijkstra sees of a red disc). As in TimedDijkstra, discs centred within
  KEEP_OUT of the start or the goal are left out. Bins after HORIZON are free
- cost: the arrival time, A* with the Dijkstra field of the goal / the plan speed as the heuristic
- without a plan within MAX_EXPANSIONS (or at the reset), TimedDijkstra plans as before

TIME_MODEL sets the speed the plan's times are made with (--timing of experiments/token_replan.py):
- "speed": shared.SPEED (1.6 m/s) for every move
- "measured": the robot's own cruising speed, the mean of its speeds above MOVING_SPEED over the last MEASURE_WINDOW,
  clipped to [MIN_PLAN_SPEED, shared.MAX_SPEED] (shared.SPEED before there are enough samples)
- "tracker": the search runs at the mean speed of the unicycle tracker (ma_replan/unicycle_tracker.py) along the
  robot's current path, then the plan is timed again by the tracker, piece by piece between the waits (from the
  robot's state now, from rest after a wait). A wait ends at its planned departure, or at the arrival if that is later.
  The new times are kept only if no point (and no wait, over all its bins) falls in a blocked cell of its bin,
  otherwise the times of the search stay (counted in stats["retime_rejected"])

The plan has times, with the waits as a point repeated with two times. SpaceTimePostingPlanner sends these times
with the shared path (as TIMING = "tracker" does with the tracker's times), keeps the robot's own schedule for the
conflict check of its bid, and gives the waits to apply_waits, which makes DWA stop at a wait point until its
departure time by cutting DWA's reference path there. Between the waits DWA drives as before, without a schedule.
"""

from __future__ import annotations

import heapq
import math
import time
from typing import Dict, List, Optional

import numpy as np

from ma_replan import shared_plans as shared
from ma_replan.merit_token import PostingPlanner

BIN = 1.0  # [s] time bins of the search and the obstacles
TIME_MARGIN = 0.5  # [s] an obstacle of a bin is where the other robot is predicted from the bin's start - this to its end + this
SAMPLE_DT = 0.25  # [s] spacing of the predicted positions within a bin
KEEP_OUT = shared.DISC_RADIUS + shared.ROBOT_RADIUS + 0.2  # [m] as in TimedDijkstra
ESCAPE_DIST = 1.2  # [m] a start inside the inflation may move through inflated (not occupied) cells this close to it
MAX_EXPANSIONS = 200_000
NO_VALUE = 1e6  # Dijkstra field values above this: not reachable
TIME_MODEL = "speed"  # "speed", "measured" or "tracker", see above
MEASURE_WINDOW = 3.0  # [s]
MOVING_SPEED = 0.3  # [m/s] slower samples (stops, waits) are not part of the cruising speed
MIN_SAMPLES = 5
MIN_PLAN_SPEED = 1.0  # [m/s]


def record_speed(env, robot_obs, dt: float) -> None:
    """
    Keep the robot's speed of every step, for TIME_MODEL = "measured"
    """
    from collections import deque

    speeds = env.__dict__.setdefault("_own_speeds", deque(maxlen=int(round(MEASURE_WINDOW / dt))))
    speeds.append(float(np.linalg.norm(robot_obs.state.linear_vel)))


def plan_speed(env) -> float:
    """
    Speed of the moves of a new plan [m/s], by TIME_MODEL
    """
    if TIME_MODEL == "measured":
        samples = [v for v in env.__dict__.get("_own_speeds", ()) if v >= MOVING_SPEED]
        if len(samples) < MIN_SAMPLES:
            return shared.SPEED
        return float(np.clip(np.mean(samples), MIN_PLAN_SPEED, shared.MAX_SPEED))
    if TIME_MODEL == "tracker":
        from ma_replan.unicycle_tracker import track_times

        path = getattr(env, "_previous_global_path", None)
        if path is None or len(path[0]) < 2:
            return shared.SPEED
        pos = np.asarray(env._simulator.get_observation().state.pos, dtype=float)
        path = path[0]
        rest = path[int(np.argmin(np.linalg.norm(path - pos, axis=1))):]
        length = float(np.linalg.norm(np.diff(rest, axis=0), axis=1).sum()) if len(rest) > 1 else 0.0
        if length < 1.0:
            return shared.SPEED
        duration = float(track_times(rest, *shared.tracker_state(env), fallback_speed=shared.SPEED)[-1])
        return float(np.clip(length / max(duration, 1e-6), MIN_PLAN_SPEED, shared.MAX_SPEED))
    return shared.SPEED


def fallback_times(env, path: np.ndarray, committed_steps: int, dt: float) -> Optional[np.ndarray]:
    """
    Times of a path planned without the search (the reset, TimedDijkstra), by TIME_MODEL; None: the receivers
    use shared.SPEED
    """
    if TIME_MODEL == "speed":
        return None
    head = dt * np.arange(committed_steps)
    rest = path[committed_steps:]
    if TIME_MODEL == "tracker":
        from ma_replan.unicycle_tracker import track_times

        times = track_times(rest, *shared.tracker_state(env), fallback_speed=shared.SPEED)
    else:
        times = shared.arc_length(rest) / plan_speed(env)
    times = np.concatenate((head, committed_steps * dt + times))
    return np.maximum.accumulate(times + 1e-6 * np.arange(len(times)))


class SpaceTimeDijkstra(shared.TimedDijkstra):
    """
    TimedDijkstra with a space-time A* first, TimedDijkstra when that finds no path
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.last_plan: Optional[dict] = None
        self.stats = dict(plans=0, fallbacks=0, expansions=[], seconds=[], speeds=[], retimed=0, retime_rejected=0)

    def make_plan(self, start_pos: np.ndarray, goal_pos: np.ndarray, t0: Optional[float] = None):
        self.last_plan = None
        step = self._clock[0]
        if step == 0:
            return super().make_plan(start_pos, goal_pos, t0)
        t0 = step * self._board.dt if t0 is None else t0
        speed = plan_speed(self._env)
        self.stats["speeds"].append(speed)
        plan = self._search(np.asarray(start_pos, dtype=float), np.asarray(goal_pos, dtype=float), t0, step, speed)
        if plan is None:
            self.stats["fallbacks"] += 1
            return super().make_plan(start_pos, goal_pos, t0)
        self.stats["plans"] += 1
        self.last_conflict = False
        self.last_plan = plan
        cells = plan["cells"]
        keep = np.concatenate(([True], np.any(np.diff(cells, axis=0) != 0, axis=1)))  # without the repeated cells
        cost_map = self._planner.get_costmap()
        return cells[keep], cost_map.index_array2pose_array(cells[keep])

    # --- the obstacles
    def _obstacles(self, start: np.ndarray, goal: np.ndarray, t0: float, step: int, shape, res: float):
        """
        :return: blocked cells of each bin (bins, nx, ny), the disc centers of each bin [(robot, time, (x, y))]
        """
        num_bins = int(math.ceil(shared.HORIZON / BIN))
        blocked = np.zeros((num_bins,) + tuple(shape), dtype=bool)
        discs: List[List[tuple]] = [[] for _ in range(num_bins)]
        seen = shared.known_robots(self._env, self._robot_id, self._num_robots)
        speeds = self.tracker.speeds(seen) if self.tracker is not None else None
        times = t0 + np.arange(-TIME_MARGIN, num_bins * BIN + TIME_MARGIN + 1e-9, SAMPLE_DT)
        radius = shared.DISC_RADIUS + self._planner.INFLATION_RADIUS
        r_cells = int(math.ceil(radius / res))
        di, dj = np.mgrid[-r_cells: r_cells + 1, -r_cells: r_cells + 1]
        for other_id, pos in seen.items():
            speed = None if speeds is None else speeds.get(other_id)
            centers = self._board.predict(other_id, pos, step, np.maximum(times, step * self._board.dt), speed)
            for t, c in zip(times, centers):
                if np.linalg.norm(c - start) <= KEEP_OUT or np.linalg.norm(c - goal) <= KEEP_OUT:
                    continue
                first = max(int(math.floor((t - t0 - TIME_MARGIN) / BIN + 1e-9)), 0)
                last = min(int(math.floor((t - t0 + TIME_MARGIN) / BIN - 1e-9)), num_bins - 1)
                if last < first:
                    continue
                # cell (i, j) has its center at (i + 0.5, j + 0.5) * res, as index_array2pose_array
                ci, cj = c / res - 0.5
                i0, j0 = int(round(ci)), int(round(cj))
                ii, jj = i0 + di, j0 + dj
                inside = ((ii - ci) ** 2 + (jj - cj) ** 2 <= (radius / res) ** 2) \
                    & (ii >= 0) & (ii < shape[0]) & (jj >= 0) & (jj < shape[1])
                for b in range(first, last + 1):
                    blocked[b, ii[inside], jj[inside]] = True
                    discs[b].append((other_id, float(t), (float(c[0]), float(c[1]))))
        return blocked, discs

    # --- the search
    def _search(self, start: np.ndarray, goal: np.ndarray, t0: float, step: int, speed: float) -> Optional[dict]:
        t_start = time.perf_counter()
        cost_map = self._planner.get_costmap()  # inflated by robot radius + inflation radius
        res = float(cost_map.get_resolution())
        occupancy = cost_map.get_map_as_np("occupancy")
        shape = occupancy.shape
        s_ij = tuple(int(v) for v in cost_map.pose2index(start))
        g_ij = tuple(int(v) for v in cost_map.pose2index(goal))
        if not (0 <= s_ij[0] < shape[0] and 0 <= s_ij[1] < shape[1] and 0 <= g_ij[0] < shape[0] and 0 <= g_ij[1] < shape[1]):
            return None
        free = occupancy == 0
        ii, jj = np.ogrid[: shape[0], : shape[1]]
        near_start = ((ii + 0.5) * res - start[0]) ** 2 + ((jj + 0.5) * res - start[1]) ** 2 <= ESCAPE_DIST ** 2
        free = free | (near_start & (occupancy < 1.0) & (not free[s_ij]))
        free[s_ij] = free[g_ij] = True
        field = np.asarray(cost_map.construct_dijkstra_map(goal_pose=goal), dtype=float)
        euclid = np.hypot((ii + 0.5) * res - goal[0], (jj + 0.5) * res - goal[1])
        heuristic = np.where(field < NO_VALUE, field, euclid) / speed
        blocked, discs = self._obstacles(start, goal, t0, step, shape, res)
        num_bins = blocked.shape[0]

        moves = [(di, dj, math.hypot(di, dj) * res / speed)
                 for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
        best: Dict[tuple, float] = {(s_ij[0], s_ij[1], 0): 0.0}
        parent: Dict[tuple, Optional[tuple]] = {(s_ij[0], s_ij[1], 0): None}
        heap = [(float(heuristic[s_ij]), 0.0, s_ij[0], s_ij[1], 0)]
        expansions = 0
        found = None
        while heap:
            _, t, i, j, b = heapq.heappop(heap)
            key = (i, j, b)
            if best.get(key, math.inf) < t:
                continue
            expansions += 1
            if (i, j) == g_ij:
                found = key
                break
            if expansions > MAX_EXPANSIONS:
                break
            successors = [(i + di, j + dj, t + dt) for di, dj, dt in moves]
            if b < num_bins:  # waiting helps only while there are obstacles
                successors.append((i, j, (b + 1) * BIN))
            for a, c, t2 in successors:
                if not (0 <= a < shape[0] and 0 <= c < shape[1]) or not free[a, c]:
                    continue
                b2 = min(int(t2 // BIN), num_bins)
                if b2 < num_bins and blocked[b2, a, c]:
                    continue
                key2 = (a, c, b2)
                if t2 < best.get(key2, math.inf) - 1e-9:
                    best[key2] = t2
                    parent[key2] = key
                    heapq.heappush(heap, (t2 + float(heuristic[a, c]), t2, a, c, b2))
        seconds = time.perf_counter() - t_start
        self.stats["expansions"].append(expansions)
        self.stats["seconds"].append(seconds)
        if found is None:
            return None
        keys = []
        key = found
        while key is not None:
            keys.append(key)
            key = parent[key]
        keys.reverse()
        cells = np.array([(k[0], k[1]) for k in keys], dtype=int)
        times = np.array([best[k] for k in keys])  # from t0
        path = cost_map.index_array2pose_array(cells)[0]
        retimed = None
        if TIME_MODEL == "tracker":
            new_times = self._retime(path, cells, times, blocked)
            retimed = new_times is not None
            if retimed:
                times = new_times
                self.stats["retimed"] += 1
            else:
                self.stats["retime_rejected"] += 1
        waits = [(n, float(times[n - 1]), float(times[n])) for n in range(1, len(keys))
                 if keys[n][:2] == keys[n - 1][:2] and times[n] - times[n - 1] > 1e-3]
        return dict(step=step, t0=t0, start=start, goal=goal, cells=cells, times=times, path=path, waits=waits,
                    discs=discs, expansions=expansions, seconds=seconds, robot=self._robot_id, speed=speed,
                    retimed=retimed, search_times=np.array([best[k] for k in keys]))

    def _retime(self, path: np.ndarray, cells: np.ndarray, times: np.ndarray, blocked: np.ndarray):
        """
        The tracker's times along the plan, the waits kept (see TIME_MODEL), None if they fall in a blocked cell
        """
        from ma_replan.unicycle_tracker import track_times

        n = len(path)
        same = np.concatenate(([False], np.all(cells[1:] == cells[:-1], axis=1)))  # point k waits after k - 1
        groups = []  # (arrival index, departure index)
        k = 1
        while k < n:
            if same[k]:
                a = k - 1
                while k < n and same[k]:
                    k += 1
                groups.append((a, k - 1))
            else:
                k += 1
        new = np.empty(n)
        state = shared.tracker_state(self._env)
        start, t = 0, 0.0
        for a, d in groups + [(n - 1, None)]:
            seg = track_times(path[start: a + 1], *state, fallback_speed=shared.SPEED)
            new[start: a + 1] = t + seg
            if d is None:
                break
            arrival = new[a]
            for j in range(a + 1, d + 1):  # the wait: until its planned departure, or none if late
                new[j] = max(times[j], arrival)
            start, t = d, new[d]
            state = (None, 0.0, 0.0)
        new = np.maximum.accumulate(new + 1e-6 * np.arange(n))
        num_bins = blocked.shape[0]
        for k in range(n):
            b = int(new[k] // BIN)
            if b < num_bins and blocked[b, cells[k, 0], cells[k, 1]]:
                return None
        for a, d in groups:  # every bin of a wait, which may now start earlier
            for b in range(int(new[a] // BIN), min(int(new[d] // BIN), num_bins - 1) + 1):
                if blocked[b, cells[a, 0], cells[a, 1]]:
                    return None
        return new


class SpaceTimePostingPlanner(PostingPlanner):
    """
    PostingPlanner that sends the times of a space-time plan, keeps the robot's own schedule (for its bids) and its
    waits (for apply_waits), and logs the plans it takes
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.adopted: List[dict] = []

    def make_plan(self, start_pos: np.ndarray, goal_pos: np.ndarray):
        num_committed = self.num_committed
        inner = self._planner
        indices, path = super(PostingPlanner, self).make_plan(start_pos, goal_pos)  # CommittedStartPlanner
        env = inner._env
        env.__dict__["_own_schedule"] = None
        env.__dict__["_spacetime_waits"] = []
        if path is None or len(indices) <= 1:
            return indices, path
        committed_steps = self._latency_steps if self.num_committed > num_committed else 0
        start_step = self._clock[0] - committed_steps
        full = np.array(path[0])
        plan = inner.last_plan
        if plan is None:  # TimedDijkstra, or the plan at the reset: as PostingPlanner, timed by TIME_MODEL
            times = fallback_times(env, full, committed_steps, self._board.dt)
            self._board.post(self._robot_id, self._clock[0], full, times, start_step=start_step)
            return indices, path
        dt = self._board.dt
        # the shared path: p(t), DWA's prediction up to the step before p_hat, then the plan (with its waits)
        # from p_hat's cell, at the time p_hat is reached (committed_steps * dt after p(t))
        prefix = full[:committed_steps] if committed_steps > 0 else np.empty((0, 2))
        shared_path = np.vstack((prefix, plan["path"]))
        shared_times = np.concatenate((dt * np.arange(len(prefix)), committed_steps * dt + plan["times"]))
        self._board.post(self._robot_id, self._clock[0], shared_path, shared_times, start_step=start_step)
        env.__dict__["_own_schedule"] = (shared_path, start_step * dt + shared_times)
        # the waits on the path the env uses: full = p(t), DWA's prediction, the plan without its repeated cells
        offset = len(full) - int(np.sum(np.concatenate(([True], np.any(np.diff(plan["cells"], axis=0) != 0, axis=1)))))
        dedup_index = np.cumsum(np.concatenate(([True], np.any(np.diff(plan["cells"], axis=0) != 0, axis=1)))) - 1
        waits = [dict(index=int(offset + dedup_index[n]), xy=plan["path"][n], depart=float(plan["t0"] + t_dep),
                      arrive=float(plan["t0"] + t_arr)) for n, t_arr, t_dep in plan["waits"]]
        env.__dict__["_spacetime_waits"] = waits
        positions = {r: np.array(p, dtype=float) for r, p in shared.seen_robots(env, self._robot_id, len(self._board.posts)).items()}
        self.adopted.append(dict(plan, post_step=self._clock[0], start_step=start_step, shared_path=shared_path,
                                 shared_times=shared_times, env_waits=waits, others_now=positions))
        return indices, path


def apply_waits(dwa, env, clock: List[int], dt: float) -> dict:
    """
    Make DWA stop at a wait point of the robot's plan until its departure time: until then DWA's reference path ends
    at the wait point. A robot that reaches the wait point after its departure time does not wait
    :return: counts, steps: steps with a cut reference path
    """
    stats = dict(steps=0)
    compute = dwa.compute_velocity_command

    def compute_velocity_command(robot_obs, goal_state, reference_path):
        record_speed(env, robot_obs, dt)
        waits = env.__dict__.get("_spacetime_waits") or []
        now = clock[0] * dt
        active = next((w for w in waits if now < w["depart"] - 1e-9), None)
        if active is not None and reference_path is not None and active["index"] + 1 < reference_path.shape[1]:
            stats["steps"] += 1
            reference_path = reference_path[:, : active["index"] + 1]
        return compute(robot_obs, goal_state, reference_path)

    dwa.compute_velocity_command = compute_velocity_command
    return stats
