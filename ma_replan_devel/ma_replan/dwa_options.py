"""
Options for DWA (navigation_stack_py/local_planner/dwa_planner.py) that change only one DWAPlanner instance, as
shared_plans.patch_dwa does. Without an option nothing is changed.

DWA rates each candidate (a command kept for 1 s) only by where its prediction ends: the distance to the global path
and to the sub-goal. The heading term has the weight 1e-4. When every candidate that moves forward collides (the
robot faces a pillar), the candidates left keep the robot in place, and of these the one that slides sideways
(vel_y_limit +-0.1 m/s) comes closer to the path, so it is chosen, while turning in place gains nothing. The robot then
slides along the pillar at 0.1 m/s, which a differential drive robot cannot do.

- "unicycle": no lateral motion, vel_y_limit [0, 0] with one sample (40 candidates instead of 120)
- "recovery": when DWA keeps the robot still (the chosen candidate's speed at the end of its prediction is below
  V_EPS), a manoeuvre with a target heading fixed when it starts:
    target: of HEADINGS directions, those in which a straight line of FREE_DIST is free by DWA's own collision check
            (its cost map, ROBOT_RADIUS), with free neighbours (+-360/HEADINGS deg) too, the one closest to the path
            (the direction to the point LOOKAHEAD ahead of the nearest point of the path). The direction of the path
            alone is not enough: next to a pillar it can still point into the inflation
    turn:   more than ALIGN_TOL from the target, the candidate that stays in place and ends closest to the target, one
            with a finite cost if there is one, until within ALIGN_DONE
    drive:  the forward candidate that ends closest to the target, of those with a cost below MAX_DRIVE_COST (finite
            and not penalized for coming close to another robot, shared_plans.DWA_PENALTY, so a stop to let another
            robot pass stays), until the robot has moved DRIVE_DIST. Without such a candidate the manoeuvre ends
  Turning alone is not enough: facing a free heading, DWA can still prefer to stop and turn back towards the path.
  The manoeuvre ends whenever DWA moves forward by itself.
  When every candidate collides (the robot is already a little inside the inflation, e.g. 1.03 m from a pillar), DWA
  cannot move at all. Then a candidate counts as free if it never comes closer to the obstacles than the robot is
  now (as the start of ma_replan/hybrid_astar.py): of those that move forward, the one that ends farthest from the
  obstacles is chosen, without one the robot turns in place to a heading that is free in that sense.
  The choice is always one of DWA's candidates, so its prediction (predict_path_list, best_index) stays consistent
- "unicycle_recovery": both
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

OPTIONS = ("unicycle", "recovery", "unicycle_recovery")
V_EPS = 0.05  # [m/s] the chosen candidate does not move forward
IN_PLACE = 0.05  # [m] a candidate that moves less than this over its prediction stays in place
LOOKAHEAD = 1.0  # [m] the direction of the path is to the point this far ahead of the nearest point
MIN_TARGET_DIST = 0.3  # [m] no direction when the robot is this close to that point (the end of the path)
ALIGN_TOL = np.deg2rad(15.0)  # [rad] facing the target this closely, the manoeuvre drives without turning first
ALIGN_DONE = np.deg2rad(5.0)  # [rad] the turn ends this close to the target (the free heading has 5 deg of margin)
HEADINGS = 72  # directions checked for a free heading
FREE_DIST = 1.0  # [m] a heading is free if a straight line this long from the robot does not collide
FREE_STEP = 0.1  # [m] points checked along that line
DRIVE_DIST = 0.5  # [m] the drive of the manoeuvre ends after this distance
MAX_DRIVE_COST = 500.0  # a forward candidate costing more is penalized (shared_plans.DWA_PENALTY = 1000)


@dataclass
class RecoveryStats:
    steps: int = 0  # steps where the recovery changed DWA's choice


@dataclass
class Manoeuvre:
    mode: Optional[str] = None  # None, "turn" or "drive"
    target: float = 0.0  # [rad]
    origin: Optional[np.ndarray] = None  # where the drive started

    def reset(self) -> None:
        self.mode, self.origin = None, None


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def path_direction(pos: np.ndarray, path: np.ndarray) -> Optional[float]:
    """
    :param path: (N, 2)
    :return: direction from pos to the point LOOKAHEAD ahead of the nearest point of the path, None if that point is
             closer than MIN_TARGET_DIST
    """
    nearest = int(np.argmin(np.linalg.norm(path - pos, axis=1)))
    rest = path[nearest:]
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(rest, axis=0), axis=1))))
    target = rest[min(int(np.searchsorted(along, LOOKAHEAD)), len(rest) - 1)]
    if np.linalg.norm(target - pos) < MIN_TARGET_DIST:
        return None
    return float(np.arctan2(target[1] - pos[1], target[0] - pos[0]))


def free_heading(pos: np.ndarray, direction: float, collides) -> float:
    """
    :param collides: collides(xy) -> bool, DWA's collision check of a position
    :return: of the free headings (a straight line of FREE_DIST from pos does not collide), the one closest to
             direction whose neighbours (+-360/HEADINGS deg) are free too, so that a robot turned to it within
             ALIGN_DONE can move forward (next to a pillar, at the edge of the inflation, a few degrees towards the
             pillar collide); without such a heading the closest free one, direction if none is free
    """
    headings = direction + np.arange(HEADINGS) * 2.0 * np.pi / HEADINGS
    dists = np.arange(1, int(round(FREE_DIST / FREE_STEP)) + 1) * FREE_STEP
    free = np.array([not any(collides(pos + d * np.array([np.cos(h), np.sin(h)])) for d in dists) for h in headings])
    margin = free & np.roll(free, 1) & np.roll(free, -1)
    order = np.argsort(np.abs(wrap(headings - direction)), kind="stable")
    for mask in (margin, free):
        for k in order:
            if mask[k]:
                return float(wrap(headings[k]))
    return direction


def in_place_toward(trajs: np.ndarray, costs: np.ndarray, pose: np.ndarray, heading: float) -> int:
    """
    :return: the candidate that stays in place and ends closest to heading, one with a finite cost if there is one,
             -1 if none stays in place
    """
    moved = np.max(np.linalg.norm(trajs[:, :, :2] - pose[:2], axis=2), axis=1)
    in_place = np.flatnonzero(moved < IN_PLACE)
    if len(in_place) == 0:
        return -1
    finite = in_place[np.isfinite(costs[in_place])]
    if len(finite):
        in_place = finite
    return int(in_place[np.argmin(np.abs(wrap(heading - trajs[in_place, -1, 2])))])


def escape_choice(trajs: np.ndarray, pose: np.ndarray, direction: float, clearance, radius: float) -> int:
    """
    Every candidate collides: free is what does not come closer to the obstacles than the robot is now
    :param clearance: clearance(xy) -> distance [m] that DWA's collision check compares with radius
    :return: the forward candidate that ends farthest from the obstacles, else the candidate in place that ends closest
             to a free heading (of direction), -1 if there is neither
    """
    floor = min(radius, clearance(pose[:2])) - 1e-6
    ok = np.array([all(clearance(p) >= floor for p in traj[:, :2]) for traj in trajs])
    forward = np.flatnonzero(ok & (trajs[:, -1, 3] >= V_EPS))
    if len(forward):
        return int(forward[np.argmax([clearance(trajs[i, -1, :2]) for i in forward])])
    heading = free_heading(pose[:2], direction, lambda xy: clearance(xy) < floor)
    return in_place_toward(trajs, np.full(len(trajs), np.inf), pose, heading)


def recovery_choice(trajs: np.ndarray, costs: np.ndarray, index: int, pose: np.ndarray, path: np.ndarray,
                    state: Manoeuvre, collides=None, clearance=None, radius: float = None) -> int:
    """
    :param trajs: DWA's candidates (N, steps, [x, y, yaw, vx, vy, w])
    :param costs: their costs (N,)
    :param index: DWA's choice
    :param pose: [x, y, yaw] of the robot
    :param path: reference path (M, 2)
    :param state: the manoeuvre, updated
    :param collides: collides(xy) -> bool, DWA's collision check, None: the target is the direction of the path
    :param clearance, radius: for escape_choice when every candidate collides, None: not used
    :return: the candidate to use
    """
    if index < 0 or len(trajs) == 0 or path is None or len(path) == 0:
        state.reset()
        return index
    direction = path_direction(pose[:2], path)
    if direction is None:
        state.reset()
        return index
    if clearance is not None and not np.any(np.isfinite(costs)):
        # DWA's argmin is then its first candidate, whatever it does
        state.reset()
        escape = escape_choice(trajs, pose, direction, clearance, radius)
        return index if escape < 0 else escape
    if trajs[index, -1, 3] >= V_EPS:
        state.reset()  # DWA moves forward by itself
        return index
    if state.mode is None:
        state.target = direction if collides is None else free_heading(pose[:2], direction, collides)
        state.mode = "drive" if abs(wrap(state.target - pose[2])) <= ALIGN_TOL else "turn"
    if state.mode == "turn":
        if abs(wrap(state.target - pose[2])) > ALIGN_DONE:
            turn = in_place_toward(trajs, costs, pose, state.target)
            if turn < 0:
                state.reset()
                return index
            return turn
        state.mode = "drive"
    if state.origin is None:
        state.origin = pose[:2].copy()
    if np.linalg.norm(pose[:2] - state.origin) >= DRIVE_DIST:
        state.reset()
        return index
    forward = np.flatnonzero((trajs[:, -1, 3] >= V_EPS) & (costs < MAX_DRIVE_COST))
    if len(forward) == 0:
        state.reset()
        return index
    return int(forward[np.argmin(np.abs(wrap(state.target - trajs[forward, -1, 2])))])


def apply_dwa_option(dwa, option: Optional[str]) -> Optional[RecoveryStats]:
    """
    :param dwa: a DWAPlanner, before it is wrapped (LocalPlannerRecorder) or patched (shared_plans.patch_dwa)
    :return: the counts of the recovery, None without it
    """
    if option is None:
        return None
    if option not in OPTIONS:
        raise ValueError(f"unknown dwa option {option}")
    if option in ("unicycle", "unicycle_recovery"):
        dwa.LINEAR_VEL_Y_LIMIT = {"MAX": 0.0, "MIN": 0.0}
        dwa.LINEAR_VEL_Y_RESOLUTION = 1
    if option not in ("recovery", "unicycle_recovery"):
        return None

    stats = RecoveryStats()
    state = Manoeuvre()
    context = {}
    compute = dwa.compute_velocity_command
    find_best = dwa._find_best_trajectory

    def compute_velocity_command(robot_obs, goal_state, reference_path):
        robot = robot_obs.state
        context["pose"] = np.array([robot.pos[0], robot.pos[1], robot.yaw], dtype=float)
        context["path"] = None if reference_path is None else np.asarray(reference_path)[0]
        try:
            return compute(robot_obs, goal_state, reference_path)
        finally:
            context.clear()

    def find_best_trajectory(trajs, costs):
        index = find_best(trajs, costs)
        if "pose" not in context:
            return index
        cost_map = dwa.get_costmap()
        resolution = cost_map.get_resolution()
        clearance = lambda xy: cost_map.get_obs_dist(xy) + resolution  # noqa: E731  check_collision's distance
        choice = recovery_choice(trajs, np.asarray(costs), index, context["pose"], context["path"], state,
                                 lambda xy: clearance(xy) < dwa.ROBOT_RADIUS, clearance, dwa.ROBOT_RADIUS)
        if choice != index:
            stats.steps += 1
        return choice

    dwa.compute_velocity_command = compute_velocity_command
    dwa._find_best_trajectory = find_best_trajectory
    return stats
