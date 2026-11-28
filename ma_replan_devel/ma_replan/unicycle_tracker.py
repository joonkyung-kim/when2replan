"""
    Times along a path from a rollout of a unicycle that tracks it, like the closed-loop prediction of CL-RRT/DMA-RRT

    shared_plans.py with TIMING = "tracker" uses these times instead of SPEED: the sender attaches them to its shared
    path, and each robot times its own paths with them in the conflict checks.

    The robot of when2replan's simulator is a unicycle with a small sideways speed (|vy| <= 0.1 m/s), which this
    leaves out. The tracker is pure pursuit along the Dijkstra path, with DWA's limits (config/run/multi_robot.yaml,
    dwa_planner.py):
    - lookahead LOOKAHEAD = 1.0 m, the robot radius. The times are those of the path points, so the rollout has to
      stay on the path: with DWA's sub goal distance (3 v + 2 m, up to 8 m) it cut across the corners, through the
      pillars, and passed the corner points too early. On the shared paths of merit_shared (4 robots, seed 0) 1.0 m
      keeps the rollout within 0.77 m of the path and its center 0.92 m from the pillars (the paths: 0.97 m); 0.7 m
      oscillates on the grid steps of the path, 1.5 m and 2.0 m cut the corners closer to the pillars (0.52, 0.27 m)
    - speed command MAX_SPEED, lowered so that the turn rate stays within MAX_TURN_RATE (the curvature is kept),
      and so that the robot can stop at the end of the path
    - turning in place when the lookahead point is behind (DWA has no reverse)
    - acceleration limits of DWA, control interval 0.1 s, the same update as the simulator
    It does not see obstacles or the other robots: the times are those of a robot alone on the path.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

DT = 0.1  # [s] control interval of the simulator
MAX_SPEED = 2.0  # [m/s] DWA vel_x_limit max (min 0: no reverse)
MAX_TURN_RATE = 2.0  # [rad/s] DWA vel_theta_limit
MAX_ACCEL = 2.5  # [m/s^2] DWA ACCEL_LIMIT ax
MAX_TURN_ACCEL = 4.0  # [rad/s^2] DWA ACCEL_LIMIT dw
LOOKAHEAD = 1.0  # [m] pure pursuit lookahead along the path, the robot radius
TURN_TIME = 0.5  # [s] turning in place aims to face the lookahead point in this time
GOAL_TOLERANCE = 0.2  # [m] the end of the path is reached this close
MAX_TIME = 60.0  # [s] the rollout stops here, the rest of the path is timed at fallback_speed


def arc_length(path: np.ndarray) -> np.ndarray:
    return np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))))


def track_times(path: np.ndarray, yaw: Optional[float] = None, speed: float = 0.0, turn_rate: float = 0.0,
                max_time: float = MAX_TIME, fallback_speed: float = 1.6) -> np.ndarray:
    """
    Time at which the tracker reaches each point of the path, starting at path[0], see track
    """
    return track(path, yaw, speed, turn_rate, max_time, fallback_speed)[0]


def track(path: np.ndarray, yaw: Optional[float] = None, speed: float = 0.0, turn_rate: float = 0.0,
          max_time: float = MAX_TIME, fallback_speed: float = 1.6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Time at which the tracker reaches each point of the path, starting at path[0], and the rollout
    :param path: size: (N, 2)
    :param yaw: heading at path[0], the direction of the path if None
    :param speed: forward speed at path[0] [m/s]
    :param turn_rate: turn rate at path[0] [rad/s]
    :param max_time: the rollout stops at this time [s], e.g. the horizon of the conflict checks
    :return: times [s] from path[0], non-decreasing, size: (N,)
             rollout: after each control step, [x, y, yaw, v, w, lookahead x, lookahead y, last point reached]
             (the lookahead point is the one the step steered to), size: (steps + 1, 8), row 0 is the start
    """
    path = np.asarray(path, dtype=float)
    n = len(path)
    times = np.zeros(n)
    if n <= 1:
        return times, np.array([[*path[0], 0.0 if yaw is None else yaw, speed, turn_rate, *path[0], 0]])
    cum = arc_length(path)
    length = float(cum[-1])
    xs, ys = path[:, 0], path[:, 1]
    x, y = float(xs[0]), float(ys[0])
    if yaw is None:
        k = int(np.searchsorted(cum, min(0.5, length)))
        yaw = math.atan2(ys[k] - y, xs[k] - x)
    theta = float(yaw)
    v = float(np.clip(speed, 0.0, MAX_SPEED))
    w = float(np.clip(turn_rate, -MAX_TURN_RATE, MAX_TURN_RATE))

    reached = 0  # last point reached, the progress along the path
    t = 0.0
    rollout = [[x, y, theta, v, w, x, y, 0]]
    while reached < n - 1 and t < max_time:
        lookahead = LOOKAHEAD
        s_target = min(cum[reached] + lookahead, length)
        tx, ty = float(np.interp(s_target, cum, xs)), float(np.interp(s_target, cum, ys))
        dx, dy = tx - x, ty - y
        dist = math.hypot(dx, dy)
        alpha = math.atan2(math.sin(math.atan2(dy, dx) - theta), math.cos(math.atan2(dy, dx) - theta))

        # speed and turn rate commands
        remaining = length - cum[reached] + math.hypot(xs[reached] - x, ys[reached] - y)
        v_cmd = min(MAX_SPEED, math.sqrt(2.0 * MAX_ACCEL * max(remaining - GOAL_TOLERANCE, 0.0)))
        if abs(alpha) > math.pi / 2:  # behind: turn in place
            v_cmd = 0.0
            w_cmd = math.copysign(MAX_TURN_RATE, alpha)
        else:
            curvature = 2.0 * math.sin(alpha) / max(dist, 1e-6)
            if abs(curvature) > 1e-9:
                v_cmd = min(v_cmd, MAX_TURN_RATE / abs(curvature))
            w_cmd = v_cmd * curvature
            if v_cmd < 1e-3:  # at the end: face the point
                w_cmd = float(np.clip(alpha / TURN_TIME, -MAX_TURN_RATE, MAX_TURN_RATE))
        v = min(max(v_cmd, v - MAX_ACCEL * DT, 0.0), v + MAX_ACCEL * DT, MAX_SPEED)
        w = min(max(w_cmd, w - MAX_TURN_ACCEL * DT, -MAX_TURN_RATE), w + MAX_TURN_ACCEL * DT, MAX_TURN_RATE)

        # the simulator's update: the position with the heading before the step
        x += v * math.cos(theta) * DT
        y += v * math.sin(theta) * DT
        theta = math.atan2(math.sin(theta + w * DT), math.cos(theta + w * DT))
        t += DT

        # progress: the nearest point up to the lookahead ahead of the last one reached
        end = int(np.searchsorted(cum, cum[reached] + lookahead, side="right"))
        window = slice(reached, min(max(end, reached + 2), n))
        d = np.hypot(xs[window] - x, ys[window] - y)
        nearest = reached + int(np.argmin(d))
        if math.hypot(xs[-1] - x, ys[-1] - y) < GOAL_TOLERANCE:
            nearest = n - 1
        if nearest > reached:
            # the points passed in this step, in between by arc length
            span = cum[nearest] - cum[reached]
            frac = (cum[reached + 1: nearest + 1] - cum[reached]) / span if span > 0 else 1.0
            times[reached + 1: nearest + 1] = t - DT + DT * frac
            reached = nearest
        rollout.append([x, y, theta, v, w, tx, ty, reached])
    if reached < n - 1:  # not at the end within max_time
        times[reached + 1:] = times[reached] + (cum[reached + 1:] - cum[reached]) / fallback_speed
    return times, np.array(rollout)
