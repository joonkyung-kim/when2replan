"""
How often the positions the shared variants read every step (shared.seen_robots, all other robots, exact) are of
robots the lidar does not see: no scan point within the robot's radius + 0.3 m of the other robot.
Run from ma_replan_devel (seed 0, no video):
python3 -m experiments.measure.visibility merit_shared 8 [tracker]
(docs/results/timing_sweep.md, what the lidar sees)
"""
import sys
import tempfile
from collections import defaultdict

import numpy as np

variant, num_robots = sys.argv[1], int(sys.argv[2])
timing = sys.argv[3] if len(sys.argv) > 3 else None
from ma_replan import shared_plans as shared
from ma_replan import multi_robot as mr
import experiments.token_replan as tr

RADIUS = 1.0
original_observe = mr.MultiRobotSimulator._observe


def observe(self, robot_state, min_dist):
    obs = original_observe(self, robot_state, min_dist)
    self._last_scan = obs.scan_points.get_points()
    self._last_pos = np.asarray(robot_state.pos, dtype=float)
    return obs


mr.MultiRobotSimulator._observe = observe
counts = defaultdict(int)  # reason -> count
gaps = []  # lengths of the runs of not seen steps per (observer, other)
state = {}
original_update = shared.SpeedTracker.update


def update(self):
    sim = self._env._simulator
    seen = shared.seen_robots(self._env, self._robot_id, self._num_robots)
    scan = getattr(sim, "_last_scan", None)
    for other, pos in seen.items():
        if self._board.done_step.get(other, np.inf) < self._clock[0]:
            continue
        dist = float(np.linalg.norm(pos - sim._last_pos))
        hit = scan is not None and len(scan) and np.min(np.linalg.norm(scan - pos, axis=1)) < RADIUS + 0.3
        if hit:
            reason = "seen"
        elif dist > 10.0 + RADIUS:
            reason = "out of range (> 10 m)"
        else:
            reason = "occluded"
        counts[reason] += 1
        key = (self._robot_id, other)
        if reason == "seen":
            if state.get(key):
                gaps.append(state[key])
            state[key] = 0
        else:
            state[key] = state.get(key, 0) + 1
    return original_update(self)


shared.SpeedTracker.update = update
with tempfile.TemporaryDirectory() as d:
    tr.run_variant(variant, 0, d, num_robots, video=False, timing=timing)
gaps += [g for g in state.values() if g]
total = sum(counts.values())
print(f"== {variant} {num_robots} robots {timing or ''}: {total} (observer, other robot, step) pairs")
for reason, c in sorted(counts.items(), key=lambda x: -x[1]):
    print(f"  {reason:24s} {c:6d}  {100 * c / total:5.1f} %")
g = np.array(gaps) * 0.1
print(f"  not seen stretches: {len(g)}, mean {g.mean():.1f} s, median {np.median(g):.1f} s, max {g.max():.1f} s")
