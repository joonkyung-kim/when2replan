"""
CPU time (time.thread_time, per robot thread, so not the waiting for the GIL) of the parts of a run.
Run from ma_replan_devel (seed 0, no video):
python3 -m experiments.measure.profile_variants merit_shared 8 [tracker]
(docs/results/timing_sweep.md, compute time)
"""
import sys
import tempfile
import time
from collections import defaultdict

import numpy as np

variant, num_robots = sys.argv[1], int(sys.argv[2])
timing = sys.argv[3] if len(sys.argv) > 3 else None
from ma_replan import shared_plans as shared
from ma_replan import committed_start as cs
from ma_replan import merit_token as mt
from navigation_stack_py.global_planner.djikstra_planner import DijkstraPlanner
from navigation_stack_py.local_planner.dwa_planner import DWAPlanner
import experiments.token_replan as tr

T = defaultdict(list)


def timed(name, fn):
    def wrapper(*args, **kwargs):
        t0 = time.thread_time()
        try:
            return fn(*args, **kwargs)
        finally:
            T[name].append(time.thread_time() - t0)
    return wrapper


DWAPlanner.compute_velocity_command = timed("DWA step (with shared penalty if any)", DWAPlanner.compute_velocity_command)
DijkstraPlanner.make_plan = timed("one Dijkstra search", DijkstraPlanner.make_plan)
shared.SpeedTracker.update = timed("SpeedTracker.update (errors + measured)", shared.SpeedTracker.update)
cs.CommittedStartPlanner.make_plan = timed("replan (whole)", cs.CommittedStartPlanner.make_plan)
mt.PostingPlanner.make_plan = timed("replan (whole)", mt.PostingPlanner.make_plan)
tr.compute_bid = timed("bid", tr.compute_bid)
with tempfile.TemporaryDirectory() as d:
    tr.run_variant(variant, 0, d, num_robots, video=False, timing=timing)
steps = len(T["DWA step (with shared penalty if any)"])
print(f"== {variant} {num_robots} robots {timing or ''}: {steps} robot steps")
for name, v in T.items():
    v = np.array(v) * 1000
    print(f"{name:42s} n={len(v):5d} mean {v.mean():6.1f} ms max {v.max():6.1f}  per robot-step {v.sum() / steps:6.2f} ms")
