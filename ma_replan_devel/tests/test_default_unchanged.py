"""
The default global planner (Dijkstra) gives the same results as before ma_replan/hybrid_astar.py was added: runs of
experiments/token_replan.py without --planner (and with planner="dijkstra"), in processes that import hybrid_astar,
are compared byte for byte with result yaml files in outputs/ (committed with the code that made them)
"""
import os

import pytest

from conftest import DEVEL_DIR, run_python_parallel

SWEEP = os.path.join(DEVEL_DIR, "outputs", "token_replan", "sweep")
# (variant, robots, seed, run_variant keyword arguments, reference)
CASES = [
    ("merit_shared", 4, 0, {"speed": 1.6}, os.path.join(SWEEP, "4robot_speed1.6")),
    ("merit_shared", 6, 3, {"timing": "tracker", "positions": "visible"},
     os.path.join(SWEEP, "6robot_tracker_positionsvisible")),
    ("merit_shared", 8, 0, {"speed": 2.0, "positions": "none", "planner": "dijkstra"},
     os.path.join(SWEEP, "8robot_speed2.0_positionsnone")),
    ("merit_committed", 4, 0, {}, os.path.join(DEVEL_DIR, "outputs", "token_replan", "4robot")),
]

RUN = """
import tempfile
import ma_replan.hybrid_astar  # imported, not used
from experiments.token_replan import run_variant
with tempfile.TemporaryDirectory() as d:
    run_variant({variant!r}, {seed}, d, {robots}, video=False, **{kwargs!r})
    with open(d + "/results/{variant}_seed{seed}.yaml", "rb") as f:
        print("RESULT" + f.read().hex())
"""


@pytest.mark.slow
def test_default_planner_reproduces_the_results():
    for _, _, _, _, ref in CASES:
        assert os.path.isdir(ref), ref
    outs = run_python_parallel([RUN.format(variant=v, robots=n, seed=s, kwargs=k) for v, n, s, k, _ in CASES])
    for (variant, robots, seed, kwargs, ref), out in zip(CASES, outs):
        got = bytes.fromhex(out.split("RESULT", 1)[1].strip())
        with open(os.path.join(ref, "results", f"{variant}_seed{seed}.yaml"), "rb") as f:
            expected = f.read()
        assert got == expected, f"{variant} {robots} robots seed {seed} {kwargs} differs from {ref}"
