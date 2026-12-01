"""
Hybrid A* global planner (ma_replan/hybrid_astar.py): unit tests on small maps and the sixteen pillar map, and runs of
experiments/token_replan.py with --planner hybrid_astar (slow)
"""
import json
import math
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from conftest import run_python_parallel
from ma_replan import hybrid_astar as ha
from ma_replan.hybrid_astar import HeadingProvider, HybridAStarPlanner
from ma_replan.paths import DEVEL_DIR, MULTI_ROBOT_SCENARIOS, REPO_DIR, SIXTEEN_PILLAR_MAP
from navigation_stack_py.utils import MapHandler

CONFIG = {"common": {"robot_radius": 1.0, "inflation_radius": 0.1}}
INFLATION = 1.1
RES = 0.1


def empty_map(size: float = 20.0, blocks=()):
    """
    :param blocks: obstacles (x_min, x_max, y_min, y_max) [m]
    """
    n = int(round(size / RES))
    occ = np.zeros((n, n))
    for x0, x1, y0, y1 in blocks:
        occ[int(round(x0 / RES)):int(round(x1 / RES)), int(round(y0 / RES)):int(round(y1 / RES))] = 1.0
    m = MapHandler()
    m.load_map_from_occupancy_map(occ, np.array([0.0, 0.0]), RES)
    return m


def pillar_map():
    m = MapHandler()
    m.load_map_from_file(str(REPO_DIR / SIXTEEN_PILLAR_MAP))
    return m


def scenarios():
    out = []
    for path in MULTI_ROBOT_SCENARIOS:
        with open(DEVEL_DIR / path) as f:
            s = yaml.safe_load(f)
        out.append((np.array([s["start_pose"]["x"], s["start_pose"]["y"]], dtype=float),
                    np.array([s["goal_pose"]["x"], s["goal_pose"]["y"]], dtype=float), float(s["start_pose"]["yaw"])))
    return out


def plan(cost_map, start, goal, yaw=None, **overrides):
    planner = HybridAStarPlanner(CONFIG, heading_fn=None if yaw is None else (lambda _: yaw), **overrides)
    planner.set_costmap(cost_map)
    indices, path = planner.make_plan(np.asarray(start, dtype=float), np.asarray(goal, dtype=float))
    return planner, indices, path


def segment_headings(path: np.ndarray) -> np.ndarray:
    d = np.diff(path, axis=0)
    return np.arctan2(d[:, 1], d[:, 0])


def test_output_format():
    m = pillar_map()
    start, goal, yaw = scenarios()[0]
    planner, indices, path = plan(m, start, goal, yaw)
    assert path is not None, planner.last_stats
    assert path.ndim == 3 and path.shape[0] == 1 and path.shape[2] == 2
    assert indices.shape == (path.shape[1], 2) and np.issubdtype(indices.dtype, np.integer)
    np.testing.assert_allclose(path[0, 0], start)
    assert np.linalg.norm(path[0, -1] - goal) <= 0.1
    assert np.max(np.linalg.norm(np.diff(path[0], axis=0), axis=1)) <= 0.15
    np.testing.assert_array_equal(indices, planner.get_costmap().pose_array2index_array(path[0]))


def test_straight_on_empty_map():
    planner, _, path = plan(empty_map(), (2.0, 10.0), (18.0, 10.0), yaw=0.0)
    assert path is not None
    assert planner.last_stats["length"] <= 16.0 * 1.02


def test_collision_free_on_pillar_map():
    m = pillar_map()
    for start, goal, yaw in scenarios():
        planner, _, path = plan(m, start, goal, yaw)
        assert path is not None, planner.last_stats
        p = path[0]
        far = (np.linalg.norm(p - start, axis=1) > INFLATION) & (np.linalg.norm(p - goal, axis=1) > INFLATION)
        assert np.all(m.get_obs_dist_array(p[far]) > INFLATION - RES), (start, goal)


def test_turning_radius():
    """
    The arcs keep the curvature within 1 / R_MIN: the chords of SAMPLE m turn by at most SAMPLE / R_MIN. The straight
    shot to the goal may turn by SHOT_ANGLE once, the last GOAL_TOL is left out (joined to the goal by a line)
    """
    m = pillar_map()
    for start, goal, yaw in scenarios():
        _, _, path = plan(m, start, goal, yaw)
        p = path[0]
        turns = np.abs(ha.wrap(np.diff(segment_headings(p))))
        keep = np.linalg.norm(p[1:-1] - goal, axis=1) > ha.GOAL_TOL + RES
        turns = turns[keep]
        limit = ha.SAMPLE / ha.R_MIN + 1e-6
        assert np.sum(turns > limit) <= 1, (start, goal, np.sort(turns)[-3:])
        assert np.all(turns <= ha.SHOT_ANGLE + limit)


def test_start_heading_kept_when_free():
    m = pillar_map()
    start, goal, yaw = scenarios()[4]  # (12.5, 1) up the middle corridor
    planner, _, path = plan(m, start, goal + np.array([3.0, 0.0]), yaw)  # a goal off to the side, not a straight line
    first = segment_headings(path[0][:2])[0]
    assert abs(ha.wrap(first - yaw)) <= math.radians(5.0)
    assert planner.last_stats["start_rotation"] == 0.0 and not planner.last_stats["rotated_search"]


def test_small_rotation_when_boxed_in_at_a_corner():
    # robot 0 at (1, 1) faces the corner of a pillar 1.5 m ahead: no forward arc of radius 1 m stays in the map and
    # out of the inflation, so it turns in place, as little as possible
    m = pillar_map()
    start, goal, yaw = scenarios()[0]
    planner, _, path = plan(m, start, goal, yaw)
    assert path is not None
    assert planner.last_stats["rotated_search"]
    assert 0.0 < planner.last_stats["start_rotation"] <= math.radians(20.0)


def test_turns_in_place_when_facing_a_wall():
    # a wall 1.4 m ahead: no forward arc of radius 1 m fits, the goal is behind
    m = empty_map(blocks=[(6.4, 7.0, 4.0, 16.0)])
    planner, _, path = plan(m, (5.0, 10.0), (1.5, 10.0), yaw=0.0)
    assert path is not None, planner.last_stats
    assert planner.last_stats["rotated_search"]
    assert planner.last_stats["start_rotation"] > math.pi / 2


def test_no_rotation_when_forward_arcs_reach_the_goal():
    # the goal behind, in the open: a U-turn forward, not a turn in place
    planner, _, path = plan(empty_map(), (10.0, 10.0), (5.0, 10.0), yaw=0.0)
    assert path is not None
    assert planner.last_stats["start_rotation"] == 0.0 and not planner.last_stats["rotated_search"]
    assert abs(ha.wrap(segment_headings(path[0][:2])[0])) <= math.radians(5.0)


def test_unreachable_goal_fails_cleanly():
    # the goal inside a closed box
    ring = [(6.0, 14.0, 6.0, 6.5), (6.0, 14.0, 13.5, 14.0), (6.0, 6.5, 6.0, 14.0), (13.5, 14.0, 6.0, 14.0)]
    t = time.perf_counter()
    planner, indices, path = plan(empty_map(blocks=ring), (2.0, 2.0), (10.0, 10.0), yaw=0.0)
    assert path is None and len(indices) == 0
    assert planner.last_stats["reason"] == "goal not reachable"
    assert time.perf_counter() - t < 1.0


def test_start_inside_inflation():
    # 1.05 m from the face of a pillar (x 2.1-4.1, y 2.2-4.2), facing it
    m = pillar_map()
    start = np.array([5.15, 3.2])
    assert m.get_obs_dist(start) < INFLATION
    planner, _, path = plan(m, start, (18.6, 12.5), yaw=math.pi)
    assert path is not None, planner.last_stats
    p = path[0]
    clearance = m.get_obs_dist_array(p)
    near = np.linalg.norm(p - start, axis=1) <= INFLATION
    assert np.all(clearance[near] >= clearance[0] - RES)  # never closer to the pillar than at the start
    assert np.all(clearance[~near] > INFLATION - RES)


def test_keeps_out_of_discs():
    from ma_replan.shared_plans import DISC_RADIUS, add_discs

    m = add_discs(empty_map(), [np.array([10.0, 10.0])], DISC_RADIUS)
    planner, _, path = plan(m, (2.0, 10.0), (18.0, 10.0), yaw=0.0)
    assert path is not None, planner.last_stats
    dist = np.linalg.norm(path[0] - np.array([10.0, 10.0]), axis=1)
    assert np.min(dist) >= DISC_RADIUS + INFLATION - 1.5 * RES


def test_deterministic_for_a_random_state():
    m = pillar_map()
    start, goal, yaw = scenarios()[1]
    np.random.seed(5)
    _, _, a = plan(m, start, goal, yaw)
    np.random.seed(5)
    _, _, b = plan(m, start, goal, yaw)
    np.testing.assert_array_equal(a, b)


def test_dijkstra_field_does_not_use_the_random_state():
    inflated = pillar_map().get_inflated_map(INFLATION)
    np.random.seed(3)
    before = np.random.get_state()[1].copy()
    inflated.construct_dijkstra_map(np.array([24.0, 24.0]))
    np.testing.assert_array_equal(before, np.random.get_state()[1])


def test_planning_time():
    m = pillar_map()
    times = []
    for start, goal, yaw in scenarios():
        planner, _, path = plan(m, start, goal, yaw)
        assert path is not None
        times.append(planner.last_stats["time"])
    print("planning times [s]:", np.round(times, 3))
    assert np.median(times) < 1.0


def fake_env(pos, yaw):
    state = SimpleNamespace(pos=np.asarray(pos, dtype=float), yaw=yaw)
    return SimpleNamespace(_simulator=SimpleNamespace(_robot_state=state))


def test_heading_provider():
    pos_t = np.array([1.0, 1.0])
    predicted = np.stack((1.0 + 0.1 * np.arange(1, 11), 1.0 + 0.05 * np.arange(1, 11)), axis=1)  # slope 0.5
    recorder = SimpleNamespace(history=deque([(pos_t, predicted)] + [(predicted[k], None) for k in range(8)]))
    env = fake_env(predicted[7], yaw=0.3)
    heading = HeadingProvider(env, recorder)
    assert heading(predicted[7]) == 0.3  # where the robot is now: its yaw
    assert heading(predicted[8]) == pytest.approx(math.atan2(0.5, 1.0))  # p_hat: DWA's predicted motion
    assert heading(pos_t) == pytest.approx(math.atan2(0.5, 1.0))  # p(t): the first predicted motion
    assert heading(np.array([7.0, 7.0])) == 0.3  # unknown: the yaw now
    stopped = SimpleNamespace(history=deque([(pos_t, np.repeat(pos_t[None], 10, axis=0))]))
    assert HeadingProvider(fake_env((3.0, 3.0), yaw=-1.0), stopped)(pos_t) == -1.0  # no motion: the yaw now


RUN = """
import json, tempfile, yaml
from ma_replan import hybrid_astar
from experiments.token_replan import run_variant
plans = []  # (planner, path found) of every Hybrid A* plan
make_plan = hybrid_astar.HybridAStarPlanner.make_plan
def counted(self, start, goal):
    indices, path = make_plan(self, start, goal)
    plans.append((id(self), path is not None))
    return indices, path
hybrid_astar.HybridAStarPlanner.make_plan = counted
with tempfile.TemporaryDirectory() as d:
    run_variant({variant!r}, 0, d, 4, video=False, planner="hybrid_astar", **{kwargs!r})
    with open(d + "/results/{variant}_seed0.yaml") as f:
        result = yaml.safe_load(f)
print("RESULT" + json.dumps(dict(result=result, planners=len(set(p for p, _ in plans)), plans=len(plans),
                                 found=sum(ok for _, ok in plans))))
"""


@pytest.mark.slow
def test_token_replan_runs_with_hybrid_astar():
    cases = [("merit_shared", {}), ("merit_shared", {"timing": "tracker"}), ("merit_shared", {"positions": "visible"}),
             ("merit_committed", {})]
    outs = run_python_parallel([RUN.format(variant=v, kwargs=k) for v, k in cases])
    for (variant, kwargs), out in zip(cases, outs):
        data = json.loads(out.split("RESULT", 1)[1])
        result = data["result"]
        print(variant, kwargs, [(r["outcome"], r["time"], r["replans"]) for r in result],
              f"Hybrid A* plans found {data['found']}/{data['plans']}")
        assert data["planners"] == 4  # every robot plans with Hybrid A*
        assert len(result) == 4
        assert all(r["outcome"] in ("goal", "collision", "timeout") for r in result)
