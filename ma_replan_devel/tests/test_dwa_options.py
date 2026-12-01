"""
Options of DWA (ma_replan/dwa_options.py): unit tests with DWAPlanner on the sixteen pillar map, and runs of
experiments/token_replan.py with --dwa (slow)
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from conftest import run_python_parallel
from navigation_stack_py.utils import MapHandler  # first: navigation_stack_py.common imports it back
from ma_replan import dwa_options as do
from ma_replan.hybrid_astar import HybridAStarPlanner
from ma_replan.paths import DEVEL_DIR, MULTI_ROBOT_CONFIG, REPO_DIR, SIXTEEN_PILLAR_MAP
from navigation_stack_py.common import AgentState
from navigation_stack_py.common.robot_observation import RobotObservation
from navigation_stack_py.local_planner.dwa_planner import DWAPlanner

with open(DEVEL_DIR / MULTI_ROBOT_CONFIG) as f:
    NAV = yaml.safe_load(f)["navigation"]
DT = NAV["common"]["control_interval_time"]
# robot 5 of 8 robots, merit_measured, --planner hybrid_astar, seed 0, at 26 s: facing the pillar centered at
# (9.5, 15.6), 1.1 m from its edge, goal (12.5, 1.0)
STUCK = (np.array([10.06, 17.7]), -1.56, np.array([12.5, 1.0]))
OPEN = (np.array([15.6, 12.7]), np.pi / 2, np.array([15.6, 24.0]))
# robot 2 of 6 robots, merit_shared 2.0 m/s, --positions none, --planner hybrid_astar, seed 0, at 30 s: 1.03 m from the
# pillar, a little inside the inflation, so every DWA candidate collides
INSIDE = (np.array([11.24, 17.17]), -0.76, np.array([12.5, 1.0]))


def pillar_map():
    m = MapHandler()
    m.load_map_from_file(str(REPO_DIR / SIXTEEN_PILLAR_MAP))
    return m


MAP = pillar_map()


def make_dwa(option=None):
    c = NAV["common"]
    params = SimpleNamespace(control_interval_time=c["control_interval_time"], robot_radius=c["robot_radius"],
                             inflation_radius=c["inflation_radius"], dwa_config=NAV["dwa_config"])
    dwa = DWAPlanner(params)
    stats = do.apply_dwa_option(dwa, option)
    dwa.set_costmap(MAP)
    return dwa, stats


def hybrid_path(start, yaw, goal):
    np.random.seed(0)
    planner = HybridAStarPlanner(NAV, heading_fn=lambda _: yaw)
    planner.set_costmap(MAP)
    _, path = planner.make_plan(start, goal)
    assert path is not None
    return path


def simulate(option, case, steps: int):
    """
    The robot follows DWA's commands on the static map (the env's motion model, without other robots)
    :return: per step (position, yaw, command [vx, vy, w], number of candidates), recovery stats
    """
    start, yaw, goal = case
    path = hybrid_path(start, yaw, goal)
    dwa, stats = make_dwa(option)
    state = AgentState(pos=start.copy(), yaw=yaw, linear_vel=np.zeros(2), angular_vel=0.0)
    goal_state = AgentState(pos=goal, yaw=0.0)
    log = []
    for _ in range(steps):
        out = dwa.compute_velocity_command(RobotObservation(state=state), goal_state, path)
        if out.is_goal_reached:
            break
        cmd = np.array([out.control_command.linear_vel[0], out.control_command.linear_vel[1],
                        out.control_command.angular_vel])
        rot = np.array([[np.cos(state.yaw), -np.sin(state.yaw)], [np.sin(state.yaw), np.cos(state.yaw)]])
        yaw_new = float(do.wrap(state.yaw + cmd[2] * DT))
        state = AgentState(pos=state.pos + rot @ cmd[:2] * DT, yaw=yaw_new, linear_vel=cmd[:2], angular_vel=cmd[2])
        log.append((state.pos.copy(), state.yaw, cmd, len(out.predict_path_list)))
    return log, stats


def first_forward(log, speed: float = 0.5):
    """
    :return: time [s] of the first command faster than speed, None if none
    """
    return next(((k + 1) * DT for k, (_, _, cmd, _) in enumerate(log) if cmd[0] > speed), None)


def test_no_option_changes_nothing():
    dwa, _ = make_dwa()
    before = dict(vars(dwa))
    assert do.apply_dwa_option(dwa, None) is None
    assert vars(dwa) == before


def test_unknown_option():
    dwa, _ = make_dwa()
    with pytest.raises(ValueError):
        do.apply_dwa_option(dwa, "sideways")


def test_unicycle_has_no_lateral_motion():
    log, stats = simulate("unicycle", OPEN, 30)
    assert stats is None
    assert all(cmd[1] == 0.0 for _, _, cmd, _ in log)
    assert all(n == 40 for *_, n in log)  # 5 x 1 x 8 candidates instead of 5 x 3 x 8
    default, _ = simulate(None, OPEN, 30)
    assert all(n == 120 for *_, n in default)


def test_the_default_dwa_slides_along_the_pillar():
    """
    The case the recovery is for: no forward motion for seconds, lateral motion instead
    """
    log, _ = simulate(None, STUCK, 60)
    assert first_forward(log) is None
    assert np.mean([abs(cmd[1]) > 0.05 for _, _, cmd, _ in log]) > 0.5
    unicycle, _ = simulate("unicycle", STUCK, 100)
    assert first_forward(unicycle) is None  # without lateral motion it does not move at all
    assert np.linalg.norm(unicycle[-1][0] - STUCK[0]) < 0.05


def test_recovery_turns_in_place_and_drives_on():
    log, stats = simulate("unicycle_recovery", STUCK, 250)
    t = first_forward(log)
    assert t is not None and t < 4.0, t
    before = [p for p, *_ in log[:int(round(t / DT)) - 1]]
    assert max(np.linalg.norm(p - STUCK[0]) for p in before) < 0.1  # turned in place
    assert stats.steps > 0
    assert np.linalg.norm(log[-1][0] - STUCK[2]) < 1.5  # reached the goal (DWA's tolerance 1 m)
    assert min(MAP.get_obs_dist(p) for p, *_ in log) >= 1.1 - MAP.get_resolution() - 1e-6


def test_recovery_escapes_from_inside_the_inflation():
    start, _, _ = INSIDE
    floor = MAP.get_obs_dist(start)
    assert floor < 1.1
    default, _ = simulate(None, INSIDE, 50)
    assert max(np.linalg.norm(p - start) for p, *_ in default) < 0.5  # DWA alone does not get out
    log, stats = simulate("unicycle_recovery", INSIDE, 250)
    moved = next(k * DT for k, (p, *_) in enumerate(log) if np.linalg.norm(p - start) > 0.5)
    assert moved < 3.0, moved
    assert stats.steps > 0
    assert min(MAP.get_obs_dist(p) for p, *_ in log) >= floor - 1e-6  # never closer to the pillar than at the start
    assert np.linalg.norm(log[-1][0] - INSIDE[2]) < 1.5


def test_recovery_does_not_change_free_driving():
    default, _ = simulate(None, OPEN, 100)
    recovery, stats = simulate("recovery", OPEN, 100)
    assert stats.steps == 0
    assert len(default) == len(recovery)
    for (p0, y0, c0, _), (p1, y1, c1, _) in zip(default, recovery):
        assert np.array_equal(c0, c1) and np.array_equal(p0, p1) and y0 == y1


def candidates(pose, yaws, speeds):
    """
    Constant commands from rest: (N, 10, [x, y, yaw, vx, vy, w]) moving straight with the given speeds and turning
    linearly to the given final yaws
    """
    trajs = np.zeros((len(yaws), 10, 6))
    for i, (yaw, v) in enumerate(zip(yaws, speeds)):
        trajs[i, :, 2] = np.linspace(pose[2], yaw, 11)[1:]
        trajs[i, :, 3] = v
        trajs[i, :, 0] = pose[0] + v * DT * np.arange(1, 11) * np.cos(pose[2])
        trajs[i, :, 1] = pose[1] + v * DT * np.arange(1, 11) * np.sin(pose[2])
    return trajs


def test_recovery_choice():
    path = np.stack([np.linspace(0, 5, 51), np.zeros(51)], axis=1)  # along +x
    pose = np.array([0.0, 0.0, -np.pi / 2])
    trajs = candidates(pose, [-np.pi / 2, -1.2, -0.6, -0.2, 0.0], [0.0, 0.0, 0.0, 0.0, 0.3])
    costs = np.array([1.0, 2.0, 3.0, np.inf, 5.0])
    choose = lambda *a, **k: do.recovery_choice(*a, **k)  # noqa: E731
    # DWA keeps still facing away from the path: turn in place, to the finite candidate closest to the path's +x
    state = do.Manoeuvre()
    assert choose(trajs, costs, 0, pose, path, state) == 2
    assert state.mode == "turn" and state.target == 0.0
    # with the infinite one allowed it would be index 3, finite ones are preferred
    assert choose(trajs, np.array([1.0, np.inf, np.inf, np.inf, np.inf]), 0, pose, path, do.Manoeuvre()) == 0
    # facing the target: the turn ends and the robot drives, the forward candidate closest to the target
    facing = np.array([0.0, 0.0, 0.03])
    ahead = candidates(facing, [0.03, 0.4, 0.0, 0.03], [0.0, 0.3, 0.3, 0.3])
    assert choose(ahead, np.array([1.0, 2.0, 3.0, 1001.0]), 0, facing, path, state) == 2  # 3: penalized
    assert state.mode == "drive" and np.array_equal(state.origin, facing[:2])
    # after DRIVE_DIST the manoeuvre ends
    moved = np.array([0.6, 0.0, 0.0])
    assert choose(candidates(moved, [0.0, 0.0], [0.0, 0.3]), np.ones(2), 0, moved, path, state) == 0
    assert state.mode is None
    # DWA moves forward by itself: kept, the manoeuvre ends
    state = do.Manoeuvre(mode="turn")
    assert choose(trajs, costs, 4, pose, path, state) == 4 and state.mode is None
    # only penalized forward candidates (another robot): DWA's stop is kept
    assert choose(ahead, np.array([1.0, 1001.0, 1002.0, 1003.0]), 0, facing, path, do.Manoeuvre()) == 0
    # no path, or at its end: kept
    assert choose(trajs, costs, 0, pose, None, do.Manoeuvre()) == 0
    assert choose(trajs, costs, 0, np.array([5.0, 0.0, -np.pi / 2]), path, do.Manoeuvre()) == 0
    # a free heading instead of the path's direction: +x collides, so the robot turns towards the closest free one
    collides = lambda xy: xy[1] < 0.5 * xy[0]  # noqa: E731  (from +x only headings above 26.6 deg are free)
    up = candidates(pose, [-np.pi / 2, 0.0, 1.0, 2.0], [0.0] * 4)
    assert choose(up, np.ones(4), 0, pose, path, do.Manoeuvre(), collides) == 2


def test_escape_choice():
    pose = np.array([0.0, 0.0, 0.0])
    clearance = lambda xy: 0.95 + 0.1 * xy[1]  # noqa: E731  (inside radius 1.0, farther from the obstacle towards +y)
    straight = candidates(pose, [0.0, 0.0, 0.5], [0.3, 0.0, 0.0])  # forward along x: clearance stays 0.95, allowed
    assert do.escape_choice(straight, pose, 0.0, clearance, 1.0) == 0
    away = candidates(np.array([0.0, 0.0, -0.3]), [-0.3, -0.3], [0.3, 0.0])  # forward towards -y comes closer
    assert do.escape_choice(away, np.array([0.0, 0.0, -0.3]), 0.0, clearance, 1.0) == 1  # turns in place instead
    # through recovery_choice when every candidate collides
    assert do.recovery_choice(away, np.full(2, np.inf), 0, np.array([0.0, 0.0, -0.3]),
                              np.stack([np.linspace(0, 5, 51), np.zeros(51)], axis=1), do.Manoeuvre(),
                              clearance=clearance, radius=1.0) == 1


def test_free_heading_keeps_a_margin():
    # everything below y = -0.05 collides: towards +x a straight line just stays free, but -5 deg does not
    collides = lambda xy: xy[1] < -0.05  # noqa: E731
    heading = do.free_heading(np.zeros(2), np.deg2rad(-30.0), collides)
    assert np.isclose(heading, np.deg2rad(5.0), atol=1e-9)  # 0 deg is free, but its neighbour -5 deg is not
    assert np.isclose(do.free_heading(np.zeros(2), 1.0, lambda xy: False), 1.0)
    assert do.free_heading(np.zeros(2), 1.0, lambda xy: True) == 1.0  # nothing free: the direction itself


@pytest.mark.slow
def test_token_replan_runs_with_the_dwa_options():
    code = """
import json, tempfile, yaml
from experiments.token_replan import run_variant
with tempfile.TemporaryDirectory() as d:
    run_variant({variant!r}, 0, d, 4, video=False, dwa={option!r})
    with open(d + "/results/{variant}_seed0.yaml") as f:
        result = yaml.safe_load(f)
print("RESULT" + json.dumps([[r["outcome"], r["dwa_recovery_steps"]] for r in result]))
"""
    cases = [("merit_shared", "unicycle"), ("merit_shared", "recovery"), ("merit_shared", "unicycle_recovery"),
             ("merit_committed", "unicycle_recovery")]
    outs = run_python_parallel([code.format(variant=v, option=o) for v, o in cases])
    for (variant, option), out in zip(cases, outs):
        rows = json.loads(out.split("RESULT", 1)[1])
        assert len(rows) == 4, (variant, option)
        for outcome, steps in rows:
            assert outcome in ("goal", "collision", "timeout")
            assert steps == 0 if option == "unicycle" else steps >= 0
