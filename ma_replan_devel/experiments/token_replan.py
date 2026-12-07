"""
    Who replans: the merit token of DMA-RRT in when2replan's multi robot run
    (formerly DMA-RRT/implementation/experiments/when2replan_merit_multi_robot.py)

    Four robots on the sixteen pillar map swap corners (ma_replan/multi_robot.py, no moving obstacles, the other
    robots are seen by lidar), or 2 to 8 robots with --robots: robots 4-7 start in the middle of the edges.
    Instead of RL or a rule deciding when each robot replans, a token decides who (ma_replan/merit_token.py).

    The variants combine the replanning method and the start of the new path:
      time_current:     when2replan's time_based_replan, every robot replans every 1 s from its position (baseline)
      time_committed:   the same, from the predicted position
      merit_current:    the token, from the position
      merit_committed:  the token, from the predicted position (DMA-RRT like)
      merit_shared:     merit_committed, and the robot that replans broadcasts its path with its start time, which the
                        others keep out of in Dijkstra and DWA (ma_replan/shared_plans.py). A path in
                        conflict with a shared plan costs CONFLICT_PENALTY more in the bids
      merit_measured, rr_measured: *_shared with the speed of each other robot measured over the last second,
                        instead of SPEED for all
      rr_committed, rr_shared: the same with a round-robin token (the baseline of Sec. 7.2.1 of DMA-RRT): the token
                        goes to the next active robot in a fixed order, whatever the bids. The holder still replans only
                        if its bid is above 0
      <rule>_<start>:   no token, every robot decides when to replan by itself with a replanning method of when2replan
                        (REPLAN_METHODS): time / stuck / distance / random (the env's *_based_replan) or rl (the DQN of
                        when2replan, ma_replan.paths.MODEL, on the robot's own observation). start: current / committed /
                        shared / measured as above, so e.g. rl_shared is merit_shared with the DQN in place of the token
                        and the bids. A replan always takes the new path (no bid compares it with the current one), and
                        robots may replan in the same cycle

    --timing tracker: the times along the shared paths and the own paths come from a rollout of a unicycle
    tracker (ma_replan/unicycle_tracker.py) instead of SPEED

    --positions none: the predictions along the shared paths start at the start time of the path (sent with it), not
    at the exact position of the robot read every step, as in DMA-RRT (shared_plans.POSITIONS). Not with *_measured
    --positions visible: from the exact position only while the lidar sees the robot, out of sight from where and
    when it was last seen (or from the start of a newer path). Not with *_measured

    --planner hybrid_astar: Hybrid A* (ma_replan/hybrid_astar.py) instead of the Dijkstra global planner, forward
    arcs with a minimum turning radius, for every variant

    --planner spacetime [--timing measured|tracker|start|start_tracker]: *_shared variants only. A space-time A* over (x, y, 1 s time bins) with the other robots'
    predicted discs in each bin, which can wait (ma_replan/spacetime.py), before TimedDijkstra. The shared paths
    carry the plan's times, and DWA stops at a wait point until its departure time. The plans taken are saved in
    spacetime/<variant>_seed<seed>_plans.pkl (experiments/explanation/plot_spacetime.py draws them)

    --bid time (with --planner spacetime): the merit bid is the improvement of the arrival time [s] instead of the
    remaining length [m] (merit_token.BID). --penalty wait (with a time bid): a conflict of the current path costs the
    shortest wait on it that clears the conflict, not 50 m / the plan speed (merit_token.conflict_wait). --bid time_now: the current path's remaining time is its length / the plan
    speed now (plus its waits), not the times of its schedule, which were planned with the speed of then

    --moving_speed V (with --timing measured): the cruising speed of a plan is the mean of the robot's speeds of at least V
    m/s over the last MEASURE_WINDOW (spacetime.MOVING_SPEED, 0.3 by default; 1.0 leaves out most of the speeding up
    and slowing down). Before MIN_SAMPLES such speeds the plan speed is shared.SPEED (--speed)

    --horizon td (with --planner spacetime): the conflicts of the bids and the other robots in the space-time search are
    looked at only up to T_d = N T_c + T_lat + v_max / a_max ahead (coordination_horizon), not shared.HORIZON = 15 s.
    --horizon S: up to S seconds
    --progress (with --planner spacetime): a prediction along another robot's timed path goes at the rate the robot
    kept to its times over the last second (shared.PROGRESS), the robot's own remaining times too
    --hold (with --planner spacetime): a robot that does not replan in a cycle and whose first conflict is sooner than
    T_c + T_lat + v_max / a_max stops (a wait of one cycle, apply_waits) if the other robot of the conflict bid more in
    the previous cycle (bid, then robot id): no replan could clear the conflict in time (hold_if_late)
    --scenario_set DIR: the scenarios of the robots from DIR/robot<i>.yaml (random start/goal sets of
    experiments/make_random_scenarios.py) instead of the fixed point-symmetric swap

    --planner spacetime runs ST + judge (spacetime.JUDGE, the default): the search avoids by the bid's conflict check
    (discs over the check's time window, the plan checked with first_conflict and repaired as TimedDijkstra does, the
    new path's penalty if a conflict is left), with the check's time window +-0.5 s (shared.TIME_WINDOW, every robot)
    and the repair limit 4 (shared.MAX_REPAIRS) (spacetime.set_judge). --no_st_judge: the search as before the judge
    (discs over +-0.5 s around a bin, no check), the window +-1 s and the limit 8 as for Dijkstra; the space-time
    runs before 2026-12-04 (st_sweep*, ...) are this

    --scan_robots drop (with --planner spacetime): the scan points of the other robots (scan cells within VISIBLE_DIST of
    another robot, free on the static map) are taken out of the map of every global plan, the bids', the adopted
    plans' and the fallback TimedDijkstra's (shared.SCAN_ROBOTS). The other robots are then only their predicted
    discs and conflict repairs, not obstacles at every time. The results have spacetime.scan_robots: maps, dropped and
    kept scan cells. Default keep: the map as the env gives it

    --dwa unicycle|recovery|unicycle_recovery: options of DWA (ma_replan/dwa_options.py), no lateral motion and/or
    turning in place towards the path when no forward candidate is chosen. The results then have dwa_recovery_steps

    Outputs: outputs/token_replan/<N>robot[_speed<S>][_tie<rule>][_timing<T>][_positions<P>][_planner<G>][_dwa<D>]/{results,collisions,videos,token,grid,replay}/
    collisions/<variant>_seed<seed>.yaml keeps the two kinds of collision apart, per robot: the collision that stopped
    it (cause "static": the robot on the static map, the pillars; cause "robot": on another robot) and its robot-robot
    collisions (centers closer than 2 * robot_radius, which do not stop the robots; track_collisions)

    Run from ma_replan_devel (or scripts/run_token_replan.sh):
    python3 -m experiments.token_replan
    python3 -m experiments.token_replan --variants merit_committed --seed 1
    python3 -m experiments.token_replan --variants time_current merit_committed merit_shared
    python3 -m experiments.token_replan --robots 8 --variants time_current merit_shared rr_shared
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import pickle
import threading
import time
from typing import List, Optional

import numpy as np
import yaml

from ma_replan import shared_plans as shared
from ma_replan.committed_start import CommittedStartPlanner, LocalPlannerRecorder
from ma_replan.merit_token import (BLOCKED_PENALTY, MIN_IMPROVEMENT, TOKEN_METHODS, MeritToken, PostingPlanner,
                                   compute_bid)
from ma_replan.paths import (MULTI_ROBOT_CONFIG, MULTI_ROBOT_SCENARIOS, OUTPUT_DIR, RL_CONFIG, load_yaml,
                             output_file)
from ma_replan.video import grid_video

# robot 0 and the others in robot 0's video, the colors of when2replan's visualizer
ROBOT_COLORS = ["#2c962c", "#8c564b", "#e377c2", "#17becf", "#28288c", "#00806e", "#6e6e6e", "#8c1450"]
HOLD_TIME: Optional[float] = None  # [s] --hold: T_c + T_lat + v_max / a_max, set by run_variant, None: no hold
# a replanning method of when2replan in place of the token: the env method, "rl_based_replan" runs the DQN
REPLAN_METHODS = dict(time="time_based_replan", stuck="stuck_based_replan", distance="distance_based_replan",
                      random="random_based_replan", rl="rl_based_replan")
VARIANTS = ["time_current", "time_committed", "merit_current", "merit_committed", "merit_shared", "rr_committed",
            "rr_shared", "merit_measured", "rr_measured"]
VARIANTS += [f"{m}_{s}" for m in REPLAN_METHODS for s in ("current", "committed", "shared", "measured")
             if f"{m}_{s}" not in VARIANTS]


class PlanTimer:
    """
    Times the global planning of one robot: set_costmap + make_plan of each plan, in wall time (perf_counter) and in
    CPU time of the robot's thread (thread_time). The robots compute one at a time (RobotStateExchanger), so the wall
    time is the planner's own unless other processes take the core. Kinds:
      replan  the plan of env.step(1), through the planner the env calls (committed start, posting, judge, repairs)
      bid     the plan compute_bid makes for the bid of a token method (it calls the inner planner itself)
      reset   the plan of env.reset
      decide  not a plan: model.predict of the rl method (when2replan's DQN), for comparison
    Only wraps the methods of the two planner instances: no random draws, the runs stay the same
    """

    def __init__(self, env, outer, inner) -> None:
        self._env = env
        self.calls: dict = {}  # kind -> [(step, wall [s], cpu [s]), ...]
        self.in_reset = False
        self._active = False
        self._pending: dict = {}  # kind -> (wall, cpu) of the set_costmap before the make_plan
        for obj, is_outer in ((outer, True), (inner, False)):
            for name in ("set_costmap", "make_plan"):
                setattr(obj, name, self._wrap(getattr(obj, name), name, is_outer))

    def _wrap(self, fn, name: str, is_outer: bool):
        def timed(*args, **kwargs):
            if self._active:  # the outer planner calling the inner one: timed by the outer call
                return fn(*args, **kwargs)
            kind = "reset" if self.in_reset else "replan" if is_outer else "bid"
            self._active = True
            wall, cpu = time.perf_counter(), time.thread_time()
            try:
                return fn(*args, **kwargs)
            finally:
                wall, cpu = time.perf_counter() - wall, time.thread_time() - cpu
                self._active = False
                pw, pc = self._pending.pop(kind, (0.0, 0.0))
                if name == "set_costmap":
                    self._pending[kind] = (pw + wall, pc + cpu)
                else:
                    self.add(kind, wall + pw, cpu + pc)

        return timed

    def add(self, kind: str, wall: float, cpu: float) -> None:
        self.calls.setdefault(kind, []).append((int(getattr(self._env, "_step_count", 0)), wall, cpu))

    def summary(self) -> dict:
        """
        per kind: calls, total and max [ms]
        """
        return {kind: dict(calls=len(v), wall_ms=round(1000 * sum(c[1] for c in v), 2),
                           cpu_ms=round(1000 * sum(c[2] for c in v), 2), max_wall_ms=round(1000 * max(c[1] for c in v), 2))
                for kind, v in self.calls.items()}

    def raw(self) -> dict:
        """
        per kind: [step, wall [ms], cpu [ms]] of each call
        """
        return {kind: [[s, round(1000 * w, 3), round(1000 * c, 3)] for s, w, c in v] for kind, v in self.calls.items()}


def load_rl_model(env):
    """
    when2replan's DQN (ma_replan.paths.MODEL) for the observation of env. Only the policy is used: the replay buffer
    is made with one entry instead of the 800k of training
    """
    from navigation_stack_py.rl_modules.dqn.dqn import DQN
    from ma_replan.paths import MODEL, REPO_DIR

    model = DQN.load(str(REPO_DIR / MODEL), env=env, custom_objects=dict(buffer_size=1, learning_starts=0))
    if model.observation_space.shape != env.observation_space.shape:
        raise ValueError(f"the model's observation {model.observation_space.shape} != the env's "
                         f"{env.observation_space.shape} (config/rl_params/default.yaml)")
    return model


def watch_collisions(env, rec: dict) -> None:
    """
    Call track_collisions after every simulator step of the robot: one env step is several simulator steps when the
    robot replans (the rollout with the old path), like shared_plans.count_steps
    """
    sim = env._simulator
    original = sim.step

    def step(control_cmd):
        result = original(control_cmd)
        rec["steps"] += 1
        track_collisions(sim, rec)
        return result

    sim.step = step


def track_collisions(sim, rec: dict) -> None:
    """
    After each simulator step of a robot: its robot-robot collisions and the cause of the collision that stops it.
    A robot-robot collision is a time interval in which the centers of two robots are closer than 2 * robot_radius
    (their bodies overlap); with strict_robot_collision=False the simulator does not stop the robots for it.
    The simulator stops a robot when its body is on an occupied cell of the merged map, which has the static map
    (the pillars of sixteen_pillar, no outer walls) and the other robots drawn as discs (on these, only below about
    1.6-1.7 m between the centers). The cause of that collision is "static" if the robot is on the static map alone,
    otherwise "robot"
    """
    t = round(rec["steps"] * sim.CONTROL_INTERVAL, 2)
    pos = sim._robot_state.pos
    ids = [j for j in range(len(sim._other_robots) + 1) if j != rec["robot"]]  # the exchanger's order
    dists = {j: float(np.linalg.norm(other.pos - pos)) for j, other in zip(ids, sim._other_robots)}
    for j, d in dists.items():
        current = rec["open"].get(j)
        if d < 2.0 * sim.ROBOT_RADIUS:
            if current is None:
                current = rec["open"][j] = dict(robot=j, start=t, end=t, min_dist=d)
            current["end"] = t
            current["min_dist"] = min(current["min_dist"], d)
        elif current is not None:
            rec["contacts"].append(rec["open"].pop(j))
    obs = sim.get_observation()
    if obs.is_collision and rec["collision"] is None:
        p = obs.state.pos
        static = bool(sim._static_map.check_collision(p, sim.ROBOT_RADIUS))
        nearest = min(dists, key=dists.get) if dists else None
        rec["collision"] = dict(time=t, cause="static" if static else "robot", pos=[round(float(x), 3) for x in p],
                                nearest_robot=nearest,
                                nearest_robot_dist=round(dists[nearest], 3) if nearest is not None else None)


def collision_record(rec: dict) -> dict:
    contacts = sorted(rec["contacts"] + list(rec["open"].values()), key=lambda c: (c["start"], c["robot"]))
    return dict(collision=rec["collision"],
                robot_contacts=[dict(robot=c["robot"], start=c["start"], end=c["end"], min_dist=round(c["min_dist"], 3))
                                for c in contacts])


def coordination_horizon(num_robots: int, cycle_steps: int, latency_steps: int, dt: float) -> float:
    """
    T_d = N T_c + T_lat + v_max / a_max: a robot may wait up to N cycles for the token (the bid rule leaves out only
    the last holder, so this is not guaranteed), its new path is used T_lat after, and stopping from v_max takes
    v_max / a_max. Conflicts further ahead can still be cleared by a later replan
    """
    from ma_replan.unicycle_tracker import MAX_ACCEL

    return num_robots * cycle_steps * dt + latency_steps * dt + shared.MAX_SPEED / MAX_ACCEL


def hold_if_late(env, token, board, clock, robot_id: int, cycle: int, cycle_steps: int) -> Optional[int]:
    """
    --hold, in a cycle the robot does not replan: if the first conflict of its path (compute_bid) is sooner than
    HOLD_TIME and the other robot of the conflict is still driving and had the higher (bid, robot id) in the previous
    cycle, the robot stops for one cycle: a wait at the point its stopping distance v^2 / (2 a_max) ahead, until the
    next cycle, when this is decided again. Its plan and the shared path stay, the others see it fall behind with
    --progress. The holds of earlier cycles are dropped
    :return: the other robot if the robot holds, else None
    """
    from ma_replan.unicycle_tracker import MAX_ACCEL

    now = clock[0] * board.dt
    waits = [w for w in env.__dict__.get("_spacetime_waits") or [] if not w.get("hold")]
    conflict = env.__dict__.get("_last_conflict")
    held = None
    if conflict is not None and conflict[0] - now < HOLD_TIME:
        other = conflict[1]
        bids = token.bids.get(cycle - 1, {})
        if not token.is_done(other, cycle) and (bids.get(robot_id, 0.0), robot_id) < (bids.get(other, -np.inf), other):
            path = np.asarray(env._previous_global_path[0], dtype=float)
            nearest = int(np.argmin(np.linalg.norm(path - np.asarray(env._simulator._robot_state.pos), axis=1)))
            _, speed, _ = shared.tracker_state(env)
            cum = shared.arc_length(path)
            index = min(int(np.searchsorted(cum, cum[nearest] + speed ** 2 / (2.0 * MAX_ACCEL))), len(path) - 1)
            waits.insert(0, dict(index=index, xy=path[index], arrive=now, depart=now + cycle_steps * board.dt,
                                 hold=True))
            held = int(other)
    env.__dict__["_spacetime_waits"] = waits
    return held


def run_robot(robot_id, method, committed, env, recorder, planner, token, exchanger, results, cycle_steps, safe_dist,
              board=None, clock=None, num_robots=0, coordinator=None, order=None, model=None):
    """
    run_multi_robot.run_robot with the replanning method of the variant
    """
    exchanger.acquire(robot_id)
    try:
        frames, log = [], []
        min_dist = np.inf
        collisions = dict(robot=robot_id, open={}, contacts=[], collision=None, steps=0)
        watch_collisions(env, collisions)
        recorder.clear()
        if clock is not None:
            clock[0] = 0
        timer = env.__dict__.get("_plan_timer")
        timer.in_reset = True
        obs = env.reset()
        timer.in_reset = False
        done = False
        while not done and env._step_count < env.get_max_steps():
            step = env._step_count
            if method in TOKEN_METHODS and order == "wait":
                # no token, no cycle: a robot decides when it is refused a square, one robot at a time. Back from a
                # detour it is off its path and replans
                action = 0
                reason = coordinator.take_turn(robot_id)
                if reason == "pushed":  # make room: a path to the goal around the squares of the pushing robot
                    planner._planner.forced_block = coordinator.push_block(robot_id)
                    action = 1
                    token.replans.setdefault(step // cycle_steps, []).append(robot_id)
                    log.append(dict(cycle=step // cycle_steps, step=step, reason=reason, holder=robot_id, bid=0.0,
                                    replan=1, blocked=False, conflict=False, cost_current=0.0, cost_new=0.0,
                                    rank=coordinator.rank(robot_id)))
                elif reason is not None:
                    cycle = step // cycle_steps
                    bid, cost_current, cost_new, is_blocked, is_conflict = compute_bid(
                        env, recorder, planner, committed, safe_dist, board, robot_id, num_robots, clock, coordinator
                    )
                    token.post_bid(cycle, robot_id, bid)
                    if bid > 0.0 or reason == "detour":
                        action = 1
                        token.replans.setdefault(cycle, []).append(robot_id)
                    log.append(dict(cycle=cycle, step=step, reason=reason, holder=robot_id, bid=round(float(bid), 2), replan=action,
                                    blocked=is_blocked, conflict=is_conflict, cost_current=round(float(cost_current), 2),
                                    cost_new=round(float(cost_new), 2), rank=coordinator.rank(robot_id)))
                    parts = env.__dict__.pop("_bid_parts", None)
                    if parts is not None:
                        log[-1]["parts"] = parts
            elif method in TOKEN_METHODS and order is not None:
                # no token: every robot decides once per cycle, the robots of higher priority earlier in the cycle
                action = 0
                phase = (cycle_steps * coordinator.rank(robot_id)) // num_robots
                if step > 0 and (step - phase) % cycle_steps == 0:
                    cycle = step // cycle_steps
                    bid, cost_current, cost_new, is_blocked, is_conflict = compute_bid(
                        env, recorder, planner, committed, safe_dist, board, robot_id, num_robots, clock, coordinator
                    )
                    token.post_bid(cycle, robot_id, bid)
                    if bid > 0.0:
                        action = 1
                        token.replans.setdefault(cycle, []).append(robot_id)
                    log.append(dict(cycle=cycle, holder=robot_id, bid=round(float(bid), 2), replan=action,
                                    blocked=is_blocked, conflict=is_conflict, cost_current=round(float(cost_current), 2),
                                    cost_new=round(float(cost_new), 2), rank=coordinator.rank(robot_id)))
                    parts = env.__dict__.pop("_bid_parts", None)
                    if parts is not None:
                        log[-1]["parts"] = parts
            elif method in TOKEN_METHODS:
                action = 0
                if step % cycle_steps == 0:
                    cycle = step // cycle_steps
                    holder = token.holder(cycle)
                    bid, cost_current, cost_new, is_blocked, is_conflict = compute_bid(
                        env, recorder, planner, committed, safe_dist, board, robot_id, num_robots, clock, coordinator
                    )
                    token.post_bid(cycle, robot_id, bid)
                    if holder == robot_id and bid > 0.0:
                        action = 1
                        token.replans.setdefault(cycle, []).append(robot_id)
                    log.append(dict(cycle=cycle, holder=holder, bid=round(float(bid), 2), replan=action,
                                    blocked=is_blocked, conflict=is_conflict, cost_current=round(float(cost_current), 2),
                                    cost_new=round(float(cost_new), 2)))
                    if HOLD_TIME is not None:
                        conflict = env.__dict__.get("_last_conflict")
                        log[-1]["conflict_time"] = None if conflict is None else round(conflict[0] - clock[0] * board.dt, 2)
                        log[-1]["conflict_robot"] = None if conflict is None else int(conflict[1])
                        log[-1]["hold"] = None if action else hold_if_late(env, token, board, clock, robot_id, cycle,
                                                                           cycle_steps)
                    parts = env.__dict__.pop("_bid_parts", None)  # BID = "time" / "time_now" only
                    if parts is not None:
                        log[-1]["parts"] = parts
            elif method == "rl":
                wall, cpu = time.perf_counter(), time.thread_time()
                action, _ = model.predict(obs, deterministic=True)
                timer.add("decide", time.perf_counter() - wall, time.thread_time() - cpu)
            else:
                action = getattr(env, REPLAN_METHODS[method])()
            obs, _, done, info = env.step(action)
            frames.extend(info["visualized_data_list"])
            min_dist = min(min_dist, env.get_dist_to_other_robots())
        token.done_step[robot_id] = env._step_count
        if coordinator is not None:
            coordinator.done[robot_id] = True
        if board is not None:
            board.done_step[robot_id] = clock[0]

        final_state = env.get_robot_state()
        all_done = False
        while not all_done:
            _, all_done = exchanger.exchange(robot_id, final_state, is_done=True)
        data = dict(info["data"])
        data["min_dist_to_other_robots"] = min_dist
        data["collision_record"] = collision_record(collisions)
        results[robot_id] = (data, frames, final_state, log)
    except Exception as e:
        exchanger.abort()
        results[robot_id] = e
    finally:
        exchanger.release(robot_id)


def scenario_set(folder: str, num_robots: int) -> List[str]:
    """
    robot0.yaml ... robot<N-1>.yaml of a folder of scenarios (experiments/make_random_scenarios.py)
    """
    return [os.path.join(folder, f"robot{i}.yaml") for i in range(num_robots)]


def run_variant(variant: str, seed: int, out_dir: str, num_robots: int = 4, video: bool = True,
                speed: Optional[float] = None, tie_break: Optional[str] = None,
                timing: Optional[str] = None, positions: Optional[str] = None,
                planner: Optional[str] = None, dwa: Optional[str] = None, bid: Optional[str] = None,
                penalty: Optional[str] = None, coordination: Optional[str] = None,
                order: Optional[str] = None, scan_robots: Optional[str] = None,
                scenarios: Optional[List[str]] = None) -> Optional[str]:
    """
    :param speed: assumed speed along the shared paths instead of shared.SPEED, for this robot's own path too
    :param tie_break: shared.TIE_BREAK instead of the default
    :param timing: shared.TIMING instead of the default ("tracker": times from ma_replan/unicycle_tracker.py)
    :param positions: shared.POSITIONS instead of the default ("none": the predictions do not use the positions)
    :param planner: "hybrid_astar": ma_replan/hybrid_astar.py instead of the global planner of the config (Dijkstra)
    :param dwa: an option of ma_replan/dwa_options.py for DWA, None: DWA as it is
    :param bid: merit_token.BID, "time" and "time_now" only with planner "spacetime"
    :param penalty: merit_token.PENALTY, "wait" only with a time bid
    :param coordination: "cells": the robots reserve the cells of the map before entering them
        (ma_replan/cell_coordination.py), for every variant
    :param scan_robots: shared.SCAN_ROBOTS, "drop" only with planner "spacetime": the scan points of the other robots
        are taken out of the maps of the global plans
    :param scenarios: one scenario YAML per robot (relative to ma_replan_devel), None: MULTI_ROBOT_SCENARIOS, the fixed
        point-symmetric swap (e.g. scenario_set("config/scenario/sixteen_pillar/multi_robot_random_t20/n8/set03", 8))
    """
    if scan_robots not in (None, "keep", "drop"):
        raise ValueError(f"unknown scan_robots {scan_robots}")
    if scan_robots == "drop" and planner != "spacetime":
        raise ValueError("--scan_robots drop needs --planner spacetime")
    if coordination not in (None, "cells"):
        raise ValueError(f"unknown coordination {coordination}")
    coordinator = None
    if coordination == "cells":
        from ma_replan.cell_coordination import CellCoordinator, apply_cells

        coordinator = CellCoordinator(
            num_robots, dynamic=order in ("delay", "wait"), trigger=order == "wait",
            push_replan=os.environ.get("MA_REPLAN_PUSH") == "replan", claims=os.environ.get("MA_REPLAN_CLAIMS") == "1",
            latency_steps=int(os.environ.get("MA_REPLAN_LATENCY", 10)) - 1)
    if order not in (None, "fixed", "delay", "wait"):
        raise ValueError(f"unknown order {order}")
    if order is not None and coordinator is None:
        raise ValueError("--order needs --coordination cells")
    if penalty not in (None, "length", "wait"):
        raise ValueError(f"unknown penalty {penalty}")
    if penalty == "wait" and bid not in ("time", "time_now"):
        raise ValueError("--penalty wait needs --bid time or time_now")
    if penalty is not None:
        import ma_replan.merit_token as merit_token_module

        merit_token_module.PENALTY = penalty
    if bid == "cells":
        if coordinator is None:
            raise ValueError("--bid cells needs --coordination cells")
    elif bid not in (None, "length", "time", "time_now"):
        raise ValueError(f"unknown bid {bid}")
    if bid in ("time", "time_now") and planner != "spacetime":
        raise ValueError("--bid time needs --planner spacetime")
    if bid is not None:
        import ma_replan.merit_token as merit_token_module

        merit_token_module.BID = bid
    if planner not in (None, "dijkstra", "hybrid_astar", "spacetime"):
        raise ValueError(f"unknown planner {planner}")
    use_hybrid_astar = planner == "hybrid_astar"  # the loop below reuses the name planner
    use_spacetime = planner == "spacetime"
    if use_spacetime:
        from ma_replan import spacetime

        if timing not in (None, "speed", "measured", "tracker", "start", "start_tracker"):
            raise ValueError(f"unknown timing {timing} for --planner spacetime")
        spacetime.TIME_MODEL = timing or "speed"  # the times of the plans; shared.TIMING marks the paths with waits
        if "MA_REPLAN_MOVING_SPEED" in os.environ:  # --moving_speed
            if spacetime.TIME_MODEL != "measured":
                raise ValueError("--moving_speed is for --timing measured")
            spacetime.MOVING_SPEED = float(os.environ["MA_REPLAN_MOVING_SPEED"])
        timing = "spacetime"
    elif timing in ("measured", "start", "start_tracker"):
        raise ValueError(f"--timing {timing} is for --planner spacetime" + (", use the *_measured variants otherwise" if timing == "measured" else ""))
    wait_stats = []
    if dwa is not None:
        from ma_replan.dwa_options import OPTIONS as DWA_OPTIONS
        if dwa not in DWA_OPTIONS:
            raise ValueError(f"unknown dwa option {dwa}")
    dwa_stats = []
    if positions is not None:
        if positions != "exact" and variant.endswith("_measured"):
            raise ValueError(f"a measured speed needs the exact positions, not with positions {positions}")
        shared.POSITIONS = positions
    if timing is not None:
        shared.TIMING = timing
    if speed is not None:
        shared.SPEED = speed
    if tie_break is not None:
        shared.TIE_BREAK = tie_break
    from ma_replan import multi_robot as mr
    from ma_replan import pygame_visualizer
    from stable_baselines3.common.utils import set_random_seed

    method, start = variant.split("_")
    is_shared = start in ("shared", "measured")
    committed = start in ("committed", "shared", "measured")
    if use_spacetime and not is_shared:
        raise ValueError("--planner spacetime needs a *_shared or *_measured variant")
    navigation_config = load_yaml(MULTI_ROBOT_CONFIG)["navigation"]
    common = navigation_config["common"]
    cycle_steps = common["global_planner_calculation_interval"]  # the cycle of the token and of --order fixed / delay
    if "MA_REPLAN_LATENCY" in os.environ:  # --latency: steps from the request for a path to its use, 10 by default
        common["global_planner_calculation_interval"] = int(os.environ["MA_REPLAN_LATENCY"])
    latency_steps = common["global_planner_calculation_interval"] - 1
    if scan_robots is not None:
        shared.SCAN_ROBOTS = scan_robots
        shared.MAP_LAG = latency_steps
    safe_dist = common["robot_radius"] + common["inflation_radius"]
    global HOLD_TIME
    dt = common["control_interval_time"]
    horizon = os.environ.get("MA_REPLAN_HORIZON")  # --horizon
    progress = os.environ.get("MA_REPLAN_PROGRESS") == "1"  # --progress
    hold = os.environ.get("MA_REPLAN_HOLD") == "1"  # --hold
    st_judge = os.environ.get("MA_REPLAN_ST_JUDGE", "1") != "0"  # on by default, "0" with --no_st_judge
    if (horizon is not None or progress or hold) and not use_spacetime:
        raise ValueError("--horizon, --progress and --hold are for --planner spacetime")
    if use_spacetime:
        spacetime.set_judge(st_judge)
    if horizon is not None:
        shared.HORIZON = coordination_horizon(num_robots, cycle_steps, latency_steps, dt) if horizon == "td" else float(horizon)
    shared.PROGRESS = progress
    from ma_replan.unicycle_tracker import MAX_ACCEL

    HOLD_TIME = cycle_steps * dt + latency_steps * dt + shared.MAX_SPEED / MAX_ACCEL if hold else None

    set_random_seed(seed)
    exchanger = mr.RobotStateExchanger(num_robots, seed)
    token = MeritToken(num_robots, seed, cycle_steps, round_robin=method == "rr")
    board = shared.PlanBoard(num_robots, common["control_interval_time"]) if is_shared else None
    clocks = [[0] for _ in range(num_robots)]
    envs, recorders, planners, trackers = [], [], [], []
    scenarios = MULTI_ROBOT_SCENARIOS[:num_robots] if scenarios is None else list(scenarios)
    if len(scenarios) != num_robots:
        raise ValueError(f"{len(scenarios)} scenarios for {num_robots} robots")
    for robot_id, scenario in enumerate(scenarios):
        env = mr.MultiRobotNavigationStackEnv(
            robot_id=robot_id, exchanger=exchanger, strict_robot_collision=False,
            navigation_config=navigation_config, scenario_list=[load_yaml(scenario)], seed=seed,
            visualize_mode="none", rl_config=load_yaml(RL_CONFIG), save_visualized_data=True,
        )
        env.seed(seed)
        heading = None
        if use_hybrid_astar:
            from ma_replan.hybrid_astar import HeadingProvider, HybridAStarPlanner

            heading = HeadingProvider(env)
            env._global_planner = HybridAStarPlanner(navigation_config, heading_fn=heading)
        if dwa is not None:
            from ma_replan.dwa_options import apply_dwa_option

            dwa_stats.append(apply_dwa_option(env._local_planner, dwa))
        mode = "committed" if committed else "current"
        if coordinator is not None:
            apply_cells(env._local_planner, env, coordinator, robot_id, num_robots)
            if bid == "cells":
                from ma_replan.cell_coordination import CellAwarePlanner

                env._global_planner = CellAwarePlanner(env._global_planner, coordinator, robot_id, shared.SPEED)
        if is_shared:
            clock = clocks[robot_id]
            tracker = shared.SpeedTracker(robot_id, num_robots, board, env, clock, measured=start == "measured")
            trackers.append(tracker)
            shared.count_steps(env._simulator, clock, tracker)
            if shared.PROGRESS:
                shared.record_track(env._simulator, board, robot_id, clock)
                env.__dict__["_progress"] = (board, robot_id)
            shared.patch_dwa(env._local_planner, robot_id, num_robots, board, env, clock, tracker)
            if use_spacetime:
                from ma_replan import spacetime

                wait_stats.append(spacetime.apply_waits(env._local_planner, env, clock, board.dt))
            recorder = LocalPlannerRecorder(env._local_planner)
            if use_spacetime:
                timed = spacetime.SpaceTimeDijkstra(env._global_planner, robot_id, num_robots, board, env, clock,
                                                    tracker)
                planner = spacetime.SpaceTimePostingPlanner(timed, recorder, mode, latency_steps, robot_id=robot_id,
                                                            board=board, clock=clock)
            else:
                timed = shared.TimedDijkstra(env._global_planner, robot_id, num_robots, board, env, clock, tracker)
                planner = PostingPlanner(timed, recorder, mode, latency_steps, robot_id=robot_id, board=board,
                                         clock=clock)
        else:
            recorder = LocalPlannerRecorder(env._local_planner)
            planner = CommittedStartPlanner(env._global_planner, recorder, mode, latency_steps)
        if heading is not None:
            heading.recorder = recorder
        env._local_planner = recorder
        env._global_planner = planner
        env.__dict__["_plan_timer"] = PlanTimer(env, planner, planner._planner)
        envs.append(env)
        recorders.append(recorder)
        planners.append(planner)

    model = load_rl_model(envs[0]) if method == "rl" else None  # one model: the robots compute one at a time
    results = [None] * num_robots
    threads = [
        threading.Thread(
            target=run_robot,
            args=(i, method, committed, envs[i], recorders[i], planners[i], token, exchanger, results, cycle_steps,
                  safe_dist, board, clocks[i] if is_shared else None, num_robots, coordinator, order, model),
        )
        for i in range(num_robots)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for result in results:
        if isinstance(result, Exception):
            raise result

    # same frame handling as run_multi_robot.run: park the robots that are done, add the others to every frame
    num_frames = max(len(frames) for _, frames, _, _ in results)
    for _, frames, final_state, _ in results:
        frames.extend([mr.get_parked_frame(frames[-1], final_state) for _ in range(num_frames - len(frames))])
    frames = results[0][1]
    for k, frame in enumerate(frames):
        frame["other_robots"] = [mr.get_robot_frame(j, results[j][1][k]) for j in range(1, num_robots)]

    if coordinator is not None:
        with open(output_file(out_dir, "cells", f"{variant}_seed{seed}_cells.pkl"), "wb") as f:
            pickle.dump(dict(frames=coordinator.frames, stats=coordinator.stats, num_robots=num_robots,
                             path_log=coordinator.path_log, order_log=coordinator.order_log,
                             turn_log=coordinator.turn_log, push=coordinator.stats_push,
                             delay=coordinator.delay,
                             dt=common["control_interval_time"]), f, protocol=pickle.HIGHEST_PROTOCOL)
    video_path = None
    if video:
        pkl_path = output_file(out_dir, "replay", f"{variant}_seed{seed}_data.pkl")
        map_path = output_file(out_dir, "replay", f"{variant}_seed{seed}_map.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(frames, f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(map_path, "wb") as f:
            pickle.dump(envs[0].get_static_map_polygons(), f, protocol=pickle.HIGHEST_PROTOCOL)
        video_path = output_file(out_dir, "videos", f"{variant}_seed{seed}.mp4")
        pygame_visualizer.main(pkl_path, map_pkl=map_path, save_path=video_path, headless=True)

    lines = [f"== {variant} ({num_robots} robots, seed {seed})"]
    summary, collision_summary = [], []
    for robot_id, (data, _, _, log) in enumerate(results):
        outcome = "goal" if data["reach_goal"] else "collision" if data["collision"] else "timeout"
        lines.append(
            f"robot {robot_id}: {outcome:9s} time {data['time']:5.1f} s, replans {data['num_update_global_planner']:3d}, "
            f"travel {data['travel_distance']:5.1f} m, min distance to other robots {data['min_dist_to_other_robots']:.2f} m"
        )
        record = data["collision_record"]
        collision_summary.append(dict(robot=robot_id, outcome=outcome, **record))
        hit = record["collision"]
        if hit is not None:
            near = (f", nearest robot {hit['nearest_robot']} at {hit['nearest_robot_dist']:.2f} m"
                    if hit["nearest_robot"] is not None else "")
            what = "the static map (pillar)" if hit["cause"] == "static" else f"robot {hit['nearest_robot']}"
            lines.append(f"  stopped by a collision with {what} at {hit['time']:.1f} s{near}")
        for c in record["robot_contacts"]:
            lines.append(f"  robot-robot collision with robot {c['robot']} (centers < 2 * robot radius): "
                         f"{c['start']:.1f}-{c['end']:.1f} s, closest {c['min_dist']:.2f} m")
        summary.append(dict(robot=robot_id, outcome=outcome, time=float(data["time"]),
                            replans=int(data["num_update_global_planner"]), travel=float(data["travel_distance"]),
                            min_dist=float(data["min_dist_to_other_robots"]), cycles=log))
        if trackers:
            summary[-1]["prediction_errors"] = {
                float(h): [round(e, 3) for e in trackers[robot_id].errors[h]] for h in shared.ERROR_HORIZONS
            }
        if dwa_stats:
            stats = dwa_stats[robot_id]
            summary[-1]["dwa_recovery_steps"] = 0 if stats is None else int(stats.steps)
        if use_spacetime:
            st = planners[robot_id]._planner.stats
            summary[-1]["spacetime"] = dict(
                plans=st["plans"], fallbacks=st["fallbacks"], wait_steps=int(wait_stats[robot_id]["steps"]),
                time_model=spacetime.TIME_MODEL,
                mean_plan_speed=round(float(np.mean(st["speeds"])), 2) if st["speeds"] else None,
                retimed=st["retimed"], retime_rejected=st["retime_rejected"],
                judged=st["judged"], judge_repairs=st["repairs"], judge_conflicts_left=st["conflicts_left"],
                adopted=len(planners[robot_id].adopted),
                adopted_with_waits=sum(1 for p in planners[robot_id].adopted if p["waits"]),
                mean_search_ms=round(1000 * float(np.mean(st["seconds"])), 1) if st["seconds"] else None,
                max_search_ms=round(1000 * float(np.max(st["seconds"])), 1) if st["seconds"] else None)
            if shared.SCAN_ROBOTS == "drop":
                summary[-1]["spacetime"]["scan_robots"] = dict(planners[robot_id]._planner.scan_stats)
            lines.append(f"  spacetime: {summary[-1]['spacetime']}")
        summary[-1]["plan_timing"] = envs[robot_id].__dict__["_plan_timer"].summary()
        lines.append(f"  plan timing: {summary[-1]['plan_timing']}")
    if method in TOKEN_METHODS:
        holders = [token.holder(c) for c in sorted(token.bids)]
        counts = {r: holders.count(r) for r in range(num_robots)}
        replans = {r: sum(r in v for v in token.replans.values()) for r in range(num_robots)}
        lines.append(f"token held (cycles): {counts}, replanned with it: {replans}, cycles: {len(holders)}")
    if board is not None:
        repairs = [p._planner.num_repairs for p in planners]
        lines.append(f"messages: {board.num_messages} plans, {board.num_floats * 4 / 1000:.1f} kB as float32, "
                     f"Dijkstra repairs around shared plans per robot: {repairs}")
        errors = {h: np.concatenate([t.errors[h] for t in trackers]) for h in shared.ERROR_HORIZONS}
        lines.append("prediction error of the other robots: " + ", ".join(
            f"{h:.0f} s ahead mean {np.mean(e):.2f} m, 90% {np.percentile(e, 90):.2f} m" for h, e in errors.items()))
        if video:
            plot_token(token, results, num_robots, output_file(out_dir, "token", f"{variant}_seed{seed}_token.png"))
    if use_spacetime:
        with open(output_file(out_dir, "spacetime", f"{variant}_seed{seed}_plans.pkl"), "wb") as f:
            pickle.dump(dict(adopted=[p.adopted for p in planners], positions=[r.positions for r in recorders],
                             outcomes=[s["outcome"] for s in summary], dt=board.dt, num_robots=num_robots,
                             goals=[np.asarray(e._goal_state.pos, dtype=float) for e in envs]), f)
    with open(output_file(out_dir, "results", f"{variant}_seed{seed}.yaml"), "w") as f:
        yaml.safe_dump(summary, f, sort_keys=False)
    with open(output_file(out_dir, "timing", f"{variant}_seed{seed}.yaml"), "w") as f:
        yaml.safe_dump([e.__dict__["_plan_timer"].raw() for e in envs], f, sort_keys=False, default_flow_style=None)
    with open(output_file(out_dir, "collisions", f"{variant}_seed{seed}.yaml"), "w") as f:
        yaml.safe_dump(collision_summary, f, sort_keys=False)
    print("\n".join(lines), flush=True)
    return video_path


def plot_token(token: MeritToken, results, num_robots: int, save_path: str) -> None:
    """
    Timeline of the token: holder, bids and replans of every cycle
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ROBOT_COLORS
    cycles = sorted(token.bids)
    fig, (ax, ax_bid) = plt.subplots(2, 1, figsize=(14, 6.5 + 0.4 * max(num_robots - 4, 0)), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1, 1.3]))
    for c in cycles:
        holder = token.holder(c)
        if holder is not None:
            ax.add_patch(plt.Rectangle((c - 0.45, holder - 0.4), 0.9, 0.8, color=colors[holder], alpha=0.35))
        for r in token.replans.get(c, []):
            ax.plot(c, r, "*", color="black", ms=11)
    for r in range(num_robots):
        log = results[r][3]
        xs = [e["cycle"] for e in log]
        ax_bid.plot(xs, [e["bid"] for e in log], "-o", ms=3, color=colors[r], label=f"robot {r}")
        blocked = [e["cycle"] for e in log if e["blocked"]]
        ax_bid.plot(blocked, [-3] * len(blocked), "|", ms=10, color=colors[r])
        if log:
            ax.plot([log[-1]["cycle"] + 0.6], [r], ">", color=colors[r], ms=8)
    ax.set_yticks(range(num_robots), [f"robot {r}" for r in range(num_robots)])
    ax.set_ylim(-0.6, num_robots - 0.4)
    ax.set_title("token holder of each 1 s cycle (shaded), replans (*), end of the robot's run (>)", loc="left")
    ax_bid.set_ylabel("bid = improvement [m]")
    ax_bid.set_xlabel("cycle = time [s]")
    ax_bid.set_yscale("symlog", linthresh=5)
    ax_bid.set_title(f"bids (0 below {MIN_IMPROVEMENT} m, about {BLOCKED_PENALTY:.0f} when the current path is blocked), "
                     "| at the bottom: current path blocked", loc="left")
    ax_bid.legend(loc="upper right", fontsize=8)
    ax_bid.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=100)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=VARIANTS[:4], choices=VARIANTS)
    parser.add_argument("--robots", type=int, default=4, choices=range(2, 9), help="robots 0 to N - 1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default=None,
                        help="default: outputs/token_replan/<N>robot, <N>robot_speed<S> with --speed")
    parser.add_argument("--no_video", action="store_true", help="only the results, faster")
    parser.add_argument("--speed", type=float, default=None,
                        help=f"assumed speed along the shared paths [m/s], default {shared.SPEED}")
    parser.add_argument("--tie_break", type=str, default=None, choices=("order", "distance"),
                        help=f"conflicts at the same time in TimedDijkstra, default {shared.TIE_BREAK}")
    parser.add_argument("--timing", type=str, default=None, choices=("speed", "tracker", "measured", "start", "start_tracker"),
                        help=f"times along the shared and own paths, default {shared.TIMING}. measured: only with "
                             "--planner spacetime (the plan's speed is the robot's own cruising speed)")
    parser.add_argument("--positions", type=str, default=None, choices=("exact", "none", "visible"),
                        help=f"where the predictions along the shared paths start, default {shared.POSITIONS}")
    parser.add_argument("--planner", type=str, default=None, choices=("dijkstra", "hybrid_astar", "spacetime"),
                        help="global planner, default the config's (Dijkstra)")
    parser.add_argument("--bid", type=str, default=None, choices=("length", "time", "time_now", "cells"),
                        help="merit bid: improvement of the remaining length (default) or, with --planner spacetime, "
                             "of the arrival time (time_now: the current path timed with the plan speed now)")
    parser.add_argument("--penalty", type=str, default=None, choices=("length", "wait"),
                        help="conflict penalty of a time bid: CONFLICT_PENALTY / the plan speed (default) or the shortest "
                             "wait on the current path that clears the conflict")
    parser.add_argument("--order", type=str, default=None, choices=("fixed", "delay", "wait"),
                        help="with --coordination cells: no token, every robot decides once per cycle in the order of "
                             "the priorities. fixed: robot 0 first. delay: the priorities follow the delays. wait: no "
                             "cycle either, a robot decides when it is refused a square, one robot per second, the "
                             "priorities follow the delays")
    parser.add_argument("--latency", type=int, default=None,
                        help="steps from the request for a path to its use (global_planner_calculation_interval), "
                             "10 by default, 1: the path is used in the next step")
    parser.add_argument("--push", type=str, default=None, choices=("replan",),
                        help="with --order wait: a pushed robot replans around the pushing robot instead of going to "
                             "a neighbor square and back")
    parser.add_argument("--claims", action="store_true",
                        help="with --bid cells: the squares the other robots are about to enter count as taken")
    parser.add_argument("--tau", type=float, default=None,
                        help="with --bid cells: expected wait for a square another robot holds [s]")
    parser.add_argument("--coordination", type=str, default=None, choices=("cells",),
                        help="cells: the robots reserve the cells of the map before entering them, PIBT-like "
                             "(ma_replan/cell_coordination.py)")
    parser.add_argument("--moving_speed", type=float, default=None,
                        help="with --timing measured: only the robot's speeds of at least this [m/s] make its cruising "
                             "speed, default 0.3 (spacetime.MOVING_SPEED)")
    parser.add_argument("--dwa", type=str, default=None, choices=("unicycle", "recovery", "unicycle_recovery"),
                        help="option of DWA (ma_replan/dwa_options.py), default DWA as it is")
    parser.add_argument("--horizon", type=str, default=None,
                        help="with --planner spacetime: how far ahead conflicts are looked at, td: N T_c + T_lat + "
                             "v_max / a_max (coordination_horizon), or seconds. Default shared.HORIZON (15 s)")
    parser.add_argument("--progress", action="store_true",
                        help="with --planner spacetime: predictions at each robot's progress rate on its times")
    parser.add_argument("--scan_robots", type=str, default=None, choices=("keep", "drop"),
                        help="with --planner spacetime: the other robots in the scan of a global plan's map are "
                             "obstacles at every time (keep, default) or taken out of the map (drop): then only their "
                             "predicted discs, in the space-time search and in the fallback TimedDijkstra")
    parser.add_argument("--no_st_judge", action="store_true",
                        help="with --planner spacetime: without the judge (default: ST + judge, the search avoids by "
                             "the bid's conflict check, the check's window +-0.5 s and the repair limit 4); then the "
                             "window +-1 s and the limit 8, as for Dijkstra")
    parser.add_argument("--scenario_set", type=str, default=None,
                        help="a folder with robot0.yaml ... robot<N-1>.yaml (relative to ma_replan_devel), e.g. "
                             "config/scenario/sixteen_pillar/multi_robot_random_t20/n8/set03; default: the fixed "
                             "point-symmetric swap")
    parser.add_argument("--hold", action="store_true",
                        help="with --planner spacetime: stop for a cycle when a conflict comes too soon for a replan "
                             "and the other robot has the higher bid (hold_if_late)")
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = os.path.join(OUTPUT_DIR, "token_replan", f"{args.robots}robot")
        if args.speed is not None:
            args.out_dir += f"_speed{args.speed:g}"
        if args.tie_break is not None and args.tie_break != "order":
            args.out_dir += f"_tie{args.tie_break}"
        if args.timing is not None and args.timing != "speed":
            args.out_dir += f"_timing{args.timing}"
        if args.positions is not None and args.positions != "exact":
            args.out_dir += f"_positions{args.positions}"
        if args.planner is not None and args.planner != "dijkstra":
            args.out_dir += f"_planner{args.planner}"
        if args.dwa is not None:
            args.out_dir += f"_dwa{args.dwa}"
        if args.horizon is not None:
            args.out_dir += f"_horizon{args.horizon}"
        if args.progress:
            args.out_dir += "_progress"
        if args.hold:
            args.out_dir += "_hold"
        if args.no_st_judge:
            args.out_dir += "_nojudge"
        if args.scan_robots == "drop":
            args.out_dir += "_scandrop"
        if args.bid is not None and args.bid != "length":
            args.out_dir += f"_bid{args.bid}"
        if args.penalty is not None and args.penalty != "length":
            args.out_dir += f"_penalty{args.penalty}"
        if args.coordination is not None:
            args.out_dir += f"_coord{args.coordination}"
        if args.tau is not None:
            args.out_dir += f"_tau{args.tau:g}"
        if args.order is not None:
            args.out_dir += f"_order{args.order}"
        if args.push is not None:
            args.out_dir += f"_push{args.push}"
        if args.claims:
            args.out_dir += "_claims"
        if args.latency is not None:
            args.out_dir += f"_latency{args.latency}"
        if args.moving_speed is not None:
            args.out_dir += f"_moving{args.moving_speed:g}"
        if args.scenario_set is not None:
            args.out_dir += "_" + "_".join(os.path.normpath(args.scenario_set).split(os.sep)[-3:])

    if args.tau is not None:
        os.environ["MA_REPLAN_TAU"] = str(args.tau)
    if args.latency is not None:
        os.environ["MA_REPLAN_LATENCY"] = str(args.latency)
    if args.push is not None:
        os.environ["MA_REPLAN_PUSH"] = args.push
    if args.claims:
        os.environ["MA_REPLAN_CLAIMS"] = "1"
    if args.moving_speed is not None:
        if args.planner != "spacetime" or args.timing != "measured":
            parser.error("--moving_speed needs --planner spacetime --timing measured")
        os.environ["MA_REPLAN_MOVING_SPEED"] = str(args.moving_speed)
    if args.scan_robots == "drop" and args.planner != "spacetime":
        parser.error("--scan_robots drop needs --planner spacetime")
    if (args.horizon is not None or args.progress or args.hold or args.no_st_judge) and args.planner != "spacetime":
        parser.error("--horizon, --progress, --hold and --no_st_judge need --planner spacetime")
    if args.horizon is not None:
        if args.horizon != "td":
            float(args.horizon)
        os.environ["MA_REPLAN_HORIZON"] = args.horizon
    if args.progress:
        os.environ["MA_REPLAN_PROGRESS"] = "1"
    if args.hold:
        os.environ["MA_REPLAN_HOLD"] = "1"
    os.environ["MA_REPLAN_ST_JUDGE"] = "0" if args.no_st_judge else "1"
    # one process per variant: the robots of a run share threads and the numpy global random state
    with multiprocessing.get_context("spawn").Pool(len(args.variants)) as pool:
        videos = pool.starmap(
            run_variant,
            [(v, args.seed, args.out_dir, args.robots, not args.no_video, args.speed, args.tie_break, args.timing,
              args.positions, args.planner, args.dwa, args.bid, args.penalty, args.coordination, args.order,
              args.scan_robots, None if args.scenario_set is None else scenario_set(args.scenario_set, args.robots))
             for v in args.variants],
        )
    if not args.no_video and len(videos) in (3, 4):
        save_path = output_file(args.out_dir, "grid", f"grid_{'_'.join(args.variants)}_seed{args.seed}.mp4"
                                 if len(videos) == 3 else f"grid_seed{args.seed}.mp4")
        grid_video(videos, args.variants, save_path)
        print(f"Saved {save_path}")


if __name__ == "__main__":
    main()
