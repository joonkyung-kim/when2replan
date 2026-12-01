"""
    How the times of the shared paths change the shared variants of experiments/token_replan.py, over seeds and
    numbers of robots. Each run is experiments.token_replan.run_variant without video, in its own process (it sets
    the globals of shared_plans.py).

    Timings (CONDITIONS):
      speed1.6:  every shared path at shared.SPEED = 1.6 m/s (the default)
      speed2.0:  at 2.0 m/s, DWA's max speed
      measured:  the *_measured variants, the speed of each robot measured over the last second
      tracker:   --timing tracker, the times of a unicycle tracker rollout (ma_replan/unicycle_tracker.py)
    The seed changes the random state of each robot (Dijkstra's ties, ma_replan/multi_robot.py), the starts and the
    goals stay the same.

    --positions none: the predictions start at the start time of each shared path instead of at the exact position
    of the robot (shared_plans.POSITIONS), without "measured", which needs the positions.
    --positions visible: from the exact position only while the lidar sees the robot (shared_plans.POSITIONS).
    --planner hybrid_astar: the Hybrid A* global planner (ma_replan/hybrid_astar.py) instead of Dijkstra.
    --dwa unicycle|recovery|unicycle_recovery: an option of DWA (ma_replan/dwa_options.py).

    Outputs: outputs/token_replan/sweep/<N>robot_<condition>[_positions<P>][_planner<G>][_dwa<D>]/results/
    <variant>_seed<S>.yaml (as token_replan) and outputs/token_replan/sweep/summary[_<G>][_dwa<D>].yaml (summary.yaml:
    Dijkstra, DWA as it is)

    Run from ma_replan_devel:
    python3 -m experiments.token_sweep run --robots 4 6 8 --seeds 0 1 2 3 4 5 6 7 8 9
    python3 -m experiments.token_sweep run --positions none --conditions speed1.6 speed2.0 tracker
    python3 -m experiments.token_sweep run --positions visible --conditions speed1.6 speed2.0 tracker --methods merit
    python3 -m experiments.token_sweep run --planner hybrid_astar --methods merit
    python3 -m experiments.token_sweep summary
    python3 -m experiments.token_sweep summary --planner hybrid_astar
    python3 -m experiments.token_sweep run --planner hybrid_astar --methods merit --dwa unicycle_recovery
"""

from __future__ import annotations

import argparse
import glob
import multiprocessing
import os
import re
import traceback
from collections import defaultdict

import numpy as np
import yaml

from ma_replan.paths import OUTPUT_DIR

SWEEP_DIR = os.path.join(OUTPUT_DIR, "token_replan", "sweep")
CONDITIONS = ["speed1.6", "speed2.0", "measured", "tracker"]
POSITIONS = ["exact", "none", "visible"]
METHODS = ["merit", "rr"]
PLANNERS = ["dijkstra", "hybrid_astar"]
DWA_OPTIONS = ["unicycle", "recovery", "unicycle_recovery"]
MAX_TIME = 50.0  # [s] max_episode_steps 500 of config/run/multi_robot.yaml


def run_dir(num_robots: int, condition: str, positions: str = "exact", planner: str = "dijkstra",
            dwa: str = None) -> str:
    suffix = "" if positions == "exact" else f"_positions{positions}"
    suffix += "" if planner == "dijkstra" else f"_planner{planner}"
    suffix += "" if dwa is None else f"_dwa{dwa}"
    return os.path.join(SWEEP_DIR, f"{num_robots}robot_{condition}{suffix}")


def job_args(method: str, condition: str):
    """
    variant, speed, timing of run_variant
    """
    if condition == "measured":
        return f"{method}_measured", None, None
    if condition == "tracker":
        return f"{method}_shared", None, "tracker"
    return f"{method}_shared", float(condition[len("speed"):]), None


def run_job(job) -> str:
    method, condition, num_robots, seed, positions, planner, dwa = job
    variant, speed, timing = job_args(method, condition)
    out_dir = run_dir(num_robots, condition, positions, planner, dwa)
    if os.path.exists(os.path.join(out_dir, "results", f"{variant}_seed{seed}.yaml")):
        return f"skip {job}"
    try:
        from experiments.token_replan import run_variant
        run_variant(variant, seed, out_dir, num_robots, video=False, speed=speed, timing=timing,
                    positions=None if positions == "exact" else positions,
                    planner=None if planner == "dijkstra" else planner, dwa=dwa)
        return f"done {job}"
    except Exception:
        return f"FAILED {job}\n{traceback.format_exc()}"


def run(robots, seeds, conditions, methods, workers: int, positions: str = "exact", planner: str = "dijkstra",
        dwa: str = None) -> None:
    if positions != "exact" and "measured" in conditions:
        raise ValueError(f"measured needs the exact positions, leave it out with --positions {positions}")
    jobs = [(m, c, n, s, positions, planner, dwa) for n in sorted(robots, reverse=True) for s in seeds for c in conditions
            for m in methods]
    print(f"{len(jobs)} runs on {workers} processes", flush=True)
    # one process per run: run_variant sets shared.SPEED / shared.TIMING
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for k, line in enumerate(pool.imap_unordered(run_job, jobs), 1):
            print(f"[{k}/{len(jobs)}] {line}", flush=True)


def run_metrics(robots: list) -> dict:
    goal = [r for r in robots if r["outcome"] == "goal"]
    errors = {h: np.concatenate([r["prediction_errors"][h] for r in robots]) for h in (1.0, 3.0)}
    return dict(
        reached=len(goal), num_robots=len(robots),
        collisions=sum(r["outcome"] == "collision" for r in robots),
        timeouts=sum(r["outcome"] == "timeout" for r in robots),
        all_reached=len(goal) == len(robots),
        last_arrival=max(r["time"] for r in goal) if len(goal) == len(robots) else None,
        mean_time=float(np.mean([r["time"] if r["outcome"] == "goal" else MAX_TIME for r in robots])),
        replans=sum(r["replans"] for r in robots),
        min_dist=min(r["min_dist"] for r in robots),
        err1=float(np.mean(errors[1.0])), err3=float(np.mean(errors[3.0])),
        recovery_steps=sum(r.get("dwa_recovery_steps", 0) for r in robots),
    )


def summary(planner: str = "dijkstra", dwa: str = None) -> None:
    table = defaultdict(list)  # (positions, robots, method, condition) -> [(seed, metrics)]
    for path in sorted(glob.glob(os.path.join(SWEEP_DIR, "*robot_*", "results", "*_seed*.yaml"))):
        m = re.search(r"(\d+)robot_([^/_]+)(?:_positions([a-z]+))?(?:_planner(dijkstra|hybrid_astar))?(?:_dwa(\w+))?"
                      r"/results/(\w+?)_(shared|measured)_seed(\d+)\.yaml$", path)
        if (m[4] or "dijkstra") != planner or m[5] != dwa:
            continue
        num_robots, condition, positions, method, seed = int(m[1]), m[2], m[3] or "exact", m[6], int(m[8])
        with open(path) as f:
            table[(positions, num_robots, method, condition)].append((seed, run_metrics(yaml.safe_load(f))))
    out = []
    header = (f"{'pos':5} {'robots':>6} {'method':6} {'timing':9} {'runs':>4} {'all in':>7} {'reached':>8} {'coll':>4} "
              f"{'mean t':>7} {'last t*':>8} {'replans':>7} {'err 1s':>6} {'err 3s':>6} {'min d':>5}"
              + (f" {'recovery':>8}" if dwa is not None else ""))
    print(header)
    for key in sorted(table, key=lambda k: (POSITIONS.index(k[0]), k[1], METHODS.index(k[2]), CONDITIONS.index(k[3]))):
        positions, num_robots, method, condition = key
        runs = sorted(table[key])
        ms = [m for _, m in runs]
        complete = [m["last_arrival"] for m in ms if m["all_reached"]]
        row = dict(
            positions=positions, robots=num_robots, method=method, timing=condition, seeds=[s for s, _ in runs],
            runs_all_reached=sum(m["all_reached"] for m in ms),
            reached=f"{sum(m['reached'] for m in ms)}/{sum(m['num_robots'] for m in ms)}",
            collisions=sum(m["collisions"] for m in ms),
            mean_time=round(float(np.mean([m["mean_time"] for m in ms])), 2),
            last_arrival_of_complete_runs=round(float(np.mean(complete)), 2) if complete else None,
            replans=round(float(np.mean([m["replans"] for m in ms])), 1),
            err1=round(float(np.mean([m["err1"] for m in ms])), 3),
            err3=round(float(np.mean([m["err3"] for m in ms])), 3),
            min_dist=round(float(min(m["min_dist"] for m in ms)), 2),
            per_seed={s: dict(reached=m["reached"], last_arrival=m["last_arrival"], err1=round(m["err1"], 3))
                      for s, m in runs},
        )
        if dwa is not None:
            row["recovery_steps"] = round(float(np.mean([m["recovery_steps"] for m in ms])), 1)
        out.append(row)
        last = f"{row['last_arrival_of_complete_runs']:.1f}" if complete else "-"
        print(f"{positions:5} {num_robots:>6} {method:6} {condition:9} {len(runs):>4} {row['runs_all_reached']:>3}/{len(runs):<3} "
              f"{row['reached']:>8} {row['collisions']:>4} {row['mean_time']:>7.1f} {last:>8} {row['replans']:>7.1f} "
              f"{row['err1']:>6.2f} {row['err3']:>6.2f} {row['min_dist']:>5.2f}"
              + (f" {row['recovery_steps']:>8.1f}" if dwa is not None else ""))
    print("mean t: mean arrival time over all robots, a timeout counted as 50 s; "
          "last t*: mean last arrival over the runs where all robots reached"
          + ("; last column: steps per run where the DWA recovery turned the robot" if dwa is not None else ""))
    name = "summary" + ("" if planner == "dijkstra" else f"_{planner}") + ("" if dwa is None else f"_dwa{dwa}")
    name += ".yaml"
    with open(os.path.join(SWEEP_DIR, name), "w") as f:
        yaml.safe_dump(out, f, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--robots", type=int, nargs="+", default=[4, 6, 8])
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    p.add_argument("--positions", default="exact", choices=POSITIONS)
    p.add_argument("--planner", default="dijkstra", choices=PLANNERS)
    p.add_argument("--dwa", default=None, choices=DWA_OPTIONS)
    q = sub.add_parser("summary")
    q.add_argument("--planner", default="dijkstra", choices=PLANNERS)
    q.add_argument("--dwa", default=None, choices=DWA_OPTIONS)
    args = parser.parse_args()
    if args.command == "run":
        run(args.robots, args.seeds, args.conditions, args.methods, args.workers, args.positions, args.planner,
            args.dwa)
    summary(args.planner, args.dwa)


if __name__ == "__main__":
    main()
