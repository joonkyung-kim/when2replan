"""
Whether the timing errors of the predictions of the other robots fall in first_conflict's window
(shared_plans.TIME_WINDOW, +-1 s).

Every second each robot predicts every other robot (that is not done) HORIZONS ahead, as first_conflict does
(PlanBoard.predict with the positions, speeds and times of the run). After the run, each prediction is compared
with where that robot really went:
  time error: when the robot really passed closest to the predicted point (in the first stretch within TOL of it),
              minus the predicted time. Positive: the robot came later than predicted.
  missed:     the robot never came within TOL of the predicted point (it took another way)
  at end:     the prediction is the end of the shared path (the robot is predicted to have arrived), left out
Also whether the robot posted a new path between the prediction and the predicted time.
The wrappers only read, the runs are the same as experiments/token_sweep.py (the results yaml are compared).

Run from ma_replan_devel:
python3 -m experiments.measure.time_window run --robots 4 6 8 --seeds 0 1 2 3 4
python3 -m experiments.measure.time_window summary
"""
from __future__ import annotations

import argparse
import glob
import multiprocessing
import os
import pickle
import traceback
from collections import defaultdict

import numpy as np

from ma_replan.paths import OUTPUT_DIR

OUT_DIR = os.path.join(OUTPUT_DIR, "token_replan", "time_window")
HORIZONS = np.array([1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0])  # [s] first_conflict checks up to shared.HORIZON = 15 s
TOL = 1.0  # [m] the robot passed the predicted point if its center came this close
PERIOD = 10  # [steps] predict every second
# (positions, condition)
CASES = [("exact", "speed1.6"), ("exact", "speed2.0"), ("exact", "measured"), ("exact", "tracker"),
         ("visible", "speed1.6"), ("visible", "speed2.0"), ("visible", "tracker"),
         ("none", "speed1.6"), ("none", "speed2.0"), ("none", "tracker")]


def run_job(job) -> str:
    positions, condition, num_robots, seed = job
    out = os.path.join(OUT_DIR, f"{num_robots}robot_{condition}_positions{positions}_seed{seed}.pkl")
    if os.path.exists(out):
        return f"skip {job}"
    try:
        import tempfile

        import yaml

        from experiments.token_replan import run_variant
        from experiments.token_sweep import job_args, run_dir
        from ma_replan import shared_plans as shared

        predictions = []  # (observer, other, step, predicted xy (len(HORIZONS), 2), path end xy)
        truth = defaultdict(dict)  # robot -> step -> xy
        boards = []
        original_update = shared.SpeedTracker.update

        def update(self):
            original_update(self)  # first, so that the sightings are of this step
            step = self._clock[0]
            if not boards:
                boards.append(self._board)
            for other, pos in shared.seen_robots(self._env, self._robot_id, self._num_robots).items():
                truth[other][step] = pos
            if step % PERIOD:
                return
            known = shared.known_robots(self._env, self._robot_id, self._num_robots)
            for other, pos in known.items():
                if self._board.done_step.get(other, np.inf) < step:
                    continue
                post = self._board.visible(other, step)
                if post is None:
                    continue
                times = step * self._board.dt + HORIZONS
                predicted = self._board.predict(other, pos, step, times, self.speed(other))
                predictions.append((self._robot_id, other, step, predicted, post[0][-1].copy()))

        shared.SpeedTracker.update = update
        variant, speed, timing = job_args("merit", condition)
        with tempfile.TemporaryDirectory() as d:
            run_variant(variant, seed, d, num_robots, video=False, speed=speed, timing=timing,
                        positions=None if positions == "exact" else positions)
            with open(os.path.join(d, "results", f"{variant}_seed{seed}.yaml")) as f:
                result = yaml.safe_load(f)
        reference = os.path.join(run_dir(num_robots, condition, positions), "results", f"{variant}_seed{seed}.yaml")
        same = None
        if os.path.exists(reference):
            with open(reference) as f:
                same = yaml.safe_load(f) == result
        board = boards[0]
        posts = {r: [p[0] for p in board.posts[r]] for r in range(num_robots)}
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(out, "wb") as f:
            pickle.dump(dict(predictions=predictions, truth={r: dict(v) for r, v in truth.items()}, posts=posts,
                             done_step=dict(board.done_step), dt=board.dt, same_as_sweep=same,
                             outcomes=[r["outcome"] for r in result]), f)
        return f"done {job} same as sweep: {same}"
    except Exception:
        return f"FAILED {job}\n{traceback.format_exc()}"


def run(robots, seeds, workers: int) -> None:
    jobs = [(p, c, n, s) for n in sorted(robots, reverse=True) for s in seeds for p, c in CASES]
    print(f"{len(jobs)} runs on {workers} processes", flush=True)
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for k, line in enumerate(pool.imap_unordered(run_job, jobs), 1):
            print(f"[{k}/{len(jobs)}] {line}", flush=True)


def errors_of(data):
    """
    :return: per prediction and horizon: (horizon index, time error or nan, missed, at end, new post before, observer
             saw... ) as arrays
    """
    dt = data["dt"]
    rows = []  # (horizon index, time error, missed, at end, new path before the predicted time)
    trajs = {}
    for r, steps in data["truth"].items():
        keys = np.array(sorted(steps))
        trajs[r] = (keys, np.array([steps[k] for k in keys]))
    for observer, other, step, predicted, end in data["predictions"]:
        keys, xy = trajs[other]
        after = keys >= step
        keys_a, xy_a = keys[after], xy[after]
        posts = np.array(data["posts"][other])
        for i, h in enumerate(HORIZONS):
            due = step + int(round(h / dt))
            new_post = bool(np.any((posts > step) & (posts <= due)))
            if np.linalg.norm(predicted[i] - end) < 1e-6:
                rows.append((i, np.nan, False, True, new_post))
                continue
            d = np.linalg.norm(xy_a - predicted[i], axis=1)
            inside = np.flatnonzero(d <= TOL)
            if len(inside) == 0:
                rows.append((i, np.nan, True, False, new_post))
                continue
            first = inside[0]
            last = first
            while last + 1 < len(d) and d[last + 1] <= TOL:
                last += 1
            closest = first + int(np.argmin(d[first:last + 1]))
            rows.append((i, keys_a[closest] * dt - (step * dt + h), False, False, new_post))
    return np.array(rows, dtype=float)


def summary() -> None:
    table = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(OUT_DIR, "*.pkl"))):
        name = os.path.basename(path)[:-4]
        robots, condition, positions, _ = name.split("_")
        with open(path, "rb") as f:
            data = pickle.load(f)
        if data["same_as_sweep"] is False:
            print(f"!! {name} differs from the sweep")
        table[(positions[len("positions"):], int(robots[:-5]), condition)].append(errors_of(data))
    order = {c: k for k, c in enumerate(CASES)}
    print(f"time error = when the robot really passed the predicted point - the predicted time, "
          f"in +-1 s: |error| <= 1 s, missed: never within {TOL} m")
    for key in sorted(table, key=lambda k: (k[1], order[(k[0], k[2])])):
        positions, robots, condition = key
        rows = np.concatenate(table[key])
        print(f"\n== {robots} robots, positions {positions}, {condition}, {len(table[key])} seeds")
        print(f"{'ahead':>5} {'n':>6} {'end':>5} {'missed':>6} {'in+-1s':>6} {'late>1':>6} {'early>1':>7} "
              f"{'|e| med':>7} {'|e| 90%':>7} {'missed, new path':>16}")
        for i, h in enumerate(HORIZONS):
            r = rows[rows[:, 0] == i]
            live = r[r[:, 3] == 0]
            missed = live[:, 2] == 1
            e = live[~missed, 1]
            n = len(live)
            print(f"{h:>4.0f}s {n:>6d} {100 * np.mean(r[:, 3]):>4.0f}% {100 * np.mean(missed):>5.0f}% "
                  f"{100 * np.sum(np.abs(e) <= 1) / n:>5.0f}% {100 * np.sum(e > 1) / n:>5.0f}% "
                  f"{100 * np.sum(e < -1) / n:>6.0f}% {np.median(np.abs(e)):>7.2f} {np.percentile(np.abs(e), 90):>7.2f} "
                  f"{100 * np.mean(live[missed, 4]) if missed.any() else 0:>15.0f}%")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--robots", type=int, nargs="+", default=[4, 6, 8])
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    sub.add_parser("summary")
    args = parser.parse_args()
    if args.command == "run":
        run(args.robots, args.seeds, args.workers)
    summary()


if __name__ == "__main__":
    main()
