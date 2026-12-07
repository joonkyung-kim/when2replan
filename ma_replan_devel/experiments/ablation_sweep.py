"""
    The planner comparison and the ablations of the shared-plan stack, over seeds. Each run is
    experiments.token_replan.run_variant without video, in its own process: the switches below patch module functions.

    A configuration:
      token:     merit | rr, or no token: time | stuck | distance | random | rl, every robot replans when when2replan's
                 method says so (RULES, the <rule>_* variants of token_replan)
      mode:      sj054  ST + judge, +-0.5 s, 4 repairs (the default of token_replan --planner spacetime)
                 sj18   ST + judge, +-1.0 s, 8 repairs (spacetime.JUDGE_TIME_WINDOW / JUDGE_MAX_REPAIRS)
                 st     ST without the judge (--no_st_judge)
                 dj     Dijkstra (TimedDijkstra, no --planner)
      option:    speed (1.6 m/s, the default) | s20 (--speed 2.0) | measured | tracker (--timing tracker). measured is
                 --timing measured for the space-time modes and the *_measured variant for Dijkstra
      dwa_rules: all   DWA as in token_replan: + the penalty on the others' predicted positions (shared.patch_dwa)
                       and the waits of the space-time plan (spacetime.apply_waits)
                 penalty  without the waits
                 none     when2replan's DWA as it is (neither)
      dijkstra:  timed  TimedDijkstra as in token_replan
                 plain  TimedDijkstra without the re-search: one Dijkstra plan, its conflict is still checked once so
                        the bid sees it as before (last_conflict)

    Studies (STUDIES), each in outputs/token_replan/<study>/:
      planner_compare          merit and rr, 4/6/8 robots, the 4 modes x 4 options, seeds 0-19
      dwa_ablation             8 robots, merit, 1.6 m/s: dwa_rules none/penalty/all for sj054, none/all for dj
      timed_dijkstra_ablation  8 robots, merit, 1.6 m/s, dj: dijkstra plain/timed x dwa_rules none/all
      replan_rules             the token replaced by when2replan's methods (RULES), 4/6/8 robots, 1.6 m/s, sj054 and dj,
                               seeds 0-19, against merit and rr of planner_compare
      plan_timing              merit, rr and RULES as replan_rules, run again with the time of the global planning
                               per robot (plan_timing in the runs: replan / bid / reset plans, rl's decisions)
      random_t15, random_t20   distance, time, rl, merit and rr as replan_rules on random start/goal: seed k runs set
                               k of SCENARIO_DIRS (min travel 15 / 20 m), 4/6/8 robots, sj054 and dj, seeds 0-19
      replan_rules_plain       the five methods of random_t* on the fixed swap with Dijkstra without the re-search
                               (dijkstra plain), 4/6/8 robots, seeds 0-19
    A configuration that another study already has (SAME_AS) is not run again, the summary reads it from there.

    Outputs of a study:
      runs/<config>/seed<S>.yaml   the configuration, per robot outcome/time/replans/min_dist, the collision records
                                   and the Dijkstra repairs per robot (in git)
      raw/<config>/{results,collisions,spacetime}/   as token_replan (local only, .gitignore)
      logs/<config>/seed<S>.txt    the printed summary of the run (local only)
      summary.yaml                 per configuration and the paired comparisons (in git)

    Run from ma_replan_devel:
    python3 -m experiments.ablation_sweep run --study dwa_ablation
    python3 -m experiments.ablation_sweep run --study planner_compare --robots 8 --tokens merit --seeds 0 1 2
    python3 -m experiments.ablation_sweep summary --study timed_dijkstra_ablation
    python3 -m experiments.ablation_sweep one --study timed_dijkstra_ablation --config plain_pen --seed 13 --video
"""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import multiprocessing
import os
import re
import traceback

import numpy as np
import yaml

from ma_replan.paths import OUTPUT_DIR

ROOT = os.path.join(OUTPUT_DIR, "token_replan")
MAX_TIME = 50.0  # [s] max_episode_steps 500 of config/run/multi_robot.yaml
MODES = ["sj054", "sj18", "st", "dj"]
OPTIONS = ["speed", "s20", "measured", "tracker"]
TOKENS = ["merit", "rr"]
RULES = ["rl", "time", "stuck", "distance", "random"]
# random start/goal sets of experiments/make_random_scenarios.py, the minimum travel 15 m / 20 m
SCENARIO_DIRS = {f"t{t}": f"config/scenario/sixteen_pillar/multi_robot_random_t{t}" for t in (15, 20)}
RANDOM_METHODS = ["distance", "time", "rl", "merit", "rr"]


def config(token="merit", mode="sj054", option="speed", robots=8, dwa_rules="all", dijkstra="timed",
           scenarios=None) -> dict:
    c = dict(token=token, mode=mode, option=option, num_robots=robots, dwa_rules=dwa_rules, dijkstra=dijkstra)
    if scenarios is not None:
        c["scenarios"] = scenarios  # random start/goal: set k of SCENARIO_DIRS[scenarios] for seed k
    return c


def _planner_compare() -> dict:
    return {f"{t}/{m}_{o}_n{n}": config(t, m, o, n) for t in TOKENS for n in (4, 6, 8) for m in MODES for o in OPTIONS}


STUDIES = {
    "planner_compare": dict(
        configs=_planner_compare(), seeds=list(range(20)),
        pairs=[(f"{t} n{n}: sj054 - {m}", [(f"{t}/sj054_{o}_n{n}", f"{t}/{m}_{o}_n{n}") for o in OPTIONS])
               for t in TOKENS for n in (4, 6, 8) for m in ("dj", "st", "sj18")]
              + [(f"n{n}: merit - rr, {m}", [(f"merit/{m}_{o}_n{n}", f"rr/{m}_{o}_n{n}") for o in OPTIONS])
                 for n in (4, 6, 8) for m in MODES]),
    "dwa_ablation": dict(
        configs=dict(st_orig=config(dwa_rules="none"), st_pen=config(dwa_rules="penalty"), st_full=config(),
                     dj_orig=config(mode="dj", dwa_rules="none"), dj_pen=config(mode="dj")),
        seeds=list(range(20)),
        pairs=[("st_full", "st_orig"), ("st_full", "st_pen"), ("st_pen", "st_orig"), ("dj_pen", "dj_orig")]),
    "timed_dijkstra_ablation": dict(
        configs=dict(plain_orig=config(mode="dj", dwa_rules="none", dijkstra="plain"),
                     timed_orig=config(mode="dj", dwa_rules="none"),
                     plain_pen=config(mode="dj", dijkstra="plain"), timed_pen=config(mode="dj")),
        seeds=list(range(20)),
        pairs=[("timed_pen", "plain_pen"), ("timed_orig", "plain_orig")]),
    "replan_rules": dict(
        configs={f"{t}/{m}_speed_n{n}": config(t, m, "speed", n) for t in TOKENS + RULES for m in ("sj054", "dj")
                 for n in (4, 6, 8)},
        seeds=list(range(20)),
        pairs=[(f"{t}/{m}_speed_n{n}", f"merit/{m}_speed_n{n}") for m in ("sj054", "dj") for n in (4, 6, 8)
               for t in RULES + ["rr"]]),
    # the replan_rules runs again, merit first, with the time of the global planning (token_replan.PlanTimer) in the
    # runs; run on the P-cores alone (taskset -c 0-7 --workers 8): the E-cores are slower and would mix in
    "plan_timing": dict(
        configs={f"{t}/{m}_speed_n{n}": config(t, m, "speed", n) for t in TOKENS + RULES for m in ("sj054", "dj")
                 for n in (4, 6, 8)},
        seeds=list(range(20)),
        pairs=[(f"{t}/{m}_speed_n{n}", f"merit/{m}_speed_n{n}") for m in ("sj054", "dj") for n in (4, 6, 8)
               for t in RULES + ["rr"]]),
    # replan_rules' five methods (RANDOM_METHODS) on random start/goal: seed k runs set k of the 20 sets per robot count,
    # so every seed is a different situation (on the fixed swap the seed only changes the ties and the token's draws)
    **{f"random_{s}": dict(
        configs={f"{t}/{m}_speed_n{n}": config(t, m, "speed", n, scenarios=s) for t in RANDOM_METHODS
                 for m in ("sj054", "dj") for n in (4, 6, 8)},
        seeds=list(range(20)),
        pairs=[(f"{t}/{m}_speed_n{n}", f"merit/{m}_speed_n{n}") for m in ("sj054", "dj") for n in (4, 6, 8)
               for t in RANDOM_METHODS if t != "merit"]) for s in SCENARIO_DIRS},
    # replan_rules' five methods (RANDOM_METHODS) with Dijkstra without the re-search (dijkstra plain, as
    # timed_dijkstra_ablation plain_pen): only the global planner differs from replan_rules' dj
    "replan_rules_plain": dict(
        configs={f"{t}/djplain_speed_n{n}": config(t, "dj", "speed", n, dijkstra="plain") for t in RANDOM_METHODS
                 for n in (4, 6, 8)},
        seeds=list(range(20)),
        pairs=[(f"{t}/djplain_speed_n{n}", f"merit/djplain_speed_n{n}") for n in (4, 6, 8)
               for t in RANDOM_METHODS if t != "merit"]),
}
# configurations run once, read by the other studies
SAME_AS = {
    ("dwa_ablation", "st_full"): ("planner_compare", "merit/sj054_speed_n8"),
    ("dwa_ablation", "dj_pen"): ("planner_compare", "merit/dj_speed_n8"),
    ("timed_dijkstra_ablation", "timed_orig"): ("dwa_ablation", "dj_orig"),
    ("timed_dijkstra_ablation", "timed_pen"): ("planner_compare", "merit/dj_speed_n8"),
    **{("replan_rules", f"{t}/{m}_speed_n{n}"): ("planner_compare", f"{t}/{m}_speed_n{n}")
       for t in TOKENS for m in ("sj054", "dj") for n in (4, 6, 8)},
    ("replan_rules_plain", "merit/djplain_speed_n8"): ("timed_dijkstra_ablation", "plain_pen"),
}


def source(study: str, name: str):
    while (study, name) in SAME_AS:
        study, name = SAME_AS[(study, name)]
    return study, name


def run_args(c: dict):
    """
    variant, speed, timing, planner of run_variant
    """
    variant, speed, timing = f"{c['token']}_shared", None, None
    if c["option"] == "s20":
        speed = 2.0
    elif c["option"] == "tracker":
        timing = "tracker"
    elif c["option"] == "measured":
        if c["mode"] == "dj":
            variant = f"{c['token']}_measured"  # Dijkstra's measured option measures the others' speeds
        else:
            timing = "measured"
    return variant, speed, timing, None if c["mode"] == "dj" else "spacetime"


def apply_switches(c: dict) -> None:
    """
    In the process of one run, before run_variant
    """
    os.environ["MA_REPLAN_ST_JUDGE"] = "0" if c["mode"] == "st" else "1"
    from ma_replan import shared_plans as shared, spacetime

    if c["mode"] == "sj18":
        spacetime.JUDGE_TIME_WINDOW, spacetime.JUDGE_MAX_REPAIRS = 1.0, 8
    if c["dwa_rules"] == "none":
        shared.patch_dwa = lambda *a, **k: None
    if c["dwa_rules"] in ("none", "penalty"):
        spacetime.apply_waits = lambda *a, **k: dict(steps=0)
    if c["dijkstra"] == "plain":
        def make_plan(self, start_pos, goal_pos, t0=None):
            step = self._clock[0]
            self.last_conflict = False
            self._planner.set_costmap(self._base)
            indices, path = self._planner.make_plan(start_pos, goal_pos)
            if step == 0 or path is None or len(indices) <= 1:
                return indices, path
            t0 = step * self._board.dt if t0 is None else t0
            seen = shared.known_robots(self._env, self._robot_id, self._num_robots)
            speeds = self.tracker.speeds(seen) if self.tracker is not None else None
            if shared.first_conflict(self._board, path[0], t0, seen, step, speeds,
                                     shared.own_times(self._env, path[0])) is not None:
                self.last_conflict = True
            return indices, path

        shared.TimedDijkstra.make_plan = make_plan


def run_one(study: str, name: str, seed: int, video: bool = False) -> str:
    c = STUDIES[study]["configs"][name]
    base = os.path.join(ROOT, study)
    compact = os.path.join(base, "runs", name, f"seed{seed}.yaml")
    if os.path.exists(compact) and not video:
        return f"skip {study} {name} {seed}"
    apply_switches(c)
    from experiments.token_replan import run_variant, scenario_set

    variant, speed, timing, planner = run_args(c)
    scenarios = None
    if "scenarios" in c:
        scenarios = scenario_set(os.path.join(SCENARIO_DIRS[c["scenarios"]], f"n{c['num_robots']}", f"set{seed:02d}"),
                                 c["num_robots"])
    raw = os.path.join(base, "raw", name) if not video else os.path.join(base, f"seed{seed}", name.replace("/", "_"))
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        run_variant(variant, seed, raw, c["num_robots"], video, speed=speed, timing=timing, planner=planner,
                    scenarios=scenarios)
    text = printed.getvalue()
    with open(os.path.join(raw, "results", f"{variant}_seed{seed}.yaml")) as f:
        res = yaml.safe_load(f)
    with open(os.path.join(raw, "collisions", f"{variant}_seed{seed}.yaml")) as f:
        col = yaml.safe_load(f)
    m = re.search(r"Dijkstra repairs around shared plans per robot: \[([^\]]*)\]", text)
    out = dict(**c, seed=seed, variant=variant,
               robots=[dict(robot=int(r["robot"]), outcome=r["outcome"], time=float(r["time"]),
                            replans=int(r["replans"]), min_dist=float(r["min_dist"]),
                            **({"plan_timing": r["plan_timing"]} if study == "plan_timing" else {})) for r in res],
               collisions=col, repairs=[int(x) for x in m.group(1).split(",")] if m else None)
    target = compact if not video else os.path.join(raw, "summary.yaml")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w") as f:
        yaml.safe_dump(out, f, sort_keys=False)
    log = os.path.join(base, "logs", name, f"seed{seed}.txt") if not video else os.path.join(raw, "log.txt")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as f:
        f.write(text)
    return f"done {study} {name} {seed}: " + " ".join(f"{r['outcome']}:{r['time']:.1f}" for r in out["robots"])


def _job(job) -> str:
    try:
        return run_one(*job)
    except Exception:
        return f"FAILED {job}\n{traceback.format_exc()}"


def run(study: str, seeds, workers: int, robots=None, tokens=None) -> None:
    s = STUDIES[study]
    jobs = []
    for name, c in s["configs"].items():
        if (study, name) in SAME_AS or (robots and c["num_robots"] not in robots) or (tokens and c["token"] not in tokens):
            continue
        jobs += [(study, name, seed) for seed in (seeds or s["seeds"])]
    print(f"{len(jobs)} runs on {workers} processes", flush=True)
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for k, line in enumerate(pool.imap_unordered(_job, jobs), 1):
            print(f"[{k}/{len(jobs)}] {line}", flush=True)


# ---- summary ----
def score(n: int, robots: list) -> float:
    """
    4 robots: the last arrival (makespan, a collision counts at its time), 6 and 8: the mean arrival time;
    a robot that does not arrive counts as MAX_TIME
    """
    if n == 4:
        return max(r["time"] if r["outcome"] in ("goal", "collision") else MAX_TIME for r in robots)
    return float(np.mean([r["time"] if r["outcome"] == "goal" else MAX_TIME for r in robots]))


def sign_p(k_minus: int, k_plus: int) -> float:
    m = k_minus + k_plus
    return 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, i) for i in range(min(k_minus, k_plus) + 1)) / 2 ** m)


def load_runs(study: str, name: str, seeds) -> list:
    st, nm = source(study, name)
    out = []
    for seed in seeds:
        path = os.path.join(ROOT, st, "runs", nm, f"seed{seed}.yaml")
        if os.path.exists(path):
            with open(path) as f:
                out.append(yaml.safe_load(f))
    return out


def repairs_of(study: str, name: str, run: dict):
    if run.get("repairs") is not None:
        return sum(run["repairs"])
    st, nm = source(study, name)
    path = os.path.join(ROOT, st, "logs", nm, f"seed{run['seed']}.txt")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        m = re.search(r"Dijkstra repairs around shared plans per robot: \[([^\]]*)\]", f.read())
    return sum(int(x) for x in m.group(1).split(",")) if m else None


def stats(study: str, name: str, runs: list) -> dict:
    n = STUDIES[study]["configs"][name]["num_robots"]
    robots = [x for r in runs for x in r["robots"]]
    contact = [r for r in runs if any(len(c["robot_contacts"]) > 0 for c in r["collisions"])]
    cause = lambda k: sum(1 for r in runs for c in r["collisions"]
                          if c["collision"] is not None and c["collision"].get("cause") == k)
    repairs = [repairs_of(study, name, r) for r in runs]
    return dict(
        runs=len(runs), robots_total=len(robots),
        # runs that differ in some robot's outcome or time: the seed only changes Dijkstra's ties and the random draws
        # of the token / random_based_replan, so a run without them is the same for every seed
        distinct_runs=len({tuple((x["outcome"], round(x["time"], 1)) for x in r["robots"]) for r in runs}),
        goal=sum(x["outcome"] == "goal" for x in robots), timeout=sum(x["outcome"] == "timeout" for x in robots),
        stop_robot=cause("robot"), stop_static=cause("static"),
        contact_runs=len(contact),
        contact_min_dist=min((k["min_dist"] for r in contact for c in r["collisions"] for k in c["robot_contacts"]),
                             default=None),
        time=float(np.mean([score(n, r["robots"]) for r in runs])),
        replans=sum(x["replans"] for x in robots),
        repairs=None if any(v is None for v in repairs) else sum(repairs),
    )


def summary(study: str) -> None:
    s = STUDIES[study]
    configs, runs = {}, {}
    for name, c in s["configs"].items():
        runs[name] = load_runs(study, name, s["seeds"])
        if runs[name]:
            st, nm = source(study, name)
            configs[name] = dict(**c, **({} if st == study else dict(from_study=st, from_config=nm)),
                                 **stats(study, name, runs[name]))
    pairs = {}
    for pair in s["pairs"]:
        # (a, b), or (label, [(a, b), ...]) pooled over the (seed, pair) samples
        label, members = (f"{pair[0]} - {pair[1]}", [pair]) if isinstance(pair[1], str) else pair
        d = []
        for a, b in members:
            n = s["configs"][a]["num_robots"]
            ra, rb = {r["seed"]: r for r in runs.get(a, [])}, {r["seed"]: r for r in runs.get(b, [])}
            d += [score(n, ra[k]["robots"]) - score(n, rb[k]["robots"]) for k in sorted(set(ra) & set(rb))]
        if not d:
            continue
        d = np.array(d)
        faster, slower = int((d < -1e-9).sum()), int((d > 1e-9).sum())
        pairs[label] = dict(samples=len(d), mean=float(d.mean()),
                         ci95=float(1.96 * d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else None,
                         faster=faster, slower=slower, sign_p=sign_p(faster, slower))
    out = dict(
        study=study,
        notes="goal/timeout/stop_*: robots; stop_robot: stopped by a robot-robot collision, stop_static: by an obstacle; "
              "contact_runs: runs where two centers came closer than 2.0 m; time: 4 robots the last arrival, 6 and 8 "
              "the mean arrival, 50 s for a robot that does not arrive; repairs: Dijkstra re-searches with discs, bids "
              "included; pairs: a minus b of time per seed (pooled over the options where listed), faster/slower: "
              "samples where a is faster/slower, sign test (over seeds that may repeat the same run: distinct_runs)",
        configs=configs, pairs=pairs)
    with open(os.path.join(ROOT, study, "summary.yaml"), "w") as f:
        yaml.safe_dump(out, f, sort_keys=False, allow_unicode=True)
    print(f"{'config':28} {'goal':>8} {'timeout':>7} {'stopR':>5} {'stopW':>5} {'contact':>7} {'time':>6} {'replans':>7} {'distinct':>8}")
    for name, v in configs.items():
        print(f"{name:28} {v['goal']:>4}/{v['robots_total']:<3} {v['timeout']:>7} {v['stop_robot']:>5} {v['stop_static']:>5} "
              f"{v['contact_runs']:>4}/{v['runs']:<2} {v['time']:>6.1f} {v['replans']:>7} {v['distinct_runs']:>8}")
    for k, v in pairs.items():
        print(f"{k}: {v['mean']:+.2f} s, {v['faster']}:{v['slower']}, p = {v['sign_p']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--study", required=True, choices=list(STUDIES))
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--robots", type=int, nargs="+", default=None)
    p.add_argument("--tokens", nargs="+", default=None, choices=TOKENS + RULES)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    q = sub.add_parser("summary")
    q.add_argument("--study", required=True, choices=list(STUDIES))
    o = sub.add_parser("one", help="one run in this process, --video writes it to <study>/seed<S>/<config>/")
    o.add_argument("--study", required=True, choices=list(STUDIES))
    o.add_argument("--config", required=True)
    o.add_argument("--seed", type=int, required=True)
    o.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if args.command == "one":
        print(run_one(args.study, args.config, args.seed, args.video))
        return
    if args.command == "run":
        run(args.study, args.seeds, args.workers, args.robots, args.tokens)
    summary(args.study)


if __name__ == "__main__":
    main()
