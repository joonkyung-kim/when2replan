"""
Markdown tables of docs/results/replan_rules.md (sections 7 and 9): distance, time, RL, merit and rr replanning with
TimedDijkstra (dj) and ST-A* + judge (sj054), 4/6/8 robots, seeds 0-19 of the replan_rules study (merit and rr from
planner_compare), or of random_t15 / random_t20 (random start/goal set k for seed k, section 9), or of
replan_rules_plain (Dijkstra without the re-search on the fixed swap, section 10, with the paired difference to
TimedDijkstra of replan_rules per method).
Per configuration: arrival, robots stopped by a robot-robot and by a robot-wall collision, contacts (centers < 2.0 m
without a stop), replans per episode, makespan (last arrival, a robot that does not arrive counts as 50 s), the paired
difference to merit with the sign test, and the number of distinct runs among the 20 seeds.

    python -m experiments.method_table [--study random_t15 | replan_rules_plain]
"""
import argparse
import os

import numpy as np
import yaml

from experiments.ablation_sweep import MAX_TIME, ROOT, sign_p, source

METHODS = ["distance", "time", "rl", "merit", "rr"]
NAMES = dict(distance="distance", time="time", rl="RL", merit="merit", rr="RR")
PLANNERS = dict(dj="DWA + TimedDijkstra", sj054="DWA + ST-A* (+ 판정)")
PLAIN = dict(djplain="DWA + Dijkstra (다시 찾기 없음)")
SEEDS = range(20)


def load(study: str, method: str, cfg: str) -> list:
    study, name = source(study, f"{method}/{cfg}")  # a configuration another study already has
    runs = []
    for s in SEEDS:
        with open(os.path.join(ROOT, study, "runs", name, f"seed{s}.yaml")) as f:
            runs.append(yaml.safe_load(f))
    return runs


def makespan(run: dict) -> float:
    return max(r["time"] if r["outcome"] == "goal" else MAX_TIME for r in run["robots"])


def row(n: int, runs: list, base: list) -> dict:
    robot = wall = contact_runs = contacts = 0
    for d in runs:
        pairs = set()
        for c in d["collisions"]:
            if c["collision"]:
                if c["collision"]["cause"] == "robot":
                    robot += 1
                else:
                    wall += 1
            for k in c["robot_contacts"]:
                pairs.add(tuple(sorted((c["robot"], k["robot"]))) + (k["start"],))
        contact_runs += bool(pairs)
        contacts += len(pairs)
    replans = np.mean([sum(r["replans"] for r in d["robots"]) for d in runs])
    ms = np.array([makespan(d) for d in runs])
    out = dict(
        goal=f"{sum(r['outcome'] == 'goal' for d in runs for r in d['robots'])}/{len(runs) * n} "
             f"({sum(all(r['outcome'] == 'goal' for r in d['robots']) for d in runs)})",
        stops=f"{robot} / {wall}", contact=f"{contact_runs}/{contacts}" if contacts else "0",
        replans=f"{replans:.1f} ({replans / n:.1f})", ms=f"{ms.mean():.2f}", diff="–",
        distinct=len({tuple((r["outcome"], round(r["time"], 1)) for r in d["robots"]) for d in runs}))
    if base is not None:
        d = ms - np.array([makespan(b) for b in base])
        fast, slow = int((d < -1e-9).sum()), int((d > 1e-9).sum())
        p = sign_p(fast, slow)
        out["diff"] = f"{d.mean():+.2f} ({fast}:{slow}, " + ("p<0.001" if p < 0.001 else f"p={p:.3f}") + ")"
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", default="replan_rules",
                        choices=("replan_rules", "random_t15", "random_t20", "replan_rules_plain"))
    args = parser.parse_args()
    plain = args.study == "replan_rules_plain"
    for planner, title in (PLAIN if plain else PLANNERS).items():
        print(f"#### {title}\n")
        print("| 로봇 | 방법 | 도달 (전원 도착) | 로봇–로봇 / 벽 멈춤 | 접촉 실행/건 | replan (로봇당) | makespan [s] "
              "| − merit [s] | 다른 실행 |")
        print("|---|---|---|---|---|---|---|---|---|")
        for n in (4, 6, 8):
            cfg = f"{planner}_speed_n{n}"
            data = {m: load(args.study, m, cfg) for m in METHODS}
            for m in METHODS:
                r = row(n, data[m], None if m == "merit" else data["merit"])
                print(f"| {n} | {NAMES[m]} | {r['goal']} | {r['stops']} | {r['contact']} | {r['replans']} | {r['ms']} "
                      f"| {r['diff']} | {r['distinct']} |")
        print()
    if plain:
        print("#### Dijkstra (다시 찾기 없음) − TimedDijkstra, 같은 방법·같은 seed\n")
        print("| 로봇 | 방법 | makespan: Dijkstra / TimedDijkstra [s] | 차이 (Dijkstra가 빠른:느린 seed) | 도달: Dijkstra / TimedDijkstra |")
        print("|---|---|---|---|---|")
        for n in (4, 6, 8):
            for m in METHODS:
                a = load("replan_rules_plain", m, f"djplain_speed_n{n}")
                b = load("replan_rules", m, f"dj_speed_n{n}")
                r = row(n, a, b)
                print(f"| {n} | {NAMES[m]} | {r['ms']} / {np.mean([makespan(d) for d in b]):.2f} | {r['diff']} "
                      f"| {r['goal'].split(' ')[0]} / {row(n, b, None)['goal'].split(' ')[0]} |")
        print()


if __name__ == "__main__":
    main()
