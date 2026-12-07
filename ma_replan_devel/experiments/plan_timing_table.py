"""
Markdown tables of docs/results/replan_rules.md (section 8): the global planning time of the plan_timing study
(token_replan.PlanTimer, P-cores alone), merit, rr and the five replanning rules with TimedDijkstra (dj) and
ST-A* + judge (sj054), 4/6/8 robots, seeds 0-19.
Per configuration, summed over all robots of an episode and averaged over the seeds: the planning time (replans
and, for merit and rr, the bids), the calls, the RL decisions (model.predict), the first plan of reset, the paired
difference to merit with the sign test, and per plan the mean, 95th percentile and max with the plans over 1 s (the
latency the simulation assumes).

    python -m experiments.plan_timing_table
"""
import os

import numpy as np
import yaml

from experiments.ablation_sweep import ROOT, sign_p

METHODS = ["merit", "rr", "rl", "time", "stuck", "distance", "random"]
NAMES = dict(merit="merit", rr="RR", rl="RL", time="time", stuck="stuck", distance="distance", random="random")
PLANNERS = dict(dj="DWA + TimedDijkstra", sj054="DWA + ST-A* (+ 판정)")
SEEDS = range(20)
DIR = os.path.join(ROOT, "plan_timing")


def load(method: str, cfg: str):
    episodes, plans = [], []
    for s in SEEDS:
        with open(os.path.join(DIR, "runs", method, cfg, f"seed{s}.yaml")) as f:
            run = yaml.safe_load(f)
        tot = {}
        for r in run["robots"]:
            for kind, v in r["plan_timing"].items():
                t = tot.setdefault(kind, [0, 0.0])
                t[0] += v["calls"]
                t[1] += v["wall_ms"] / 1000.0
        episodes.append(tot)
        with open(os.path.join(DIR, "raw", method, cfg, "timing", f"{method}_shared_seed{s}.yaml")) as f:
            for r in yaml.safe_load(f):
                for kind in ("replan", "bid"):
                    plans += [c[1] for c in r.get(kind, [])]
    return episodes, np.array(plans)


def mean(episodes, kind, i):
    return float(np.mean([e.get(kind, [0, 0.0])[i] for e in episodes]))


def plan_time(episodes):
    return np.array([e.get("replan", [0, 0.0])[1] + e.get("bid", [0, 0.0])[1] for e in episodes])


def main() -> None:
    for planner, title in PLANNERS.items():
        print(f"#### {title}\n")
        print("| 로봇 | 방법 | 계획 시간 합 [s] | 로봇당 [s] | replan 계획 | bid 계획 | − merit [s] | RL 판단 [s] "
              "| 계획 1번: 평균 / p95 / 최대 [ms] | 1 s 넘은 계획 |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for n in (4, 6, 8):
            cfg = f"{planner}_speed_n{n}"
            data = {m: load(m, cfg) for m in METHODS}
            base = plan_time(data["merit"][0])
            for m in METHODS:
                ep, plans = data[m]
                total = plan_time(ep)
                diff = "–"
                if m != "merit":
                    d = total - base
                    less, more = int((d < 0).sum()), int((d > 0).sum())
                    p = sign_p(less, more)
                    diff = f"{d.mean():+.2f} ({less}:{more}, " + ("p<0.001" if p < 0.001 else f"p={p:.3f}") + ")"
                bid = (f"{mean(ep, 'bid', 0):.0f}번 {mean(ep, 'bid', 1):.2f} s" if m in ("merit", "rr") else "–")
                decide = f"{mean(ep, 'decide', 1):.2f}" if m == "rl" else "–"
                print(f"| {n} | {NAMES[m]} | {total.mean():.2f} | {total.mean() / n:.2f} "
                      f"| {mean(ep, 'replan', 0):.0f}번 {mean(ep, 'replan', 1):.2f} s | {bid} | {diff} | {decide} "
                      f"| {plans.mean() * 1:.0f} / {np.percentile(plans, 95):.0f} / {plans.max():.0f} "
                      f"| {int((plans > 1000.0).sum())} / {len(plans)} |")
        print()
    reset = [mean(load("merit", f"{p}_speed_n{n}")[0], "reset", 1) / n for p in PLANNERS for n in (4, 6, 8)]
    print(f"reset (first plan) per robot: {min(reset):.3f}-{max(reset):.3f} s")


if __name__ == "__main__":
    main()
