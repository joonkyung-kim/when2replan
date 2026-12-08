"""
    Record one merit_shared run of experiments/token_replan.py (space-time A*) for make_mutual_wait_video.py, with the
    conflict penalty of the bids (shared.CONFLICT_PENALTY) switched during the run: <penalty> before step SWITCH_STEP
    (env, default 130 = 13 s), AFTER (env, default 50) from it on, read from the shared clock at every bid.
    Exports positions, every message, the token cycles, the board's +1 s prediction of every robot at every step,
    the results and the collision records.

    The mutual-wait run (c), from ma_replan_devel, without the ST judge as runs (a) and (b) (recorded before the judge
    became the default; MA_REPLAN_ST_JUDGE=0 reproduces them exactly):
    MA_REPLAN_ST_JUDGE=0 PYTHONPATH=. python3 -m experiments.explanation.record_penalty_switch 0 <out_dir> \
        ../plots/mutual_wait/data/seed6_conflict0to50_at13.json 6 4 tracker

    args: <penalty> <out_dir> <out.json> [seed, default 0] [num_robots, default 4] [timing|-] [conflict horizon|-]
    [speed|-]
"""
import json, os, pickle, sys

sys.path.insert(0, os.getcwd())
import numpy as np
import yaml

import experiments.token_replan as tr
from ma_replan import shared_plans as shared

BOARDS = []
_init = shared.PlanBoard.__init__


def _keep(self, *a, **k):
    _init(self, *a, **k)
    BOARDS.append(self)


def r2(a):
    return np.round(np.asarray(a, dtype=float), 3).tolist()


if __name__ == '__main__':
    penalty, out_dir, out_json = float(sys.argv[1]), sys.argv[2], sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    num_robots = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    timing = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != '-' else None  # ST timing option (speed/measured/tracker), default speed
    horizon = float(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7] != '-' else None
    speed = float(sys.argv[8]) if len(sys.argv) > 8 and sys.argv[8] != '-' else None  # --speed (2.0), default shared.SPEED
    if horizon is not None:
        _fc = shared.first_conflict

        def _limited(*a, **k):
            k['horizon'] = min(k.get('horizon', horizon), horizon)
            return _fc(*a, **k)

        shared.first_conflict = _limited
    SWITCH_STEP, AFTER = int(os.environ.get('SWITCH_STEP', 130)), float(os.environ.get('AFTER', 50))
    from ma_replan import merit_token
    _bid = tr.compute_bid

    def _switched(env, recorder, planner, committed, safe_dist, board=None, robot_id=0, num_robots=0, clock=None,
                  coordinator=None):
        shared.CONFLICT_PENALTY = AFTER if clock is not None and clock[0] >= SWITCH_STEP else penalty
        return _bid(env, recorder, planner, committed, safe_dist, board, robot_id, num_robots, clock, coordinator)

    tr.compute_bid = merit_token.compute_bid = _switched
    shared.CONFLICT_PENALTY = penalty
    shared.PlanBoard.__init__ = _keep
    summary = tr.run_variant('merit_shared', seed, out_dir, num_robots, False, speed=speed, timing=timing, planner='spacetime')
    assert len(BOARDS) == 1
    board = BOARDS[0]
    dt = board.dt
    P = pickle.load(open(f'{out_dir}/spacetime/merit_shared_seed{seed}_plans.pkl', 'rb'))
    res = yaml.safe_load(open(f'{out_dir}/results/merit_shared_seed{seed}.yaml'))
    col = yaml.safe_load(open(f'{out_dir}/collisions/merit_shared_seed{seed}.yaml'))
    pos = [np.asarray(p, dtype=float)[:, :2] for p in P['positions']]
    n = len(pos)
    steps = max(len(p) for p in pos)
    shared.POSITIONS = 'exact'
    ahead = []
    for r in range(n):
        A = []
        done = board.done_step.get(r, np.inf)
        for k in range(steps):
            if k >= len(pos[r]) or board.visible(r, k) is None or done < k:
                A.append(None)
                continue
            A.append(r2(board.predict(r, pos[r][k], k, np.array([k * dt + 1.0]))[0]))
        ahead.append(A)
    msgs = {r: [dict(post=int(ps), start=int(ss), x=r2(path[:, 0]), y=r2(path[:, 1]),
                     t=r2(times if times is not None else cum / shared.SPEED), timed=times is not None)
                for ps, path, cum, times, ss in board.posts[r]] for r in range(n)}
    cycles = {int(rob['robot']): rob['cycles'] for rob in res}
    # min distance between robot centers over the run, unrounded, at every simulator step
    md = np.inf
    pair = None
    for k in range(steps):
        for a in range(n):
            for b in range(a + 1, n):
                d = float(np.linalg.norm(pos[a][min(k, len(pos[a]) - 1)] - pos[b][min(k, len(pos[b]) - 1)]))
                if d < md:
                    md, pair = d, (a, b, k)
    out = dict(penalty=penalty, switch=dict(step=SWITCH_STEP, after=AFTER), timing=timing, horizon=horizon, speed=speed, seed=seed, num_robots=num_robots, dt=dt, steps=steps, positions=[r2(p) for p in pos], goals=r2(P['goals']),
               messages=msgs, cycles=cycles, ahead=ahead,
               results=[dict(robot=int(r['robot']), outcome=r['outcome'], time=float(r['time']), replans=int(r['replans']),
                             travel=float(r['travel']), min_dist=float(r['min_dist'])) for r in res],
               collisions=col, min_center_dist=dict(dist=md, robots=pair[:2], time=pair[2] * dt))
    json.dump(out, open(out_json, 'w'))
    print('ok', penalty, [(r['robot'], r['outcome'], r['time'], r['replans']) for r in out['results']],
          'min center dist %.4f' % md, pair)
