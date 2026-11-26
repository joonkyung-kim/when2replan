#!/usr/bin/env bash
# when2replan's replanning methods on every robot (experiments/multi_robot_baseline.py)
# -> outputs/multi_robot_baseline/<N>robot/<seed>/<method>/{csv,pkl,video}/
#
#   scripts/run_multi_robot_baseline.sh                        # 4 robots, seed 0, all methods (as in the old log/)
#   scripts/run_multi_robot_baseline.sh run.num_robots=8 run.seeds=[0,1] run.method_list=[time_based_replan]
# Arguments are Hydra overrides of config/run/multi_robot.yaml, the later ones win.
source "$(dirname "$0")/common.sh"
"$PYTHON" -m experiments.multi_robot_baseline \
    run.num_robots=4 run.seeds=[0] \
    "run.method_list=[rl_based_replan,time_based_replan,stuck_based_replan,distance_based_replan,random_based_replan,no_replan]" \
    "$@"
