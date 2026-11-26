#!/usr/bin/env bash
# DMA-RRT's token decides who replans in when2replan's multi robot run (experiments/token_replan.py)
# -> outputs/token_replan/<N>robot[_speed<S>]/{results,videos,token,grid,replay}/
#
#   scripts/run_token_replan.sh                 # the runs behind outputs/token_replan (takes a while)
#   scripts/run_token_replan.sh --robots 4 --variants time_current merit_shared rr_shared --seed 1
# With arguments, they are passed to experiments/token_replan.py as they are (see --help).
source "$(dirname "$0")/common.sh"
run() { echo ">> token_replan $*"; "$PYTHON" -m experiments.token_replan "$@"; }

if [[ $# -gt 0 ]]; then
    run "$@"
    exit 0
fi

# 4 robots: the token against time based replanning, from the position or the predicted (committed) start
run --robots 4 --seed 0 --variants time_current time_committed merit_current merit_committed
run --robots 4 --seed 0 --variants time_current merit_committed merit_shared
run --robots 4 --seed 0 --variants rr_committed rr_shared merit_shared
# 6 and 8 robots with shared plans
run --robots 6 --seed 0 --variants time_current merit_shared rr_shared
run --robots 6 --seed 2 --variants merit_shared rr_shared
run --robots 8 --seed 0 --variants time_current merit_shared rr_shared
run --robots 8 --seed 0 --variants merit_shared rr_shared merit_measured rr_measured
# the assumed speed along the shared paths: 2.0 m/s instead of 1.6 m/s
run --robots 6 --seed 2 --speed 2.0 --variants merit_shared rr_shared
run --robots 8 --seed 0 --speed 2.0 --variants merit_shared rr_shared
