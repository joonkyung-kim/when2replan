#!/usr/bin/env bash
# One robot replanning from DWA's predicted (committed) start against its current position
# (experiments/committed_start.py) -> outputs/committed_start/{results.yaml, videos, comparison, replay}/
#
#   scripts/run_committed_start.sh               # 30 seeds x 4 methods x 2 modes, then the videos of the seeds below
#   scripts/run_committed_start.sh --seeds 50 --workers 20
#   scripts/run_committed_start.sh --video time_based_replan 1
# With arguments, they are passed to experiments/committed_start.py as they are (see --help).
source "$(dirname "$0")/common.sh"
run() { echo ">> committed_start $*"; "$PYTHON" -m experiments.committed_start "$@"; }

if [[ $# -gt 0 ]]; then
    run "$@"
    exit 0
fi

run --seeds 30
# seeds whose outcome differed between the two modes in the earlier runs
run --video time_based_replan 1
run --video time_based_replan 23
run --video distance_based_replan 33
