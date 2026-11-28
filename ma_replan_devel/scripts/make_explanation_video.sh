#!/usr/bin/env bash
# The explanation video of merit_committed vs merit_shared (4 robots, seed 0)
# -> video/explanation/committed_vs_shared_explained.mp4 (+ stills/ with --stills)
#
#   scripts/make_explanation_video.sh            # records first if video/explanation/cache/ is empty (~1 min)
#   scripts/make_explanation_video.sh --stills   # also one png per scene
# Needs outputs/token_replan/4robot/replay/merit_{committed,shared}_seed0_*.pkl:
#   scripts/run_token_replan.sh --robots 4 --seed 0 --variants rr_committed rr_shared merit_shared   (and merit_committed)
source "$(dirname "$0")/common.sh"
"$PYTHON" -m experiments.explanation.make_video "$@"
