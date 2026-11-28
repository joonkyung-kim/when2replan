#!/usr/bin/env bash
# Explanation videos -> video/explanation/ (+ stills with --stills)
#
#   scripts/make_explanation_video.sh [--stills]             committed vs shared (committed_vs_shared_explained.mp4)
#   scripts/make_explanation_video.sh red_discs [--stills]   how TimedDijkstra adds the red discs (red_discs_explained.mp4)
#   scripts/make_explanation_video.sh dwa [--stills]         what DWA does (dwa_explained.mp4)
#   scripts/make_explanation_video.sh repair_replay [--tie_break order|distance]
#                                                            the replay, stopping at every replan to show the red discs
#                                                            (repair_replay_merit_shared_seed0[_tiedistance].mp4, needs
#                                                            outputs/token_replan/4robot[_tiedistance]/replay/)
#   scripts/make_explanation_video.sh all [--stills]
#
# The runs are recorded first into video/explanation/cache/ if it is empty (about 1 min, 2 min for dwa's 8 robot runs).
# Needs outputs/token_replan/{4,8}robot/replay/ (scripts/run_token_replan.sh):
#   4robot merit_committed, merit_shared (seed 0); 8robot merit_shared, merit_measured (seed 0, for dwa)
source "$(dirname "$0")/common.sh"
case "${1:-}" in
  red_discs) shift; "$PYTHON" -m experiments.explanation.make_repair_video "$@" ;;
  dwa) shift; "$PYTHON" -m experiments.explanation.make_dwa_video "$@" ;;
  repair_replay) shift; "$PYTHON" -m experiments.explanation.make_repair_replay "$@" ;;
  all) shift
    "$PYTHON" -m experiments.explanation.make_video "$@"
    "$PYTHON" -m experiments.explanation.make_repair_video "$@"
    "$PYTHON" -m experiments.explanation.make_dwa_video "$@" ;;
  *) "$PYTHON" -m experiments.explanation.make_video "$@" ;;
esac
