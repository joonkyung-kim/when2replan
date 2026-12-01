#!/usr/bin/env bash
# Explanation videos -> video/explanation/ (+ stills with --stills)
#
#   scripts/make_explanation_video.sh [--stills]             committed vs shared (committed_vs_shared_explained.mp4)
#   scripts/make_explanation_video.sh red_discs [--stills]   how TimedDijkstra adds the red discs (red_discs_explained.mp4)
#   scripts/make_explanation_video.sh dwa [--stills]         what DWA does (dwa_explained.mp4)
#   scripts/make_explanation_video.sh repair_replay [--tie_break order|distance] [--timing speed|tracker]
#                                                            the replay, stopping at every replan to show the red discs
#                                                            (repair_replay_merit_shared_seed0[_tie<rule>][_timing<T>].mp4,
#                                                            needs outputs/token_replan/4robot[_tie<rule>][_timing<T>]/replay/)
#   scripts/make_explanation_video.sh timing [--stills DIR]  what --timing tracker changes: the sender's timetable,
#                                                            the receiver's prediction, the run (timing_tracker_explained.mp4,
#                                                            needs outputs/token_replan/4robot{,_timingtracker}/replay/)
#   scripts/make_explanation_video.sh stuck [--variant V --timing T --robot R]
#                                                            why a robot times out: DWA stuck at a pillar corner
#                                                            (stuck_rr_shared_seed0_timingtracker_robot2.mp4 by default)
#   scripts/make_explanation_video.sh corner_stuck [--stills DIR]
#                                                            robot 3 of 6 robots, --positions visible, tracker, seed 3:
#                                                            stale prediction of robot 5 → path back → DWA stuck at a
#                                                            pillar corner (stuck_merit_shared_seed3_6robot_timingtracker_
#                                                            positionsvisible_robot3.mp4)
#   scripts/make_explanation_video.sh compare [--stills DIR] merit_shared 1.6 m/s vs tracker side by side, with predictions
#                                                            and errors (compare_speed_vs_tracker_merit_shared_seed0.mp4)
#   scripts/make_explanation_video.sh bid [--stills]         how a bid is computed (cost_current, cost_new) and how the
#                                                            bids pass the token (bid_explained.mp4, records
#                                                            cache/merit_shared_seed0_bids.pkl first if missing)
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
  timing) shift; "$PYTHON" -m experiments.explanation.make_timing_video "$@" ;;
  stuck) shift; "$PYTHON" -m experiments.explanation.make_stuck_video "$@" ;;
  corner_stuck) shift; "$PYTHON" -m experiments.explanation.make_corner_stuck_video "$@" ;;
  compare) shift; "$PYTHON" -m experiments.explanation.make_compare_video "$@" ;;
  bid) shift; "$PYTHON" -m experiments.explanation.make_bid_video "$@" ;;
  all) shift
    "$PYTHON" -m experiments.explanation.make_video "$@"
    "$PYTHON" -m experiments.explanation.make_repair_video "$@"
    "$PYTHON" -m experiments.explanation.make_dwa_video "$@" ;;
  *) "$PYTHON" -m experiments.explanation.make_video "$@" ;;
esac
