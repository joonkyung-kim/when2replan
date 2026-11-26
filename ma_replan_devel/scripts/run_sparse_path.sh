#!/usr/bin/env bash
# when2replan's Dijkstra path as a sparse waypoint graph -> outputs/sparse_path/{figures,videos,replay}/
#   experiments/sparsify_path.py:   points, length, deviation and unsafe edges (figure). Its third case uses the
#                                   4 robot run of scripts/run_multi_robot_baseline.sh, if it is there
#   experiments/sparse_tracking.py: one robot (simulator + DWA) tracking the dense and the sparse path, side by side
#
#   scripts/run_sparse_path.sh
#   scripts/run_sparse_path.sh --method time_based_replan --max_edge 3.0   # passed to sparse_tracking.py
source "$(dirname "$0")/common.sh"
echo ">> sparsify_path"
"$PYTHON" -m experiments.sparsify_path
echo ">> sparse_tracking $*"
"$PYTHON" -m experiments.sparse_tracking "$@"
