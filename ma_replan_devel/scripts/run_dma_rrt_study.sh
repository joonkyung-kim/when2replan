#!/usr/bin/env bash
# The DMA-RRT reimplementation (dma_rrt/, experiments/dma_rrt_study/), steps 0-11 of docs/dma_rrt_study_notes.md
# -> outputs/dma_rrt_study/<folder>/
#
#   scripts/run_dma_rrt_study.sh demos     # the figures and videos (minutes)
#   scripts/run_dma_rrt_study.sh compare   # the comparisons of the notes (hours with 20 processes)
#   scripts/run_dma_rrt_study.sh demo_team --scene open_10 --asynchronous --video outputs/dma_rrt_study/x.mp4
source "$(dirname "$0")/common.sh"
S=experiments.dma_rrt_study
O=outputs/dma_rrt_study
mkdir -p $O/{1_basic_rrt,2_single_robot,3_team_our_tree,4_team_paper_tree,5_team_paper_strict,6_team_paper_strict_our_rrt,not_paper,time_explained}
run() { echo ">> $*"; "$PYTHON" -m "$@"; }

case "${1:-demos}" in
demos)
    run $S.demo_rrt --save $O/1_basic_rrt/rrt.png
    run $S.visualize_rrt_steps --video $O/1_basic_rrt/rrt_steps.mp4
    run $S.demo_cl_rrt --video $O/2_single_robot/cl_rrt.mp4
    run $S.demo_cl_rrt --paper --video $O/2_single_robot/cl_rrt_paper.mp4
    run $S.demo_execution --video $O/2_single_robot/execution.mp4
    run $S.demo_execution --moving --no_obstacle --video $O/2_single_robot/moving.mp4
    run $S.demo_team --scene hallway_2 --video $O/3_team_our_tree/team_hallway.mp4
    run $S.demo_team --scene open_10 --asynchronous --video $O/3_team_our_tree/team_async_open_10.mp4
    run $S.demo_team --scene four_agents_4 --asynchronous --paper --video $O/4_team_paper_tree/team_paper_four_agents_4.mp4
    run $S.demo_team --scene four_agents_4 --asynchronous --paper --paper_strict --coordination merit --video $O/5_team_paper_strict/team_strict_four_agents_4.mp4
    run $S.demo_team --scene four_agents_4 --asynchronous --paper --paper_strict --our_rrt --coordination merit --video $O/6_team_paper_strict_our_rrt/team_strict_our_rrt_four_agents_4.mp4
    run $S.demo_time --out_dir $O/time_explained
    ;;
compare)
    run $S.compare_cl_rrt
    run $S.compare_execution
    run $S.compare_moving_obstacles
    run $S.compare_team
    run $S.compare_async --clip_each_wheel --paper_strict --coordinations round_robin merit --variants timed_fast_better --scenes hallway_2 four_agents_4 open_10
    ;;
*)
    name="$1"; shift
    run $S.$name "$@"
    ;;
esac
