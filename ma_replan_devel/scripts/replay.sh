#!/usr/bin/env bash
# Render a logged run again with when2replan's pygame visualizer (ma_replan/pygame_visualizer.py)
#
#   scripts/replay.sh outputs/token_replan/4robot/replay/merit_shared_seed0_data.pkl outputs/token_replan/4robot/replay/merit_shared_seed0_map.pkl
#   scripts/replay.sh <data.pkl> <map.pkl> --headless --save_path out.mp4
# Without --headless a window opens.
source "$(dirname "$0")/common.sh"
data="$1"; map="$2"; shift 2
"$PYTHON" -m ma_replan.pygame_visualizer main "$data" --map_pkl "$map" "$@"
