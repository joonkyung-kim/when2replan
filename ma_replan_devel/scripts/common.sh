#!/usr/bin/env bash
# Sourced by the other scripts: the when2replan311 env (python and its ffmpeg), and ma_replan_devel as the working
# directory, so that `python -m experiments.<name>` finds ma_replan/, dma_rrt/ and experiments/.
# Another env: MA_REPLAN_ENV=/path/to/env scripts/<script>.sh
set -euo pipefail
DEVEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${MA_REPLAN_ENV:-$HOME/miniconda3/envs/when2replan311}"
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    echo "No python in $ENV_DIR, set MA_REPLAN_ENV to the when2replan env" >&2
    exit 1
fi
export PATH="$ENV_DIR/bin:$PATH"  # ffmpeg / ffprobe of the env, used by the visualizer and the grid videos
export PYTHONPATH="$DEVEL_DIR${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="$ENV_DIR/bin/python"
cd "$DEVEL_DIR"
