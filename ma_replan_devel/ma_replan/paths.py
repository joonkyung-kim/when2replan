"""
    Paths of ma_replan_devel

    - DEVEL_DIR: this folder. Configs (config/...) and outputs (outputs/...) are relative to it.
    - REPO_DIR: the when2replan repo. navigation_stack_py, maps/ and trained_model/ stay there, and the scenario
      YAMLs give their known_static_map relative to it (navigation_stack_py's ParameterHandler resolves it).
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

DEVEL_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = DEVEL_DIR.parent
OUTPUT_DIR = DEVEL_DIR / "outputs"

# configs used by the experiments, relative to DEVEL_DIR
MULTI_ROBOT_CONFIG = "config/run/multi_robot.yaml"
SINGLE_ROBOT_CONFIG = "config/run/single_robot.yaml"
RL_CONFIG = "config/rl_params/default.yaml"
MULTI_ROBOT_SCENARIOS = [f"config/scenario/sixteen_pillar/multi_robot/robot{i}.yaml" for i in range(8)]
RANDOM_SCENARIO = "config/scenario/sixteen_pillar/random.yaml"  # random start/goal, 10 random moving obstacles
# relative to REPO_DIR
MODEL = "trained_model/DijkstraxDWA/16pillar.zip"
SIXTEEN_PILLAR_MAP = "maps/sixteen_pillar/sixteen_pillar/map.yaml"


def load_yaml(path: str) -> dict:
    """
    A config of ma_replan_devel, relative to DEVEL_DIR (or absolute)
    """
    with open(DEVEL_DIR / path, "r") as f:
        return yaml.safe_load(f)


def output_file(out_dir: str, kind: str, name: str) -> str:
    """
    Path of one output file, sorted by kind (grid, videos, token, results, replay, ...), the folder is created
    """
    os.makedirs(os.path.join(out_dir, kind), exist_ok=True)
    return os.path.join(out_dir, kind, name)
