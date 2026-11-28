"""
    Videos made with ffmpeg from the visualizer's mp4 files: two side by side, or 3-4 in a grid
    ffmpeg comes with the when2replan311 env (scripts/common.sh puts it in PATH)
"""

from __future__ import annotations

import shutil
import subprocess
from typing import List

def side_by_side(left: str, right: str, save_path: str) -> None:
    """
    Both videos next to each other, the shorter one holds its last frame
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("No ffmpeg in PATH, the side by side video is not made")
        return
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error", "-i", left, "-i", right,
            "-filter_complex", "[0:v]tpad=stop=-1:stop_mode=clone[a];[1:v]tpad=stop=-1:stop_mode=clone[b];"
            "[a][b]hstack=inputs=2:shortest=0,scale=1400:-2",
            "-t", str(max(video_duration(left), video_duration(right))),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", save_path,
        ],
        check=True,
    )


def video_duration(path: str) -> float:
    ffprobe = shutil.which("ffprobe")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def grid_video(videos: List[str], labels: List[str], save_path: str) -> None:
    """
    The variants next to each other (2, 3) or in a 2 x 2 grid (4) with their names, the shorter videos hold their
    last frame
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or len(videos) not in (2, 3, 4):
        return
    inputs = []
    for video in videos:
        inputs += ["-i", video]
    parts = []
    for i, label in enumerate(labels):
        parts.append(
            f"[{i}:v]tpad=stop=-1:stop_mode=clone,scale=700:-2,"
            f"drawtext=text='{label}':x=(w-tw)/2:y=h-40:fontsize=28:fontcolor=black:box=1:boxcolor=white@0.8[v{i}]"
        )
    durations = [float(subprocess.run(
        [shutil.which("ffprobe"), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", v],
        capture_output=True, text=True, check=True).stdout) for v in videos]
    if len(videos) == 4:
        filter_graph = ";".join(parts) + ";[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0"
    else:
        stack = "".join(f"[v{i}]" for i in range(len(videos)))
        filter_graph = ";".join(parts) + f";{stack}hstack=inputs={len(videos)}"
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", *inputs, "-filter_complex", filter_graph, "-t", str(max(durations)),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", save_path],
        check=True,
    )

