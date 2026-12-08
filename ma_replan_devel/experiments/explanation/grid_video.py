"""
    The grid of final_frame.py as a video: the runs of several token_replan out_dirs played side by side in sync (frame
    k = k * 0.1 s in every panel), in the layout of `final_frame --grid --cols N`. Each panel is drawn by the Replay of
    ma_replan/pygame_visualizer.py with the replan dots of final_frame on top, and the header "Time | Replans" counts
    up. A panel stops at its last arrival (the frame of final_frame) and stays there until the longest run ends, so
    the last frame is the grid figure.

    python3 -m experiments.explanation.grid_video <out_dir> [<out_dir> ...] [--seed 8] [--cols 4] [--width 3840]
        [--hold 3] [--speed 2] --save_path grid_seed8_row.mp4
    --speed 2: played twice as fast (every frame kept, 20 fps instead of 10), the last frame still held --hold s
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
import subprocess

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402
from PIL import Image  # noqa: E402

from experiments.explanation import final_frame as ff  # noqa: E402
from ma_replan import pygame_visualizer as pv  # noqa: E402


class Run:
    """
    One logged run drawn frame by frame up to its last arrival
    """

    def __init__(self, out_dir: str, seed: int) -> None:
        res = glob.glob(os.path.join(out_dir, "results", f"*_seed{seed}.yaml"))
        if len(res) != 1:
            raise SystemExit(f"{out_dir}: expected one results/*_seed{seed}.yaml, got {res}")
        self.variant = os.path.basename(res[0])[:-len(f"_seed{seed}.yaml")]
        t, _ = ff.last_arrival(res[0])
        if t is None:
            raise SystemExit(f"{self.variant}: no robot reached its goal")
        stem = os.path.join(out_dir, "replay", f"{self.variant}_seed{seed}")
        with open(stem + "_data.pkl", "rb") as f:
            self.frames = pickle.load(f)
        with open(stem + "_map.pkl", "rb") as f:
            self.polygons = pickle.load(f)
        self.end = min(int(round(t / pv.CONTROL_TIME_INTERVAL)), len(self.frames) - 1)
        self.reset()

    def reset(self) -> None:
        self.replay = pv.Replay(self.frames, self.polygons)
        self.canvas = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT))
        self.points, self.i, self.image = [], -1, None

    def step(self, k: int):
        """
        (stamp-less image, header parts) at video frame k: frame min(k, end), the frames before drawn first
        """
        while self.i < min(k, self.end):
            self.i += 1
            self.replay.draw(self.canvas, self.i)
            self.points += ff.replan_points(self.frames[self.i:self.i + 1], 0)
            ff.mark_replans(self.canvas, self.points)
            self.image = Image.frombytes("RGB", self.canvas.get_size(), pygame.image.tostring(self.canvas, "RGB"))
        parts = ("Time: " + str(round(self.i * pv.CONTROL_TIME_INTERVAL, 1)) + " s", "|", f"Replans: {len(self.points)}")
        return self.image, parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dirs", nargs="+")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--cols", type=int, default=None, help="columns (default: all in one row)")
    parser.add_argument("--width", type=int, default=3840, help="width of the video [px], the grid is scaled to it")
    parser.add_argument("--hold", type=float, default=3.0, help="the last frame held this long [s]")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed: the frame rate times this")
    parser.add_argument("--save_path", required=True)
    args = parser.parse_args()
    pygame.init()
    pygame.display.set_mode((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT))
    runs = [Run(d, args.seed) for d in args.out_dirs]
    cols = args.cols or len(runs)
    captions = ff.captions_of([r.variant for r in runs])
    n = max(r.end for r in runs) + 1
    # the rows kept: those of the grid figure (the drawn rows of the last frames)
    top, bottom = ff.crop_rows([r.step(n)[0] for r in runs])
    for r in runs:
        r.reset()
    fps = round(args.speed / pv.CONTROL_TIME_INTERVAL)
    first = ff.compose(*zip(*[r.step(0) for r in runs]), captions, cols, top, bottom)
    w, h = first.size
    out_h = round(h * args.width / w / 2) * 2
    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
         "-i", "-", "-vf", f"scale={args.width}:{out_h}:flags=lanczos", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "18", "-movflags", "+faststart", args.save_path], stdin=subprocess.PIPE)
    frame = first
    for k in range(n):
        if k:
            frame = ff.compose(*zip(*[r.step(k) for r in runs]), captions, cols, top, bottom)
        enc.stdin.write(frame.tobytes())
        if k % 100 == 0:
            print(f"frame {k}/{n}", flush=True)
    for _ in range(round(args.hold * fps)):
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {args.save_path}")
    pygame.quit()
    print(f"{args.save_path}: {args.width}x{out_h}, {fps} fps, {n / fps:.1f} s + {args.hold:g} s held, "
          + ", ".join(f"{r.variant} ends {r.end * pv.CONTROL_TIME_INTERVAL:.1f} s" for r in runs))


if __name__ == "__main__":
    main()
