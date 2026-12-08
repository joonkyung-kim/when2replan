"""
    The frame of a token_replan video at the last arrival: the moment the last robot that reaches its goal arrives.
    Drawn by the same Replay of ma_replan/pygame_visualizer.py as the video (frame i = i * 0.1 s, with the time stamp),
    and saved as a PNG, not cut from the mp4 (no compression). Every point where a robot ran its global planner
    (is_replan of its frames) is marked on top: a dot in the robot's color. Their number (all robots, the first plan at
    the start not counted) is written next to the time stamp.

    python3 -m experiments.explanation.final_frame <out_dir> [<out_dir> ...] [--seed 8] [--save_dir DIR] [--grid]
    <out_dir> is the --out_dir of token_replan with one variant: <out_dir>/{results,replay}/<variant>_seed<S>_*
    -> <save_dir or out_dir>/<variant>_seed<S>_final.png and .svg (the SVG: the same frame drawn as vectors, element by
       element as Replay.draw, in the same 1400 x 1400 px coordinates)
    --grid (4 out_dirs): also <save_dir>/grid_seed<S>_final.png, the four in a 2 x 2 grid in the given order, with
       "(a) <method>" ... "(d) <method>" under them and "Time | Replans" centered over them (larger than the stamp),
       and grid_seed<S>_final.svg with the same layout; with --cols 4 the four in one row (grid_seed<S>_final_row.png/.svg)
"""

from __future__ import annotations

import argparse
import glob
import html
import os
import pickle

import yaml

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402

from ma_replan import pygame_visualizer as pv  # noqa: E402


def last_arrival(results_yaml: str):
    """
    (time of the last robot that reaches its goal [s], outcomes of all robots)
    """
    with open(results_yaml) as f:
        res = yaml.safe_load(f)
    arrivals = [float(r["time"]) for r in res if r["outcome"] == "goal"]
    return (max(arrivals) if arrivals else None), [(int(r["robot"]), r["outcome"], float(r["time"])) for r in res]


REPLAN_R = 0.3  # m, the replan dot
STAMP_GAP = 40  # px, around the bar between the time stamp and the replan count


def replan_points(frames, i: int):
    """
    [(robot id, (x, y))] of the frames 0..i where a robot replanned: robot 0 is the frame, the others are in
    frame["other_robots"]
    """
    out = []
    for f in frames[:i + 1]:
        robots = [dict(f, robot_id=0)] + list(f.get("other_robots", []))
        out += [(r.get("robot_id", k), r["robot_state"].pos) for k, r in enumerate(robots) if r["is_replan"]]
    return out


def mark_replans(surface, points) -> None:
    for r, (x, y) in points:
        color = pv.GREEN if r == 0 else pv.OTHER_ROBOT_COLORS[r][0]
        c = (pv.rhu(x * pv.SCALE + pv.CENTER[0]), pv.rhu(y * pv.SCALE + pv.CENTER[1]))
        pygame.draw.circle(surface, color, c, REPLAN_R * pv.SCALE)


def _c(c) -> str:
    return f"rgb({c[0]},{c[1]},{c[2]})"


def _xy(p) -> tuple:
    return p[0] * pv.SCALE + pv.CENTER[0], p[1] * pv.SCALE + pv.CENTER[1]


def _dot(out, p, r_m: float, color) -> None:
    x, y = _xy(p)
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r_m * pv.SCALE:.2f}" fill="{_c(color)}"/>')


def _ring(out, p, r_px: float, width: float, color) -> None:
    """
    pygame.draw.circle(radius r, width w): the ring from r - w to r
    """
    x, y = _xy(p)
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r_px - width / 2:.2f}" fill="none" stroke="{_c(color)}" '
               f'stroke-width="{width:g}"/>')


def _poly(pts) -> str:
    return " ".join(f"{_xy(q)[0]:.1f},{_xy(q)[1]:.1f}" for q in pts)


def _svg_robot(out, state, color) -> None:
    """
    pv.draw_robot: the ring and two wheels; pv.draw_replan_marker is the same ring in AMBER
    """
    import numpy as np

    R, yaw = pv.ROBOT_RADIUS, state.yaw
    _ring(out, state.pos, R * pv.SCALE, pv.LINE_WIDTH, color)
    wl, ww = R * 0.4, R * 0.2
    h, n = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    for side in (1, -1):
        c = np.asarray(state.pos) + side * (R - ww / 2.0) * n
        q = [c + wl * h + side * ww * n, c + wl * h - side * ww * n, c - wl * h - side * ww * n,
             c - wl * h + side * ww * n]
        out.append(f'<polygon points="{_poly(q)}" fill="{_c(color)}"/>')


def _svg_trajectory(out, traj, replans, color, replan_color) -> None:
    """
    pv.draw_trajectory, the points of a parked robot (repeated) drawn once
    """
    if len(traj) <= 2:
        return
    last = None
    for p, rep in zip(traj, replans):
        key = (round(float(p[0]), 4), round(float(p[1]), 4), rep)
        if key == last:
            continue
        last = key
        _dot(out, p, 0.2 if rep else 0.1, replan_color if rep else color)


def _svg_paths(out, ref, local, best, ref_color, local_color, best_color) -> None:
    """
    pv.draw_paths: the reference path dots, the local path candidates and the best one
    """
    if ref is not None:
        for p in ref:
            _dot(out, p, 0.05, ref_color)
    if local is not None:
        for path, color, w in [(q, local_color, 0.03) for q in local] + [(local[best], best_color, 0.05)]:
            out.append(f'<polyline points="{_poly(path)}" fill="none" stroke="{_c(color)}" '
                       f'stroke-width="{round(w * pv.SCALE)}"/>')


def svg_frame(frames, i: int, polygons, points) -> list:
    """
    Replay.draw of frame i (after frames 0..i) as SVG elements, then the replan dots of mark_replans
    """
    from navigation_stack_py.common import MotionModel

    d = frames[i]
    out = []
    for p in d["scan"]:  # the inflation of the scan
        _dot(out, p, pv.ROBOT_RADIUS, pv.LIGHTGREY)
    for poly in polygons:  # the inflation of the map: the edges swept by the robot radius
        out.append(f'<polygon points="{_poly(poly)}" fill="{_c(pv.LIGHTGREY)}" stroke="{_c(pv.LIGHTGREY)}" '
                   f'stroke-width="{2 * pv.ROBOT_RADIUS * pv.SCALE:g}" stroke-linejoin="round"/>')
    goals = [(d["goal"], pv.GREEN)] + [(o["goal"], pv.OTHER_ROBOT_COLORS[o.get("robot_id", j)][0])
                                       for j, o in enumerate(d.get("other_robots", []))]
    for g, color in goals:
        _ring(out, g, pv.GOAL_RADIUS / 2.0 * pv.SCALE, 2, color)
    for poly in sorted(polygons, key=lambda q: abs(pv.signed_area(q)), reverse=True):  # render_static_map
        if pv.signed_area(poly) <= 0:
            out.append(f'<polygon points="{_poly(poly)}" fill="{_c(pv.BLACK)}"/>')
        else:  # a hole: cut out, its boundary kept
            out.append(f'<polygon points="{_poly(poly)}" fill="white" stroke="{_c(pv.BLACK)}" '
                       f'stroke-width="{max(2, round(0.1 * pv.SCALE))}"/>')
    seen = frames[:i + 1]
    _svg_trajectory(out, [f["robot_state"].pos for f in seen], [bool(f["is_replan"]) for f in seen], pv.LIGHTBLUE,
                    pv.GREEN)
    _svg_robot(out, d["robot_state"], pv.RED if d.get("is_collision", False) else pv.GREEN)
    if d["is_replan"]:
        _ring(out, d["robot_state"].pos, pv.ROBOT_RADIUS * pv.SCALE, pv.LINE_WIDTH, pv.AMBER)
    for ob in d["obstacles"]:
        _dot(out, ob.pos, ob.size[0], pv.BLUE if ob.motion_model == MotionModel.POINT_MASS_MODEL else pv.ORANGE)
    for j, o in enumerate(d.get("other_robots", [])):
        color, local_color, best_color = pv.OTHER_ROBOT_COLORS[o.get("robot_id", j)]
        _svg_trajectory(out, [f["other_robots"][j]["robot_state"].pos for f in seen],
                        [bool(f["other_robots"][j]["is_replan"]) for f in seen], color, color)
        _svg_paths(out, o["global_path"], o["local_path_list"], o["local_path_best_index"], color, local_color,
                   best_color)
        _svg_robot(out, o["robot_state"], pv.RED if o.get("is_collision", False) else color)
        if o["is_replan"]:
            _ring(out, o["robot_state"].pos, pv.ROBOT_RADIUS * pv.SCALE, pv.LINE_WIDTH, pv.AMBER)
    for p in d["scan"]:
        _dot(out, p, 0.2, pv.OLIVE)
    _svg_paths(out, d["global_path"], d["local_path_list"], d["local_path_best_index"], pv.GREEN, pv.LIGHTGREEN,
               pv.DARKGREEN)
    for r, p in points:
        _dot(out, p, REPLAN_R, pv.GREEN if r == 0 else pv.OTHER_ROBOT_COLORS[r][0])
    return out


SVG_FONT = "Liberation Sans, Arial, Helvetica, sans-serif"


def svg_text(x, y, s, size, anchor="start", baseline="auto") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{SVG_FONT}" font-size="{size:g}" font-weight="bold" '
            f'text-anchor="{anchor}" dominant-baseline="{baseline}" fill="black">{html.escape(s, quote=False)}</text>')


def save_svg(path: str, w: float, h: float, body: list) -> None:
    with open(path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:g}" height="{h:g}" viewBox="0 0 {w:g} {h:g}">\n'
                f'<rect width="100%" height="100%" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")


def render(data_pkl: str, map_pkl: str, t: float, png: str):
    with open(data_pkl, "rb") as f:
        frames = pickle.load(f)
    with open(map_pkl, "rb") as f:
        polygons = pickle.load(f)
    i = min(int(round(t / pv.CONTROL_TIME_INTERVAL)), len(frames) - 1)
    pygame.init()
    window = pygame.display.set_mode((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT))
    canvas = pygame.Surface((pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT))
    replay = pv.Replay(frames, polygons)
    for k in range(i + 1):  # in order: Replay accumulates the trajectories
        replay.draw(canvas, k)
    points = replan_points(frames, i)
    mark_replans(canvas, points)
    from PIL import Image

    clean = Image.frombytes("RGB", canvas.get_size(), pygame.image.tostring(canvas, "RGB"))  # for the grid
    window.blit(canvas, (0, 0))
    font = pygame.font.Font(None, pv.FONT_SIZE)  # the time stamp of the video
    x = pv.FONT_LOCATION[0]
    parts = ("Time: " + str(round(i * pv.CONTROL_TIME_INTERVAL, 1)) + " s", "|", f"Replans: {len(points)}")
    body = svg_frame(frames, i, polygons, points)
    elems = list(body)
    from PIL import ImageFont

    pil = ImageFont.truetype(FONT, 100)
    for part in parts:
        text = font.render(part, True, (0, 0, 0))
        window.blit(text, (x, pv.FONT_LOCATION[1]))
        # the SVG stamp: as wide as pygame's (its default font is narrower), on pygame's baseline
        elems.append(svg_text(x, pv.FONT_LOCATION[1] + font.get_ascent(), part,
                              round(100 * text.get_width() / max(1.0, pil.getlength(part)), 1)))
        x += text.get_width() + STAMP_GAP
    pygame.image.save(window, png)
    save_svg(png[:-4] + ".svg", pv.WINDOW_WIDTH, pv.WINDOW_HEIGHT, elems)
    pygame.quit()
    return i, points, clean, parts, body


# the method names of the captions
NAMES = dict(time="Time-based", rl="RL", rr="Round-robin", merit="Merit", stuck="Stuck-based",
             distance="Distance-based", random="Random")
# px: the header (time | replans) over each panel, the caption under it, the white margin kept around the drawing
GRID_GAP, GRID_PAD, HEAD_H, CAPTION_H, TEXT_SIZE, MAP_MARGIN, HEAD_GAP = 120, 20, 130, 140, 100, 20, 45
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"  # Arial-like, narrower than DejaVu
if not os.path.exists(FONT):
    FONT = os.path.join(os.path.dirname(__import__("matplotlib").__file__), "mpl-data", "fonts", "ttf",
                        "DejaVuSans-Bold.ttf")


def crop_rows(ims):
    """
    (top, bottom) px: the white rows over and under the drawing cut to the drawn rows of all the images, MAP_MARGIN kept
    """
    from PIL import Image

    boxes = [Image.eval(im, lambda v: 255 - v).getbbox() for im in ims]
    return (max(0, min(b[1] for b in boxes) - MAP_MARGIN),
            min(ims[0].size[1], max(b[3] for b in boxes) + MAP_MARGIN))


def compose(ims, heads, captions, cols: int, top: int, bottom: int, svg=None, bodies=None):
    """
    The panels (stamp-less frames) cut to rows top..bottom in a grid of `cols` columns, row by row: the header parts
    centered over each, the caption under it. With svg (a list), the same layout is appended to it as SVG elements
    (bodies: the SVG elements of each panel).
    """
    from PIL import Image, ImageDraw, ImageFont

    w, h = ims[0].size[0], bottom - top
    rows = -(-len(ims) // cols)
    cell_h = HEAD_H + h + CAPTION_H
    canvas = Image.new("RGB", (cols * w + (cols - 1) * GRID_GAP + 2 * GRID_PAD,
                               rows * cell_h + (rows - 1) * GRID_GAP + 2 * GRID_PAD), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(FONT, TEXT_SIZE)
    asc, desc = font.getmetrics()
    mid = (asc - desc) / 2  # baseline below the middle of the text (PIL's anchor "m"), for the SVG
    for k, (im, parts, caption) in enumerate(zip(ims, heads, captions)):
        x = GRID_PAD + (k % cols) * (w + GRID_GAP)
        y = GRID_PAD + (k // cols) * (cell_h + GRID_GAP)
        canvas.paste(im.crop((0, top, w, bottom)), (x, y + HEAD_H))
        if svg is not None:
            svg.append(f'<clipPath id="panel{k}"><rect x="0" y="{top}" width="{w}" height="{h}"/></clipPath>')
            svg.append(f'<g transform="translate({x},{y + HEAD_H - top})" clip-path="url(#panel{k})">')
            svg += bodies[k]
            svg.append("</g>")
        widths = [font.getlength(p) for p in parts]
        tx = x + (w - sum(widths) - HEAD_GAP * (len(parts) - 1)) / 2
        for part, pw in zip(parts, widths):
            draw.text((tx, y + HEAD_H / 2), part, fill="black", font=font, anchor="lm")
            if svg is not None:
                svg.append(svg_text(tx, y + HEAD_H / 2 + mid, part, TEXT_SIZE))
            tx += pw + HEAD_GAP
        draw.text((x + w / 2, y + HEAD_H + h + CAPTION_H / 2), caption, fill="black", font=font, anchor="mm")
        if svg is not None:
            svg.append(svg_text(x + w / 2, y + HEAD_H + h + CAPTION_H / 2 + mid, caption, TEXT_SIZE, anchor="middle"))
    return canvas


def captions_of(variants):
    return [f"({'abcdefgh'[k]}) {NAMES.get(v.split('_')[0], v)}" for k, v in enumerate(variants)]


def grid(panels, variants, out: str, cols: int = 2) -> None:
    """
    panels: (stamp-less frame, header parts, SVG elements) of render, in a grid of `cols` columns row by row: the
    header centered over each, the caption "(a) <method>" under it
    """
    ims = [p[0] for p in panels]
    top, bottom = crop_rows(ims)
    svg = []
    canvas = compose(ims, [p[1] for p in panels], captions_of(variants), cols, top, bottom, svg, [p[2] for p in panels])
    canvas.save(out)
    save_svg(out[:-4] + ".svg", canvas.size[0], canvas.size[1], svg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dirs", nargs="+")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--save_dir", default=None)
    parser.add_argument("--grid", action="store_true", help="also the four PNGs in a 2 x 2 grid (4 out_dirs)")
    parser.add_argument("--cols", type=int, default=2, help="columns of the --grid: 4 for one row (grid_seed<S>_final_row)")
    args = parser.parse_args()
    made = []
    for d in args.out_dirs:
        for res in sorted(glob.glob(os.path.join(d, "results", f"*_seed{args.seed}.yaml"))):
            variant = os.path.basename(res)[:-len(f"_seed{args.seed}.yaml")]
            t, outcomes = last_arrival(res)
            if t is None:
                print(f"{variant}: no robot reached its goal")
                continue
            stem = f"{variant}_seed{args.seed}"
            png = os.path.join(args.save_dir or d, f"{stem}_final.png")
            os.makedirs(os.path.dirname(png), exist_ok=True)
            i, points, clean, parts, body = render(os.path.join(d, "replay", f"{stem}_data.pkl"), os.path.join(d, "replay", f"{stem}_map.pkl"),
                       t, png)
            print(f"{variant}: last arrival {t:.1f} s (frame {i}) -> {png}")
            print("   " + ", ".join(f"r{r} {o} {tt:.1f}" for r, o, tt in outcomes))
            counts = [sum(1 for q, _ in points if q == r) for r in range(len(outcomes))]
            print(f"   replan points per robot {counts}, total {sum(counts)}")
            made.append(((clean, parts, body), variant))
    if args.grid:
        if len(made) != 4:
            raise SystemExit(f"--grid needs 4 images, got {len(made)}")
        suffix = "_row" if args.cols == len(made) else ("" if args.cols == 2 else f"_cols{args.cols}")
        out = os.path.join(args.save_dir or args.out_dirs[0], f"grid_seed{args.seed}_final{suffix}.png")
        grid([p for p, _ in made], [v for _, v in made], out, args.cols)
        print(f"grid -> {out}")


if __name__ == "__main__":
    main()
