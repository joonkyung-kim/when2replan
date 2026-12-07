"""
    2x2 grid of the space-time A* figures, with little text:
    (a) step 2d: blocked cells of every bin, stacked;  (b) step 3: move or wait;
    (c) step 5: robot A's route over time;             (d) step 5: robot A's path in space and time.
    A line over the grid says what a bin is.
    The panels leave out their headers, notes and legends; one legend under the grid serves all four.
    The PNG is the SVG rasterized (librsvg), so both look the same.

    python3 -m experiments.explanation.make_st_astar_grid
    python3 -m experiments.explanation.make_st_astar_grid --words
    -> ../plots/st_astar/st_astar_grid.svg, .png: robot A / B as Ⓐ / Ⓑ
       ../plots/st_astar/st_astar_grid_words.svg, .png (--words): written "robot A" / "robot B"
       and each also *_framed.svg, .png: a frame around every panel
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
from typing import Tuple

import numpy as np
from PIL import Image, ImageFont

from experiments.explanation import make_planner_videos as mv
from experiments.explanation import make_spacetime_astar_svgs as st
from experiments.explanation.make_timed_dijkstra_svgs import (
    AMBER, DISC_RED, FONT, GREEN, INK, PURPLE, rgb)

GAP, PAD, CAPTION, CAPTION_SIZE, LEGEND_SIZE, LEGEND_ROW, CROP_PAD = 80, 60, 150, 48, 46, 74, 14
CAPTION_GAP = 10  # px between a caption's two lines; the first is bold
LEGEND_PAD = 28  # px inside the legend's frame
FRAME_PAD = 16  # px between a panel and its frame (framed version)
NOTE = ("Time is split into 1-second bins",  # over the grid, one line each, centered
        "(e.g., bin 0 = 0–1 s, bin 1 = 1–2 s, bin 2 = 2–3 s, …)")
NOTE_SIZE, NOTE_GAP = 48, 16  # px, the font and the space between the lines
AXIS_TEXT, LABEL_TEXT = 2.4, 2.2  # axis numbers / labels in the figures, relative to the single figures
SPILL = 200  # px around a figure searched for content
OUT = os.path.join(st.OUT_DIR, "st_astar_grid")
NOTE_FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
NOTE_PAD = (40, 22)  # px around the note's text, x and y
LEGEND_FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"  # what librsvg uses for Helvetica


@contextlib.contextmanager
def without_text_blocks():
    """
    the builders with header() and legend() (and so legend3()) drawing nothing, and larger axis text and row-figure labels
    """
    saved = st.header, st.legend, st.AXIS_TEXT, st.LABEL_TEXT, st.COMPACT
    st.header = st.legend = lambda *a, **k: None
    st.AXIS_TEXT, st.LABEL_TEXT, st.COMPACT = AXIS_TEXT, LABEL_TEXT, True
    try:
        yield
    finally:
        st.header, st.legend, st.AXIS_TEXT, st.LABEL_TEXT, st.COMPACT = saved


def panels(rd):
    w3, w2 = (st.CANVAS_W, st.CANVAS3_H), (st.CANVAS_W, st.CANVAS_H)
    with without_text_blocks():
        return [(("(a) Blocked cells of every bin", "(stacked over time)"), st.build_step2d(rd), w3),
                (("(b) Search", "(from one state: move or wait)"), st.build_step3(rd, rd["waits"][0], notes=False), w3),
                (("(c) Robot A's route over time", "(wait, then cross)"), st.build_step5_row(rd, example=False), w2),
                (("(d) Robot A's path", "(in space and time)"), st.build_step5_3d(rd), w3)]


def raster(doc: str, size) -> np.ndarray:
    mv.W, mv.H = size
    return mv.Raster()(doc)


def content_box(doc: str, size):
    """
    (x, y, w, h) of the drawn content (not white), with CROP_PAD around it
    """
    big = (size[0] + 2 * SPILL, size[1] + 2 * SPILL)  # larger labels may reach past the figure's own canvas
    img = raster(re.sub(r'width="[^"]*" height="[^"]*" viewBox="[^"]*"',
                        f'width="{big[0]}" height="{big[1]}" viewBox="{-SPILL} {-SPILL} {big[0]} {big[1]}"', doc, count=1),
                 big)
    ys, xs = np.nonzero((img < 245).any(axis=2))
    x0, y0 = xs.min() - CROP_PAD - SPILL, ys.min() - CROP_PAD - SPILL
    x1, y1 = xs.max() + 1 + CROP_PAD - SPILL, ys.max() + 1 + CROP_PAD - SPILL
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def text(x, y, s, size, anchor="start", weight="normal", color=INK) -> str:
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{rgb(color)}">{s}</text>')


def note(cx: float, top: float) -> Tuple[str, float]:
    """
    NOTE in white on a dark rounded box centered at cx, the first line bold; returns the SVG and the box's height
    """
    font = ImageFont.truetype(NOTE_FONT, NOTE_SIZE)
    w = max(font.getlength(line) for line in NOTE) + 2 * NOTE_PAD[0]
    h = len(NOTE) * NOTE_SIZE + (len(NOTE) - 1) * NOTE_GAP + 2 * NOTE_PAD[1]
    out = (f'<rect x="{cx - w / 2:.1f}" y="{top:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{NOTE_SIZE / 2:.1f}" '
           f'fill="{rgb(INK)}"/>')
    for k, line in enumerate(NOTE):
        base = top + NOTE_PAD[1] + k * (NOTE_SIZE + NOTE_GAP) + NOTE_SIZE * 0.78  # cap-height centered in its line
        out += text(cx, base, line, NOTE_SIZE, "middle", "bold" if k == 0 else "normal", (255, 255, 255))
    return out, h


def legend_item(x, y, kind, color, label):
    """
    one legend entry at (x, y = text baseline); returns the SVG and the x after it
    """
    k = LEGEND_SIZE / 28  # the marks were drawn for 28 px text
    c, mid = rgb(color), y - LEGEND_SIZE * 0.35
    if kind == "slab":
        mark = (f'<rect x="{x}" y="{mid - 12 * k:.1f}" width="{24 * k:.1f}" height="{24 * k:.1f}" '
                f'fill="{rgb(DISC_RED, 0.18)}" stroke="{rgb(DISC_RED, 0.5)}"/>')
    elif kind == "line":
        mark = f'<line x1="{x}" y1="{mid:.1f}" x2="{x + 30 * k:.1f}" y2="{mid:.1f}" stroke="{c}" stroke-width="{5 * k:.1f}"/>'
    elif kind == "move":
        mark = (f'<line x1="{x}" y1="{mid:.1f}" x2="{x + 22 * k:.1f}" y2="{mid:.1f}" stroke="{c}" '
                f'stroke-width="{4 * k:.1f}"/><circle cx="{x + 24 * k:.1f}" cy="{mid:.1f}" r="{6 * k:.1f}" fill="{c}"/>')
    elif kind == "xmove":
        a, b, e = x + 16 * k, x + 30 * k, 7 * k
        mark = (f'<line x1="{x}" y1="{mid:.1f}" x2="{x + 14 * k:.1f}" y2="{mid:.1f}" stroke="{c}" '
                f'stroke-width="{4 * k:.1f}" stroke-dasharray="5 3"/><path d="M{a:.1f},{mid - e:.1f}L{b:.1f},'
                f'{mid + e:.1f}M{a:.1f},{mid + e:.1f}L{b:.1f},{mid - e:.1f}" stroke="{c}" stroke-width="{4 * k:.1f}"/>')
    elif kind == "robot":
        mark = (f'<circle cx="{x + 14 * k:.1f}" cy="{mid:.1f}" r="{11 * k:.1f}" fill="none" stroke="{c}" '
                f'stroke-width="{5 * k:.1f}"/>')
    else:
        raise ValueError(kind)
    w = ImageFont.truetype(LEGEND_FONT, LEGEND_SIZE).getlength(label.replace("Ⓐ", "OO").replace("Ⓑ", "OO"))
    return mark + text(x + 42 * k, y, label, LEGEND_SIZE), x + 42 * k + w + 56 * k


LEGEND = [[("robot", GREEN, "robot A"), ("robot", PURPLE, "robot B"), ("slab", DISC_RED, "blocked by robot B in a 1 s bin"),
           ("line", PURPLE, "robot B over time (predicted)")],
          [("line", GREEN, "robot A's plan"), ("line", AMBER, "robot A waits"), ("move", GREEN, "movable cell"),
           ("xmove", DISC_RED, "non-movable cell")]]


# the symbol version: robot A / B written as a circled letter in the robot's color
SYMBOL_TEXT = {"(c) Robot A's route over time": "(c) Route of Ⓐ over time", "(d) Robot A's path": "(d) Path of Ⓐ",
               "A arrives, 12.72 s": "Ⓐ arrives, 12.72 s", "A starts, 0 s": "Ⓐ starts, 0 s", "A waits": "Ⓐ waits",
               "A at 3.75 s": "Ⓐ at 3.75 s", "B crosses at 4.22 s": "Ⓑ crosses at 4.22 s",
               "position along robot A's straight route, x [m]": "position along Ⓐ's straight route, x [m]",
               "robot A": "robot A (Ⓐ)", "robot B": "robot B (Ⓑ)", "blocked by robot B in a 1 s bin": "blocked by Ⓑ in a 1 s bin",
               "robot B over time (predicted)": "Ⓑ over time (predicted)", "robot A's plan": "plan of Ⓐ",
               "robot A waits": "Ⓐ waits"}


def symbol_label(label: str) -> str:
    return SYMBOL_TEXT.get(label, label)


def symbol_svg(doc: str) -> str:
    """
    the texts of SYMBOL_TEXT replaced (build() colors the symbols afterwards)
    """
    return re.sub(r">([^<>]+)</text>", lambda mo: f">{symbol_label(mo.group(1))}</text>", doc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--words", action="store_true", help='write "robot A" / "robot B" instead of Ⓐ / Ⓑ')
    args = parser.parse_args()
    for framed in (False, True):
        build(not args.words, framed)


def build(symbols: bool, framed: bool = False) -> None:
    """
    symbols: robot A / B as Ⓐ / Ⓑ (-> st_astar_grid.*), else written out (-> st_astar_grid_words.*);
    framed: a frame around every panel (-> *_framed.*)
    """
    fp = FRAME_PAD if framed else 0
    rd = st.space_time()[-1]
    label = symbol_label if symbols else (lambda x: x)
    items = []
    for caption, s, size in panels(rd):
        doc = s.document(size)
        items.append((tuple(label(c) for c in caption), symbol_svg(doc) if symbols else doc, content_box(doc, size)))
    cell_w = max(b[2] for _, _, b in items)
    row_h = [max(items[2 * r][2][3], items[2 * r + 1][2][3]) for r in range(2)]
    width = 2 * cell_w + GAP + 2 * PAD
    body, y = [], PAD
    svg, h = note(width / 2, y)
    body.append(svg)
    y += h + 50 + fp
    for r in range(2):
        for c in range(2):
            caption, doc, (bx, by, bw, bh) = items[2 * r + c]
            x = PAD + c * (cell_w + GAP)
            px, py = x + (cell_w - bw) / 2, y + (row_h[r] - bh) / 2
            if framed:  # the same frame for every panel: the cell, FRAME_PAD around it
                body.append(f'<rect x="{x - fp:.1f}" y="{y - fp:.1f}" width="{cell_w + 2 * fp:.1f}" '
                            f'height="{row_h[r] + 2 * fp:.1f}" rx="16" fill="white" stroke="{rgb(INK, 0.45)}" '
                            f'stroke-width="2.5"/>')
            inner = re.sub(r'^<svg [^>]*>', f'<svg x="{px:.1f}" y="{py:.1f}" width="{bw}" height="{bh}" '
                                            f'viewBox="{bx} {by} {bw} {bh}">', doc.strip())
            body.append(inner)
            for k, line in enumerate(caption):
                base = y + row_h[r] + fp + 20 + CAPTION_SIZE * 0.9 + k * (CAPTION_SIZE + CAPTION_GAP)
                body.append(text(x + cell_w / 2, base, line, CAPTION_SIZE, "middle", "bold" if k == 0 else "normal"))
        y += row_h[r] + fp + CAPTION + (GAP + fp if r == 0 else 30)
    # shared legend, each row centered, in a rounded frame as wide as the longest row
    rows = []
    for row in LEGEND:
        parts, x = [], 0.0
        for it in row:
            svg, x = legend_item(x, 0, *it[:2], label(it[2]))
            parts.append(svg)
        rows.append(("".join(parts), x - 56 * LEGEND_SIZE / 28))
    frame_w = max(w for _, w in rows) + 2 * LEGEND_PAD
    frame_h = len(rows) * LEGEND_ROW - (LEGEND_ROW - LEGEND_SIZE) + 2 * LEGEND_PAD
    body.append(f'<rect x="{(width - frame_w) / 2:.1f}" y="{y:.1f}" width="{frame_w:.1f}" height="{frame_h:.1f}" '
                f'rx="16" fill="white" stroke="{rgb(INK, 0.45)}" stroke-width="2.5"/>')
    y += LEGEND_PAD
    for parts, w in rows:
        body.append(f'<g transform="translate({(width - w) / 2:.1f},{y + LEGEND_SIZE * 0.92:.1f})">{parts}</g>')
        y += LEGEND_ROW
    y += LEGEND_PAD - (LEGEND_ROW - LEGEND_SIZE)
    height = int(y + PAD)
    doc = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">\n<rect width="100%" height="100%" fill="white"/>\n'
           + "\n".join(body) + "\n</svg>\n")
    if symbols:  # every Ⓐ / Ⓑ in its robot's color
        for ch, color in (("Ⓐ", GREEN), ("Ⓑ", PURPLE)):  # bold: regular text would fall back to a light face
            doc = doc.replace(ch, f'<tspan fill="{rgb(color)}" font-weight="bold">{ch}</tspan>')
    out = OUT + ("" if symbols else "_words") + ("_framed" if framed else "")
    with open(out + ".svg", "w") as f:
        f.write(doc)
    Image.fromarray(raster(doc, (width, height))).save(out + ".png")
    print(f"Saved {os.path.normpath(out)}.svg/.png ({width}x{height})")


if __name__ == "__main__":
    main()
