#!/usr/bin/env python3
"""Generate printable calibration charts as exact-scale PDFs.

    uv run tools/print_charts.py                 # all charts into print/
    uv run tools/print_charts.py --only charuco-letter

Charts (see docs/calibration.md for how each is used):

  charuco-letter   ChArUco board on US Letter, for lens calibration with the
                   camera held 0.6-0.75 m from the board (before mounting).
  charuco-tabloid  Same on 11x17, if you have a printer for it.
  charuco-poster   24x36 in board for a print shop (mount on foam board). Big
                   enough to detect from the 60 in mount.
  rail-markers     60 mm ArUco markers, 6 per Letter page, for the rail tops.
                   Used to detect a bumped camera and re-solve the pose.

Every page has a 100 mm scale bar. Print at "Actual size" / 100 %, measure the
bar. A small overall error is harmless; see docs/calibration.md if one direction is stretched.
A <chart>.json next to each PDF records the exact geometry the calibration
code must use.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MM_PER_IN = 25.4
DPI = 600

PAPER_MM = {
    "letter": (215.9, 279.4),
    "tabloid": (279.4, 431.8),
    "poster": (609.6, 914.4),  # 24 x 36 in
}

CHARUCO_DICT = cv2.aruco.DICT_5X5_100
RAIL_DICT = cv2.aruco.DICT_4X4_50  # a different dictionary, so boards and rail markers never collide


@dataclass
class CharucoSpec:
    paper: str
    squares_x: int
    squares_y: int
    square_mm: float
    marker_mm: float
    dictionary: str = "DICT_5X5_100"


CHARUCO = {
    "charuco-letter": CharucoSpec("letter", 7, 9, 25.0, 18.75),
    "charuco-tabloid": CharucoSpec("tabloid", 9, 13, 28.0, 21.0),
    "charuco-poster": CharucoSpec("poster", 8, 13, 65.0, 48.75),
}

RAIL_MARKER_MM = 60.0
RAIL_MARKER_IDS = list(range(12))


def mm2px(mm: float) -> int:
    return int(round(mm / MM_PER_IN * DPI))


def font(size_mm: float) -> ImageFont.ImageFont:
    px = mm2px(size_mm)
    for name in ("DejaVuSans.ttf", "Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            pass
    return ImageFont.load_default()


def blank_page(paper: str) -> Image.Image:
    w, h = PAPER_MM[paper]
    return Image.new("L", (mm2px(w), mm2px(h)), 255)


def draw_scale_bar(page: Image.Image, x_mm: float, y_mm: float, label: str) -> None:
    d = ImageDraw.Draw(page)
    x0, y0, x1 = mm2px(x_mm), mm2px(y_mm), mm2px(x_mm + 100)
    tick = mm2px(2)
    d.rectangle([x0, y0, x1, y0 + mm2px(1.0)], fill=0)
    for i in range(11):
        xi = mm2px(x_mm + 10 * i)
        d.rectangle([xi, y0 - tick, xi + mm2px(0.3), y0], fill=0)
    d.text((x0, y0 + mm2px(2)), f"100 mm scale bar. {label}", fill=0, font=font(3))


def charuco(name: str, spec: CharucoSpec, out: Path) -> None:
    pw, ph = PAPER_MM[spec.paper]
    bw, bh = spec.squares_x * spec.square_mm, spec.squares_y * spec.square_mm
    if bw > pw - 20 or bh > ph - 30:
        raise ValueError(f"{name}: board {bw}x{bh} mm does not fit on {spec.paper}")
    dictionary = cv2.aruco.getPredefinedDictionary(CHARUCO_DICT)
    board = cv2.aruco.CharucoBoard(
        (spec.squares_x, spec.squares_y), spec.square_mm, spec.marker_mm, dictionary
    )
    img = board.generateImage((mm2px(bw), mm2px(bh)), marginSize=0, borderBits=1)
    page = blank_page(spec.paper)
    left_mm, top_mm = (pw - bw) / 2, 10.0
    page.paste(Image.fromarray(img), (mm2px(left_mm), mm2px(top_mm)))
    draw_scale_bar(
        page, left_mm, top_mm + bh + 6,
        f"ChArUco {spec.squares_x}x{spec.squares_y}, {spec.square_mm} mm squares, "
        f"{spec.marker_mm} mm markers, {spec.dictionary}. Print at 100%.",
    )
    save(page, out / f"{name}.pdf", {"kind": "charuco", **asdict(spec)})


def rail_markers(out: Path) -> None:
    dictionary = cv2.aruco.getPredefinedDictionary(RAIL_DICT)
    pw, ph = PAPER_MM["letter"]
    cell_w, cell_h = 95.0, 80.0
    cols, rows = 2, 3
    pages = []
    for start in range(0, len(RAIL_MARKER_IDS), cols * rows):
        page = blank_page("letter")
        d = ImageDraw.Draw(page)
        x_off = (pw - cols * cell_w) / 2
        for k, mid in enumerate(RAIL_MARKER_IDS[start:start + cols * rows]):
            cx = x_off + (k % cols) * cell_w
            cy = 12 + (k // cols) * cell_h
            # dashed cut line
            for x in np.arange(cx, cx + cell_w, 4):
                d.line([mm2px(x), mm2px(cy), mm2px(x + 2), mm2px(cy)], fill=128)
                d.line([mm2px(x), mm2px(cy + cell_h), mm2px(x + 2), mm2px(cy + cell_h)], fill=128)
            for y in np.arange(cy, cy + cell_h, 4):
                d.line([mm2px(cx), mm2px(y), mm2px(cx), mm2px(y + 2)], fill=128)
                d.line([mm2px(cx + cell_w), mm2px(y), mm2px(cx + cell_w), mm2px(y + 2)], fill=128)
            m = cv2.aruco.generateImageMarker(dictionary, mid, mm2px(RAIL_MARKER_MM), borderBits=1)
            mx = cx + (cell_w - RAIL_MARKER_MM) / 2
            page.paste(Image.fromarray(m), (mm2px(mx), mm2px(cy + 5)))
            d.text((mm2px(cx + 3), mm2px(cy + 68)), f"rail marker {mid}  (4x4_50, 60 mm)", fill=0, font=font(3.5))
        draw_scale_bar(page, (pw - 100) / 2, ph - 18, "Rail markers. Print at 100%.")
        pages.append(page)
    save(pages, out / "rail-markers.pdf", {
        "kind": "rail_markers", "dictionary": "DICT_4X4_50",
        "marker_mm": RAIL_MARKER_MM, "ids": RAIL_MARKER_IDS,
    })


def save(pages, path: Path, meta: dict) -> None:
    pages = pages if isinstance(pages, list) else [pages]
    pages[0].save(path, "PDF", resolution=DPI, save_all=True, append_images=pages[1:])
    meta = {**meta, "dpi": DPI, "pdf": path.name}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {path}")


def main() -> None:
    names = [*CHARUCO, "rail-markers"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("print"))
    ap.add_argument("--only", choices=names, action="append")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.only or names:
        if name == "rail-markers":
            rail_markers(args.out)
        else:
            charuco(name, CHARUCO[name], args.out)


if __name__ == "__main__":
    main()
