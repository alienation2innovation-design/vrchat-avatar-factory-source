"""Draw the Set B arm-length comparison so Gary can judge it from pictures.

Gary's instruction was explicit: *"Return the comparison evidence only,
with no recommendation hidden inside the render generation. Gary chooses
the arm silhouette from pictures."* So this draws MEASURED LANDMARKS onto
matched tiles and stops. It does not rank the columns, it does not colour
one of them green, and it does not print a verdict.

WHY THE LINES CAN BE TRUSTED. `c11_boards._camera` is orthographic with
`ortho_scale = SPAN` on a square tile, aimed at `(0, 0, TARGET_Z)` with
zero pitch. An orthographic projection with no pitch maps world Z to
image row by a constant, so a millimetre height converts to a pixel row
with no perspective term and no camera matrix to invert:

    row(z) = (TARGET_Z + SPAN / 2 - z) * TILE / SPAN

Every column shares one camera, so a line drawn across the whole board is
the same world height in all three tiles. That is the entire reason the
board is comparable, and it is why the camera must never be per-column.

THE NUMBERS COME FROM THE RIG, NOT FROM THE REQUEST. The three variants
were asked for at 431.084 / 495.0 / 572.115 mm, but what is drawn is what
`landmarks.json` measured after the fact. If a variant missed its target
the board shows the miss.
"""
from __future__ import annotations

import argparse
import json
import pathlib

from PIL import Image, ImageDraw, ImageFont

#: Must match `c14_pose_boards.SPAN` / `TARGET_Z` and `c11_boards.TILE`.
#: They are duplicated rather than imported because this runs OUTSIDE
#: Blender and those modules import `bpy` at module scope.
SPAN = 2.10
TARGET_Z = 0.95
TILE = 640

TOP_Z_M = TARGET_Z + SPAN / 2.0
PX_PER_M = TILE / SPAN

HEADER_H = 96
FOOTER_H = 210
ROW_LABEL_W = 0

INK = (232, 232, 232)
DIM = (150, 150, 150)
BG = (18, 18, 20)
HIP_C = (90, 170, 255)
KNEE_C = (255, 170, 60)
TIP_C = (255, 90, 120)


def row_for_mm(z_mm: float) -> float:
    """World height in millimetres -> pixel row inside a tile."""
    return (TOP_Z_M - z_mm / 1000.0) * PX_PER_M


def _font(size: int):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
        except OSError:
            continue
    return ImageFont.load_default()


def _dashed(draw, y, x0, x1, colour, dash=14, gap=10, width=2):
    x = x0
    while x < x1:
        draw.line([(x, y), (min(x + dash, x1), y)], fill=colour, width=width)
        x += dash + gap


def build(tiles, columns, landmarks, static, out_path, title):
    """`tiles` is {(column, pose): Path}; `columns` fixes left-to-right
    order so the board cannot silently reorder between runs."""
    poses = ["arm.tpose", "arm.forward"]
    width = TILE * len(columns)
    height = HEADER_H + TILE * len(poses) + FOOTER_H
    board = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(board)

    f_title = _font(30)
    f_head = _font(24)
    f_body = _font(19)
    f_small = _font(16)

    draw.text((18, 14), title, font=f_title, fill=INK)
    draw.text((18, 56),
              "One orthographic camera, one body, one pose set. Only the "
              "shoulder-to-wrist chain differs.",
              font=f_small, fill=DIM)

    for ci, col in enumerate(columns):
        x0 = ci * TILE
        for pi, pose in enumerate(poses):
            y0 = HEADER_H + pi * TILE
            tile = Image.open(tiles[(col, pose)]).convert("RGBA")
            board.paste(tile, (x0, y0), tile)

    hips = static["Hips"]
    knee = static["LeftLowerLeg"]

    # Body landmarks span the WHOLE board: the body is identical in all
    # three columns, so one line at one height is a fact about all of them.
    for pi, pose in enumerate(poses):
        y0 = HEADER_H + pi * TILE
        for z, colour, label in ((hips, HIP_C, f"hip joint {hips:.0f} mm"),
                                 (knee, KNEE_C, f"knee {knee:.0f} mm")):
            y = y0 + row_for_mm(z)
            _dashed(draw, y, 0, width, colour)
            draw.text((8, y - 21), label, font=f_small, fill=colour)

    # The fingertip is the one landmark that MOVES between columns, so it
    # is drawn per tile and never across the board.
    for ci, col in enumerate(columns):
        x0 = ci * TILE
        rec = landmarks[col]
        for pi, pose in enumerate(poses):
            if pose != "arm.forward":
                continue
            y0 = HEADER_H + pi * TILE
            tip = rec["hang"]["fingertip_z_mm"]
            y = y0 + row_for_mm(tip)
            draw.line([(x0 + 8, y), (x0 + TILE - 8, y)], fill=TIP_C, width=3)
            delta = tip - knee
            side = "above knee" if delta > 0 else "below knee"
            draw.text((x0 + 12, y + 6),
                      f"fingertip {tip:.0f} mm  ({abs(delta):.0f} mm {side})",
                      font=f_body, fill=TIP_C)

    # Column headers sit ON the board, under the title, so a cropped
    # screenshot of one column still says which column it is.
    for ci, col in enumerate(columns):
        rec = landmarks[col]
        x0 = ci * TILE
        draw.text((x0 + 14, HEADER_H - 34), rec["label"], font=f_head,
                  fill=INK)
        draw.line([(x0, HEADER_H), (x0, height - FOOTER_H)],
                  fill=(60, 60, 66), width=1)

    fy = HEADER_H + TILE * len(poses)
    draw.line([(0, fy), (width, fy)], fill=(60, 60, 66), width=1)
    draw.text((18, fy + 10),
              "TOP ROW T-pose    BOTTOM ROW arms down "
              "(`arm.forward`, which on this rig executes as upper-arm "
              "local X -90 degrees: a hang, not a forward reach)",
              font=f_small, fill=DIM)

    cols_txt = [
        ("shoulder to elbow", "upper_mm", "{:.1f} mm"),
        ("elbow to wrist", "lower_mm", "{:.1f} mm"),
        ("total chain", "chain_mm", "{:.3f} mm"),
        ("elbow fraction (bone)", "elbow_fraction", "{:.5f}"),
        ("elbow fraction (surface)", "surface_fraction", "{:.4f}"),
        ("chain / shoulder width", "ratio", "{:.4f}"),
        ("hanging wrist vs hips", "wrist_vs_hips", "{:+.1f} mm"),
        ("fingertip vs knee", "tip_vs_knee", "{:+.1f} mm"),
    ]
    for ri, (label, key, fmt) in enumerate(cols_txt):
        y = fy + 40 + ri * 16
        draw.text((18, y), label, font=f_small, fill=DIM)
        for ci, col in enumerate(columns):
            v = landmarks[col]["stats"][key]
            draw.text((260 + ci * TILE, y), fmt.format(v), font=f_small,
                      fill=INK)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path)
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True,
                    help="JSON describing columns, tiles and measurements")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    spec = json.loads(pathlib.Path(args.spec).read_text(encoding="utf-8"))
    tiles = {(c, p): pathlib.Path(v)
             for c, poses in spec["tiles"].items()
             for p, v in poses.items()}
    out = build(tiles, spec["columns"], spec["landmarks"], spec["static"],
                pathlib.Path(args.out), spec["title"])
    print(f"annotated board written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
