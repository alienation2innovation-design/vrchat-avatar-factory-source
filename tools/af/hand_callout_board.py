"""Put the sheet's hand callout beside the two 3D hands, honestly.

Gary asked for the canonical concept-sheet hand callout "beside current
SDK hand and f2-tight hand at matched scale/orientation". ORIENTATION can
be matched exactly: the callout is a DORSAL view, so both renders are the
dorsal view from one camera. **SCALE CANNOT BE**, and the repo already
says so in the artefact that owns the callout:

    view_registry.sheet_wrist_hand_callout.cannot_supply.scale --
    "a callout has no scale datum of its own and no shared landmark with
    the turnaround figures; nothing converts a pixel here to a
    millimetre"

So this board matches the two RENDERS to each other in millimetres --
they come from one `handboards` camera and that comparison is exact --
and fits the callout to the same panel height for LAYOUT only. The banner
on the board says which of the two kinds of match each pair has, because
a viewer who assumes the sheet is to scale would read a size difference
that is not evidence of anything.

The crop is not eyeballed. `zyvrax-limb-authority.json` records the panel
bounds measured off the callout strip's own printed frame lines, and this
reads them from the contract rather than restating them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

from PIL import Image, ImageDraw, ImageFont

REPO = pathlib.Path(__file__).resolve().parents[2]
AUTHORITY = REPO / "contracts" / "reference" / "zyvrax-limb-authority.json"

PANEL_W = 640
PANEL_H = 640
HEADER_H = 150
CAPTION_H = 250

BG = (18, 18, 20)
INK = (232, 232, 232)
DIM = (150, 150, 150)
WARN = (255, 170, 60)
OK = (120, 220, 150)


def _font(size: int):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
        except OSError:
            continue
    return ImageFont.load_default()


def callout_spec():
    """The crop and the caveats, read from the contract that owns them."""
    doc = json.loads(AUTHORITY.read_text(encoding="utf-8"))
    entry = doc["view_registry"]["sheet_wrist_hand_callout"]
    return entry["crop"], entry["what_it_does_supply"], entry["cannot_supply"]


def _fit(img, box_w, box_h):
    scale = min(box_w / img.width, box_h / img.height)
    return img.resize((max(1, int(img.width * scale)),
                       max(1, int(img.height * scale))), Image.LANCZOS)


def _wrap(draw, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=font) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def build(sheet_path, renders, out_path, rotate_renders=90):
    """`rotate_renders` turns the two 3D tiles so their digits point the
    same way as the callout's. The callout hangs fingers DOWN; the
    handboards camera frames the hand fingers-LEFT. A comparison of
    knuckle ridges across a 90-degree difference in reading direction is
    a comparison of two different things, so the tiles are turned. This
    is a rigid rotation of the whole tile: no scaling, no reflection, so
    no proportion in either image changes."""
    crop, supplies, cannot = callout_spec()
    sheet = Image.open(sheet_path).convert("RGB")
    panel = sheet.crop((crop["x0"], crop["y0"], crop["x1"], crop["y1"]))

    columns = [
        ("CONCEPT SHEET callout (dorsal)",
         _fit(panel, PANEL_W - 40, PANEL_H - 40),
         "CANONICAL_AUTHORITY. Layout-fitted, NOT to scale."),
        ("CURRENT SDK hand (dorsal)",
         _fit(Image.open(renders["current"]).convert("RGB")
              .rotate(rotate_renders, expand=True),
              PANEL_W - 40, PANEL_H - 40),
         f"c15_solved - the hand Gary wore. Tile turned {rotate_renders} deg."),
        ("f2-tight hand (dorsal)",
         _fit(Image.open(renders["f2"]).convert("RGB")
              .rotate(rotate_renders, expand=True),
              PANEL_W - 40, PANEL_H - 40),
         f"8.4.0-pc-thumb-flesh - authored, never promoted. "
         f"Tile turned {rotate_renders} deg."),
    ]

    width = PANEL_W * len(columns)
    height = HEADER_H + PANEL_H + CAPTION_H
    board = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(board)

    f_title = _font(30)
    f_head = _font(23)
    f_body = _font(17)
    f_small = _font(16)

    draw.text((18, 12), "SET B - HAND: SHEET AUTHORITY vs THE TWO 3D HANDS",
              font=f_title, fill=INK)
    draw.text((18, 52),
              "ORIENTATION IS MATCHED (all three dorsal). SCALE IS NOT, and "
              "only between the sheet and the renders:", font=f_body,
              fill=WARN)
    draw.text((18, 76),
              "  the two RENDERS share one handboards camera, so their "
              "sizes are comparable in millimetres;", font=f_body, fill=OK)
    draw.text((18, 98),
              f"  the SHEET callout is fitted to the panel. Contract: "
              f"\"{cannot['scale']}\"", font=f_small, fill=WARN)

    for ci, (title, img, sub) in enumerate(columns):
        x0 = ci * PANEL_W
        draw.text((x0 + 16, HEADER_H - 30), title, font=f_head, fill=INK)
        board.paste(img, (x0 + (PANEL_W - img.width) // 2,
                          HEADER_H + (PANEL_H - img.height) // 2))
        draw.line([(x0, HEADER_H), (x0, HEADER_H + PANEL_H)],
                  fill=(60, 60, 66), width=1)
        draw.text((x0 + 16, HEADER_H + PANEL_H + 8), sub, font=f_small,
                  fill=DIM)

    cy = HEADER_H + PANEL_H + 40
    draw.line([(0, cy - 6), (width, cy - 6)], fill=(60, 60, 66), width=1)
    draw.text((18, cy), "WHAT THE CALLOUT IS ENTITLED TO SETTLE "
                        "(from the authority contract):",
              font=f_body, fill=INK)
    for i, item in enumerate(supplies):
        for j, line in enumerate(_wrap(draw, f"- {item}", f_small, 900)):
            draw.text((28, cy + 26 + i * 34 + j * 18), line, font=f_small,
                      fill=OK)

    draw.text((960, cy), "WHAT IT CANNOT SETTLE - do not judge these here:",
              font=f_body, fill=INK)
    for i, (key, why) in enumerate(sorted(cannot.items())):
        draw.text((970, cy + 26 + i * 34), f"- {key}", font=f_small,
                  fill=WARN)
        for j, line in enumerate(_wrap(draw, why, _font(13), 880)[:1]):
            draw.text((1090, cy + 27 + i * 34), line, font=_font(13),
                      fill=DIM)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path)
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--current", required=True)
    ap.add_argument("--f2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rotate-renders", type=int, default=90,
                    help="degrees CCW applied to the two render tiles so "
                         "their digits read the same way as the callout's")
    args = ap.parse_args(argv)

    sheet = pathlib.Path(args.sheet)
    digest = hashlib.sha256(sheet.read_bytes()).hexdigest()
    out = build(sheet, {"current": args.current, "f2": args.f2},
                pathlib.Path(args.out), rotate_renders=args.rotate_renders)
    print(f"sheet sha256 {digest[:16]}")
    print(f"hand callout board written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
