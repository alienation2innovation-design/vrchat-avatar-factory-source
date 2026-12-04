"""Compose the cuff refit board into matched BEFORE/AFTER sheets.

One sheet per (side, treatment): the four views across, BEFORE on the top
row and AFTER on the bottom, so a panel and the panel under it differ by
the cuff geometry alone. Labels are burned in.

    python -m tools.af.refit_board_sheets --dir <board dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BOLD = "C:/Windows/Fonts/arialbd.ttf"
MONO = "C:/Windows/Fonts/consolab.ttf"

VIEWS = ("front", "outer", "back", "three_quarter")
TREATS = ("clay", "textured", "collision")
SIDES = ("left", "right")

BG = (24, 24, 26)
FG = (242, 242, 244)
DIM = (168, 168, 174)
RED = (232, 72, 64)
GREEN = (96, 196, 120)


def _font(p, s):
    try:
        return ImageFont.truetype(p, s)
    except OSError:
        return ImageFont.load_default()


def _flat(p, cell):
    im = Image.open(p).convert("RGBA")
    bg = Image.new("RGBA", im.size, BG + (255,))
    bg.alpha_composite(im)
    return bg.convert("RGB").resize((cell, cell), Image.LANCZOS)


def compose(d: Path, subtitle=None, notes=None):
    rep = json.loads((d / "cuff-refit-board.json").read_text())
    xr = rep["crossings"]
    subtitle = subtitle or ("refit onto B  |  the arm is unchanged; "
                            "the cuff moved")
    notes = notes or {}
    sheets = d / "sheets"
    sheets.mkdir(exist_ok=True)
    cell, pad = 430, 12
    big = _font(BOLD, 60)
    sub = _font(MONO, 20)
    cap = _font(BOLD, 28)
    small = _font(MONO, 18)
    made = []

    for side in SIDES:
        for treat in TREATS:
            need = [d / ("%s__%s_%s__%s.png" % (t, side, v, treat))
                    for t in ("BEFORE", "AFTER") for v in VIEWS]
            if not all(p.exists() for p in need):
                continue
            w = pad + 4 * (cell + pad)
            head = 100
            h = head + 2 * (cap.size + 6 + cell + pad) + 34
            sh = Image.new("RGB", (w, h), BG)
            dr = ImageDraw.Draw(sh)
            dr.text((pad, 12), "%s WRIST" % side.upper(), font=big, fill=FG)
            dr.text((pad, 78), subtitle, font=sub, fill=DIM)
            dr.text((w - pad - 220, 26), treat.upper(), font=cap, fill=DIM)
            y = head
            for tag in ("BEFORE", "AFTER"):
                n = xr[tag][side.capitalize()]
                note = notes.get(tag, {}).get(
                    side, "%d genuine cuff/body crossings" % n)
                col = RED if tag == "BEFORE" else GREEN
                dr.text((pad, y), tag, font=cap, fill=col)
                dr.text((pad + 150, y + 4), note, font=small, fill=col)
                y += cap.size + 6
                for i, v in enumerate(VIEWS):
                    p = d / ("%s__%s_%s__%s.png" % (tag, side, v, treat))
                    x = pad + i * (cell + pad)
                    sh.paste(_flat(p, cell), (x, y))
                    dr.rectangle([x, y, x + cell - 1, y + cell - 1],
                                 outline=(64, 64, 70))
                    dr.text((x + 8, y + cell - 26), v, font=small, fill=DIM)
                y += cell + pad
            if treat == "collision":
                dr.text((pad, h - 26),
                        "red = body face in a genuine triangle crossing "
                        "with the cuff", font=small, fill=RED)
            out = sheets / ("SHEET__%s__%s.png" % (side, treat))
            sh.save(out)
            made.append(out)

    # whole character
    for treat in ("clay", "textured"):
        need = [d / ("%s__character_%s__%s.png" % (t, v, treat))
                for t in ("BEFORE", "AFTER")
                for v in ("front", "three_quarter")]
        if not all(p.exists() for p in need):
            continue
        cw = 560
        w = pad + 4 * (cw + pad)
        head = 100
        h = head + cap.size + 6 + cw + pad + 34
        sh = Image.new("RGB", (w, h), BG)
        dr = ImageDraw.Draw(sh)
        dr.text((pad, 12), "WHOLE CHARACTER", font=big, fill=FG)
        dr.text((pad, 78), subtitle, font=sub, fill=DIM)
        dr.text((w - pad - 220, 26), treat.upper(), font=cap, fill=DIM)
        y = head + cap.size + 6
        i = 0
        for tag in ("BEFORE", "AFTER"):
            for v in ("front", "three_quarter"):
                p = d / ("%s__character_%s__%s.png" % (tag, v, treat))
                x = pad + i * (cw + pad)
                sh.paste(_flat(p, cw), (x, y))
                dr.rectangle([x, y, x + cw - 1, y + cw - 1],
                             outline=(64, 64, 70))
                dr.text((x + 8, y - cap.size - 2), "%s / %s" % (tag, v),
                        font=cap,
                        fill=GREEN if tag == "AFTER" else RED)
                i += 1
        y += cw + pad
        dr.text((pad, h - 26),
                "invariant: exactly TWO arms, TWO hands and TWO cuffs in "
                "every panel", font=small, fill=GREEN)
        out = sheets / ("SHEET__character__%s.png" % treat)
        sh.save(out)
        made.append(out)
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--subtitle")
    ap.add_argument("--notes", help="JSON {tag: {side: note}}")
    a = ap.parse_args()
    made = compose(Path(a.dir).resolve(), a.subtitle,
                   json.loads(a.notes) if a.notes else None)
    print(json.dumps({"sheets": [p.name for p in made],
                      "count": len(made)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
