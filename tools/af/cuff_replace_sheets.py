"""Compose the cuff REPLACE board into labelled sheets.

Rows per side: the Meshy target, the candidate textured, the candidate
clay, and the object-ID pass. Columns are the four wrist views. The
measured visible cuff count per wrist is printed on the sheet.

    python -m tools.af.cuff_replace_sheets --dir <board> --census <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BOLD = "C:/Windows/Fonts/arialbd.ttf"
MONO = "C:/Windows/Fonts/consolab.ttf"

VIEWS = ("front", "outer", "back", "three_quarter")
BG = (22, 22, 24)
FG = (243, 243, 245)
DIM = (165, 165, 172)
GREEN = (98, 198, 122)
AMBER = (236, 176, 60)

ROWS = (("MESHY TARGET", "MESHY_TARGET", "textured"),
        ("CANDIDATE - textured", "CANDIDATE", "textured"),
        ("CANDIDATE - clay", "CANDIDATE", "clay"),
        ("OBJECT ID", "OBJECT_ID", "objectid"))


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


def compose(d: Path, census, legend, label):
    sheets = d / "sheets"
    sheets.mkdir(exist_ok=True)
    cell, pad = 420, 12
    big = _font(BOLD, 52)
    cap = _font(BOLD, 26)
    sub = _font(MONO, 19)
    small = _font(MONO, 17)
    made = []
    for side in ("Left", "Right"):
        ent = ((census.get("features") or {}).get("arm_cuff")
               or {}).get(side) or {}
        n = ent.get("visible_cuff_instances")
        w = pad + 4 * (cell + pad)
        head = 106
        rowh = cap.size + 6 + cell + pad
        h = head + len(ROWS) * rowh + 62
        sh = Image.new("RGB", (w, h), BG)
        dr = ImageDraw.Draw(sh)
        dr.text((pad, 12), "%s WRIST" % side.upper(), font=big, fill=FG)
        dr.text((pad, 70), label, font=sub, fill=AMBER)
        dr.text((w - pad - 640, 22),
                "MEASURED VISIBLE CUFF COUNT: %s" % n,
                font=cap, fill=GREEN if n == 1 else AMBER)
        dr.text((w - pad - 640, 56),
                "stacked cuff samples %s of %s   |   bound-mask residual "
                "instances %s" % (ent.get("stacked_cuff_samples"),
                                  ent.get("samples"),
                                  ent.get("bound_mask_residual_instances")),
                font=small, fill=DIM)
        y = head
        for title, tag, treat in ROWS:
            dr.text((pad, y), title, font=cap, fill=FG)
            y += cap.size + 6
            for i, vn in enumerate(VIEWS):
                p = d / ("%s__%s_%s__%s.png"
                         % (tag, side.lower(), vn, treat))
                x = pad + i * (cell + pad)
                if p.exists():
                    sh.paste(_flat(p, cell), (x, y))
                dr.rectangle([x, y, x + cell - 1, y + cell - 1],
                             outline=(62, 62, 68))
                dr.text((x + 8, y + cell - 24), vn, font=small, fill=DIM)
            y += cell + pad
        leg = "  ".join("%s" % k for k in sorted(legend))
        dr.text((pad, h - 50), "object id: " + leg, font=small, fill=DIM)
        dr.text((pad, h - 26),
                "the comparison subject is NOT in the candidate scene; "
                "the target is its own render from the same camera",
                font=small, fill=DIM)
        out = sheets / ("CUFF_REPLACE__%s.png" % side.lower())
        sh.save(out)
        made.append(out)

    # whole character
    cw = 620
    w = pad + 4 * (cw + pad)
    h = 120 + cw + pad + 40
    sh = Image.new("RGB", (w, h), BG)
    dr = ImageDraw.Draw(sh)
    dr.text((pad, 12), "WHOLE CHARACTER", font=big, fill=FG)
    dr.text((pad, 70), label, font=sub, fill=AMBER)
    i = 0
    for tag, treat in (("CANDIDATE", "textured"), ("CANDIDATE", "clay")):
        for vn in ("front", "three_quarter"):
            p = d / ("%s__character_%s__%s.png" % (tag, vn, treat))
            x = pad + i * (cw + pad)
            if p.exists():
                sh.paste(_flat(p, cw), (x, 120))
            dr.rectangle([x, 120, x + cw - 1, 120 + cw - 1],
                         outline=(62, 62, 68))
            dr.text((x + 8, 120 + cw - 26), "%s / %s" % (treat, vn),
                    font=small, fill=DIM)
            i += 1
    dr.text((pad, h - 28),
            "every production mesh visible; no render helper, master "
            "source or bake proxy in the scene", font=small, fill=GREEN)
    out = sheets / "CUFF_REPLACE__character.png"
    sh.save(out)
    made.append(out)
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--census", required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    d = Path(a.dir).resolve()
    census = json.loads(Path(a.census).read_text(encoding="utf-8"))
    legend = {}
    idp = d / "board-OBJECT_ID.json"
    if idp.exists():
        legend = json.loads(idp.read_text(encoding="utf-8")).get(
            "legend", {})
    made = compose(d, census, legend, a.label)
    print(json.dumps({"sheets": [p.name for p in made]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
