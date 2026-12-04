"""Compose the ownership evidence into one labelled sheet per side.

Rows are the four panels Gary named, columns the four wrist views, and
the component count, boundary-loop count and face count are printed on
the sheet rather than left in a JSON.

    python -m tools.af.ownership_sheets --dir <board dir> \\
        --ownership <old-cuff-ownership-v2.json> \\
        --previous <old-cuff-ownership.json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BOLD = "C:/Windows/Fonts/arialbd.ttf"
MONO = "C:/Windows/Fonts/consolab.ttf"

VIEWS = ("front", "outer", "back", "three_quarter")
PANELS = ("FOUNDATION B", "OLD MASK", "NEWLY DISCOVERED",
          "PROPOSED COMPLETE MASK")

BG = (22, 22, 24)
FG = (243, 243, 245)
DIM = (165, 165, 172)
RED = (236, 80, 62)
AMBER = (236, 176, 60)
GREEN = (98, 198, 122)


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


def caption(panel, side, own, prev):
    e = own["sides"][side]
    if panel == "FOUNDATION B":
        g = e["garment_in_band"]
        return ("garment-class faces on B, painted red   |   %d faces in "
                "%d component(s)   |   station %.1f - %.1f mm   |   the "
                "frozen cuff spans %.1f - %.1f mm"
                % (g["faces"], g["components"], g["station_mm"]["min"],
                   g["station_mm"]["max"], e["frozen_cuff_span_mm"][0],
                   e["frozen_cuff_span_mm"][1]))
    if panel == "OLD MASK":
        m = prev["sides"][side]["ownership_mask"]
        return ("SUPERSEDED_INCOMPLETE   |   %d faces   |   %d component, "
                "%d boundary loops   |   station %.2f - %.2f mm"
                % (m["faces"], m["components"], m["boundary_loops"],
                   m["station_span_mm"][0], m["station_span_mm"][1]))
    if panel == "NEWLY DISCOVERED":
        n = e["newly_discovered"]
        st = n.get("station_mm") or {}
        return ("%d faces the old mask missed, %d of them garment-class "
                "  |   station %.1f - %.1f mm   |   %.0f mm2"
                % (n["faces"], n["of_those_garment_class"],
                   st.get("min", 0.0), st.get("max", 0.0),
                   n.get("area_mm2", 0.0)))
    p = e["proposed_mask"]
    return ("%d faces   |   %d component, %d boundary loops   |   station "
            "%.2f - %.2f mm   |   %d garment + %d skin inside   |   "
            "%d garment left outside"
            % (p["faces"], p["components"], p["boundary_loops"],
               p["station_span_mm"][0], p["station_span_mm"][1],
               p["garment_faces_inside"], p["skin_and_other_faces_inside"],
               p["garment_faces_left_outside"]))


def compose(d: Path, own, prev):
    sheets = d / "sheets"
    sheets.mkdir(exist_ok=True)
    cell, pad = 400, 12
    big = _font(BOLD, 54)
    cap = _font(BOLD, 26)
    sub = _font(MONO, 18)
    small = _font(MONO, 17)
    made = []
    for side in ("Left", "Right"):
        w = pad + 4 * (cell + pad)
        head = 104
        rowh = cap.size + 4 + sub.size + 8 + cell + pad
        h = head + 4 * rowh + 34
        sh = Image.new("RGB", (w, h), BG)
        dr = ImageDraw.Draw(sh)
        dr.text((pad, 12), "%s WRIST - OWNERSHIP" % side.upper(),
                font=big, fill=FG)
        dr.text((pad, 74),
                "foundation B  %s...   read-only; nothing was written"
                % own["foundation"]["sha256"][:16], font=sub, fill=DIM)
        y = head
        for panel in PANELS:
            col = {"FOUNDATION B": FG, "OLD MASK": AMBER,
                   "NEWLY DISCOVERED": RED,
                   "PROPOSED COMPLETE MASK": GREEN}[panel]
            dr.text((pad, y), panel, font=cap, fill=col)
            y += cap.size + 4
            dr.text((pad, y), caption(panel, side, own, prev),
                    font=sub, fill=DIM)
            y += sub.size + 8
            for i, vn in enumerate(VIEWS):
                p = d / ("%s__%s__%s.png"
                         % (side, panel.replace(" ", "_"), vn))
                x = pad + i * (cell + pad)
                if p.exists():
                    sh.paste(_flat(p, cell), (x, y))
                dr.rectangle([x, y, x + cell - 1, y + cell - 1],
                             outline=(62, 62, 68))
                dr.text((x + 8, y + cell - 24), vn, font=small, fill=DIM)
            y += cell + pad
        dr.text((pad, h - 26),
                "red = the face set named by the row. Station 0 is the "
                "Hand bone head; larger is toward the elbow.",
                font=small, fill=DIM)
        out = sheets / ("OWNERSHIP__%s.png" % side.lower())
        sh.save(out)
        made.append(out)
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ownership", required=True)
    ap.add_argument("--previous", required=True)
    a = ap.parse_args()
    own = json.loads(Path(a.ownership).read_text(encoding="utf-8"))
    prev = json.loads(Path(a.previous).read_text(encoding="utf-8"))
    made = compose(Path(a.dir).resolve(), own, prev)
    print(json.dumps({"sheets": [p.name for p in made]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
