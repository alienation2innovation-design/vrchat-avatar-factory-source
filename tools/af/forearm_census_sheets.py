"""Compose the read-only forearm feature census into the four-panel sheets.

    [ MESHY TEXTURED | MESHY CLAY | STATION-COLOURED FEATURE MAP |
      CROSS-SECTION PROFILE ]

The fourth panel is drawn from the census arrays, not from a render: the
profile is what BOUNDS the features, so it has to be readable beside the
pictures it justifies. Every station printed on the sheet comes from the
census JSON; nothing here measures anything.

    python -m tools.af.forearm_census_sheets --dir <board> --census <json> \\
        --intervals <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BOLD = "C:/Windows/Fonts/arialbd.ttf"
MONO = "C:/Windows/Fonts/consolab.ttf"

BG = (22, 22, 24)
FG = (243, 243, 245)
DIM = (165, 165, 172)
GREEN = (98, 198, 122)
AMBER = (236, 176, 60)

VIEWS = ("front", "outer", "three_quarter")
PANELS = (("MESHY TEXTURED", "MESHY_TEXTURED"),
          ("MESHY CLAY", "MESHY_CLAY"),
          ("STATION-COLOURED FEATURE MAP", "FEATURE_MAP"))

FEAT = (("skin_distal", (0.30, 0.55, 0.95)),
        ("second_distal_shell", (0.25, 0.82, 0.85)),
        ("garment_sleeve_cuff", (0.90, 0.72, 0.25)),
        ("proximal_armband", (0.92, 0.25, 0.20)),
        ("skin_proximal", (0.35, 0.80, 0.40)))


def _font(p, s):
    try:
        return ImageFont.truetype(p, s)
    except OSError:
        return ImageFont.load_default()


def _flat(p, w, h):
    im = Image.open(p).convert("RGBA")
    bg = Image.new("RGBA", im.size, BG + (255,))
    bg.alpha_composite(im)
    return bg.convert("RGB").resize((w, h), Image.LANCZOS)


def _rgb(c):
    return tuple(int(round(x * 255)) for x in c)


def profile_panel(side, ent, ivals, w, h):
    """Radius, relief, crease and garment share against station."""
    im = Image.new("RGB", (w, h), (16, 16, 18))
    dr = ImageDraw.Draw(im)
    lab = _font(BOLD, 20)
    sm = _font(MONO, 14)
    pr = ent["profile"]
    st = pr["station_mm"]
    x0, x1 = 66, w - 18
    smin, smax = 0.0, max(260.0, max(st))

    def px(s):
        return x0 + (s - smin) / (smax - smin) * (x1 - x0)

    tracks = (("median radius mm", pr["median_radius_mm"], (120, 190, 255)),
              ("relief mm over smoothed", pr["stands_proud_mm"],
               (250, 200, 90)),
              ("max crease deg", pr["max_crease_deg"], (255, 120, 110)),
              ("garment share (corroboration only)", pr["garment_share"],
               (170, 170, 178)))
    top = 38
    th = (h - top - 32) // len(tracks)
    for ti, (name, ys, col) in enumerate(tracks):
        y0 = top + ti * th
        y1 = y0 + th - 16
        vals = [v for v in ys if v is not None]
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
        if hi - lo < 1e-9:
            hi = lo + 1.0
        for key, col_f in FEAT:
            iv = ivals.get(key)
            if not iv:
                continue
            dr.rectangle([px(iv[0]), y0, px(iv[1]), y1],
                         fill=tuple(int(c * 0.26 + 16) for c in _rgb(col_f)))
        dr.rectangle([x0, y0, x1, y1], outline=(58, 58, 64))
        pts = []
        for s, v in zip(st, ys):
            if v is None:
                continue
            pts.append((px(s), y1 - (v - lo) / (hi - lo) * (y1 - y0)))
        if len(pts) > 1:
            dr.line(pts, fill=col, width=2)
        if name.startswith("max crease"):
            cy = y1 - (35.0 - lo) / (hi - lo) * (y1 - y0)
            dr.line([(x0, cy), (x1, cy)], fill=(120, 84, 84), width=1)
            dr.text((x1 - 110, cy + 2), "crease floor 35", font=sm,
                    fill=(158, 116, 116))
        dr.text((x0 + 5, y0 + 2), name, font=sm, fill=col)
        dr.text((4, y0 + 2), "%.0f" % hi, font=sm, fill=DIM)
        dr.text((4, y1 - 14), "%.0f" % lo, font=sm, fill=DIM)
    for key, col_f in FEAT:
        iv = ivals.get(key)
        if not iv:
            continue
        for s in iv:
            if smin < s < smax:
                dr.line([(px(s), top), (px(s), h - 32)],
                        fill=_rgb(col_f), width=1)
    for s in range(0, int(smax) + 1, 40):
        dr.text((px(s) - 10, h - 28), "%d" % s, font=sm, fill=DIM)
    dr.text((x0, h - 14), "station mm from the %s Hand bone head; elbow "
            "%.1f" % (side, ent["axis"]["elbow_station_mm"]), font=sm,
            fill=DIM)
    dr.text((8, 10), "CROSS-SECTION PROFILE", font=lab, fill=FG)
    return im


def compose(d: Path, cen, ivals_all, own):
    sheets = d / "sheets"
    sheets.mkdir(exist_ok=True)
    big = _font(BOLD, 46)
    cap = _font(BOLD, 23)
    sub = _font(MONO, 17)
    sm = _font(MONO, 16)
    cell = 430
    made = []
    for side in ("Left", "Right"):
        ent = cen["sides"][side]
        ivals = ivals_all[side]
        w = 22 + 4 * (cell + 14)
        h = 126 + 28 + cell + 24 + 300
        sh = Image.new("RGB", (w, h), BG)
        dr = ImageDraw.Draw(sh)
        dr.text((18, 12), "%s FOREARM - MESHY MASTER FEATURE CENSUS"
                % side.upper(), font=big, fill=FG)
        dr.text((18, 68), "READ-ONLY measurement of the APPROVED MASTER "
                "(GATE-LB-VR1-VISUAL). No geometry was changed. Geometry "
                "is the evidence; material only corroborates.",
                font=sub, fill=AMBER)
        dr.text((18, 94), "master sha256 %s   |   %d components in the "
                "window, largest %d faces, second %d"
                % (cen["master"]["sha256"][:16],
                   ent["forearm_components_in_window"],
                   ent["largest_component_faces"],
                   ent["second_component_faces"]), font=sm, fill=DIM)
        y = 126
        for i, (title, tag) in enumerate(PANELS):
            x = 18 + i * (cell + 14)
            dr.text((x, y), title, font=cap, fill=FG)
            col = Image.new("RGB", (cell, cell), (16, 16, 18))
            ch = cell // 3
            for k, vn in enumerate(VIEWS):
                p = d / ("%s__%s__%s.png" % (tag, side.lower(), vn))
                if p.exists():
                    col.paste(_flat(p, ch, ch),
                              (k * ch, (cell - ch) // 2))
            sh.paste(col, (x, y + 28))
            dr.rectangle([x, y + 28, x + cell - 1, y + 28 + cell - 1],
                         outline=(62, 62, 68))
            dr.text((x + 6, y + 28 + cell - 22), " | ".join(VIEWS),
                    font=sm, fill=DIM)
        x = 18 + 3 * (cell + 14)
        sh.paste(profile_panel(side, ent, ivals, cell, cell + 28), (x, y))
        dr.rectangle([x, y, x + cell - 1, y + 28 + cell - 1],
                     outline=(62, 62, 68))
        ty = y + 28 + cell + 20
        dr.text((18, ty), "FEATURE OWNERSHIP - %s" % side.upper(),
                font=cap, fill=FG)
        ty += 30
        dr.text((38, ty), "%-20s %-17s %-13s %-34s %s"
                % ("feature", "station mm", "component",
                   "boundary evidence", "proposed ownership digest"),
                font=sm, fill=DIM)
        ty += 22
        for key, col_f in FEAT:
            iv = ivals.get(key)
            r = own[side][key]
            dr.rectangle([18, ty + 3, 30, ty + 15], fill=_rgb(col_f))
            dr.text((38, ty), "%-20s %7.2f-%7.2f  %-13s %-34s %s"
                    % (key, iv[0], iv[1], r["component"], r["boundary"],
                       r["digest"]), font=sm,
                    fill=FG if r["digest"] != "NOT PROPOSED" else DIM)
            ty += 22
        for line in own[side]["verdict"]:
            dr.text((18, ty + 6), line, font=sub, fill=GREEN)
            ty += 24
        out = sheets / ("FOREARM_CENSUS__%s.png" % side.lower())
        sh.save(out)
        made.append(out)
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--census", required=True)
    ap.add_argument("--intervals", required=True)
    a = ap.parse_args()
    d = Path(a.dir).resolve()
    cen = json.loads(Path(a.census).read_text(encoding="utf-8"))
    spec = json.loads(Path(a.intervals).read_text(encoding="utf-8"))
    made = compose(d, cen, spec["intervals"], spec["ownership"])
    print(json.dumps({"sheets": [str(p) for p in made]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
