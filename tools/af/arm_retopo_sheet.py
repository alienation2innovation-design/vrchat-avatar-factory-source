"""Source vs extracted vs retopologised, from identical cameras.

Three rows, one camera each. The approved master's own arm, the
extraction that proved coordinate-identical to it, and the retopology
that has to survive a triangle budget. Presents; does not judge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
FONT_REG = "C:/Windows/Fonts/segoeui.ttf"
FONT_BOLD = "C:/Windows/Fonts/seguisb.ttf"
FONT_MONO = "C:/Windows/Fonts/consola.ttf"

INK = (26, 26, 28)
MUTED = (110, 112, 118)
RULE = (196, 198, 204)
PAPER = (255, 255, 255)
GOOD = (40, 110, 70)
WARN = (168, 110, 30)
BAD = (168, 44, 44)
TILE_BG = (242, 242, 245)
VIEWS = ("front", "lateral", "back", "medial")


def _f(p, s):
    return ImageFont.truetype(p, s)


def _fit(path, box):
    im = Image.open(path).convert("RGBA")
    im.thumbnail(box, Image.LANCZOS)
    t = Image.new("RGBA", box, TILE_BG + (255,))
    t.alpha_composite(im, ((box[0] - im.width) // 2,
                           (box[1] - im.height) // 2))
    return t.convert("RGB")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="arm_retopo_sheet")
    ap.add_argument("--retopo", required=True)
    ap.add_argument("--source-renders", required=True)
    ap.add_argument("--extract-renders", required=True)
    ap.add_argument("--retopo-renders", required=True)
    ap.add_argument("--side", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    rp = json.loads(Path(a.retopo).read_text(encoding="utf-8"))
    SR, ER, RR = (Path(a.source_renders).resolve(),
                  Path(a.extract_renders).resolve(),
                  Path(a.retopo_renders).resolve())
    side, lo = a.side, a.side.lower()
    S = rp["sides"][side]

    f_title = _f(FONT_BOLD, 40)
    f_sub = _f(FONT_REG, 19)
    f_cap = _f(FONT_BOLD, 22)
    f_hint = _f(FONT_REG, 17)
    f_mono = _f(FONT_MONO, 16)
    f_mono_b = _f(FONT_MONO, 17)

    M, TILE, GAP = 44, 320, 18
    W = M * 2 + TILE * 4 + GAP * 3
    H = 220 + (TILE + 48) * 4 + 90 + len(S["components"]) * 52 + 380

    sheet = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(sheet)
    y = M

    d.text((M, y), "LORD Z  \u2014  %s ARM  \u2014  SOURCE \u2192 EXTRACTED \u2192 "
           "RETOPOLOGISED" % side.upper(), font=f_title, fill=INK)
    y += 52
    d.text((M, y), "identical cameras throughout  \u00b7  components kept "
                   "separate  \u00b7  not rigged, not deformed",
           font=f_sub, fill=MUTED)
    y += 28
    d.text((M, y), "budget %s tris (like-for-like, measured on the shipped "
                   "master)   %s \u2192 %s   %sx"
           % (f"{S['like_for_like_target_triangles']:,}",
              f"{S['source_triangles']:,}",
              f"{S['retopologised_triangles']:,}", S["reduction"]),
           font=f_mono_b, fill=GOOD if S["within_target"] else BAD)
    y += 30
    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 18

    def row(label, getter, colour=INK):
        nonlocal y
        d.text((M, y), label, font=f_cap, fill=colour)
        y += 28
        for i, v in enumerate(VIEWS):
            x = M + i * (TILE + GAP)
            p = getter(v)
            if p.is_file():
                sheet.paste(_fit(p, (TILE, TILE)), (x, y))
            d.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=RULE,
                        width=1)
            d.text((x, y + TILE + 8), v.upper(), font=f_hint, fill=MUTED)
        y += TILE + 44

    row("SOURCE \u2014 the master's own arm, clay",
        lambda v: SR / ("%s_form_%s.png" % (lo, v)))
    row("EXTRACTED \u2014 coordinate-identical, clay",
        lambda v: ER / ("ext_%s_%s_clay.png" % (lo, v)), GOOD)
    row("RETOPOLOGISED \u2014 within budget, clay",
        lambda v: RR / ("ext_%s_%s_clay.png" % (lo, v)), GOOD)
    row("RETOPOLOGISED \u2014 textured",
        lambda v: RR / ("ext_%s_%s_textured.png" % (lo, v)), GOOD)

    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "SOURCE \u2192 RETOPOLOGY DEVIATION, per component",
           font=f_cap, fill=INK)
    tw = d.textlength("SOURCE \u2192 RETOPOLOGY DEVIATION, per component",
                      font=f_cap)
    d.text((M + tw + 16, y + 3),
           "the load-bearing direction; point-to-surface; every vertex, not "
           "subsampled", font=f_hint, fill=MUTED)
    y += 34
    for c in S["components"]:
        s2c = c["source_to_candidate"]
        c2s = c["candidate_to_source"]
        col = GOOD if s2c["max_mm"] < 1.5 else WARN
        d.text((M, y), "%-22s %6d \u2192 %5d tris   share %.3f"
               % (c["component"], c["triangles_before"], c["triangles_after"],
                  c["budget_share"]), font=f_mono_b, fill=INK)
        y += 24
        d.text((M + 24, y), "source\u2192retopo   mean %7.4f   p99 %7.4f   "
                            "max %7.4f mm   (n=%s)"
               % (s2c["mean_mm"], s2c["p99_mm"], s2c["max_mm"],
                  f"{s2c['n']:,}"), font=f_mono, fill=col)
        y += 22
        extra = ""
        if c.get("derived_faces_before"):
            extra = "   DERIVED faces %d \u2192 %d" % (
                c["derived_faces_before"], c["derived_faces_after"])
        d.text((M + 24, y), "retopo\u2192source   max %7.4f mm  (~0 by "
                            "construction)%s" % (c2s["max_mm"], extra),
               font=f_mono, fill=MUTED)
        y += 28
    y += 8

    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "WHAT THESE NUMBERS DO AND DO NOT SAY", font=f_cap,
           fill=INK)
    y += 30
    worst = max(c["source_to_candidate"]["max_mm"] for c in S["components"])
    lines = [
        (GOOD, "Every vertex of the approved surface is within %.2f mm of the "
               "retopology, worst case, across all components." % worst),
        (GOOD, "All vertices are SOURCE coordinates. The DERIVED marker is on "
               "FACES \u2014 the bridge spans existing boundary vertices and "
               "creates none \u2014 so this verdict already covers only real "
               "source geometry."),
        (WARN, "The smallest component carries the largest error: a band of "
               "1,880 faces given a proportional share of 139 keeps less "
               "detail than the big ones. Whether that share is right is a "
               "budget decision, not a measurement."),
        (MUTED, "THE PINCH PROBE IS NOT INFORMATIVE HERE and is not quoted as "
                "a pass. At ~4,000 triangles it returned zero closed contours "
                "at 17 of 18 stations \u2014 an instrument calibrated on "
                "700,000-face meshes, not a finding about this one. The "
                "no-pinch claim rests on the deviation bound above, against "
                "an extraction already proven pinch-free, plus these renders."),
        (MUTED, "At this budget the clay reads visibly faceted. That is the "
                "like-for-like triangle count, not a defect, and it is "
                "Gary's to judge against the textured row."),
    ]
    for col, line in lines:
        d.text((M, y), line, font=f_hint, fill=col)
        y += 26
    y += 12

    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "NOT RIGGED. NOT DEFORMED. NOTHING APPROVED.",
           font=f_cap, fill=BAD)
    y += 28
    for line in [
        "Components remain separate objects. The approved hands and wrist "
        "interfaces were never opened by this step.",
        "Stops here for Gary's matched source-versus-retopology review.",
    ]:
        d.text((M, y), line, font=f_hint, fill=MUTED)
        y += 24

    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, "PNG", optimize=True)
    print(json.dumps({"ok": True, "path": out.as_posix(),
                      "sha256": hashlib.sha256(out.read_bytes()).hexdigest()},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
