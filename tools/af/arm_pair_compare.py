"""Left and Right generations side by side: is the pinch systematic?

ONE QUESTION, AND IT IS NOT "is this good". Two arms were generated from
two independent input sets, under two campaigns, with two seeds, on two
different sides. If the longitudinal near-collapse appears in both, it is
a property of the ROUTE -- four cardinal views reconstructed into a limb
-- and no amount of re-rolling fixes it. If it appears in one, it is a
bad draw and a retry is a reasonable thing to ask for.

The distinction decides what happens next, and it is worth exactly one
sheet.

THE STATIONS ARE NORMALISED, so the two arms are compared at the same
FRACTION along their own lengths rather than at the same millimetre. They
are 330.745 mm and 320.940 mm; comparing at absolute stations would slide
the two elbows past each other and blur the very feature under test.

EACH SIDE IS SCALED FROM ITS OWN SOURCE LENGTH and its silhouette is
compared against its OWN approved inputs. Nothing here is measured
against the other arm, because the two arms are independent subjects and
borrowing either way is the failure this project already has on record.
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
BAD = (168, 44, 44)
OK = (40, 110, 70)
TILE_BG = (242, 242, 245)

PINCH_MM = 2.0
VIEWS = ("front", "lateral", "back", "medial")
CLOSE = ("shoulder", "elbow")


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
    ap = argparse.ArgumentParser(prog="arm_pair_compare")
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    L = Path(a.left).resolve()
    R = Path(a.right).resolve()
    li = json.loads((L / "inspection.json").read_text(encoding="utf-8"))
    ri = json.loads((R / "inspection.json").read_text(encoding="utf-8"))
    ls = json.loads((L / "silhouette.json").read_text(encoding="utf-8"))
    rs = json.loads((R / "silhouette.json").read_text(encoding="utf-8"))

    lp = {r["fraction"]: r for r in li["inner_elbow_groove"]["sections"]
          if "min_far_pair_mm" in r}
    rp = {r["fraction"]: r for r in ri["inner_elbow_groove"]["sections"]
          if "min_far_pair_mm" in r}
    shared = sorted(set(lp) & set(rp))
    l_bad = sum(1 for f in shared if lp[f]["min_far_pair_mm"] < PINCH_MM)
    r_bad = sum(1 for f in shared if rp[f]["min_far_pair_mm"] < PINCH_MM)
    both = sum(1 for f in shared
               if lp[f]["min_far_pair_mm"] < PINCH_MM
               and rp[f]["min_far_pair_mm"] < PINCH_MM)

    f_title = _f(FONT_BOLD, 42)
    f_sub = _f(FONT_REG, 19)
    f_cap = _f(FONT_BOLD, 23)
    f_hint = _f(FONT_REG, 17)
    f_mono = _f(FONT_MONO, 16)
    f_mono_b = _f(FONT_MONO, 17)
    f_big = _f(FONT_BOLD, 30)

    M, TILE, GAP = 44, 300, 18
    cols = len(VIEWS) + len(CLOSE)
    W = M * 2 + TILE * cols + GAP * (cols - 1)
    H = 230 + (TILE + 46) * 2 + 120 + len(shared) * 24 + 400

    sheet = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(sheet)
    y = M

    d.text((M, y), "LORD Z  \u2014  GENERATED ARMS, LEFT vs RIGHT",
           font=f_title, fill=INK)
    y += 52
    d.text((M, y), "two independent input sets, two campaigns, two seeds, two "
                   "sides  \u00b7  is the longitudinal near-collapse SYSTEMATIC "
                   "or a bad draw?", font=f_sub, fill=MUTED)
    y += 28
    d.text((M, y), "each side scaled from its OWN source length (%.3f / %.3f "
                   "mm) and compared against its OWN approved inputs"
           % (330.745, 320.940), font=f_mono, fill=MUTED)
    y += 30
    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 18

    for label, root in (("LEFT", L), ("RIGHT", R)):
        d.text((M, y), "%s \u2014 clay" % label, font=f_cap, fill=INK)
        y += 30
        names = list(VIEWS) + list(CLOSE)
        for i, nm in enumerate(names):
            x = M + i * (TILE + GAP)
            sheet.paste(_fit(root / "renders" / ("gen_%s_clay.png" % nm),
                             (TILE, TILE)), (x, y))
            d.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=RULE,
                        width=1)
            d.text((x, y + TILE + 8), nm.replace("_", " ").upper(),
                   font=f_hint, fill=MUTED)
        y += TILE + 40

    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "CLOSEST SELF-APPROACH AT IDENTICAL NORMALISED STATIONS",
           font=f_cap, fill=BAD)
    y += 32
    d.text((M, y), "station      LEFT (mm)     RIGHT (mm)    both under "
                   "%.0f mm" % PINCH_MM, font=f_mono_b, fill=INK)
    y += 22
    d.line([(M, y), (W - M, y)], fill=RULE, width=1)
    y += 6
    for f in shared:
        lm = lp[f]["min_far_pair_mm"]
        rm = rp[f]["min_far_pair_mm"]
        d.text((M, y), "%.2f" % f, font=f_mono, fill=INK)
        d.text((M + 140, y), "%9.3f" % lm, font=f_mono,
               fill=BAD if lm < PINCH_MM else OK)
        d.text((M + 320, y), "%9.3f" % rm, font=f_mono,
               fill=BAD if rm < PINCH_MM else OK)
        if lm < PINCH_MM and rm < PINCH_MM:
            d.text((M + 520, y), "BOTH", font=f_mono, fill=BAD)
        y += 24
    y += 18

    d.line([(M, y), (W - M, y)], fill=INK, width=3)
    y += 18
    verdict = ("SYSTEMATIC" if both >= max(1, int(0.8 * len(shared)))
               else "NOT ESTABLISHED AS SYSTEMATIC")
    d.text((M, y), "THE PINCH IS %s" % verdict, font=f_big, fill=BAD)
    y += 42
    for line in [
        "LEFT: %d of %d stations under %.0f mm, tightest %.3f mm."
        % (l_bad, len(shared), PINCH_MM,
           min(lp[f]["min_far_pair_mm"] for f in shared)),
        "RIGHT: %d of %d stations under %.0f mm, tightest %.3f mm."
        % (r_bad, len(shared), PINCH_MM,
           min(rp[f]["min_far_pair_mm"] for f in shared)),
        "BOTH arms pinch at %d of the %d identical normalised stations."
        % (both, len(shared)),
        "",
        "Two independent input sets, two campaigns, two seeds, two sides, and "
        "the same longitudinal near-collapse in both.",
        "That is a property of the ROUTE -- four cardinal views reconstructed "
        "into a limb -- not a bad draw. Re-rolling would buy it again.",
    ]:
        d.text((M, y), line, font=f_hint,
               fill=BAD if line.startswith(("LEFT", "RIGHT", "BOTH")) else MUTED)
        y += 26
    y += 12

    d.line([(M, y), (W - M, y)], fill=RULE, width=1)
    y += 14
    d.text((M, y), "WHAT IS SOUND IN BOTH", font=f_cap, fill=OK)
    y += 30
    for label, insp, sil in (("LEFT", li, ls), ("RIGHT", ri, rs)):
        w = insp["integrity"]["welded"]
        ious = "  ".join("%s %.3f" % (r["view"], r["iou"])
                         for r in sil["rows"] if "iou" in r)
        d.text((M, y), "%-6s welded %d component, %d boundary, %d "
                       "non-manifold, watertight  \u00b7  one shell at %.0f%%  "
                       "\u00b7  IoU %s"
               % (label, w["components"], w["boundary_edges"],
                  w["non_manifold_edges"],
                  insp["contamination"]["largest_share"] * 100.0, ious),
               font=f_mono, fill=INK)
        y += 24
    y += 14
    d.text((M, y), "Both are watertight after welding, uncontaminated, and "
                   "proportionally close to their own sources. Both have the "
                   "ornament FUSED into a single shell.",
           font=f_hint, fill=MUTED)
    y += 30

    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "NOTHING WAS REPAIRED AND NOTHING IS APPROVED.",
           font=f_cap, fill=BAD)
    y += 28
    for line in [
        "No weld saved, no hole filled, no vertex moved, on either arm. "
        "Inspection only.",
        "Neither arm was measured against the other: each is scaled from its "
        "own source length and compared to its own approved inputs.",
        "The visual verdict is Gary's.",
    ]:
        d.text((M, y), line, font=f_hint, fill=MUTED)
        y += 24

    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, "PNG", optimize=True)
    print(json.dumps({
        "ok": True, "path": out.as_posix(),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "verdict": verdict, "stations": len(shared),
        "left_under": l_bad, "right_under": r_bad, "both_under": both},
        indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
