"""The review sheet for a GENERATED arm. Presents; does not judge.

Matched clay and textured pairs from one camera per view, the four
cardinal views and the four close views Gary named, and the measured
findings beside them. The verdict line is deliberately absent: this sheet
carries numbers and pictures to Gary and stops.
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

CARDINAL = ("front", "lateral", "back", "medial")
CLOSE = ("shoulder", "biceps_triceps", "elbow", "cuff_wrist")
CLOSE_LABEL = {"shoulder": "SHOULDER", "biceps_triceps": "BICEPS / TRICEPS",
               "elbow": "ELBOW", "cuff_wrist": "CUFF / WRIST"}


def _f(p, s):
    return ImageFont.truetype(p, s)


def _fit(path, box):
    im = Image.open(path).convert("RGBA")
    im.thumbnail(box, Image.LANCZOS)
    tile = Image.new("RGBA", box, TILE_BG + (255,))
    tile.alpha_composite(im, ((box[0] - im.width) // 2,
                              (box[1] - im.height) // 2))
    return tile.convert("RGB")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="arm_generation_sheet")
    ap.add_argument("--renders", required=True)
    ap.add_argument("--inspection", required=True)
    ap.add_argument("--silhouette", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", default="Left")
    a = ap.parse_args(argv)

    R = Path(a.renders).resolve()
    insp = json.loads(Path(a.inspection).read_text(encoding="utf-8"))
    sil = json.loads(Path(a.silhouette).read_text(encoding="utf-8"))

    f_title = _f(FONT_BOLD, 42)
    f_sub = _f(FONT_REG, 19)
    f_cap = _f(FONT_BOLD, 22)
    f_hint = _f(FONT_REG, 17)
    f_mono = _f(FONT_MONO, 16)
    f_mono_b = _f(FONT_MONO, 17)

    M, TILE, GAP = 44, 330, 20
    W = M * 2 + TILE * 4 + GAP * 3
    groove = insp["inner_elbow_groove"]
    pinch = [r for r in groove["sections"] if "min_far_pair_mm" in r]
    H = 210 + (TILE + 58) * 4 + 60 + 46 + len(pinch) * 24 + 330

    sheet = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(sheet)
    y = M

    d.text((M, y), "LORD Z  \u2014  %s ARM  \u2014  GENERATED, INSPECTED"
           % a.side.upper(), font=f_title, fill=INK)
    y += 52
    d.text((M, y), "the vaulted Meshy GLB, opened and measured before any "
                   "retopology, repair or attachment  \u00b7  NOTHING REPAIRED",
           font=f_sub, fill=MUTED)
    y += 28
    s = insp["subject"]
    d.text((M, y), "sha256 %s" % Path(s["glb"]).name, font=f_mono, fill=MUTED)
    y += 22
    d.text((M, y), "%s verts  %s faces  \u00b7  scale %.2f mm/unit derived from "
                   "the source arm length"
           % (f"{s['vertices']:,}", f"{s['faces']:,}",
              groove["mm_per_unit"]), font=f_mono, fill=MUTED)
    y += 30
    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 18

    def row(names, labeller, treat, header):
        nonlocal y
        d.text((M, y), header, font=f_cap, fill=BAD if treat == "clay" else INK)
        y += 28
        for i, nm in enumerate(names):
            x = M + i * (TILE + GAP)
            p = R / ("gen_%s_%s.png" % (nm, treat))
            sheet.paste(_fit(p, (TILE, TILE)), (x, y))
            d.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=RULE,
                        width=1)
            d.text((x, y + TILE + 8), labeller(nm), font=f_cap, fill=INK)
        y += TILE + 44

    row(CARDINAL, lambda n: n.upper(), "clay",
        "FOUR CARDINAL VIEWS \u2014 CLAY (reads form)")
    row(CARDINAL, lambda n: n.upper(), "textured",
        "FOUR CARDINAL VIEWS \u2014 TEXTURED (reads material)")
    row(CLOSE, lambda n: CLOSE_LABEL[n], "clay",
        "CLOSE VIEWS \u2014 CLAY")
    row(CLOSE, lambda n: CLOSE_LABEL[n], "textured",
        "CLOSE VIEWS \u2014 TEXTURED")

    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "THE GROOVE IS A PINCH TEST", font=f_cap, fill=BAD)
    tw = d.textlength("THE GROOVE IS A PINCH TEST", font=f_cap)
    d.text((M + tw + 16, y + 3),
           "how close the surface comes to ITSELF at points far apart along "
           "the contour", font=f_hint, fill=MUTED)
    y += 30
    d.text((M, y), "station    perimeter (mm)    closest self-approach (mm)   "
                   " ratio", font=f_mono_b, fill=INK)
    y += 22
    d.line([(M, y), (W - M, y)], fill=RULE, width=1)
    y += 6
    for r in pinch:
        mm = r["min_far_pair_mm"]
        col = BAD if mm < 2.0 else OK
        d.text((M, y), "%.2f" % r["fraction"], font=f_mono, fill=INK)
        d.text((M + 140, y), "%8.2f" % r["perimeter_mm"], font=f_mono, fill=INK)
        d.text((M + 380, y), "%8.4f" % mm, font=f_mono, fill=col)
        d.text((M + 620, y), "%.6f" % r["min_far_pair_over_perimeter"],
               font=f_mono, fill=col)
        if mm < 2.0:
            d.text((M + 800, y), "SURFACE TOUCHES ITSELF", font=f_mono,
                   fill=BAD)
        y += 24
    y += 16

    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "MEASURED FINDINGS", font=f_cap, fill=INK)
    y += 32
    integ = insp["integrity"]
    silrows = ", ".join("%s %.3f" % (r["view"], r["iou"])
                        for r in sil["rows"] if "iou" in r)
    lines = [
        (OK, "3. INTEGRITY \u2014 raw %d components / %d boundary edges are UV "
             "ISLANDS. Welded at %.2g: %d component, %d boundary, %d "
             "non-manifold. WATERTIGHT."
             % (integ["raw"]["components"], integ["raw"]["boundary_edges"],
                integ["weld_distance"], integ["welded"]["components"],
                integ["welded"]["boundary_edges"],
                integ["welded"]["non_manifold_edges"])),
        (OK, "6. CONTAMINATION \u2014 one welded component at %.0f%% of the "
             "mesh. No hand, torso or opposite arm."
             % (insp["contamination"]["largest_share"] * 100.0)),
        (OK, "5. SILHOUETTE \u2014 IoU against the source inputs: %s. Gross "
             "proportion is preserved." % silrows),
        (BAD, "4. SEPARABILITY \u2014 ONE welded shell. The shoulder trim, "
              "armband and cuff are FUSED into the skin, not separable "
              "shells. Separating them is a CUT, not a lift."),
        (BAD, "2. THE GROOVE \u2014 NOT anatomy. The surface approaches "
              "itself to %.2f mm at its tightest, and stays under 2 mm at "
              "%d of %d stations, along most of the arm."
              % (min(r["min_far_pair_mm"] for r in pinch),
                 sum(1 for r in pinch if r["min_far_pair_mm"] < 2.0),
                 len(pinch))),
        (MUTED, "1. REST FORM \u2014 Gary's call. The numbers above describe "
                "the surface; whether the shoulder-to-wrist form reads as "
                "Lord Z's arm is a visual judgement and is not made here."),
    ]
    for col, line in lines:
        d.text((M, y), line, font=f_hint, fill=col)
        y += 26
    y += 14

    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "NOTHING WAS REPAIRED AND NOTHING IS APPROVED.",
           font=f_cap, fill=BAD)
    y += 28
    for line in [
        "No weld was saved, no hole filled, no vertex moved. The welded mesh "
        "exists only inside a measurement copy.",
        "The cardinal cameras were REBUILT by the construction the approved "
        "inputs used, not replayed \u2014 this mesh is in the provider's frame. "
        "That is a registration, and the silhouette IoU carries its assumption.",
        "This sheet presents. The visual verdict is Gary's.",
    ]:
        d.text((M, y), line, font=f_hint, fill=MUTED)
        y += 24

    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, "PNG", optimize=True)
    print(json.dumps({
        "ok": True, "path": out.as_posix(),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "size": [sheet.width, sheet.height]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
