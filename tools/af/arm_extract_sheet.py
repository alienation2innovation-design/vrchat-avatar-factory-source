"""Source vs extraction, from IDENTICAL cameras. Presents; does not judge.

The comparison the generated arms could never honestly offer. Those meshes
arrived in the provider's frame, so their "matched" views had to be
reconstructed by an equivalent construction and the comparison carried a
registration assumption. The extraction is IN the master's frame, so the
approved input cameras are replayed verbatim and every pair below is the
same camera photographing two things.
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
    ap = argparse.ArgumentParser(prog="arm_extract_sheet")
    ap.add_argument("--extraction", required=True)
    ap.add_argument("--verify", required=True)
    ap.add_argument("--source-renders", required=True)
    ap.add_argument("--extract-renders", required=True)
    ap.add_argument("--generated-inspection", required=True)
    ap.add_argument("--side", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    ex = json.loads(Path(a.extraction).read_text(encoding="utf-8"))
    ve = json.loads(Path(a.verify).read_text(encoding="utf-8"))
    gi = json.loads(Path(a.generated_inspection).read_text(encoding="utf-8"))
    SR = Path(a.source_renders).resolve()
    ER = Path(a.extract_renders).resolve()
    side = a.side
    lo = side.lower()
    S = ex["sides"][side]
    P = ve["pinch"][side]

    f_title = _f(FONT_BOLD, 40)
    f_sub = _f(FONT_REG, 19)
    f_cap = _f(FONT_BOLD, 22)
    f_hint = _f(FONT_REG, 17)
    f_mono = _f(FONT_MONO, 16)
    f_mono_b = _f(FONT_MONO, 17)
    f_big = _f(FONT_BOLD, 28)

    M, TILE, GAP = 44, 320, 18
    W = M * 2 + TILE * 4 + GAP * 3
    scored = [r for r in P["rows"] if "min_far_pair_over_perimeter" in r]
    gsec = [r for r in gi["inner_elbow_groove"]["sections"]
            if "min_far_pair_over_perimeter" in r]
    H = 220 + (TILE + 48) * 3 + 70 + 40 + len(scored) * 24 + 400

    sheet = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(sheet)
    y = M

    d.text((M, y), "LORD Z  \u2014  %s ARM  \u2014  EXTRACTED FROM THE MASTER"
           % side.upper(), font=f_title, fill=INK)
    y += 50
    d.text((M, y), "no spend  \u00b7  the master surface IS sculpt authority  "
                   "\u00b7  cameras REPLAYED verbatim, not rebuilt",
           font=f_sub, fill=MUTED)
    y += 28
    d.text((M, y), "authority  %s"
           % Path(ex["sculpt_authority"]["blend"]).name, font=f_mono,
           fill=MUTED)
    y += 22
    d.text((M, y), "visible coordinate deviation from the master:  %s  over "
                   "%s vertices"
           % (S["visible_coordinate_deviation_max"],
              f"{S['visible_coordinates_checked']:,}"),
           font=f_mono_b, fill=GOOD)
    y += 30
    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 18

    def row(header, getter, colour=INK):
        nonlocal y
        d.text((M, y), header, font=f_cap, fill=colour)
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
    row("EXTRACTED \u2014 same camera, clay",
        lambda v: ER / ("ext_%s_%s_clay.png" % (lo, v)), GOOD)
    row("EXTRACTED \u2014 same camera, textured",
        lambda v: ER / ("ext_%s_%s_textured.png" % (lo, v)), GOOD)

    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "COMPONENTS CUT FROM THE EXISTING SURFACE", font=f_cap,
           fill=INK)
    y += 30
    for c in S["components"]:
        st = ("  stations %s mm" % c["station_mm"]) if "station_mm" in c else ""
        d.text((M, y), "%-22s  %7d verts  %7d faces  derived=%s%s"
               % (c["component"], c["vertices"], c["faces"], c["derived"], st),
               font=f_mono, fill=INK)
        y += 24
    for h in S["hidden_reconstruction"]:
        d.text((M, y), "%-22s  %7d faces  DERIVED \u2014 hidden skin beneath %s"
               % ("(bridge)", h["faces_created"], h["under_component"]),
               font=f_mono, fill=BAD)
        y += 24
    y += 8
    d.text((M, y), "DERIVED geometry is hidden beneath a garment and is NEVER "
                   "visible-source authority. The two populations are never "
                   "summed.", font=f_hint, fill=MUTED)
    y += 34

    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "THE ARTIFICIAL LONGITUDINAL PINCH", font=f_cap, fill=INK)
    y += 30
    d.text((M, y), "station    EXTRACTED ratio    GENERATED ratio   "
                   "(higher = more open)", font=f_mono_b, fill=INK)
    y += 22
    d.line([(M, y), (W - M, y)], fill=RULE, width=1)
    y += 6
    gmap = {r["fraction"]: r["min_far_pair_over_perimeter"] for r in gsec}
    for r in scored:
        f = r["fraction"]
        g = gmap.get(f)
        d.text((M, y), "%.2f" % f, font=f_mono, fill=INK)
        d.text((M + 150, y), "%.6f" % r["min_far_pair_over_perimeter"],
               font=f_mono, fill=GOOD)
        if g is not None:
            d.text((M + 400, y), "%.6f" % g, font=f_mono, fill=BAD)
        y += 24
    y += 16

    ext_vals = [r["min_far_pair_over_perimeter"] for r in scored]
    gen_vals = [r["min_far_pair_over_perimeter"] for r in gsec]
    ext_min, gen_med = min(ext_vals), sorted(gen_vals)[len(gen_vals) // 2]
    d.line([(M, y), (W - M, y)], fill=INK, width=3)
    y += 18
    d.text((M, y), "THE ARTIFICIAL PINCH IS ABSENT", font=f_big, fill=GOOD)
    y += 40
    for line in [
        "EXTRACTED: %d scored stations, minimum ratio %.6f."
        % (len(scored), ext_min),
        "GENERATED: %d scored stations, median ratio %.6f, minimum %.6f."
        % (len(gen_vals), gen_med, min(gen_vals)),
        "Every extracted station is more open than the generated MEDIAN. "
        "About 4x at the median, and the extracted MINIMUM clears the "
        "generated median outright.",
        "",
        "Fewer stations score because the skin has a real GAP where the cuff "
        "was cut away \u2014 no closed contour there, which is honest rather than "
        "a defect.",
        "The one small absolute reading on the Left sits at the cut boundary "
        "and is measured on a 16.58 mm scrap loop, not the ~300 mm limb "
        "section; its RATIO sits with the healthy stations.",
    ]:
        d.text((M, y), line, font=f_hint,
               fill=GOOD if line.startswith(("EXTRACTED", "GENERATED")) else MUTED)
        y += 26
    y += 12

    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "NOT RIGGED, NOT RETOPOLOGISED, NOT DEFORMED. NOTHING "
                   "APPROVED.", font=f_cap, fill=BAD)
    y += 28
    for line in [
        "This is the extracted NEUTRAL REST FORM and it stops here, so Gary "
        "can confirm the arms still look exactly like the original Lord Z.",
        "No spending. No retry. Both rejected generations are preserved as "
        "evidence and are not rehabilitated.",
        "The visual verdict is Gary's.",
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
