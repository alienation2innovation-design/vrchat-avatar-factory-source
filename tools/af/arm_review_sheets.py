"""The reading aids: one review sheet per side, one ornament reference.

NEITHER OF THESE IS A GENERATION INPUT, and both say so on the page. The
inputs are the individual `<side>_<variant>_<nn>_<view>.png` files that
`arm_input_compose` wrote and hashed. These composites carry a title,
captions, a measurement table and a footer; the hand campaign spent 30
credits establishing that a labelled composite is not a subject.

THE REVIEW SHEET shows the four inputs in SEND ORDER, front first, with
the corrected section measurements beside them and the skin census that
decides whether the skin-only variant is usable at all.

THE ORNAMENT REFERENCE exists because Gary separated the two questions:
garments are their own components, so the armband and cuff must not be
fused into the anatomy input -- but their placement and appearance still
have to be recorded somewhere, and this is that somewhere. It is a
PLACEMENT reference: it carries the stations at which the ornament sits
along the arm, measured, not eyeballed.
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
ACCENT = (150, 60, 60)
GOOD = (40, 110, 70)

VIEW_CAPTION = {
    "front": ("FRONT", "index 0 - the authoritative front view"),
    "lateral": ("LATERAL", "index 1 - outer arm, deltoid to wrist"),
    "back": ("BACK", "index 2 - triceps mass, posterior contour"),
    "medial": ("MEDIAL", "index 3 - inner arm, torso-facing surface"),
}


def _f(path, size):
    return ImageFont.truetype(path, size)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _fit(path: Path, box):
    im = Image.open(path).convert("RGB")
    im.thumbnail(box, Image.LANCZOS)
    tile = Image.new("RGB", box, (247, 247, 249))
    tile.paste(im, ((box[0] - im.width) // 2, (box[1] - im.height) // 2))
    return tile


def build(side, payload, proof, census, out_path, variant):
    lo = side.lower()
    f_title = _f(FONT_BOLD, 40)
    f_sub = _f(FONT_REG, 19)
    f_cap = _f(FONT_BOLD, 22)
    f_hint = _f(FONT_REG, 17)
    f_mono = _f(FONT_MONO, 16)
    f_mono_b = _f(FONT_MONO, 17)

    M, TILE, GAP = 44, 380, 24
    W = M * 2 + TILE * 4 + GAP * 3
    rows = payload["sides"][side]["ordered_inputs"]

    pf = proof["sides"][side][variant]
    single = [r for r in pf["rows"] if r["single_closed_loop"]]
    table = [r for r in single if round(r["station_mm"]) % 40 == 0][:9]

    H = 200 + TILE + 120 + 90 + len(table) * 28 + 240
    sheet = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(sheet)
    y = M

    d.text((M, y), "LORD Z  \u2014  %s ARM  \u2014  MESHY INPUTS v2 (%s)"
           % (side.upper(), variant.upper()), font=f_title, fill=INK)
    y += 50
    d.text((M, y), "one isolated arm, shoulder cut plane to wrist cut plane  "
                   "\u00b7  no torso, vest, tail or hand  \u00b7  four cardinal "
                   "views, front first  \u00b7  NOT MIRRORED",
           font=f_sub, fill=MUTED)
    y += 28
    d.text((M, y), "orthographic scale %.6f m, identical on every image and "
                   "both sides  \u00b7  background %s  \u00b7  1400 x 1400"
           % (payload["ortho_scale_m"], tuple(rows[0]["background_rgb"])),
           font=f_mono, fill=MUTED)
    y += 24
    d.text((M, y), "arm length %.2f mm (the other arm differs; neither was "
                   "derived from the other)"
           % payload["sides"][side]["arm_length_mm"], font=f_mono, fill=MUTED)
    y += 30
    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 18

    d.text((M, y), "THE FOUR INPUTS, IN SEND ORDER", font=f_cap, fill=ACCENT)
    y += 32
    for i, r in enumerate(rows):
        x = M + i * (TILE + GAP)
        sheet.paste(_fit(REPO_ROOT / r["path"], (TILE, TILE)), (x, y))
        d.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=RULE, width=1)
        cap, hint = VIEW_CAPTION[r["view"]]
        d.text((x, y + TILE + 8), cap, font=f_cap, fill=INK)
        d.text((x, y + TILE + 34), hint, font=f_hint, fill=MUTED)
        d.text((x, y + TILE + 56), "sha256 %s" % r["sha256"][:32],
               font=_f(FONT_MONO, 13), fill=MUTED)
    y += TILE + 96

    d.line([(M, y), (W - M, y)], fill=RULE, width=1)
    y += 16
    d.text((M, y), "CORRECTED SECTION MEASUREMENTS", font=f_cap, fill=ACCENT)
    tw = d.textlength("CORRECTED SECTION MEASUREMENTS", font=f_cap)
    d.text((M + tw + 16, y + 3),
           "re-measured on THIS isolated arm  \u00b7  %d of %d stations cut "
           "exactly ONE closed loop"
           % (pf["stations_with_exactly_one_closed_loop"], pf["stations"]),
           font=f_hint, fill=GOOD)
    y += 32
    d.text((M, y), "the v1 sheet printed `arc_mm` under a column headed "
                   "\u201ccircumference\u201d. It is not one \u2014 it is a "
                   "POSITION along the centreline. Read as a girth it gave the "
                   "deltoid a perimeter/circle ratio of 0.235, which the "
                   "isoperimetric inequality forbids. The label was ours.",
           font=f_hint, fill=ACCENT)
    y += 28
    d.text((M, y), "station (mm)", font=f_mono_b, fill=INK)
    d.text((M + 180, y), "perimeter (mm)", font=f_mono_b, fill=INK)
    d.text((M + 400, y), "eq. radius (mm)", font=f_mono_b, fill=INK)
    d.text((M + 620, y), "closed loops", font=f_mono_b, fill=INK)
    d.text((M + 800, y), "iso-ratio (1.0 = a circle)", font=f_mono_b, fill=INK)
    y += 24
    d.line([(M, y), (W - M, y)], fill=RULE, width=1)
    y += 8
    for r in table:
        L = r["loops"][0]
        d.text((M, y), "%.0f" % r["station_mm"], font=f_mono, fill=INK)
        d.text((M + 180, y), "%.2f" % L["perimeter_mm"], font=f_mono, fill=INK)
        d.text((M + 400, y), "%.3f" % L["eq_radius_mm"], font=f_mono, fill=INK)
        d.text((M + 620, y), "%d" % r["closed_loops"], font=f_mono, fill=GOOD)
        d.text((M + 800, y), "%.3f" % L["isoperimetric_ratio"],
               font=f_mono, fill=INK)
        y += 28
    y += 18

    cen = census["sides"][side]
    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "WHAT THIS VARIANT IS", font=f_cap, fill=ACCENT)
    y += 30
    if variant == "skin":
        lines = [
            "SKIN ONLY, as instructed \u2014 and on this master that is an "
            "UPPER ARM. Measured: the arm carries ZERO skin between roughly "
            "220 mm and 320 mm.",
            "The cuff does not sit on top of skin, it REPLACES it, so removing "
            "the ornament removes the forearm surface rather than uncovering "
            "one.",
            "%d of %d stations have any geometry at all; the wrist cut-plane "
            "marker points at empty space, which is the honest picture and not "
            "a render fault."
            % (pf["stations_with_geometry"], pf["stations"]),
        ]
    else:
        lines = [
            "FULL FORM \u2014 every class in the arm region, ornament included. "
            "This is the ORNAMENT-PLACEMENT and SILHOUETTE reference.",
            "It is shown because the skin-only variant loses the forearm "
            "entirely: this master has no skin under the cuff to fall back on.",
            "Whether an anatomy input may carry the cuff is Gary's decision. "
            "It is not made here.",
        ]
    for line in lines:
        d.text((M, y), line, font=f_hint, fill=MUTED)
        y += 24
    y += 8
    d.text((M, y), "skin is %.1f%% of this arm region; %d of %d 5 mm bands are "
                   "near-total ornament"
           % (cen["skin_fraction"] * 100.0, cen["band_count"], len(cen["bins"])),
           font=f_mono, fill=INK)
    y += 34

    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "THIS SHEET IS NOT A GENERATION INPUT.", font=f_cap,
           fill=ACCENT)
    y += 28
    for line in [
        "The four files above are. Each is hashed individually in payload.json "
        "and sent in the order shown; this composite never is.",
        "Rendered from the appearance authority. Nothing was redrawn, "
        "reinterpreted, stylised, mirrored or invented.",
        "APPROVES NOTHING, REQUESTS NO SPEND. Paid generation still needs "
        "Gary's explicit final approval after these inputs are visually "
        "accepted.",
    ]:
        d.text((M, y), line, font=f_hint, fill=MUTED)
        y += 24

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "PNG", optimize=True)
    return {"side": side, "variant": variant,
            "path": out_path.relative_to(REPO_ROOT).as_posix(),
            "sha256": _sha(out_path),
            "is_generation_input": False}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="arm_review_sheets")
    ap.add_argument("--payload", required=True)
    ap.add_argument("--proof", required=True)
    ap.add_argument("--census", required=True)
    ap.add_argument("--variant", required=True, choices=("skin", "form"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    payload = json.loads(Path(a.payload).read_text(encoding="utf-8"))
    proof = json.loads(Path(a.proof).read_text(encoding="utf-8"))
    census = json.loads(Path(a.census).read_text(encoding="utf-8"))
    out_dir = Path(a.out).resolve()

    made = [build(side, payload, proof, census,
                  out_dir / ("lord-z-%s-arm-%s-v2.png"
                             % (side.lower(), a.variant)), a.variant)
            for side in ("Left", "Right")]
    print(json.dumps({"ok": True, "sheets": made}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
