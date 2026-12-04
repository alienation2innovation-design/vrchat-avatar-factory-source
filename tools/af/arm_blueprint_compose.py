"""Compose the two arm blueprint sheets Gary reviews.

ONE SHEET PER SIDE, and the sides are never merged. The Left and Right
arms are separate subjects with separate measurements and separate
campaigns; a single sheet showing both would invite exactly the mirrored
reading the reset forbids.

THE SHEET IS NOT A GENERATION INPUT, AND THIS IS THE TRAP THAT ALREADY
COST 30 CREDITS. The approved hand anchor was a LABELLED COMPOSITE -- a
title band, four captioned panels and a footer -- and its PANELS were
the inputs while the sheet itself never was. The same holds here. What
Meshy would be sent, if Gary approves, is the individual
`<side>_<view>_textured.png` panels named in `panels.json`, never this
composite. The footer says so on the page, because a caption that only
lives in a JSON file is a caption nobody reads at 2 a.m.

EVERY NUMBER ON THE SHEET IS MEASURED FROM THIS SIDE'S OWN ARM. The
measurements come from `source-arm-landmarks.json`, produced by
`blender_scripts/qa/source_arm_section_probe.py` against the appearance
authority. Nothing is mirrored, averaged across sides, or derived from
the other arm.

Run:

    python -m tools.af.arm_blueprint_compose \
        --panels builds/_work/lord-z-arm-source/blueprint-panels \
        --landmarks docs/r14/evidence/z28-arm-divergence/source-arm-landmarks.json \
        --out docs/r14/reference-proposals/lord-z-arm-blueprint-v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
PANEL_BG = (247, 247, 249)
ACCENT = (150, 60, 60)

#: view id -> (caption, what the reviewer is being asked to look at)
VIEWS = [
    ("front", "FRONT", "biceps mass, overall proportion"),
    ("back", "BACK", "triceps mass, posterior contour"),
    ("medial", "MEDIAL", "inner arm, torso-facing surface"),
    ("lateral", "LATERAL", "outer arm, deltoid to wrist line"),
    ("three_quarter_front", "THREE-QUARTER FRONT", "form read between front and lateral"),
    ("three_quarter_back", "THREE-QUARTER BACK", "form read between back and lateral"),
]
CLOSEUPS = [
    ("shoulder_deltoid", "SHOULDER / DELTOID", "the transition under the vest edge"),
    ("elbow", "ELBOW", "joint anatomy and the waist at the joint"),
    ("forearm_wrist", "FOREARM + WRIST INTERFACE", "taper, cuff, and where the approved hand attaches"),
]

MEASURE_ROWS = [
    ("deltoid_peak", "deltoid peak"),
    ("proximal_waist", "proximal waist"),
    ("upper_arm_belly", "upper-arm belly"),
    ("elbow_waist", "elbow waist"),
    ("forearm_belly", "forearm belly"),
    ("wrist_waist", "wrist waist (interface)"),
]


def _font(path, size):
    return ImageFont.truetype(path, size)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _on_white(path: Path, box: tuple[int, int]) -> Image.Image:
    """Composite a transparent panel onto white, fitted into `box`."""
    im = Image.open(path).convert("RGBA")
    im.thumbnail(box, Image.LANCZOS)
    tile = Image.new("RGBA", box, PANEL_BG + (255,))
    tile.alpha_composite(im, ((box[0] - im.width) // 2,
                              (box[1] - im.height) // 2))
    return tile.convert("RGB")


def compose_side(side: str, panels_dir: Path, marks: dict, meta: dict,
                 out_path: Path) -> dict:
    lo = side.lower()
    f_title = _font(FONT_BOLD, 40)
    f_sub = _font(FONT_REG, 19)
    f_cap = _font(FONT_BOLD, 21)
    f_hint = _font(FONT_REG, 17)
    f_small = _font(FONT_REG, 16)
    f_mono = _font(FONT_MONO, 16)
    f_mono_b = _font(FONT_MONO, 17)

    M = 44                       # page margin
    TILE = (300, 300)            # one rendered panel
    GAP = 16
    PAIR_W = TILE[0] * 2 + GAP   # clay + textured side by side
    COL_GAP = 34
    W = M * 2 + PAIR_W * 3 + COL_GAP * 2

    head_h = 150
    row_h = TILE[1] + 58
    sect_h = 46
    meas_h = 60 + len(MEASURE_ROWS) * 30 + 40
    sil_h = 190
    foot_h = 190
    H = (head_h + sect_h + row_h * 2 + sect_h + row_h
         + sect_h + meas_h + sect_h + sil_h + foot_h + M)

    sheet = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(sheet)
    y = M

    # ---------------------------------------------------------- title
    d.text((M, y), "LORD Z  \u2014  %s ARM" % side.upper(), font=f_title, fill=INK)
    y += 50
    d.text((M, y), "Blueprint proposal v1  \u00b7  orthographic renders of the "
                   "appearance authority  \u00b7  NOT REDRAWN, NOT MIRRORED",
           font=f_sub, fill=MUTED)
    y += 28
    d.text((M, y), "authority  %s" % meta["authority_path"], font=f_mono, fill=MUTED)
    y += 22
    d.text((M, y), "sha256     %s" % meta["authority_sha256"], font=f_mono, fill=MUTED)
    y += 30
    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 20

    def section(label, note=""):
        nonlocal y
        d.text((M, y), label, font=f_cap, fill=ACCENT)
        if note:
            tw = d.textlength(label, font=f_cap)
            d.text((M + tw + 16, y + 3), note, font=f_hint, fill=MUTED)
        y += 30
        d.line([(M, y), (W - M, y)], fill=RULE, width=1)
        y += 14

    def draw_row(entries):
        nonlocal y
        for i, (vid, cap, hint) in enumerate(entries):
            x = M + i * (PAIR_W + COL_GAP)
            for j, treat in enumerate(("clay", "textured")):
                p = panels_dir / ("%s_%s_%s.png" % (lo, vid, treat))
                if not p.is_file():
                    raise SystemExit("REFUSED: missing panel %s" % p)
                tile = _on_white(p, TILE)
                tx = x + j * (TILE[0] + GAP)
                sheet.paste(tile, (tx, y))
                d.rectangle([tx, y, tx + TILE[0] - 1, y + TILE[1] - 1],
                            outline=RULE, width=1)
                d.text((tx + 8, y + TILE[1] - 24), treat.upper(),
                       font=f_small, fill=MUTED)
            d.text((x, y + TILE[1] + 10), cap, font=f_cap, fill=INK)
            d.text((x, y + TILE[1] + 34), hint, font=f_hint, fill=MUTED)
        y += row_h

    section("WHOLE ARM \u2014 six views",
            "identical orthographic scale %.6f m on both sheets"
            % meta["whole_arm_ortho_scale"])
    draw_row(VIEWS[:3])
    draw_row(VIEWS[3:])

    section("REGION CLOSE-UPS",
            "identical orthographic scale %.6f m on both sheets"
            % meta["closeup_ortho_scale"])
    draw_row(CLOSEUPS)

    # --------------------------------------------------- measurements
    section("MEASURED FROM THIS ARM",
            "source_arm_section_probe.py \u00b7 never mirrored, never averaged "
            "across sides")
    L = marks[side]
    d.text((M, y), "landmark", font=f_mono_b, fill=INK)
    d.text((M + 320, y), "along axis (mm)", font=f_mono_b, fill=INK)
    d.text((M + 520, y), "circumference (mm)", font=f_mono_b, fill=INK)
    d.text((M + 760, y), "equiv. radius (mm)", font=f_mono_b, fill=INK)
    y += 24
    d.line([(M, y), (W - M, y)], fill=RULE, width=1)
    y += 10
    for key, label in MEASURE_ROWS:
        row = L[key]
        d.text((M, y), label, font=f_mono, fill=INK)
        d.text((M + 320, y), "%.1f" % row["along_mm"], font=f_mono, fill=INK)
        d.text((M + 520, y), "%.3f" % row["arc_mm"], font=f_mono, fill=INK)
        d.text((M + 760, y), "%.4f" % row["eq_radius_mm"], font=f_mono, fill=INK)
        y += 30
    y += 8
    d.text((M, y), "arm length, deltoid peak to wrist waist:  %.2f mm"
           % (meta["arm_length_m"] * 1000.0), font=f_mono_b, fill=INK)
    y += 24
    d.text((M, y), "the other arm measures %.2f mm. The two are NOT the same "
                   "arm and neither was derived from the other."
           % (meta["other_arm_length_m"] * 1000.0), font=f_hint, fill=ACCENT)
    y += 34

    # ---------------------------------------------------- silhouettes
    section("SILHOUETTE REFERENCE",
            "the drift ruler \u2014 a generated arm is rendered from these EXACT "
            "cameras and overlaid")
    sx = M
    for vid, cap, _ in (VIEWS[0], VIEWS[1], VIEWS[3], CLOSEUPS[1]):
        p = panels_dir / ("%s_%s_silhouette.png" % (lo, vid))
        tile = _on_white(p, (150, 150))
        sheet.paste(tile, (sx, y))
        d.rectangle([sx, y, sx + 149, y + 149], outline=RULE, width=1)
        d.text((sx, y + 156), cap, font=f_small, fill=MUTED)
        sx += 176
    d.text((sx + 14, y + 6),
           "Alpha is the subject mask: %s\nno colour threshold to pick, so drift "
           "is a pixel count\nrather than an impression." % meta["mask_note"],
           font=f_hint, fill=MUTED)
    y += sil_h

    # --------------------------------------------------------- footer
    d.line([(M, y), (W - M, y)], fill=INK, width=2)
    y += 16
    d.text((M, y), "THIS SHEET IS NOT A GENERATION INPUT.", font=f_cap, fill=ACCENT)
    y += 28
    for line in [
        "Its PANELS are. If Gary approves, the individual "
        "<side>_<view>_textured.png files named in panels.json are what would be sent "
        "\u2014 this composite never is.",
        "Rendered from the appearance authority. Nothing here was redrawn, "
        "reinterpreted, stylised, mirrored or invented. The master controls geometry "
        "and proportion.",
        "Pose: AS-AUTHORED A-pose, not normalised. The authority carries zero "
        "armatures, so there is no pose to zero and none was set.",
        "APPROVES NOTHING, REQUESTS NO SPEND. Approval of these exact images is a "
        "separate act from approving the cost, and both precede any Meshy call.",
    ]:
        d.text((M, y), line, font=f_hint, fill=MUTED)
        y += 24

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "PNG", optimize=True)
    return {
        "side": side,
        "path": out_path.relative_to(REPO_ROOT).as_posix(),
        "sha256": _sha256(out_path),
        "bytes": out_path.stat().st_size,
        "size": [sheet.width, sheet.height],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="arm_blueprint_compose")
    ap.add_argument("--panels", required=True)
    ap.add_argument("--landmarks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    panels_dir = Path(a.panels).resolve()
    report = json.loads((panels_dir / "panels.json").read_text(encoding="utf-8"))
    marks = json.loads(Path(a.landmarks).read_text(encoding="utf-8"))
    out_dir = Path(a.out).resolve()

    lengths = {s: report["sides"][s]["arm_length_m"] for s in ("Left", "Right")}
    sheets = []
    for side in ("Left", "Right"):
        other = "Right" if side == "Left" else "Left"
        meta = {
            "authority_path": report["subject"]["path"].split("/")[-1],
            "authority_sha256": _sha256(Path(report["subject"]["path"])),
            "whole_arm_ortho_scale": report["scales"]["whole_arm_ortho_scale"],
            "closeup_ortho_scale": report["scales"]["closeup_ortho_scale"],
            "arm_length_m": lengths[side],
            "other_arm_length_m": lengths[other],
            "mask_note": "hard black on transparent film.",
        }
        sheets.append(compose_side(
            side, panels_dir, marks, meta,
            out_dir / ("lord-z-%s-arm-blueprint-v1.png" % side.lower())))

    manifest = {
        "schema": "af-arm-blueprint-pack/1",
        "pack_version": "af-arm-blueprint-pack-0.1.0",
        "status": "PROPOSED \u2014 AWAITING GARY'S VISUAL APPROVAL",
        "approves": "NOTHING. No spend is requested and no mesh is approved.",
        "authority": {
            "path": report["subject"]["path"],
            "sha256": _sha256(Path(report["subject"]["path"])),
            "vertices": report["subject"]["vertices"],
            "re_hashed_from_disk": True,
        },
        "derived_not_drawn": (
            "every pixel is an orthographic render of the authority. Nothing was "
            "redrawn, reinterpreted, stylised, mirrored or invented."),
        "sheets": sheets,
        "sheet_is_not_an_input": (
            "these composites carry a title band, captions, a measurement table and a "
            "footer. Their PANELS are the generation inputs; the sheet itself never "
            "is. The approved hand anchor worked exactly this way."),
        "generation_inputs_if_approved": {
            side: [("%s_%s_textured.png" % (side.lower(), v))
                   for v, _, _ in VIEWS]
            for side in ("Left", "Right")
        },
        "panels_report": (panels_dir / "panels.json")
            .relative_to(REPO_ROOT).as_posix()
            if str(panels_dir).startswith(str(REPO_ROOT))
            else (panels_dir / "panels.json").as_posix(),
        "sides_independent": True,
        "arm_lengths_mm": {s: round(v * 1000.0, 3) for s, v in lengths.items()},
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"ok": True, "sheets": sheets}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
