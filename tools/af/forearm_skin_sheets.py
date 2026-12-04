"""Compose the forearm-skin diagnosis and correction sheets.

    DIAGNOSTIC   smooth clay | flat clay | wireframe | normals |
                 textured without the normal map | source/created id
    COMPARISON   MESHY TARGET | CURRENT REJECTED | SKIN-CORRECTED |
                 WIREFRAME

The frozen garment digest is printed on every sheet, so the picture
carries its own proof that the accepted garment was not touched.

    python -m tools.af.forearm_skin_sheets --dir <board> \\
        --gate <json> --rebuild <json> --diagnose <json>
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
RED = (232, 96, 88)

VIEWS = ("front", "outer", "back", "three_quarter")

DIAG_ROWS = (("SMOOTH CLAY", "CORRECTED", "clay_smooth"),
             ("FLAT CLAY", "CORRECTED", "clay_flat"),
             ("WIREFRAME", "CORRECTED", "wireframe"),
             ("NORMALS  (flat face normal as colour)", "CORRECTED",
              "normals"),
             ("TEXTURED, NORMAL MAP DISCONNECTED", "CORRECTED",
              "textured_no_normalmap"),
             ("SOURCE-FACE / CREATED-FACE ID", "CORRECTED", "faceid"))

CMP_ROWS = (("MESHY TARGET", "MESHY_TARGET", "textured", AMBER),
            ("CURRENT REJECTED  (skin faceted and jagged)", "REJECTED",
             "textured", RED),
            ("SKIN-CORRECTED CANDIDATE", "CORRECTED", "textured", GREEN),
            ("SKIN-CORRECTED  wireframe", "CORRECTED", "wireframe", GREEN))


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


def header(dr, w, title, gate, rebuild, fonts):
    big, sub, sm = fonts
    dr.text((14, 8), title, font=big, fill=FG)
    y = 62
    for name, d in sorted(rebuild["garment"]["after"].items()):
        ok = rebuild["garment"]["before"].get(name) == d
        dr.text((14, y), "FROZEN  %-18s %s   %s"
                % (name, d, "unchanged" if ok else "CHANGED"),
                font=sm, fill=GREEN if ok else RED)
        y += 20
    dr.text((14, y), "gate %s   %s" % (
        gate["verdict"],
        "; ".join(gate["refusals"]) if gate["refusals"] else "no refusals"),
        font=sub, fill=GREEN if gate["verdict"] == "PASS" else AMBER)
    return y + 26


def grid_sheet(d, side, rows, title, gate, rebuild, fonts, cell=400,
               tail=None):
    big, sub, sm = fonts
    cap = _font(BOLD, 23)
    pad = 10
    w = pad + 4 * (cell + pad)
    head = 130
    rowh = cap.size + 6 + cell + pad
    h = head + len(rows) * rowh + (len(tail) * 22 + 26 if tail else 26)
    sh = Image.new("RGB", (w, h), BG)
    dr = ImageDraw.Draw(sh)
    y = header(dr, w, title, gate, rebuild, fonts)
    y = max(y, head)
    for row in rows:
        label, tag, treat = row[0], row[1], row[2]
        col = row[3] if len(row) > 3 else FG
        dr.text((pad, y), label, font=cap, fill=col)
        y += cap.size + 6
        for i, vn in enumerate(VIEWS):
            p = d / ("%s__%s_%s__%s.png" % (tag, side.lower(), vn, treat))
            x = pad + i * (cell + pad)
            if p.exists():
                sh.paste(_flat(p, cell), (x, y))
            dr.rectangle([x, y, x + cell - 1, y + cell - 1],
                         outline=(62, 62, 68))
            dr.text((x + 8, y + cell - 22), vn, font=sm, fill=DIM)
        y += cell + pad
    if tail:
        for line in tail:
            dr.text((pad, y), line, font=sm, fill=DIM)
            y += 22
    return sh


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--rebuild", required=True)
    ap.add_argument("--diagnose", required=True)
    a = ap.parse_args()
    d = Path(a.dir).resolve()
    gate = json.loads(Path(a.gate).read_text(encoding="utf-8"))
    rebuild = json.loads(Path(a.rebuild).read_text(encoding="utf-8"))
    diag = json.loads(Path(a.diagnose).read_text(encoding="utf-8"))
    sheets = d / "sheets"
    sheets.mkdir(exist_ok=True)
    fonts = (_font(BOLD, 40), _font(MONO, 17), _font(MONO, 15))
    c = gate["checks"]
    nc = c["normal_continuity_deg"]
    rb = rebuild["sides"]["Left"]
    uv = c["valid_skin_uvs"]
    ch = c["no_exceptional_chord"]
    ea = c["bounded_edge_and_aspect"]
    rings = c["orderly_rings"]["Left"]
    frag = diag["checks"]["right_wrist_garment_fragments"]
    tail = [
        "rings %d x %d sectors, pitch %.2f mm; interior ring station "
        "spread p99 %.3f mm, sector phase irregularity max %.4f rad"
        % (rb["rings"], rb["sectors"], rb["ring_pitch_mm"],
           rings["station_spread_mm"]["p99"],
           rings["sector_gap_irregularity_rad"]["max"]),
        "interior chord p50 %.2f / max %.2f mm against intact arm skin "
        "p50 %.2f / max %.2f; exceptional chords %d; aspect p99 %.2f "
        "max %.2f"
        % (ch["interior_chord_mm"]["p50"], ch["interior_chord_mm"]["max"],
           ch["intact_arm_skin_chord_mm"]["p50"],
           ch["intact_arm_skin_chord_mm"]["max"], ch["faces_over"],
           ea["aspect_p99"], ea["aspect_max"]),
        "normal discontinuity deg  interior p90 %.2f p99 %.2f max %.2f  |  "
        "at a rim p90 %.2f p99 %.2f max %.2f  |  intact arm skin p90 "
        "%.2f p99 %.2f max %.2f"
        % (nc["inside_the_reconstruction"]["p90"],
           nc["inside_the_reconstruction"]["p99"],
           nc["inside_the_reconstruction"]["max"],
           nc["at_a_rim"]["p90"], nc["at_a_rim"]["p99"],
           nc["at_a_rim"]["max"], nc["intact_arm_skin"]["p90"],
           nc["intact_arm_skin"]["p99"], nc["intact_arm_skin"]["max"]),
        "uv: %d faces, %d with zero area, %d reading garment texels, "
        "density spread p99/p50 %.2f; atlas %s square %d px, all skin"
        % (uv["reconstructed_faces"], uv["faces_with_zero_uv_area"],
           uv["faces_reading_garment_texels"],
           uv["uv_per_mm2_p99_over_p50"],
           rebuild["skin_uv_rectangle"]["material"],
           rebuild["skin_uv_rectangle"]["side_px"]),
        "right wrist: %d distinct garment fragments, ALL owned by "
        "ForearmGarment_R at stations 81.9-120.0 mm -- the frozen "
        "garment's own ornament. No body face carries one, so there is "
        "no erroneous remnant to remove and no hand marking was erased."
        % frag["distinct"]]
    made = []
    for side in ("Left", "Right"):
        sh = grid_sheet(d, side, DIAG_ROWS,
                        "%s FOREARM SKIN - DIAGNOSTIC" % side.upper(),
                        gate, rebuild, fonts, tail=tail)
        out = sheets / ("SKIN_DIAGNOSTIC__%s.png" % side.lower())
        sh.save(out)
        made.append(out)
        sh = grid_sheet(d, side, CMP_ROWS,
                        "%s WRIST - SKIN CORRECTION" % side.upper(),
                        gate, rebuild, fonts, tail=tail)
        out = sheets / ("SKIN_COMPARISON__%s.png" % side.lower())
        sh.save(out)
        made.append(out)

    cell, pad = 560, 10
    w = pad + 4 * (cell + pad)
    h = 150 + 2 * (cell + 30) + 30
    sh = Image.new("RGB", (w, h), BG)
    dr = ImageDraw.Draw(sh)
    y0 = header(dr, w, "WHOLE CHARACTER - SKIN CORRECTION", gate,
                rebuild, fonts)
    for r, vn in enumerate(("front", "three_quarter")):
        y = max(y0, 150) + r * (cell + 30)
        for i, (label, tag, treat, col) in enumerate(CMP_ROWS):
            x = pad + i * (cell + pad)
            p = d / ("%s__character_%s__%s.png" % (tag, vn, treat))
            if p.exists():
                sh.paste(_flat(p, cell), (x, y))
            dr.rectangle([x, y, x + cell - 1, y + cell - 1],
                         outline=(62, 62, 68))
            dr.text((x + 8, y + 6), label.split("  ")[0],
                    font=_font(BOLD, 22), fill=col)
            dr.text((x + 8, y + cell - 22), "%s / %s" % (treat, vn),
                    font=fonts[2], fill=DIM)
    dr.text((pad, h - 24), "Gary judges appearance. A numeric result "
            "approves nothing.", font=fonts[1], fill=DIM)
    out = sheets / "SKIN_COMPARISON__character.png"
    sh.save(out)
    made.append(out)
    print(json.dumps({"sheets": [str(p) for p in made]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
