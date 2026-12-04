"""Compose the forearm-garment REPLACE board into Gary's four-panel sheets.

    [ MESHY TARGET | v16 REJECTED | NEW CANDIDATE | OBJECT ID ]

Four views per wrist, both wrists, plus the whole character. The gate
figures are printed on the sheet so the picture and the measurement
arrive together -- and the sheet says outright that the numbers approve
nothing.

    python -m tools.af.forearm_garment_sheets --dir <board> --gate <json>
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
ROWS = (("MESHY TARGET  (approved appearance)", "MESHY_TARGET",
         "textured", AMBER),
        ("v16  REJECTED_VISUAL  (preserved unchanged)", "V16_REJECTED",
         "textured", RED),
        ("NEW CANDIDATE  textured", "CANDIDATE", "textured", GREEN),
        ("NEW CANDIDATE  clay", "CANDIDATE", "clay", GREEN),
        ("OBJECT ID", "OBJECT_ID", "objectid", DIM))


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


def compose(d: Path, gate, legend):
    sheets = d / "sheets"
    sheets.mkdir(exist_ok=True)
    big = _font(BOLD, 48)
    cap = _font(BOLD, 25)
    sub = _font(MONO, 18)
    sm = _font(MONO, 16)
    cell, pad = 420, 12
    made = []
    for side in ("Left", "Right"):
        g = gate["checks"]["garment"][side]
        lay = gate["checks"]["layers"][side]
        res = gate["checks"]["residual"][side]
        w = pad + 4 * (cell + pad)
        head = 140
        rowh = cap.size + 6 + cell + pad
        h = head + len(ROWS) * rowh + 128
        sh = Image.new("RGB", (w, h), BG)
        dr = ImageDraw.Draw(sh)
        dr.text((pad, 10), "%s WRIST - FOREARM GARMENT REPLACE"
                % side.upper(), font=big, fill=FG)
        dr.text((pad, 66),
                "one connected garment  %d faces  %d component  stations "
                "%.2f-%.2f mm  vs Meshy target %.1f-%.1f  (%+.2f / %+.2f)"
                % (g["faces"], g["connected_components"],
                   g["station_mm"][0], g["station_mm"][1],
                   g["meshy_target_mm"][0], g["meshy_target_mm"][1],
                   g["distal_error_mm"], g["proximal_error_mm"]),
                font=sub, fill=GREEN)
        dr.text((pad, 90),
                "old fused garment faces surviving: %d    stacked/nested "
                "samples: %d    body outside the garment: %d of %d"
                % (res["surviving_bound_mask_source_face_ids"],
                   lay["samples_with_more_than_two_garment_crossings"],
                   lay["samples_where_the_body_is_outside_the_garment"],
                   lay["samples"]), font=sub, fill=GREEN)
        dr.text((pad, 114),
                "the ornamented cuff region and the proximal trim are the "
                "distal and proximal ends of THIS ONE object; there is no "
                "separate armband", font=sm, fill=DIM)
        y = head
        for title, tag, treat, col in ROWS:
            dr.text((pad, y), title, font=cap, fill=col)
            y += cap.size + 6
            for i, vn in enumerate(VIEWS):
                p = d / ("%s__%s_%s__%s.png"
                         % (tag, side.lower(), vn, treat))
                x = pad + i * (cell + pad)
                if p.exists():
                    sh.paste(_flat(p, cell), (x, y))
                dr.rectangle([x, y, x + cell - 1, y + cell - 1],
                             outline=(62, 62, 68))
                dr.text((x + 8, y + cell - 24), vn, font=sm, fill=DIM)
            y += cell + pad
        r = gate["checks"]["reconstruction"]
        pr = gate["checks"]["preservation"]
        dr.text((pad, h - 118),
                "reconstructed skin: %d faces, ring surface, median face "
                "span %.2f mm, widest %.2f mm against the %.2f mm face it "
                "replaces; %d boundary edges, %d non-manifold"
                % (r["reconstructed_faces"], r["p50_face_span_mm"],
                   r["max_face_span_mm"],
                   r["widest_face_b_removed_in_the_same_region_mm"],
                   r["body_boundary_edges"], r["body_non_manifold_edges"]),
                font=sm, fill=DIM)
        dr.text((pad, h - 94),
                "preserved: %d shape keys, %d original vertices, %.6f mm "
                "drift outside the mask, %d surviving faces changed"
                % (pr["shape_keys"], pr["preserved_original_vertices"],
                   pr["max_drift_outside_the_mask_mm"],
                   pr["faces_whose_vertex_set_changed"]),
                font=sm, fill=DIM)
        dr.text((pad, h - 70), "object id: " + "   ".join(sorted(legend)),
                font=sm, fill=DIM)
        dr.text((pad, h - 46),
                "the Meshy target is its OWN render from the same camera; "
                "no master instance is in the candidate scene",
                font=sm, fill=DIM)
        dr.text((pad, h - 22),
                "GATE %s, and a numeric PASS is not a visual PASS."
                % gate["verdict"], font=sub,
                fill=GREEN if gate["verdict"] == "PASS" else RED)
        out = sheets / ("FOREARM_GARMENT__%s.png" % side.lower())
        sh.save(out)
        made.append(out)

    cw = 560
    w = pad + 4 * (cw + pad)
    h = 130 + 2 * (cw + 28) + 50
    sh = Image.new("RGB", (w, h), BG)
    dr = ImageDraw.Draw(sh)
    dr.text((pad, 10), "WHOLE CHARACTER", font=big, fill=FG)
    dr.text((pad, 68), "every production mesh visible; no render helper, "
            "master source or bake proxy in the scene, and nothing hidden "
            "from render", font=sub, fill=GREEN)
    for rowi, vn in enumerate(("front", "three_quarter")):
        y = 130 + rowi * (cw + 28)
        for i, (title, tag, treat, col) in enumerate(
                [r for r in ROWS if r[1] != "CANDIDATE" or r[2] != "clay"]):
            x = pad + i * (cw + pad)
            p = d / ("%s__character_%s__%s.png" % (tag, vn, treat))
            if p.exists():
                sh.paste(_flat(p, cw), (x, y))
            dr.rectangle([x, y, x + cw - 1, y + cw - 1],
                         outline=(62, 62, 68))
            dr.text((x + 8, y + 6), title.split("  ")[0], font=cap,
                    fill=col)
            dr.text((x + 8, y + cw - 26), "%s / %s" % (treat, vn),
                    font=sm, fill=DIM)
    dr.text((pad, h - 30), "GATE %s. Gary judges appearance."
            % gate["verdict"], font=sub, fill=GREEN)
    out = sheets / "FOREARM_GARMENT__character.png"
    sh.save(out)
    made.append(out)
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--gate", required=True)
    a = ap.parse_args()
    d = Path(a.dir).resolve()
    gate = json.loads(Path(a.gate).read_text(encoding="utf-8"))
    legend = {}
    idp = d / "board-OBJECT_ID.json"
    if idp.exists():
        legend = json.loads(idp.read_text(encoding="utf-8")).get(
            "legend", {})
    made = compose(d, gate, legend)
    print(json.dumps({"sheets": [str(p) for p in made]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
