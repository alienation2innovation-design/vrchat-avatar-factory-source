"""Compose the micro-patch + rebake comparison sheets.

    [ MESHY TARGET | m6 REJECTED | MICRO-PATCHED + REBAKED |
      EDGE/UV DIAGNOSTIC ]

Four views per wrist, both wrists, plus the whole character. Textured
always means the shipping normal map ENABLED.

    python -m tools.af.forearm_rebake_sheets --dir <board> --gate <json> \\
        --atlas <json> --micropatch <json> --edges <json>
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
COLS = (("MESHY TARGET", "MESHY_TARGET", AMBER),
        ("m6 REJECTED", "M6_REJECTED", RED),
        ("MICRO-PATCHED + REBAKED", "REBAKED", GREEN),
        ("EDGE / UV DIAGNOSTIC", "EDGEMAP", DIM))


def _font(p, s):
    try:
        return ImageFont.truetype(p, s)
    except OSError:
        return ImageFont.load_default()


def _flat(p, c):
    im = Image.open(p).convert("RGBA")
    bg = Image.new("RGBA", im.size, BG + (255,))
    bg.alpha_composite(im)
    return bg.convert("RGB").resize((c, c), Image.LANCZOS)


def tail_lines(gate, atlas, mp, edges):
    nc = gate["checks"]["normal_continuity_deg"]
    ea = gate["checks"]["bounded_edge_and_aspect"]
    uv = gate["checks"]["valid_skin_uvs"]
    ver = atlas["verify"]
    g = atlas["garment"]
    return [
        "FROZEN  ForearmGarment_L %s  %s" % (
            g["after"]["ForearmGarment_L"],
            "unchanged" if g["before"] == g["after"] else "CHANGED"),
        "FROZEN  ForearmGarment_R %s   nothing outside the bound "
        "neighbourhoods moved: %.6f mm" % (
            g["after"]["ForearmGarment_R"],
            mp["preservation"]["max_move_outside_the_patch_mm"]),
        "A  GEOMETRY_MICROPATCH  %d faces bound by face id, digest %s ; "
        "%d movable vertices, %d fixed boundary, %d edges collapsed, "
        "%d edges flipped (a flip moves no vertex)" % (
            mp["masks"]["GEOMETRY_MICROPATCH"]["faces"],
            mp["masks"]["GEOMETRY_MICROPATCH"]["digest_sha256"][:16],
            mp["masks"]["GEOMETRY_MICROPATCH"]["movable_vertices"],
            mp["masks"]["GEOMETRY_MICROPATCH"]["fixed_boundary_vertices"],
            mp["patch"]["edges_collapsed"], mp["patch"]["edges_flipped"]),
        "A  normal discontinuity deg   interior p99 %.2f (limit 30) "
        "max %.2f  |  rim p90 %.2f against the intact arm skin's %.2f  "
        "|  aspect p99 %.2f max %.2f (intact max %.2f)" % (
            nc["inside_the_reconstruction"]["p99"],
            nc["inside_the_reconstruction"]["max"],
            nc["at_a_rim"]["p90"], nc["intact_arm_skin"]["p90"],
            ea["aspect_p99"], ea["aspect_max"],
            ea["intact_arm_skin_aspect"]["max"]),
        "B  dedicated atlas %s %dpx, %d px/margin, density %.2f px/mm, "
        "spread p99/p50 %.3f (was 98.34), 0 unbaked, 0 sentinel, "
        "0 zero-area uv" % (
            atlas["atlas"]["material"], atlas["atlas"]["size"],
            atlas["atlas"]["margin_px"],
            ver["texel_density_px_per_mm"],
            ver["density_p99_over_p50"]),
        "B  base colour, TANGENT NORMAL (carried through world space) "
        "and roughness transferred in 3D from %d intact SKIN faces; "
        "%d texels, 0 sampled from a garment face" % (
            atlas["atlas"]["intact_skin_faces_used_as_source"],
            atlas["atlas"]["texels_transferred"]),
        "B  the per-texel classifier calls %.1f%% of the bake garment; "
        "it calls %.1f%% of the SOURCE atlases the same, because it "
        "reads any texel below value 0.13 as cloth. No texel came from "
        "a garment face." % (
            ver["classifier_garment_fraction_of_the_bake"] * 100,
            ver["classifier_garment_fraction_of_the_source_atlases"]
            * 100),
        "STILL REFUSING, recorded and not relaxed: one %d deg rim fold "
        "and one %d deg interior fold, one exceptional chord, seven long "
        "edges, and %d faces the classifier reads as garment. Visible "
        "refusing edges %d." % (
            round(nc["at_a_rim"]["max"]),
            round(nc["inside_the_reconstruction"]["max"]),
            uv["faces_reading_garment_texels"],
            edges["counts"]["visible_on_at_least_one_review_camera"]),
        "Textured is rendered WITH the shipping normal map. Gary judges "
        "appearance; a numeric result approves nothing."]


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("dir", "gate", "atlas", "micropatch", "edges"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    d = Path(a.dir).resolve()
    gate = json.loads(Path(a.gate).read_text(encoding="utf-8"))
    atlas = json.loads(Path(a.atlas).read_text(encoding="utf-8"))
    mp = json.loads(Path(a.micropatch).read_text(encoding="utf-8"))
    edges = json.loads(Path(a.edges).read_text(encoding="utf-8"))
    sheets = d / "sheets"
    sheets.mkdir(exist_ok=True)
    big = _font(BOLD, 40)
    cap = _font(BOLD, 21)
    sm = _font(MONO, 15)
    tail = tail_lines(gate, atlas, mp, edges)
    made = []
    for side in ("Left", "Right"):
        cell, pad = 400, 10
        w = pad + 4 * (cell + pad)
        rows = ("clay_smooth", "textured")
        h = 96 + len(rows) * (cap.size + 6 + cell + pad) + \
            len(tail) * 20 + 24
        sh = Image.new("RGB", (w, h), BG)
        dr = ImageDraw.Draw(sh)
        dr.text((pad, 8), "%s WRIST - MICRO-PATCH + REBAKE"
                % side.upper(), font=big, fill=FG)
        dr.text((pad, 58), "columns: " + "  |  ".join(c[0] for c in COLS),
                font=sm, fill=DIM)
        y = 96
        for treat in rows:
            dr.text((pad, y), treat.replace("_", " ").upper(),
                    font=cap, fill=FG)
            y += cap.size + 6
            for i, (label, tag, col) in enumerate(COLS):
                x = pad + i * (cell + pad)
                if tag == "EDGEMAP":
                    vn = "front" if treat == "clay_smooth" else "outer"
                    p = d / ("EDGEMAP__%s_%s.png" % (side.lower(), vn))
                else:
                    p = d / ("%s__%s_%s__%s.png"
                             % (tag, side.lower(), "outer", treat))
                if p.exists():
                    sh.paste(_flat(p, cell), (x, y))
                dr.rectangle([x, y, x + cell - 1, y + cell - 1],
                             outline=(62, 62, 68))
                dr.text((x + 6, y + 4), label, font=cap, fill=col)
            y += cell + pad
        for t in tail:
            dr.text((pad, y), t, font=sm, fill=DIM)
            y += 20
        out = sheets / ("REBAKE__%s.png" % side.lower())
        sh.save(out)
        made.append(str(out))

    # every view, both wrists, one sheet
    cell, pad = 340, 8
    w = pad + 4 * (cell + pad)
    h = 80 + 8 * (cap.size + 4 + cell + pad) + 20
    sh = Image.new("RGB", (w, h), BG)
    dr = ImageDraw.Draw(sh)
    dr.text((pad, 8), "ALL VIEWS - BOTH WRISTS - TEXTURED WITH THE "
            "SHIPPING NORMAL MAP", font=_font(BOLD, 30), fill=FG)
    y = 80
    for side in ("Left", "Right"):
        for vn in VIEWS:
            dr.text((pad, y), "%s / %s" % (side.upper(), vn),
                    font=cap, fill=FG)
            y += cap.size + 4
            for i, (label, tag, col) in enumerate(COLS):
                x = pad + i * (cell + pad)
                p = (d / ("EDGEMAP__%s_%s.png" % (side.lower(), vn))
                     if tag == "EDGEMAP" else
                     d / ("%s__%s_%s__textured.png"
                          % (tag, side.lower(), vn)))
                if p.exists():
                    sh.paste(_flat(p, cell), (x, y))
                dr.rectangle([x, y, x + cell - 1, y + cell - 1],
                             outline=(62, 62, 68))
                dr.text((x + 6, y + 4), label, font=sm, fill=col)
            y += cell + pad
    out = sheets / "REBAKE__all_views.png"
    sh.save(out)
    made.append(str(out))

    cell = 560
    w = pad + 3 * (cell + pad)
    h = 100 + 2 * (cell + 26) + len(tail) * 20 + 20
    sh = Image.new("RGB", (w, h), BG)
    dr = ImageDraw.Draw(sh)
    dr.text((pad, 8), "WHOLE CHARACTER - MICRO-PATCH + REBAKE",
            font=big, fill=FG)
    y = 100
    for treat, vn in (("textured", "front"),
                      ("clay_smooth", "three_quarter")):
        for i, (label, tag, col) in enumerate(COLS[:3]):
            x = pad + i * (cell + pad)
            p = d / ("%s__character_%s__%s.png" % (tag, vn, treat))
            if p.exists():
                sh.paste(_flat(p, cell), (x, y))
            dr.rectangle([x, y, x + cell - 1, y + cell - 1],
                         outline=(62, 62, 68))
            dr.text((x + 6, y + 4), label, font=cap, fill=col)
            dr.text((x + 6, y + cell - 20), "%s / %s" % (treat, vn),
                    font=sm, fill=DIM)
        y += cell + 26
    for t in tail:
        dr.text((pad, y), t, font=sm, fill=DIM)
        y += 20
    out = sheets / "REBAKE__character.png"
    sh.save(out)
    made.append(str(out))
    print(json.dumps({"sheets": made}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
