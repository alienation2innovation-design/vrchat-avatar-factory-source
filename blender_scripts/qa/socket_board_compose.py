"""Compose the 0.2.1 socket proof board and the silhouette difference images.

THE DIFFERENCE IMAGE IS THE ARGUMENT. Two renders from the same recorded
camera differ in exactly the pixels where the shape differs, so the red
region below IS the removed region -- not a drawing of it. Blue is the
opposite check: geometry the cut ADDED. It must be empty everywhere, and
where it is not, the board says so in a number rather than hoping the eye
catches it.
"""
import json
import os
import sys
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1]
IMG = os.path.join(OUT, "img")
report = json.load(open(os.path.join(OUT, "board.json")))
L = report["labels"]

FONTS = "C:/Windows/Fonts/"


def font(size, bold=False):
    for nm in (("arialbd.ttf", "arial.ttf") if bold else ("arial.ttf",)):
        p = FONTS + nm
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_TITLE = font(40, True)
F_SUB = font(19)
F_BAND = font(24, True)
F_CAP = font(17, True)
F_SM = font(15)
F_MONO = ImageFont.truetype(FONTS + "consola.ttf", 16) if os.path.isfile(
    FONTS + "consola.ttf") else font(16)

BG = (22, 23, 26)
FG = (238, 238, 236)
DIM = (150, 152, 158)
ACC = (250, 199, 12)
PANEL = 430
GAP = 12
MARGIN = 28
COLS = 4


def load(name):
    return Image.open(os.path.join(IMG, name + ".png")).convert("RGBA")


def flat(im, bg=(34, 35, 39)):
    out = Image.new("RGB", im.size, bg)
    out.paste(im, (0, 0), im)
    return out


def mask_of(im, thr=16):
    return im.split()[3].point(lambda a: 255 if a > thr else 0)


def diff(before_name, after_name, out_name):
    """Red = present before and gone after. Blue = present only after."""
    a, b = load(before_name), load(after_name)
    ma, mb = mask_of(a), mask_of(b)
    px_a, px_b = ma.load(), mb.load()
    W, H = a.size
    im = Image.new("RGB", (W, H), (26, 27, 31))
    px = im.load()
    n_removed = n_added = n_common = 0
    for y in range(H):
        for x in range(W):
            va, vb = px_a[x, y], px_b[x, y]
            if va and vb:
                px[x, y] = (108, 110, 116)
                n_common += 1
            elif va:
                px[x, y] = (232, 42, 34)
                n_removed += 1
            elif vb:
                px[x, y] = (40, 120, 255)
                n_added += 1
    im.save(os.path.join(IMG, out_name + ".png"))
    return {"view": out_name, "before": before_name, "after": after_name,
            "pixels_removed": n_removed, "pixels_added": n_added,
            "pixels_unchanged": n_common}


# ---- the silhouette differences, from identical recorded cameras ----
diffs = [
    diff("before__body_front__clay", "after__body_front__clay", "diff__body_front"),
    diff("before__body_back__clay", "after__body_back__clay", "diff__body_back"),
    diff("before__body_3q__clay", "after__body_3q__clay", "diff__body_3q"),
    # source vs the ACTUAL socket subject, one side at a time
    diff("before__wrist_left__clay", "socket_left__wrist_left__clay",
         "diff__source_vs_socket_left"),
    diff("before__wrist_right__clay", "socket_right__wrist_right__clay",
         "diff__source_vs_socket_right"),
    diff("before__wrist_left_wide__clay", "socket_left__wrist_left_wide__clay",
         "diff__source_vs_socket_left_wide"),
    diff("before__wrist_right_wide__clay", "socket_right__wrist_right_wide__clay",
         "diff__source_vs_socket_right_wide"),
]
report["silhouette_difference"] = diffs

# --------------------------------------------------------------- the sheet
ROWS = [
    ("1 \u00b7 FULL BODY \u2014 CLAY, identical cameras", [
        ("before__body_front__clay", "BEFORE  front\n0.4.0-pc-face, both hands"),
        ("after__body_front__clay", "AFTER  front\nboth hands removed"),
        ("before__body_back__clay", "BEFORE  back"),
        ("after__body_back__clay", "AFTER  back"),
    ]),
    ("2 \u00b7 FULL BODY \u2014 TEXTURED, the same cameras again", [
        ("before__body_front__textured", "BEFORE  front  textured"),
        ("after__body_front__textured", "AFTER  front  textured"),
        ("before__body_3q__textured", "BEFORE  three-quarter"),
        ("after__body_3q__textured", "AFTER  three-quarter"),
    ]),
    ("3 \u00b7 SILHOUETTE DIFFERENCE \u2014 red = removed, blue = added", [
        ("diff__body_front", "front\nred is the only difference"),
        ("diff__body_back", "back"),
        ("diff__body_3q", "three-quarter"),
        ("overlay__body_front__material", "THE CUT, DRAWN\nred hand \u00b7 cyan seam \u00b7 gold plane"),
    ]),
    ("4 \u00b7 LEFT WRIST \u2014 close, matched before / after", [
        ("before__wrist_left__clay", "BEFORE  clay"),
        ("after__wrist_left__clay", "AFTER  clay"),
        ("before__wrist_left__textured", "BEFORE  textured"),
        ("after__wrist_left__textured", "AFTER  textured"),
    ]),
    ("5 \u00b7 LEFT WRIST \u2014 the actual socket subject, and what came off", [
        ("socket_left__wrist_left__clay", "socket.blend  LEFT\nthe subject Gary named"),
        ("socket_left__wrist_left__textured", "socket.blend  LEFT  textured"),
        ("overlay__wrist_left__material", "CUT PLANE + SEAM RING\ndrawn on the uncut body"),
        ("diff__source_vs_socket_left", "SOURCE vs SOCKET\nred = removed, blue = added"),
    ]),
    ("6 \u00b7 RIGHT WRIST \u2014 close, matched before / after", [
        ("before__wrist_right__clay", "BEFORE  clay"),
        ("after__wrist_right__clay", "AFTER  clay"),
        ("before__wrist_right__textured", "BEFORE  textured"),
        ("after__wrist_right__textured", "AFTER  textured"),
    ]),
    ("7 \u00b7 RIGHT WRIST \u2014 the actual socket subject, and what came off", [
        ("socket_right__wrist_right__clay", "socket.blend  RIGHT\nthe subject Gary named"),
        ("socket_right__wrist_right__textured", "socket.blend  RIGHT  textured"),
        ("overlay__wrist_right__material", "CUT PLANE + SEAM RING\ndrawn on the uncut body"),
        ("diff__source_vs_socket_right", "SOURCE vs SOCKET\nred = removed, blue = added"),
    ]),
    ("8 \u00b7 WIDER \u2014 the forearm above each cut, unchanged", [
        ("overlay__wrist_left_wide__material", "LEFT  forearm + cut plane"),
        ("diff__source_vs_socket_left_wide", "LEFT  difference\nnothing red above the ring"),
        ("overlay__wrist_right_wide__material", "RIGHT  forearm + cut plane"),
        ("diff__source_vs_socket_right_wide", "RIGHT  difference\nnothing red above the ring"),
    ]),
    ("9 · THE CUT PLANE, SEEN OBLIQUELY — gold disc = the plane, cyan = the seam ring", [
        ("overlay__cut_left_obl__material", "LEFT  down the forearm at 40°"),
        ("overlay__cut_left_obl_wide__material", "LEFT  wider"),
        ("overlay__cut_right_obl__material", "RIGHT  down the forearm at 40°"),
        ("overlay__cut_right_obl_wide__material", "RIGHT  wider"),
    ]),
]

CAP_H = 46
BAND_H = 40
HEAD_H = 190
p = report["preservation"]
TABLE_LINES = [
    "SOURCE BODY   %s" % L["left"]["source_body_path"],
    "  sha256      %s" % L["left"]["source_body_sha256"],
    "  mesh        %s          28,353 v / 56,714 tris" % L["left"]["mesh_name"],
    "",
    "                                    LEFT                RIGHT",
    "  connector side / region           %-18s  %s" % (
        L["left"]["side"] + " / " + L["left"]["region"],
        L["right"]["side"] + " / " + L["right"]["region"]),
    "  bones  parent -> child            %-18s  %s" % (
        L["left"]["bones"]["parent"] + "->" + L["left"]["bones"]["child"],
        L["right"]["bones"]["parent"] + "->" + L["right"]["bones"]["child"]),
    "  station, proximal of Hand head    %-18s  %s" % (
        "%.0f mm" % (L["left"]["station_m"] * 1000),
        "%.0f mm" % (L["right"]["station_m"] * 1000)),
    "  SEAM VERTEX COUNT                 %-18d  %d" % (
        L["left"]["seam_vertices"], L["right"]["seam_vertices"]),
    "  SEAM CIRCUMFERENCE                %-18s  %s" % (
        "%.4f mm" % L["left"]["circumference_mm"],
        "%.4f mm" % L["right"]["circumference_mm"]),
    "  seam area                         %-18s  %s" % (
        "%.1f mm2" % L["left"]["area_mm2"], "%.1f mm2" % L["right"]["area_mm2"]),
    "",
    "  hand vertices REMOVED             %-18d  %d" % (
        p["left"]["removed_vertices"], p["right"]["removed_vertices"]),
    "  body vertices KEPT                %-18s  %s" % (
        "{:,}".format(p["left"]["kept_vertices"]),
        "{:,}".format(p["right"]["kept_vertices"])),
    "  kept vertices moved by            %-18s  %s" % (
        "%.6f mm (max)" % p["left"]["max_deviation_of_kept_mm"],
        "%.6f mm (max)" % p["right"]["max_deviation_of_kept_mm"]),
    "  kept vertices at EXACTLY 0.0      %-18s  %s" % (
        "{:,} of {:,}".format(p["left"]["kept_vertices_at_exactly_zero"],
                              p["left"]["kept_vertices"]),
        "{:,} of {:,}".format(p["right"]["kept_vertices_at_exactly_zero"],
                              p["right"]["kept_vertices"])),
    "  every removed vertex distal of    %-18s  %s" % (
        str(p["left"]["every_removed_vertex_is_distal_of_the_cut"]).upper(),
        str(p["right"]["every_removed_vertex_is_distal_of_the_cut"]).upper()),
    "  removed span past the cut plane   %-18s  %s" % (
        "%.2f .. %.2f mm" % (p["left"]["removed_station_min_mm"],
                             p["left"]["removed_station_max_mm"]),
        "%.2f .. %.2f mm" % (p["right"]["removed_station_min_mm"],
                             p["right"]["removed_station_max_mm"])),
    "",
    "  BOTH HANDS OFF   %s of %s vertices removed (%.2f%%);  %s kept, every one unmoved" % (
        "{:,}".format(p["both"]["removed_vertices"]), "{:,}".format(28353),
        p["both"]["removed_pct_of_body"], "{:,}".format(p["both"]["kept_vertices"])),
    "  SILHOUETTE DIFF  front %s px removed / %s px ADDED   back %s / %s   3q %s / %s" % (
        "{:,}".format(diffs[0]["pixels_removed"]), diffs[0]["pixels_added"],
        "{:,}".format(diffs[1]["pixels_removed"]), diffs[1]["pixels_added"],
        "{:,}".format(diffs[2]["pixels_removed"]), diffs[2]["pixels_added"]),
    "  SOURCE vs SOCKET left %s px removed / %s ADDED    right %s / %s" % (
        "{:,}".format(diffs[3]["pixels_removed"]), diffs[3]["pixels_added"],
        "{:,}".format(diffs[4]["pixels_removed"]), diffs[4]["pixels_added"]),
    "",
    "  Every camera was computed ONCE from the BEFORE subject and replayed verbatim;",
    "  the numbers are in cameras.json.  Clay and textured are applied to BOTH sides of",
    "  every pair.  This board is EVIDENCE OF WHAT WAS REMOVED.  It is not a candidate",
    "  and it is not a request for visual approval.",
]
TABLE_H = 30 + len(TABLE_LINES) * 23

W = MARGIN * 2 + COLS * PANEL + (COLS - 1) * GAP
H = HEAD_H + sum(BAND_H + PANEL + CAP_H + GAP * 2 for _ in ROWS) + TABLE_H + MARGIN
sheet = Image.new("RGB", (W, H), BG)
dr = ImageDraw.Draw(sheet)

dr.rectangle([0, 0, W, HEAD_H - 18], fill=(15, 16, 19))
dr.text((MARGIN, 26), "LORD Z \u00b7 0.2.1 WRIST SOCKETS \u2014 WHAT THE CUT REMOVED",
        font=F_TITLE, fill=FG)
dr.text((MARGIN, 82),
        "builds/_work/lord-z-expedited/0.2.1-connectors/{left,right}/socket.blend"
        "     \u00b7     cut from " + L["left"]["source_body_path"],
        font=F_SUB, fill=DIM)
dr.text((MARGIN, 110),
        "sha256 " + L["left"]["source_body_sha256"] +
        "     \u00b7     seam  L %d v / %.3f mm   \u00b7   R %d v / %.3f mm" % (
            L["left"]["seam_vertices"], L["left"]["circumference_mm"],
            L["right"]["seam_vertices"], L["right"]["circumference_mm"]),
        font=F_SUB, fill=DIM)
dr.text((MARGIN, 140),
        "NOT A FINISHED CANDIDATE \u00b7 NOT A REQUEST FOR VISUAL APPROVAL \u2014 "
        "the hands are removed, not yet replaced",
        font=F_CAP, fill=ACC)

y = HEAD_H
for band, cells in ROWS:
    dr.line([(MARGIN, y + 6), (W - MARGIN, y + 6)], fill=(60, 62, 68), width=2)
    dr.text((MARGIN, y + 14), band, font=F_BAND, fill=ACC)
    y += BAND_H + GAP
    for i, (nm, cap) in enumerate(cells):
        x = MARGIN + i * (PANEL + GAP)
        try:
            im = Image.open(os.path.join(IMG, nm + ".png"))
        except FileNotFoundError:
            raise SystemExit("REFUSED: the board names %r and it is not on disk" % nm)
        im = flat(im.convert("RGBA")).resize((PANEL, PANEL), Image.LANCZOS)
        sheet.paste(im, (x, y))
        dr.rectangle([x, y, x + PANEL - 1, y + PANEL - 1], outline=(70, 72, 78))
        for k, line in enumerate(cap.split("\n")):
            dr.text((x + 4, y + PANEL + 6 + k * 19), line, font=F_CAP if k == 0 else F_SM,
                    fill=FG if k == 0 else DIM)
    y += PANEL + CAP_H + GAP

dr.line([(MARGIN, y + 4), (W - MARGIN, y + 4)], fill=(60, 62, 68), width=2)
y += 24
for line in TABLE_LINES:
    col = FG
    if line.strip().startswith(("SEAM ", "BOTH HANDS", "SOURCE BODY")):
        col = ACC
    dr.text((MARGIN, y), line, font=F_MONO, fill=col)
    y += 23

path = os.path.join(OUT, "BOARD-0.2.1-wrist-sockets.png")
sheet.save(path)
with open(os.path.join(OUT, "board.json"), "w", newline="\n") as fh:
    json.dump(report, fh, indent=2)
print("sheet %dx%d -> %s" % (W, H, path))
print(json.dumps(diffs, indent=2))
print("COMPOSE_OK")
