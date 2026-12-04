# -*- coding: utf-8 -*-
"""The annotated TARGET vs d45 sheet, with measured segment ratios.

Three registers, top to bottom:
  1. the bound target's wrists, landmarks drawn perpendicular to each
     arm's own axis (Lane A);
  2. d45's wrists, the same views;
  3. a SCALED BAR DIAGRAM of cuff / wrap / purple wrist, both
     normalised to the cuff-to-hand gap, which is the one anchor
     measurable on both and independent of the swollen wrist diameter.

The bars are the argument. Everything above them is so the bars can be
checked against pixels.
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SCR = Path(r"C:\Users\developer\AppData\Local\Temp\claude"
           r"\C--Projects-vrchat-avatar-factory"
           r"\2801771a-5866-4f35-80f3-7c1f3d762592\scratchpad")
D45 = Path(r"C:\Projects\vrchat-avatar-factory\builds\_work\lord-z-phase2"
           r"\lord-z-wrist-corrected-20260924T191000Z"
           r"\stage-wrist-corrected\boards")

SEG = {"cuff": (255, 170, 60), "wrap": (255, 235, 205),
       "purple wrist": (190, 120, 235), "hand": (150, 110, 190)}

# ---- MEASURED ------------------------------------------------------
# target: Lane A, axial px along each arm's own axis
# candidate: Lane B, mm along the limb axis, metallic-step cuff edges
DATA = {
    "TARGET viewer-left": {"cuff": 71.87, "wrap": 22.69, "purple": 22.14,
                           "flare": 0.981},
    "TARGET viewer-right": {"cuff": 67.97, "wrap": 28.07, "purple": 27.50,
                            "flare": 0.949},
    "d45 Left": {"cuff": 116.12, "wrap": 67.16, "purple": 16.58,
                 "flare": 1.079},
    "d45 Right": {"cuff": 125.98, "wrap": 70.81, "purple": 10.52,
                  "flare": 1.081},
}


def font(sz, bold=False):
    for n in (("segoeuib.ttf",) if bold else ()) + (
            "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(n, sz)
        except OSError:
            continue
    return ImageFont.load_default()


def fit(img, bw, bh):
    r = min(bw / img.width, bh / img.height)
    return img.resize((max(1, int(img.width * r)), max(1, int(img.height * r))),
                      Image.LANCZOS)


def main():
    W = 1680
    rows = []

    tgt = SCR / "target-annotated-wrists.png"
    if tgt.is_file():
        rows.append(("BOUND TARGET df1d9262 -- landmarks measured along "
                     "each arm's own axis", Image.open(tgt).convert("RGB")))

    tiles = []
    for name in ("corrected-wrist-Left-dorsal-textured.png",
                 "corrected-wrist-Right-dorsal-textured.png"):
        p = D45 / name
        if p.is_file():
            tiles.append(Image.open(p).convert("RGB"))
    if tiles:
        h = 420
        scaled = [fit(t, W // len(tiles), h) for t in tiles]
        strip = Image.new("RGB", (W, max(s.height for s in scaled)),
                          (18, 18, 20))
        x = 0
        for s in scaled:
            strip.paste(s, (x, 0))
            x += s.width
        rows.append(("CANDIDATE d45eec0c -- TECHNICAL_PASS, VISUAL_REFUSED",
                     strip))

    # ---- the bar diagram -------------------------------------------
    bh = 46
    gap = 26
    diag_h = len(DATA) * (bh + gap) + 150
    diag = Image.new("RGB", (W, diag_h), (18, 18, 20))
    d = ImageDraw.Draw(diag)
    f = font(19)
    fb = font(23, True)
    d.text((24, 18), "SEGMENTS NORMALISED TO THE CUFF-TO-HAND GAP "
                     "(wrap + purple wrist = 100%)", font=fb,
           fill=(255, 255, 255))
    d.text((24, 48), "the one anchor measurable on both, and independent "
                     "of the swollen wrist diameter", font=f,
           fill=(185, 185, 190))

    x0, x1 = 300, W - 300
    y = 96
    for label, v in DATA.items():
        total = v["wrap"] + v["purple"]
        d.text((24, y + 12), label, font=fb,
               fill=(255, 235, 140) if label.startswith("TARGET")
               else (140, 210, 255))
        cx = x0
        for key, val in (("wrap", v["wrap"]), ("purple wrist", v["purple"])):
            wpx = (val / total) * (x1 - x0)
            colour = SEG["wrap"] if key == "wrap" else SEG["purple wrist"]
            d.rectangle([cx, y, cx + wpx, y + bh], fill=colour)
            pct = 100.0 * val / total
            if wpx > 66:
                d.text((cx + 8, y + 13), "%s %.0f%%" % (key, pct), font=f,
                       fill=(30, 30, 35))
            cx += wpx
        d.text((x1 + 16, y + 13),
               "cuff:wrap %.2f   flare %.3f"
               % (v["cuff"] / v["wrap"], v["flare"]),
               font=f, fill=(225, 225, 230))
        y += bh + gap

    d.text((24, y + 6),
           "TARGET: wrap and purple wrist each take half the gap "
           "(50.6% / 50.5%, both arms).   d45: the wrap takes 80-87%.",
           font=f, fill=(255, 200, 200))
    d.text((24, y + 30),
           "FLARE = cuff max diameter / forearm diameter 10 mm above it. "
           "Target 0.95-0.98 (it hugs).  d45 1.08 (it bulges).",
           font=f, fill=(255, 200, 200))
    rows.append((None, diag))

    head = 52
    total_h = sum(r[1].height + (head if r[0] else 0) for r in rows) + 30
    sheet = Image.new("RGB", (W, total_h), (12, 12, 14))
    dd = ImageDraw.Draw(sheet)
    y = 10
    for title, img in rows:
        if title:
            dd.text((24, y + 14), title, font=font(26, True),
                    fill=(255, 255, 255))
            y += head
        sheet.paste(fit(img, W, img.height), (0, y))
        y += img.height
    out = SCR / "target-vs-d45-annotated.png"
    sheet.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
