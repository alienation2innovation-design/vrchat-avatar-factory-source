# -*- coding: utf-8 -*-
"""LANE A part 3 -- draw the landmarks on the target so they can be checked.

Every line is drawn PERPENDICULAR TO THE ARM'S OWN AXIS at the axial
position the measurement used, so a wrong landmark is visible as a line
in the wrong place rather than hidden in a table.
"""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC = (r"C:\Projects\vrchat-avatar-factory\assets\reference\lord-beeruz"
       r"\lord-z-final-target-2026-09-24.png")
SCR = Path(r"C:\Users\developer\AppData\Local\Temp\claude"
           r"\C--Projects-vrchat-avatar-factory"
           r"\2801771a-5866-4f35-80f3-7c1f3d762592\scratchpad")

MARK = {
    "cuff proximal": (255, 90, 90),
    "cuff distal": (255, 170, 60),
    "wrap distal": (120, 220, 255),
    "wrist": (255, 90, 220),
    "hand root": (120, 255, 150),
}


def font(sz):
    for n in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(n, sz)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    lm = json.loads((SCR / "target-landmarks.json").read_text(
        encoding="utf-8"))
    q = json.loads((SCR / "target-quantities.json").read_text(
        encoding="utf-8"))
    base = Image.open(SRC).convert("RGB")
    d = ImageDraw.Draw(base)
    f = font(17)
    fbig = font(24)

    crops = {}
    for label, arm in lm["arms"].items():
        if "UNMEASURED" in arm:
            continue
        qa = q["arms"].get(label, {})
        scale = float(arm["axial_scale_px_per_x"])
        ext = float(arm["traced_from_extremity_x"])
        prof = sorted(arm["width_profile"], key=lambda r: abs(r["x"] - ext))
        axial = [abs(r["x"] - ext) * scale for r in prof]
        ang = math.radians(float(arm["arm_angle_deg_from_horizontal"]))
        # perpendicular direction in image space
        px_, py_ = -math.sin(ang), math.cos(ang)

        bands = qa.get("bands_distal_to_proximal") or []
        cuffs = [b for b in bands if b["class"] == "cuff"]
        pales = [b for b in bands if b["class"] == "pale"]
        marks = {}
        if cuffs:
            marks["cuff distal"] = cuffs[0][
                "axial_from_extremity_mm_px"][0]
            marks["cuff proximal"] = cuffs[0][
                "axial_from_extremity_mm_px"][1]
        if pales:
            marks["wrap distal"] = pales[0][
                "axial_from_extremity_mm_px"][0]
        for key, src in (("wrist", "wrist"), ("hand root", "hand_root")):
            v = (qa.get(src) or {}).get("axial_px_from_extremity")
            if v is not None:
                marks[key] = float(v)

        xs = [r["x"] for r in prof]
        cys = [r["cy"] for r in prof]

        def at(a_px):
            best = min(range(len(axial)), key=lambda i: abs(axial[i] - a_px))
            return xs[best], cys[best], prof[best]["width_px"]

        for name, a_px in marks.items():
            x0, y0, wpx = at(a_px)
            half = wpx * 0.75
            p1 = (x0 - px_ * half, y0 - py_ * half)
            p2 = (x0 + px_ * half, y0 + py_ * half)
            d.line([p1, p2], fill=MARK[name], width=3)
            tx = p2[0] + (10 if label == "viewer_right" else -150)
            d.text((tx, p2[1] - 8), name, font=f, fill=MARK[name])

        # crop box around the distal half of the arm
        keep = [i for i in range(len(axial)) if axial[i] <= 230]
        bx = [xs[i] for i in keep]
        by = [cys[i] for i in keep]
        pad = 55
        crops[label] = (int(min(bx) - pad), int(min(by) - pad),
                        int(max(bx) + pad), int(max(by) + pad))

    base.save(SCR / "target-annotated-full.png")

    # enlarged crops side by side
    tiles = []
    for label, box in crops.items():
        c = base.crop(box)
        s = 2 if max(c.size) < 380 else 1
        if s > 1:
            c = c.resize((c.width * s, c.height * s), Image.LANCZOS)
        tiles.append((label, c))
    if tiles:
        wsum = sum(t.width for _, t in tiles)
        hmax = max(t.height for _, t in tiles)
        head = 96
        sheet = Image.new("RGB", (wsum, hmax + head), (18, 18, 20))
        x = 0
        for label, t in tiles:
            sheet.paste(t, (x, head))
            dd = ImageDraw.Draw(sheet)
            dd.text((x + 10, head - 26), label, font=fbig,
                    fill=(255, 235, 140))
            x += t.width
        dd = ImageDraw.Draw(sheet)
        dd.text((10, 8), "BOUND TARGET df1d9262 -- measured landmarks",
                font=fbig, fill=(255, 255, 255))
        lx = 10
        for name, colour in MARK.items():
            dd.rectangle([lx, 44, lx + 16, 58], fill=colour)
            dd.text((lx + 22, 42), name, font=f, fill=(225, 225, 230))
            lx += 150
        sheet.save(SCR / "target-annotated-wrists.png")
        print("wrote", SCR / "target-annotated-wrists.png")
    print("wrote", SCR / "target-annotated-full.png")


if __name__ == "__main__":
    main()
