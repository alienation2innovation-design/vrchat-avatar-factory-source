# -*- coding: utf-8 -*-
"""LANE A -- target landmarking, with the classification SHOWN.

Gary's correction: the 0.8665 and 0.9400 ratios are not accepted until
an annotation proves they describe the intended regions. They were also
not independent evidence -- wrap/gap is algebraically fixed by the same
two pixel counts that produced wrap/thickness and gap/thickness, so
"0.8665/0.9400 = 0.9218" restated an input rather than confirming it.

So this does three things and claims nothing else:
  1. traces each arm along its OWN axis, not along image rows;
  2. classifies every pixel in the arm and WRITES THE OVERLAY OUT, so
     what was called cuff, wrap, purple wrist and hand is visible;
  3. reports the full proximodistal SEQUENCE of bands, because each arm
     carries two garment bands -- an upper-arm band and the forearm
     cuff -- and a measurement that confuses them is worthless.

Anything it cannot locate is reported UNMEASURED with the reason.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC = (r"C:\Projects\vrchat-avatar-factory\assets\reference\lord-beeruz"
       r"\lord-z-final-target-2026-09-24.png")
OUT = Path(r"C:\Users\developer\AppData\Local\Temp\claude"
           r"\C--Projects-vrchat-avatar-factory"
           r"\2801771a-5866-4f35-80f3-7c1f3d762592\scratchpad")

CLASS_COLOUR = {
    "dark": (25, 25, 30),
    "gold": (245, 200, 40),
    "green": (60, 220, 90),
    "purple": (190, 120, 235),
    "pale": (255, 232, 200),
    "pink": (240, 110, 140),
    "grey": (150, 150, 155),
    "other": (255, 0, 255),
}
#: what counts as the black/gold/green garment
CUFF_CLASSES = ("dark", "gold", "green")


def classify(rgb):
    r, g, b = [float(x) for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    v, c = mx, mx - mn
    if v < 0.16:
        return "dark"
    if c < 0.06:
        return "grey"
    if mx == r:
        h = ((g - b) / c) % 6
    elif mx == g:
        h = (b - r) / c + 2
    else:
        h = (r - g) / c + 4
    h *= 60.0
    s = c / max(v, 1e-6)
    if 250 <= h <= 330 and s > 0.10:
        return "purple"
    if 70 <= h < 170:
        return "green"
    if 35 <= h < 70:
        return "gold"
    if 20 <= h < 35:
        return "pale" if v > 0.62 else "gold"
    if (h < 20 or h > 330) and v > 0.62 and s < 0.42:
        return "pale"
    if h < 20 or h > 330:
        return "pink"
    return "other"


def main():
    im = Image.open(SRC).convert("RGB")
    a = np.asarray(im).astype(np.float32) / 255.0
    h, w, _ = a.shape
    bg = a[2, 2, :]
    vis = np.abs(a - bg).max(axis=2) > 0.06

    cols = np.where(vis.any(axis=0))[0]
    rows = np.where(vis.any(axis=1))[0]
    x_lo, x_hi = int(cols.min()), int(cols.max())
    y_lo, y_hi = int(rows.min()), int(rows.max())
    cx = (x_lo + x_hi) // 2

    report = {
        "source": SRC,
        "image_px": [w, h],
        "subject_bbox_px": {"x": [x_lo, x_hi], "y": [y_lo, y_hi]},
        "note_bottom_cropped": bool(y_hi >= h - 1),
        "arms": {},
    }

    # classification raster for the overlay
    klass = np.full((h, w), "", dtype=object)
    for y in range(y_lo, min(y_hi + 1, h)):
        row_vis = vis[y]
        xs = np.nonzero(row_vis)[0]
        for x in xs:
            klass[y, x] = classify(a[y, x])

    overlay = Image.new("RGB", (w, h), (18, 18, 20))
    op = overlay.load()
    for y in range(h):
        for x in range(w):
            k = klass[y, x]
            if k:
                op[x, y] = CLASS_COLOUR.get(k, (255, 0, 255))

    # ---- trace each arm along its own axis --------------------------
    # SEED FROM THE EXTREMITY, NOT THE MIDDLE.
    #
    # A first version started beside the torso and followed the
    # nearest-centre run inward-out; it locked onto the TORSO (581 px
    # wide) and called it cuff, and the right arm failed outright. At
    # the outermost column of the subject the only pixels present are
    # the hand, so that seed is unambiguous. Trace inward from there and
    # stop when the run widens into the body.
    for label, direction in (("viewer_left", +1), ("viewer_right", -1)):
        # direction is the direction of travel PROXIMALLY (toward torso)
        x_start = (x_lo + 1) if direction > 0 else (x_hi - 1)
        x_end = cx
        step = direction

        centres, widths, xs_used = [], [], []
        stopped = None
        for x in range(x_start, x_end, step):
            col = np.nonzero(vis[:, x])[0]
            if len(col) == 0:
                continue
            runs, start, prev = [], col[0], col[0]
            for r in col[1:]:
                if r != prev + 1:
                    runs.append((start, prev))
                    start = r
                prev = r
            runs.append((start, prev))
            if centres:
                pick = min(runs, key=lambda q: abs((q[0] + q[1]) / 2.0
                                                   - centres[-1]))
            else:
                pick = max(runs, key=lambda q: q[1] - q[0])
            cy = (pick[0] + pick[1]) / 2.0
            wpx = pick[1] - pick[0] + 1
            if centres and abs(cy - centres[-1]) > 14:
                stopped = "centre jumped %.1f px at x=%d" % (
                    abs(cy - centres[-1]), x)
                break
            if len(widths) > 25:
                med = float(np.median(widths[-25:]))
                if wpx > 3.0 * med:
                    stopped = ("run widened to %d px against a running "
                               "median of %.1f at x=%d -- the torso"
                               % (wpx, med, x))
                    break
            centres.append(cy)
            widths.append(wpx)
            xs_used.append(x)

        if len(xs_used) < 60:
            report["arms"][label] = {
                "UNMEASURED": "arm trace found only %d columns"
                              % len(xs_used),
                "trace_stopped_because": stopped}
            continue

        xs_arr = np.array(xs_used, dtype=np.float64)
        cy_arr = np.array(centres, dtype=np.float64)
        wd_arr = np.array(widths, dtype=np.float64)
        slope, intercept = np.polyfit(xs_arr, cy_arr, 1)
        angle = float(np.degrees(np.arctan(slope)))
        axial_scale = float(np.sqrt(1.0 + slope ** 2))   # px along / px in x

        # classify each cross-section by majority over its middle 60%
        seq = []
        for i, x in enumerate(xs_used):
            cyi = cy_arr[i]
            half = wd_arr[i] / 2.0
            y0 = int(round(cyi - 0.6 * half))
            y1 = int(round(cyi + 0.6 * half))
            counts = {}
            for y in range(max(y0, 0), min(y1 + 1, h)):
                k = klass[y, x]
                if k:
                    counts[k] = counts.get(k, 0) + 1
            if not counts:
                continue
            top = max(counts, key=counts.get)
            seq.append({"x": int(x), "cy": float(cyi),
                        "width_px": float(wd_arr[i]),
                        "class": top,
                        "share": counts[top] / max(sum(counts.values()), 1),
                        "counts": counts})

        # compress into bands of >= 4 consecutive columns
        bands, cur = [], None
        for row in seq:
            k = "cuff" if row["class"] in CUFF_CLASSES else row["class"]
            if cur and cur["class"] == k:
                cur["to_x"] = row["x"]
                cur["n"] += 1
                cur["widths"].append(row["width_px"])
            else:
                if cur and cur["n"] >= 4:
                    bands.append(cur)
                cur = {"class": k, "from_x": row["x"], "to_x": row["x"],
                       "n": 1, "widths": [row["width_px"]]}
        if cur and cur["n"] >= 4:
            bands.append(cur)

        for b in bands:
            b["axial_px"] = abs(b["to_x"] - b["from_x"]) * axial_scale + 1
            b["width_mean_px"] = float(np.mean(b["widths"]))
            b["width_max_px"] = float(np.max(b["widths"]))
            del b["widths"]

        bands = list(reversed(bands))   # report proximal -> distal
        report["arms"][label] = {
            "columns_traced": len(xs_used),
            "trace_stopped_because": stopped,
            "traced_from_extremity_x": int(x_start),
            "x_range": [int(min(xs_used)), int(max(xs_used))],
            "arm_angle_deg_from_horizontal": round(angle, 3),
            "axial_scale_px_per_x": round(axial_scale, 5),
            "band_sequence_proximal_to_distal": bands,
            "width_profile": [{"x": int(r["x"]),
                               "cy": round(r["cy"], 2),
                               "width_px": round(r["width_px"], 1),
                               "class": r["class"]} for r in seq],
        }

    # ---- write the overlay and a legend -----------------------------
    d = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("segoeui.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    y = 8
    d.text((8, y), "PIXEL CLASSIFICATION -- this is what was measured",
           font=font, fill=(255, 255, 255))
    y += 24
    for name, colour in CLASS_COLOUR.items():
        d.rectangle([8, y, 26, y + 14], fill=colour)
        d.text((32, y - 2), name, font=font, fill=(230, 230, 235))
        y += 20
    overlay.save(OUT / "target-classification-overlay.png")

    (OUT / "target-landmarks.json").write_text(
        json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    print("AF_TL2_BEGIN")
    slim = {"image_px": report["image_px"],
            "subject_bbox_px": report["subject_bbox_px"],
            "arms": {k: ({kk: vv for kk, vv in v.items()
                          if kk != "width_profile"})
                     for k, v in report["arms"].items()}}
    print(json.dumps(slim, indent=1, default=float))
    print("AF_TL2_END")


if __name__ == "__main__":
    main()
