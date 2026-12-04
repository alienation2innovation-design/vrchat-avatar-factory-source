"""PIL diagrams for the K2 bend-zone study (matplotlib is not installed).

``python -m tools.af.bendzone_plot --in <k2 dir> --out <dir>``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK = (30, 30, 30)
GRID = (222, 222, 222)
BG = (255, 255, 255)
C_BASE = (20, 20, 20)
C_A = (0, 114, 178)
C_B = (213, 94, 0)
C_W = (0, 158, 115)
C_CUFF = (204, 121, 167)
C_BONE = (230, 159, 0)


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Axes:
    def __init__(self, img, box, xlim, ylim, title="", xlabel="", ylabel="", yticks=True):
        self.d = ImageDraw.Draw(img)
        self.box, self.xlim, self.ylim = box, xlim, ylim
        x0, y0, x1, y1 = box
        d = self.d
        f, fs = _font(13), _font(11)
        d.rectangle(box, outline=INK)
        for xv in np.arange(np.ceil(xlim[0] / 50) * 50, xlim[1] + 1, 50):
            X = self.X(xv)
            d.line([(X, y0), (X, y1)], fill=GRID)
            d.text((X - 10, y1 + 3), "%d" % xv, fill=INK, font=fs)
        for yv in (np.linspace(ylim[0], ylim[1], 6) if yticks else []):
            Y = self.Y(yv)
            d.line([(x0, Y), (x1, Y)], fill=GRID)
            d.text((x0 - 34, Y - 7), ("%g" % round(yv, 2)), fill=INK, font=fs)
        d.text((x0, y0 - 20), title, fill=INK, font=f)
        d.text(((x0 + x1) // 2 - 60, y1 + 20), xlabel, fill=INK, font=fs)
        d.text((x0 - 34, y0 - 16), ylabel, fill=INK, font=fs)

    def X(self, v):
        x0, _, x1, _ = self.box
        return x0 + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (x1 - x0)

    def Y(self, v):
        _, y0, _, y1 = self.box
        return y1 - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (y1 - y0)

    def line(self, xs, ys, color, width=2):
        pts = [(self.X(x), self.Y(y)) for x, y in zip(xs, ys) if y is not None and np.isfinite(y)]
        if len(pts) > 1:
            self.d.line(pts, fill=color, width=width)

    def vline(self, x, color, label="", dy=0, width=2):
        X = self.X(x)
        self.d.line([(X, self.box[1]), (X, self.box[3])], fill=color, width=width)
        if label:
            self.d.text((X + 3, self.box[1] + 3 + dy), label, fill=color, font=_font(11))

    def band(self, x0, x1, color, alpha=40):
        ov = Image.new("RGBA", (int(self.box[2] - self.box[0]) + 1, int(self.box[3] - self.box[1]) + 1), color + (alpha,))
        return ov, (int(self.X(x0)), int(self.box[1])), (int(self.X(x1)), int(self.box[3]))


def _shade(img, ax, x0, x1, color, alpha=45):
    X0, X1 = int(ax.X(x0)), int(ax.X(x1))
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(ov).rectangle([X0, int(ax.box[1]) + 1, X1, int(ax.box[3]) - 1], fill=color + (alpha,))
    img.paste(Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB"))


def bend_vs_arc(base, zones, cf, out_path, pose="90"):
    """Cumulative bend (deg) against rest arc, both arms; bone elbow, cuff
    rim, weight blend and the 10/50/90 % stations marked; counterfactual
    curves (weights-only c=180/L=90, joint move d=-40) overlaid."""
    W, H = 1100, 960
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 10), "Where the posed skin bends: cumulative bend vs arc from the shoulder joint (elbow_ladder %s deg)" % pose,
           fill=INK, font=_font(15))
    for k, side in enumerate(("Left", "Right")):
        y0 = 70 + k * 450
        m = base[pose][side]
        prof = m["swing_profile"]
        z = zones[side]
        ax = Axes(img, (70, y0, 1060, y0 + 330), (0, 370), (0, 100), "%s arm" % side, "arc from the UpperArm head (mm)", "deg")
        b = z["body"]
        _shade(img, ax, 0, b["rigid_end"], C_W, 40)                                   # rigid upper arm
        _shade(img, ax, b["chain_first_above_0.01"], b["chain_full_above_0.99"], C_A, 30)   # weight blend
        _shade(img, ax, z["cuff_rim"]["p1"], z["cuff_rim"]["max"], C_CUFF, 30)
        ax = Axes(img, (70, y0, 1060, y0 + 330), (0, 370), (0, 100), "%s arm" % side, "arc from the UpperArm head (mm)", "deg")
        ax.line(prof["s"], prof["deg"], C_BASE, 3)
        for key, colr, tag in (("a", C_A, "weights only c=180 L=90"), ("b", C_B, "joint moved d=-40")):
            c = cf[side][key]
            ax.line(c["s"], c["deg"], colr, 2)
        st = m["swing"]["stations"]
        for f in ("0.1", "0.5", "0.9"):
            if st[f] is not None:
                X, Y = ax.X(st[f]), ax.Y(float(f) * m["swing"]["plateau_deg"])
                d.ellipse([X - 5, Y - 5, X + 5, Y + 5], outline=C_BASE, fill=(255, 255, 255), width=2)
                d.text((X + 8, Y - 6), "%d%% @ %d" % (int(float(f) * 100), round(st[f])), fill=C_BASE, font=_font(11))
        ax.vline(z["bones_s"]["LowerArm"], C_BONE, "bone elbow %.0f" % z["bones_s"]["LowerArm"], 0)
        ax.vline(z["cuff_rim"]["p1"], C_CUFF, "cuff rim %.0f" % z["cuff_rim"]["p1"], 16)
        ax.vline(z["bones_s"]["Hand"], (120, 120, 120), "wrist bone", 0, 1)
        # weight of UpperArm as a thin dotted profile (scaled to 0..100)
        cen, tab = z["body"]["centres"], z["body"]["table"]
        wu = [(c, 100 * r[0]) for c, r in zip(cen, tab) if r[0] >= 0]
        for (xa, ya), (xb, yb) in zip(wu[:-1], wu[1:]):
            if int(xa) % 8 < 4:
                d.line([(ax.X(xa), ax.Y(ya)), (ax.X(xb), ax.Y(yb))], fill=(120, 120, 120), width=1)
        ly = y0 + 375
        items = [(C_BASE, "today's skin"), (C_A, "weights-only c=180 L=90"), (C_B, "joint moved d=-40 mm"),
                 ((120, 120, 120), "UpperArm weight x100 (dotted)")]
        lx = 80
        for colr, tx in items:
            d.line([(lx, ly + 7), (lx + 26, ly + 7)], fill=colr, width=3)
            d.text((lx + 32, ly), tx, fill=INK, font=_font(11))
            lx += 32 + 8 * len(tx) + 30
        ly += 18
        d.rectangle([80, ly, 96, ly + 10], fill=(200, 235, 222))
        d.text((100, ly - 2), "rigid upper arm (UpperArm weight >= 0.99)", fill=INK, font=_font(11))
        d.rectangle([390, ly, 406, ly + 10], fill=(205, 225, 240))
        d.text((410, ly - 2), "weight blend (forearm chain 0.01..0.99)", fill=INK, font=_font(11))
        d.rectangle([700, ly, 716, ly + 10], fill=(240, 220, 232))
        d.text((720, ly - 2), "cuff mesh extent", fill=INK, font=_font(11))
    img.save(out_path)


def ladder_overlay(base, zones, out_path, side="Left"):
    """Normalised cumulative bend at 45/90/120 with the same markers."""
    W, H = 1100, 470
    img = Image.new("RGB", (W, H), BG)
    ImageDraw.Draw(img).text((40, 10), "%s arm: normalised bend at three flexions (rest arc from the shoulder joint)" % side,
                             fill=INK, font=_font(15))
    z = zones[side]
    ax = Axes(img, (70, 60, 1060, 390), (0, 370), (0, 1.05), "", "arc (mm)", "fraction of plateau")
    cols = {"45": C_A, "90": C_BASE, "120": C_B}
    for pose, colr in cols.items():
        prof = base[pose][side]["swing_profile"]
        pl = base[pose][side]["swing"]["plateau_deg"]
        ax.line(prof["s"], [None if v is None else v / pl for v in prof["deg"]], colr, 2)
    ax.vline(z["bones_s"]["LowerArm"], C_BONE, "bone elbow", 0)
    ax.vline(z["cuff_rim"]["p1"], C_CUFF, "cuff rim", 16)
    lx = 80
    for pose, colr in cols.items():
        ImageDraw.Draw(img).line([(lx, 420), (lx + 26, 420)], fill=colr, width=3)
        ImageDraw.Draw(img).text((lx + 32, 413), "%s deg" % pose, fill=INK, font=_font(11))
        lx += 110
    img.save(out_path)


def tradeoff_bars(scan, base, zones, out_path, pose="90", side="Left"):
    """Weights-only grid: each (c, L) as a bar 10..90 % with its 50 % tick;
    cuff rim and today's bar for reference."""
    rows = [r for r in scan["a_resplit"] if r["side"] == side]
    rows.sort(key=lambda r: (r["c"], r["L"]))
    W, H = 1100, 90 + 16 * len(rows) + 60
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 10), "%s arm, %s deg: bend zone (10..90%%) per re-split (c centre, L width) vs cuff rim" % (side, pose),
           fill=INK, font=_font(15))
    ax = Axes(img, (170, 50, 1060, H - 50), (80, 320), (0, len(rows)), "", "arc (mm)", "", yticks=False)
    z = zones[side]
    ax.vline(z["cuff_rim"]["p1"], C_CUFF, "cuff rim", 0)
    ax.vline(z["bones_s"]["LowerArm"], C_BONE, "bone elbow", 14)
    bz = base[pose][side]["swing"]["stations"]
    y = 0
    for r in rows:
        m = r["poses"][pose]["swing"]
        st = m["stations"]
        yy = ax.Y(len(rows) - y - 0.5)
        if st.get("0.1") is not None and st.get("0.9") is not None:
            d.rectangle([ax.X(st["0.1"]), yy - 5, ax.X(st["0.9"]), yy + 5], fill=(150, 190, 225))
            d.line([(ax.X(st["0.5"]), yy - 7), (ax.X(st["0.5"]), yy + 7)], fill=C_BASE, width=2)
        d.text((10, yy - 7), "c%3d L%3d x%d s%d" % (r["c"], r["L"], r["poses"][pose]["cuff_body_pairs"],
                                                     r["poses"][pose]["body_self_pairs"]), fill=INK, font=_font(11))
        y += 1
    yy = ax.Y(len(rows) + 0.0)
    d.rectangle([ax.X(bz["0.1"]), ax.box[1] - 12, ax.X(bz["0.9"]), ax.box[1] - 4], fill=C_BASE)
    d.text((ax.X(bz["0.9"]) + 6, ax.box[1] - 16), "today", fill=C_BASE, font=_font(11))
    img.save(out_path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--curves", required=True, help="counterfactual swing curves json (bendzone_run --curves)")
    a = ap.parse_args(argv)
    d = json.loads((Path(a.inp) / "scan.json").read_text(encoding="utf-8"))
    base, zones, scan = d["baseline"]["poses"], d["zones"], d["scan"]
    cf = json.loads(Path(a.curves).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bend_vs_arc(base, zones, cf, out / "k2-bend-vs-arc-90.png")
    ladder_overlay(base, zones, out / "k2-ladder-normalised-left.png", "Left")
    ladder_overlay(base, zones, out / "k2-ladder-normalised-right.png", "Right")
    tradeoff_bars(scan, base, zones, out / "k2-resplit-tradeoff-left-90.png", "90", "Left")
    tradeoff_bars(scan, base, zones, out / "k2-resplit-tradeoff-right-90.png", "90", "Right")
    print("PLOTS_OK", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
