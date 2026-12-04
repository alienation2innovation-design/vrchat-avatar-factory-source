"""Diagnostic placement board: front / side / back, pack imagery (top row) and the actual body lod-z2 with candidate rims and sash-band placements (bottom row).

Every overlay is a DIAGNOSTIC drawing, not a candidate render and not geometry.  Run from the repo root:
    python -I docs/r14/evidence/f4/placement/scripts/placement_board.py OUT.png

Pack rows are mapped to body z by TWO body landmarks per view (cuff bottom 0.165, navel 1.058): the pack figure's proportions differ from the lod-z2 body by about
10 percent over cuff-to-navel, so a scale from total height would misplace the waist.  z in the top row is therefore z of the body landmark frame, accurate near the waist
to the reading error (+-5 px) and the 5 percent scale.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from PIL import Image

PACK = "assets/reference/lord-z/outfit-packs/void-pharaoh-v1/"
SHIP = "C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/"
BODY = "C:/s/z1/lod-z2.npz"
Z_CUFF, Z_NAVEL = 0.165, 1.058
K = 1.469    # A_left / A_back are 1152 px wide, A_front 784 px: same figure, scale 1.469
# view: (file, cuff row, navel row, centre column)   rows are read on the images (front: navel mark 417, anklet bottom 995)
VIEWS = {
    "front": ("A_front.jpg", 995.0, 417.0, 392),
    "side": ("A_left.jpg", 995.0 * K, 417.0 * K, 560),
    "back": ("A_back.jpg", 995.0 * K, 417.0 * K, 576),
}
# measured band rows on the pack (original pixel grid of each view): (label, column, band top row, band hem row or None)
BAND = {
    "front": [("hip L", 340, 431, None), ("front dip", 400, 439, None), ("hip R", 440, 429, 476)],
    "back": [("back L", 520, 613, 694), ("back c", 580, 617, 690), ("back R", 670, 614, 679)],
    "side": [("front", 495, 635, None), ("back (hem only)", 620, None, 701)],
}
D_RIM, F4_RIM, REC_RIM = 0.897, 1.0656, 1.010
MAP_BAND = (1.0385, 1.165)      # landmark map (writer): hem centre .. top
PACK_BAND = (0.976, 1.040)      # pack-fitted black band, centre values (hem .. top)


def zfun(view):
    _, cuff_row, navel_row, _ = VIEWS[view]
    ppm = (cuff_row - navel_row) / (Z_NAVEL - Z_CUFF)
    return (lambda row: Z_CUFF + (cuff_row - row) / ppm), ppm


def pack_panel(ax, view, zlo, zhi):
    f, cuff_row, _, cc = VIEWS[view]
    im = Image.open(PACK + f).convert("RGB")
    zf, ppm = zfun(view)
    r0 = cuff_row - (zhi - Z_CUFF) * ppm
    r1 = cuff_row - (zlo - Z_CUFF) * ppm
    half = 0.22 * ppm
    crop = im.crop((int(cc - half), int(r0), int(cc + half), int(r1)))
    ax.imshow(np.asarray(crop), extent=(-0.22, 0.22, zlo, zhi), aspect="equal")
    for lab, col, top, hem in BAND[view]:
        x = (col - cc) / ppm
        if top is not None:
            ax.plot([x], [zf(top)], "o", ms=4, color="#00e5ff")
        if hem is not None:
            ax.plot([x], [zf(hem)], "s", ms=4, color="#ff4081")
    ax.axhline(Z_NAVEL, color="w", ls="--", lw=0.8)
    ax.set_xlim(-0.22, 0.22)
    ax.set_ylim(zlo, zhi)


def draw_mesh(ax, view, Vv, Ff, color, alpha, zlo, zhi):
    ax_x = 1 if view == "side" else 0
    sign = -1 if view == "back" else 1
    P = Vv[:, [ax_x, 2]].copy()
    P[:, 0] *= sign
    n = np.cross(Vv[Ff[:, 1]] - Vv[Ff[:, 0]], Vv[Ff[:, 2]] - Vv[Ff[:, 0]])
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    cam = {"front": np.array([0, -1.0, 0]), "back": np.array([0, 1.0, 0]), "side": np.array([1.0, 0, 0])}[view]
    zc = Vv[Ff][:, :, 2].mean(1)
    xc = np.abs(Vv[Ff][:, :, 0].mean(1))
    m = ((n @ cam) > -0.2) & (zc > zlo - 0.05) & (zc < zhi + 0.05) & (xc < (0.6 if view == "side" else 0.3))
    lam = np.clip(n[m] @ (cam * 0.6 + np.array([0.3, 0.2, 0.6])), 0, 1)
    col = np.array(matplotlib.colors.to_rgb(color))[None, :] * (0.45 + 0.55 * lam[:, None])
    depth = (Vv[Ff[m]] @ cam).mean(1)
    o = np.argsort(depth)
    fc = np.concatenate([col[o], np.full((len(o), 1), alpha)], 1)
    ax.add_collection(PolyCollection(P[Ff[m]][o], facecolors=fc, edgecolors="none"))


def guides(ax):
    xl = ax.get_xlim()
    w = xl[1] - xl[0]
    ax.axhline(Z_NAVEL, color="k", ls="--", lw=0.7)
    ax.text(xl[1] - 0.005 * w, Z_NAVEL + 0.003, "navel 1.058 (measured)", fontsize=5.4, ha="right", va="bottom")
    ax.add_patch(Rectangle((xl[0], PACK_BAND[0]), w, PACK_BAND[1] - PACK_BAND[0], fc="none", ec="#00acc1", lw=1.3))
    ax.text(xl[1] - 0.005 * w, PACK_BAND[0] - 0.002, "pack-fitted black band %.3f-%.3f" % PACK_BAND, fontsize=5.4, ha="right", va="top", color="#006064")
    ax.add_patch(Rectangle((xl[0], MAP_BAND[0]), w, MAP_BAND[1] - MAP_BAND[0], fc="none", ec="#ff6d00", lw=1.0, ls=":"))
    ax.text(xl[0] + 0.005 * w, MAP_BAND[1] - 0.003, "landmark-map sash %.3f-%.3f" % MAP_BAND, fontsize=5.4, va="top", color="#e65100")
    # coverage gaps (diagnostic shading): bare skin under the pack band from D's rim; trouser fabric standing above the band top from f4's rim
    ax.add_patch(Rectangle((xl[0], D_RIM), w, PACK_BAND[0] - D_RIM, fc="#d50000", ec="none", alpha=0.22))
    ax.add_patch(Rectangle((xl[0], PACK_BAND[1]), w, F4_RIM - PACK_BAND[1], fc="#aa00ff", ec="none", alpha=0.22))
    ax.text(xl[1] - 0.005 * w, (D_RIM + PACK_BAND[0]) / 2, "D: %.0f mm bare below band" % ((PACK_BAND[0] - D_RIM) * 1000), fontsize=5.4, ha="right", va="center", color="#b71c1c")
    ax.text(xl[1] - 0.005 * w, (PACK_BAND[1] + F4_RIM) / 2 + 0.004, "f4: rim %.0f mm above band top" % ((F4_RIM - PACK_BAND[1]) * 1000), fontsize=5.4, ha="right", va="center", color="#6a1b9a")
    for z, c, lab, dy in ((D_RIM, "#d50000", "D rim 0.897 (Gary: far down the waist)", 0.003), (F4_RIM, "#aa00ff", "f4 rim 1.0656", 0.003), (REC_RIM, "#00a000", "recommended rim 1.010", -0.003)):
        ax.axhline(z, color=c, lw=1.4)
        ax.text(xl[0] + 0.005 * w, z + dy, lab, fontsize=5.4, color=c, va="bottom" if dy > 0 else "top")


def main(out):
    b = np.load(BODY)
    V, F = b["V"], b["F"]
    t4 = np.load(SHIP + "pieces-f4/trousers.npz")
    zlo, zhi = 0.86, 1.18
    fig, axs = plt.subplots(2, 3, figsize=(11.5, 5.9), dpi=150)
    names = {"front": "A_front", "side": "A_left", "back": "A_back"}
    for j, view in enumerate(("front", "side", "back")):
        pack_panel(axs[0, j], view, zlo, zhi)
        axs[0, j].set_title("%s: approved pack view %s, cuff+navel registered" % (view, names[view]), fontsize=7)
        ax = axs[1, j]
        draw_mesh(ax, view, V, F, "#b39ddb", 1.0, zlo, zhi)
        draw_mesh(ax, view, t4["V"], t4["F"], "#2e8b57", 0.55, zlo, zhi)
        ax.set_xlim(-0.22, 0.27 if view == "side" else 0.22)
        ax.set_ylim(zlo, zhi)
        ax.set_aspect("equal")
        guides(ax)
        ax.set_title("%s: lod-z2 body + f4 trousers (green) + diagnostic guides" % view, fontsize=7)
        for r in (0, 1):
            axs[r, j].tick_params(labelsize=5)
    for ax in axs[0]:
        ax.set_ylabel("z in body landmark frame (m)", fontsize=6)
    fig.suptitle("Lord Z waist placement: DIAGNOSTIC overlay (not a candidate render). Pack-fitted band measured on the pack views; rim lines are candidate placements.", fontsize=8)
    fig.text(0.5, 0.005, "cyan dots = band top read on the pack, magenta squares = band hem read on the pack (only where the band edge is visible). Body = lod-z2 sha 84d2d545. "
             "Trousers = pieces-f4 e373b63d (rim 1.0656).", fontsize=6, ha="center")
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
