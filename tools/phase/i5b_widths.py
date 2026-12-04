"""v5h I5b: three-way width table (plate mask, candidate, source mesh) per region window and plate at 5 heights, world mm via cameras.json.
python -m tools.phase.i5b_widths <geom_dir> <out_json>"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import plate_silhouette as PS, reference_images as RI  # noqa: E402
from tools.c007_rev7_gates import master_source  # noqa: E402

REGIONS = {"thighs": (0.62, 0.95), "lower-legs": (0.12, 0.50), "tail": (0.30, 0.80)}


def row_width(mask, zz, view, cams, xlo, xhi):
    """Width (mm) of the mask in the row of world height zz, counting only columns whose world x lies in [xlo, xhi] (front/back views) - for side views the whole leg depth."""
    mm = cams["views"][view]["millimetres_per_pixel"]
    py = int(round(RI.project(np.array([[0, 0, zz]]), view, cams)[0][1]))
    px = RI.project(np.array([[xlo, 0, zz], [xhi, 0, zz]]), view, cams)[:, 0]
    a, b = int(min(px)), int(max(px))
    return float(mask[py, max(a, 0):b].sum() * mm)


def main(geom, out):
    cams = RI.binding()["cameras"]
    z = np.load(Path(geom) / "asm-v5.npz")
    Vc, Fc = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    mv, mf = master_source()
    Vs, Fs = np.asarray(mv, float), np.asarray(mf, np.int64).reshape(-1, 3)
    plates = {v: binary_erosion(np.asarray(Image.open(RI.BLUEPRINT / f"mask-{v}-body-only.png").convert("L")) > 127, iterations=PS.MASK_MARGIN_PX) for v in ("front", "left")}
    cand = {v: PS.rasterize(Vc, Fc, v, cams) for v in plates}
    src = {v: PS.rasterize(Vs, Fs, v, cams) for v in plates}
    xr = {"thighs": (0.02, 0.36), "lower-legs": (0.02, 0.36), "tail": (-0.07, 0.07)}       # left leg only in the front view; the tail's own column band
    out_rows = []
    for reg, (z0, z1) in REGIONS.items():
        for zz in np.linspace(z0, z1, 5):
            for v in plates:
                if v == "front":
                    lo, hi = xr[reg]
                    wp, wc, ws = (row_width(m[v], zz, v, cams, lo, hi) for m in (plates, cand, src))
                else:
                    if reg == "tail":
                        lo, hi = -0.0, 0.0
                    # side view: the whole row is the body depth (legs overlap), tail is the part with y > 0.12: use columns of world y beyond 0.12
                    mm = cams["views"][v]["millimetres_per_pixel"]
                    py = int(round(RI.project(np.array([[0, 0, zz]]), v, cams)[0][1]))
                    pxs = RI.project(np.array([[0, 0.12, zz], [0, 0.5, zz]]), v, cams)[:, 0]
                    a, b = int(min(pxs)), int(max(pxs))
                    if reg == "tail":
                        wp, wc, ws = (float(m[v][py, a:b].sum() * mm) for m in (plates, cand, src))
                    else:
                        wp, wc, ws = (float(m[v][py].sum() * mm) for m in (plates, cand, src))
                out_rows.append({"region": reg, "view": v, "z_m": round(float(zz), 3), "plate_mm": round(wp, 1), "candidate_mm": round(wc, 1), "source_mm": round(ws, 1)})
    Path(out).write_text(json.dumps(out_rows, indent=1), "utf-8")
    for reg in REGIONS:
        for v in plates:
            rows = [r for r in out_rows if r["region"] == reg and r["view"] == v]
            print(reg, v, "plate", [r["plate_mm"] for r in rows], "cand", [r["candidate_mm"] for r in rows], "src", [r["source_mm"] for r in rows])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
