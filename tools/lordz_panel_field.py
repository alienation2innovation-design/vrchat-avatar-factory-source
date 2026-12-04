"""Build a hanging PANEL (the stole's front or back apron) as a clean structured sheet from an approved Meshy face set (host side; read-only on every avatar file).

    python -m tools.lordz_panel_field --inventory <source-inventory dir> --faceset <npz> --name stole_front --facing front --out <dir> --polygon "0,0.4552;0.05,0.5053;0.1045,0.6;0.1045,0.968"

The panel is a flat cloth hanging from the belt: symmetric about x = 0, outline given by the HALF-WIDTH profile `(half_width, z)` listed from the bottom point up to the top corner (the polygon the earlier extraction used: a long pentagon for the front, a trapezoid for the back).  The grid is CONFORMAL to that outline:
rows are heights (spacing `--dz`), each row holds `--nu` + 1 columns spread evenly across that row's own width, so the outline is exact (no stair-steps), every row has the same number of quads and the rim follows the profile.  The depth of the cloth (its y coordinate) is the front-most (back-most for the back panel) surface of the Meshy face set per cell, taken as a low
(high) percentile so the panel lies on the outer face of the cloth and not on the cloth behind it, filled and smoothed like the other fields (large folds kept, wrinkles not).  Outputs `<name>_sheet.npz` (verts, quads, outward = away from the body) and a json report.
Quad corners at the lowest point of a pointed outline are given a small minimum half-width (`--tip-half-width`) so no quad degenerates."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from tools.lordz_vest_field import clean_sheet, fill_smooth


def build(inventory: Path, faceset: Path, facing: str, profile, dz=0.004, nu=52, sigma_u_mm=9.0, sigma_z_mm=8.0, percentile=15.0, tip_half_width=0.02, min_normal_y=0.35, slot_half_width=0.0, max_slope=0.6):
    fa = np.load(inventory / "master_face_attrs.npz")
    fidx = np.load(faceset)["face_idx"]
    P = fa["cen"].astype(np.float64)[fidx]
    N = fa["nrm"].astype(np.float64)[fidx]
    prof = np.array(sorted(profile, key=lambda t: t[1]), float)          # (half_width, z) from the bottom up
    zlo, zhi = float(prof[0, 1]), float(prof[-1, 1])
    nz = int(np.ceil((zhi - zlo) / dz)) + 1
    zs = zlo + np.arange(nz) * dz
    hw = np.interp(zs, prof[:, 1], prof[:, 0])
    hw = np.maximum(hw, tip_half_width)
    sgn = -1.0 if facing == "front" else 1.0                       # front panel faces -y, back panel +y
    keep_n = N[:, 1] * sgn >= min_normal_y                          # only faces that LOOK the way the panel faces: the cloth behind it (the inner thigh, the sash edges) is not the panel's surface
    P = P[keep_n]
    # depth field on a regular (x, z) grid, per cell the outermost surface
    xmax = float(prof[:, 0].max()) + 0.01
    dx = 0.004
    nx = int(np.ceil(2 * xmax / dx)) + 1
    xs = -xmax + np.arange(nx) * dx
    ok = (P[:, 2] >= zlo - dz) & (P[:, 2] <= zhi + dz) & (np.abs(P[:, 0]) <= xmax)
    P = P[ok]
    ix = np.clip(np.floor((P[:, 0] + xmax) / dx + 0.5).astype(int), 0, nx - 1)
    iz = np.clip(np.floor((P[:, 2] - zlo) / dz + 0.5).astype(int), 0, nz - 1)
    Y = np.full((nx, nz), np.nan)
    key = ix * nz + iz
    order = np.argsort(key)
    key, yy = key[order], P[order][:, 1]
    for seg in np.split(np.arange(len(key)), np.nonzero(np.diff(key))[0] + 1):
        if len(seg) >= 2:
            Y[key[seg[0]] // nz, key[seg[0]] % nz] = np.percentile(yy[seg], percentile if facing == "front" else 100 - percentile)
    Yf = fill_smooth(Y, 300)
    Ys = ndi.gaussian_filter(Yf, (sigma_u_mm / 1000.0 / dx, sigma_z_mm / 1000.0 / dz), mode="nearest")
    # slope limit: the cloth never changes depth faster than `max_slope` (a steep step in the depth field folds the grid and the cleanup then tears a hole); a Lipschitz envelope, lower for the front panel (outermost = most negative y), upper for the back
    for _ in range(40):
        pad = np.pad(Ys, 1, mode="edge")
        nb = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                dist = float(np.hypot(di * dx, dj * dz))
                nb.append(pad[1 + di:1 + di + nx, 1 + dj:1 + dj + nz] + (max_slope * dist if facing == "front" else -max_slope * dist))
        env = np.min(nb, axis=0) if facing == "front" else np.max(nb, axis=0)
        Ys = np.minimum(Ys, env) if facing == "front" else np.maximum(Ys, env)
    # conformal grid: u in [-1, 1] across each row's own width
    us = np.linspace(-1.0, 1.0, nu + 1)
    X = us[:, None] * hw[None, :]
    ixf = (X + xmax) / dx
    i0 = np.clip(np.floor(ixf).astype(int), 0, nx - 2)
    t = ixf - i0
    zi = np.arange(nz)[None, :].repeat(nu + 1, 0)
    Yg = Ys[i0, zi] * (1 - t) + Ys[i0 + 1, zi] * t
    Zg = np.broadcast_to(zs[None, :], X.shape)
    V = np.stack([X.ravel(), Yg.ravel(), Zg.ravel()], 1)
    idx = np.arange((nu + 1) * nz).reshape(nu + 1, nz)
    quads = [(idx[i, k], idx[i + 1, k], idx[i + 1, k + 1], idx[i, k + 1]) for i in range(nu) for k in range(nz - 1)]
    Q = np.array(quads, np.int64)
    if slot_half_width > 0:
        # the SLOT for what passes behind the panel (the tail, behind the back panel): whole columns of quads whose centre lies within the slot are not built, so the panel is two strips with straight edges
        qx = np.abs(V[Q][:, :, 0].mean(1))
        Q = Q[qx > slot_half_width]
    a, b, c = V[Q[:, 0]], V[Q[:, 1]], V[Q[:, 2]]
    nrm = np.cross(b - a, c - a)
    flip = nrm[:, 1] * sgn < 0                                        # outward = away from the body = -y for the front panel
    Q[flip] = Q[flip][:, ::-1]
    Q, V, clean = clean_sheet(V, Q, min_component_quads=(200 if slot_half_width > 0 else None))
    rep = {"facing": facing, "verts": int(len(V)), "quads": int(len(Q)), "flipped": int(flip.sum()), "cleanup": clean, "z_range": [float(V[:, 2].min()), float(V[:, 2].max())], "y_range_mm": [float(V[:, 1].min() * 1000), float(V[:, 1].max() * 1000)],
           "cells_with_data_share": float(np.isfinite(Y).mean()), "profile": prof.tolist()}
    return V, Q, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--faceset", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--facing", choices=["front", "back"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--polygon", required=True, help="half_width,z;... from the bottom up (the outline is mirrored about x = 0)")
    ap.add_argument("--dz", type=float, default=0.004)
    ap.add_argument("--slot-half-width", type=float, default=0.0)
    ap.add_argument("--sigma-u-mm", type=float, default=9.0)
    ap.add_argument("--sigma-z-mm", type=float, default=8.0)
    ap.add_argument("--min-normal-y", type=float, default=0.35)
    ap.add_argument("--percentile", type=float, default=15.0)
    ap.add_argument("--nu", type=int, default=52)
    a = ap.parse_args(argv)
    prof = [tuple(float(x) for x in pt.split(",")) for pt in a.polygon.split(";")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    V, Q, rep = build(Path(a.inventory), Path(a.faceset), a.facing, prof, dz=a.dz, nu=a.nu, slot_half_width=a.slot_half_width, percentile=a.percentile, min_normal_y=a.min_normal_y, sigma_u_mm=a.sigma_u_mm, sigma_z_mm=a.sigma_z_mm)
    np.savez(out / f"{a.name}_sheet.npz", verts=V, quads=Q)
    (out / f"{a.name}_sheet.json").write_text(json.dumps(rep, indent=1), "utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
