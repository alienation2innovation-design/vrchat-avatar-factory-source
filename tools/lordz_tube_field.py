"""Build one LEG tube (trousers) as a clean structured periodic sheet from an approved Meshy face set (host side; read-only on every avatar file).

    python -m tools.lordz_tube_field --inventory <source-inventory dir> --faceset <npz of master face indices> --name trousers_left --side L --out <dir> --zlo 0.215 --zhi 0.72

A leg of baggy trousers is, at every height, one closed contour around the leg.  The tube is therefore a star-shaped grid about a CENTRELINE that follows the leg: per height bin the centre is the midpoint of the contour's robust bounding box (2nd-98th percentile, so a stray fold does not drag it), smoothed along the height;
per (azimuth about that centre, height) cell the radius is the median distance of the Meshy surface points that fall in the cell (the source is a single surface, so there is no outer/inner choice), gaps filled from their neighbours, then smoothed (periodic in azimuth) so the sculpt's small wrinkles are not carried as cloth
structure while its large folds are.  The sheet is emitted as regular quads with outward normals, cleaned like the vest (degenerate / folded quads, spikes) and supported by the Meshy master (no cell is invented far from it).  Outputs `<name>_sheet.npz` (verts, quads) and a json report with the centreline and the radius statistics.
Side: `L` keeps source points with x > 0 (the avatar's left), `R` with x < 0; points inside the pelvis column (|x| < `--min-abs-x`) are not part of a leg tube."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from tools.lordz_vest_field import clean_sheet, fill_smooth

SUPPORT_M = 0.012


def build(inventory: Path, faceset: Path, side: str, zlo: float, zhi: float, dphi=5.0, dz=0.006, sigma_phi_deg=8.0, sigma_z_mm=10.0, min_abs_x=0.0, support_m=0.03, axis_sigma_mm=14.0, support_faceset=None, fallback_faceset=None, fallback_offset_m=0.006, cut_inner_top=None):
    fa = np.load(inventory / "master_face_attrs.npz")
    allcen = fa["cen"].astype(np.float64)
    P = allcen[np.load(faceset)["face_idx"]]
    sgn = 1.0 if side == "L" else -1.0
    P = P[(P[:, 0] * sgn > min_abs_x) & (P[:, 2] >= zlo - dz) & (P[:, 2] <= zhi + dz)]
    nz = int(np.ceil((zhi - zlo) / dz)) + 1
    zs = zlo + np.arange(nz) * dz
    centres = np.full((nz, 2), np.nan)
    for k, z in enumerate(zs):
        m = np.abs(P[:, 2] - z) <= dz
        if m.sum() < 40:
            continue
        q = P[m][:, :2]
        lo, hi = np.percentile(q, 2, axis=0), np.percentile(q, 98, axis=0)
        centres[k] = 0.5 * (lo + hi)
    ok = np.isfinite(centres[:, 0])
    if ok.sum() < 4:
        raise SystemExit("REFUSED: the leg has too few contours to define a centreline")
    for a in (0, 1):
        centres[:, a] = np.interp(zs, zs[ok], centres[ok, a])
        centres[:, a] = ndi.gaussian_filter1d(centres[:, a], axis_sigma_mm / 1000.0 / dz, mode="nearest")
    nphi = int(round(360 / dphi))
    def cell_radius(Pc):
        cz = np.clip(np.floor((Pc[:, 2] - zlo) / dz + 0.5).astype(int), 0, nz - 1)
        d = Pc[:, :2] - centres[cz]
        r = np.hypot(d[:, 0], d[:, 1])
        ph = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))              # 0 = front (-y)
        pi = np.mod(np.floor((ph + 180.0) / dphi).astype(int), nphi)
        R_ = np.full((nphi, nz), np.nan)
        key = pi * nz + cz
        order = np.argsort(key)
        key, rr = key[order], r[order]
        for seg in np.split(np.arange(len(key)), np.nonzero(np.diff(key))[0] + 1):
            if len(seg) >= 3:
                R_[key[seg[0]] // nz, key[seg[0]] % nz] = np.median(rr[seg])
        return R_
    R = cell_radius(P)
    if fallback_faceset is not None:
        # cells the leg's own face set does not cover (the inner thigh and the crotch, hidden under the stole panels, whose own face set holds the inseam) take the fallback set's radius less the panel's thickness
        Pf = allcen[np.load(fallback_faceset)["face_idx"]]
        Pf = Pf[(Pf[:, 0] * sgn > min_abs_x) & (Pf[:, 2] >= zlo - dz) & (Pf[:, 2] <= zhi + dz)]
        R = np.where(np.isfinite(R), R, cell_radius(Pf) - fallback_offset_m)
    known = np.isfinite(R)
    Rf = fill_smooth(np.pad(np.where(known, R, np.nan), ((8, 8), (0, 0)), mode="wrap"), 300)[8:-8]
    sp = int(np.ceil(3 * sigma_phi_deg / dphi))
    Rs = ndi.gaussian_filter(np.pad(Rf, ((sp, sp), (0, 0)), mode="wrap"), (sigma_phi_deg / dphi, sigma_z_mm / 1000.0 / dz), mode="nearest")[sp:-sp]
    phis = -180.0 + (np.arange(nphi) + 0.5) * dphi
    X = centres[None, :, 0] + Rs * np.sin(np.radians(phis))[:, None]
    Y = centres[None, :, 1] - Rs * np.cos(np.radians(phis))[:, None]
    Zg = np.broadcast_to(zs[None, :], Rs.shape)
    V = np.stack([X.ravel(), Y.ravel(), Zg.ravel()], 1)
    idx = np.arange(nphi * nz).reshape(nphi, nz)
    quads = []
    for i in range(nphi):
        j = (i + 1) % nphi
        for k in range(nz - 1):
            quads.append((idx[i, k], idx[j, k], idx[j, k + 1], idx[i, k + 1]))
    Q = np.array(quads, np.int64)
    t = cKDTree(allcen[np.load(support_faceset)["face_idx"]] if support_faceset is not None else allcen)       # a garment whose cloth is hidden under a panel (the inner thigh under the stole) is supported by its own face set (incl. the panel): the cloth beneath is bridged, not left ragged
    dsup, _ = t.query(V)
    Q = Q[(dsup <= support_m)[Q].all(1)]
    if cut_inner_top:
        # an OPENING under the skirt hem: the inner-front quadrant of the leg's top rows (the crotch, which the source holds only as a thin inseam fold) is not built; the quads there are removed whole, so the edge is a straight bevelled rim
        zc, plo, phi_ = cut_inner_top
        qc = V[Q].mean(1)
        czq = np.clip(np.floor((qc[:, 2] - zlo) / dz + 0.5).astype(int), 0, nz - 1)
        dq = qc[:, :2] - centres[czq]
        phq = np.degrees(np.arctan2(dq[:, 0], -dq[:, 1]))
        lo_, hi_ = (plo, phi_) if side == "L" else (-phi_, -plo)
        Q = Q[~((qc[:, 2] >= zc) & (phq >= lo_) & (phq <= hi_))]
    Q, V, clean = clean_sheet(V, Q)
    a, b, c = V[Q[:, 0]], V[Q[:, 1]], V[Q[:, 2]]
    nrm = np.cross(b - a, c - a)
    cz2 = np.clip(np.floor((V[Q].mean(1)[:, 2] - zlo) / dz + 0.5).astype(int), 0, nz - 1)
    outward = np.stack([V[Q].mean(1)[:, 0] - centres[cz2, 0], V[Q].mean(1)[:, 1] - centres[cz2, 1], np.zeros(len(Q))], 1)
    flip = (nrm * outward).sum(1) < 0
    Q[flip] = Q[flip][:, ::-1]
    rep = {"side": side, "verts": int(len(V)), "quads": int(len(Q)), "flipped": int(flip.sum()), "cleanup": clean, "z_range": [float(V[:, 2].min()), float(V[:, 2].max())], "cells_with_data_share": float(known.mean()),
           "centreline_mm": {"z_bottom": [round(float(x) * 1000, 1) for x in centres[0]], "z_top": [round(float(x) * 1000, 1) for x in centres[-1]]}, "radius_mm": {"min": float(Rs.min() * 1000), "max": float(Rs.max() * 1000)}, "centres": centres.tolist(), "zs": zs.tolist()}
    return V, Q, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--faceset", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--side", choices=["L", "R"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zlo", type=float, required=True)
    ap.add_argument("--zhi", type=float, required=True)
    ap.add_argument("--sigma-phi-deg", type=float, default=8.0)
    ap.add_argument("--sigma-z-mm", type=float, default=10.0)
    ap.add_argument("--support-faceset", default="")
    ap.add_argument("--fallback-faceset", default="")
    ap.add_argument("--cut-inner-top", default="", help="zmin,phi_lo,phi_hi (left leg; mirrored for the right): quads of the inner-front quadrant above zmin are not built")
    ap.add_argument("--support-mm", type=float, default=30.0, help="a cell further than this from every face of the support set is dropped; a leg tube is a complete ring, so the garment build passes a large value and declares the bridged cells instead")
    ap.add_argument("--min-abs-x", type=float, default=0.0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    V, Q, rep = build(Path(a.inventory), Path(a.faceset), a.side, a.zlo, a.zhi, sigma_phi_deg=a.sigma_phi_deg, sigma_z_mm=a.sigma_z_mm, min_abs_x=a.min_abs_x, support_faceset=Path(a.support_faceset) if a.support_faceset else None, support_m=a.support_mm / 1000.0, fallback_faceset=Path(a.fallback_faceset) if a.fallback_faceset else None, cut_inner_top=[float(x) for x in a.cut_inner_top.split(",")] if a.cut_inner_top else None)
    np.savez(out / f"{a.name}_sheet.npz", verts=V, quads=Q)
    (out / f"{a.name}_sheet.json").write_text(json.dumps(rep, indent=1), "utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("centres", "zs")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
