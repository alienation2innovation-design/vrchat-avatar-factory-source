"""Build a RING garment (belt, collar-like bands) as a clean structured periodic sheet from an approved Meshy face set (host side; read-only on every avatar file).

    python -m tools.lordz_ring_field --inventory <source-inventory dir> --faceset <npz of master face indices> --name belt --out <dir> --zlo 0.968 --zhi 1.076 --centre 0,-0.012 [--protrusion-cap-mm 3]

Per cell of a cylindrical grid around a vertical axis (azimuth phi, height z): the outer radius of the Meshy surface (85th percentile of the face-centre radii, i.e. the outer face of the cloth) sampled on the measured surface.  The base cloth is separated from ornaments that stand
proud of it (a medallion boss, studs) by a running median along the azimuth (window `--window-deg`): radii above that median by more than the cap are cut back to it, so the ornament is NOT baked into the cloth and stays a separate owned feature.  Everything is periodic in phi, supported by the
Meshy master (any class, 8 mm), cleaned (degenerate / folded quads, spikes) and emitted as regular quads with outward normals.  Outputs `<name>_sheet.npz` (verts, quads) and a json report with the protrusion share."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from tools.lordz_vest_field import clean_sheet, fill_smooth

SUPPORT_M = 0.008


def build(inventory: Path, faceset: Path, zlo: float, zhi: float, centre, dphi=3.0, dz=0.003, window_deg=60.0, cap_m=0.003, rmax=0.30, sigma_phi_deg=10.0, sigma_z_mm=2.5, support_m=SUPPORT_M, profile_form=False, low_sigma_phi_deg=10.0, profile_sigma_z_mm=3.0, roll_amp_m=0.0, fallback_faceset=None, fallback_offset_m=0.006, support_faceset=None, column_support=False, widen_cols=0):
    fa = np.load(inventory / "master_face_attrs.npz")
    allcen = fa["cen"].astype(np.float64)
    ax = np.array(centre, float)
    nphi = int(round(360 / dphi))
    nz = int(np.ceil((zhi - zlo) / dz)) + 1

    def cell_radius(fs_):
        P = allcen[np.load(fs_)["face_idx"]]
        d = P[:, :2] - ax
        r = np.hypot(d[:, 0], d[:, 1])
        phi = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))
        z = P[:, 2]
        ok = (z >= zlo - dz) & (z <= zhi + dz) & (r < rmax)
        phi, r, z = phi[ok], r[ok], z[ok]
        pi = np.mod(np.floor((phi + 180.0) / dphi).astype(int), nphi)
        zi = np.clip(np.floor((z - zlo) / dz).astype(int), 0, nz - 1)
        R_ = np.full((nphi, nz), np.nan)
        key = pi * nz + zi
        order = np.argsort(key)
        key, rr = key[order], r[order]
        for seg in np.split(np.arange(len(key)), np.nonzero(np.diff(key))[0] + 1):
            if len(seg) >= 3:
                R_[key[seg[0]] // nz, key[seg[0]] % nz] = np.percentile(rr[seg], 85)
        return R_
    R = cell_radius(faceset)
    if fallback_faceset is not None:
        # cells the main face set does not cover (the cloth hidden under a panel that is its own garment) take the fallback set's radius less the panel's thickness: the cloth under a panel lies beneath it
        Rfb = cell_radius(fallback_faceset)
        R = np.where(np.isfinite(R), R, Rfb - fallback_offset_m)
    dom = np.isfinite(R)
    dom = ndi.binary_closing(np.pad(dom, ((nphi, nphi), (2, 2)), mode="wrap"), iterations=4)[nphi:-nphi, 2:-2]
    # interior data gaps (studs, rolled beads) are bridged on the measured surface, never left as holes
    dom = ndi.binary_fill_holes(np.pad(dom, ((nphi, nphi), (0, 0)), mode="wrap"))[nphi:-nphi]
    Rf = fill_smooth(np.pad(np.where(dom, R, np.nan), ((6, 6), (0, 0)), mode="wrap"), 200)[6:-6]
    pw = 3
    Rf = ndi.median_filter(np.pad(Rf, ((pw, pw), (0, 0)), mode="wrap"), size=3, mode="nearest")[pw:-pw]
    # separate the base cloth from proud ornaments: running median along the azimuth, protrusions beyond the cap are cut back
    w = max(3, int(round(window_deg / dphi)) | 1)
    base = ndi.median_filter(np.pad(Rf, ((w, w), (0, 0)), mode="wrap"), size=(w, 1), mode="nearest")[w:-w]
    prot = Rf - base > cap_m
    Rb = np.where(prot, base + cap_m, Rf)
    if profile_form:
        # an intentional rolled band: a smooth low-order variation around the waist plus ONE cross-section profile (top roll, band, bottom roll) shared by every azimuth - the profile is the median of the measured cross-sections, so local lumps, studs and the medallion boss never enter the cloth
        zsm = profile_sigma_z_mm / 1000.0 / dz
        m_phi = np.nanmean(Rb, axis=1)
        sp0 = int(np.ceil(3 * low_sigma_phi_deg / dphi))
        m_s = ndi.gaussian_filter1d(np.pad(m_phi, (sp0, sp0), mode="wrap"), low_sigma_phi_deg / dphi, mode="nearest")[sp0:-sp0]
        prof = np.median(Rb - m_phi[:, None], axis=0)
        # the measured cross-section: the median over every azimuth of the source's outer radius against height (a flaring cone that ends in an inward-curled top edge), smoothed along the height so the Meshy sculpt's own undulation is not carried as cloth structure
        prof = ndi.gaussian_filter1d(prof, profile_sigma_z_mm / 1000.0 / dz, mode="nearest")
        Rb = m_s[:, None] + prof[None, :]
        sigma_phi_deg, sigma_z_mm = 1.0, 0.5
    sp = int(np.ceil(3 * sigma_phi_deg / dphi))
    Rs = ndi.gaussian_filter(np.pad(Rb, ((sp, sp), (0, 0)), mode="wrap"), (sigma_phi_deg / dphi, sigma_z_mm / 1000.0 / dz), mode="nearest")[sp:-sp]
    phis = -180.0 + (np.arange(nphi) + 0.5) * dphi
    zs = zlo + (np.arange(nz)) * dz
    X = ax[0] + Rs * np.sin(np.radians(phis))[:, None]
    Y = ax[1] - Rs * np.cos(np.radians(phis))[:, None]
    Zg = np.broadcast_to(zs[None, :], Rs.shape)
    vid = -np.ones((nphi, nz), np.int64)
    quads = []
    for i in range(nphi):
        j_ = (i + 1) % nphi
        for k in range(nz - 1):
            if dom[i, k] and dom[j_, k] and dom[j_, k + 1] and dom[i, k + 1]:
                quads.append(((i, k), (j_, k), (j_, k + 1), (i, k + 1)))
    used = sorted({c for q in quads for c in q})
    for n_, (i, k) in enumerate(used):
        vid[i, k] = n_
    V = np.array([(X[i, k], Y[i, k], Zg[i, k]) for i, k in used])
    Q = np.array([[vid[c] for c in q] for q in quads], np.int64)
    t = cKDTree(allcen[np.load(support_faceset)["face_idx"]] if support_faceset is not None else allcen)     # a garment with an opening (the tail slot of the trousers) is supported by its OWN face set: the body's tail would otherwise bridge the opening
    dsup, _ = t.query(V)
    if column_support:
        # a garment with an OPENING (the tail slot of the trousers): a column of cells either has source or it is the opening.  The support test is taken per azimuth column (kept when at least half of it is supported) so the opening has straight edges, never a ragged cut
        col = np.array([i for i, k in used])
        sup_v = dsup <= support_m + max(cap_m, 0.0)
        frac = np.zeros(nphi)
        cnt = np.zeros(nphi)
        np.add.at(frac, col, sup_v.astype(float))
        np.add.at(cnt, col, 1.0)
        keep_col = (frac / np.maximum(cnt, 1.0)) >= 0.5
        for _ in range(widen_cols):                  # the opening is widened by whole columns on each side: the rim of an opening needs room for its bevel and for what passes through it
            keep_col = keep_col & np.roll(keep_col, 1) & np.roll(keep_col, -1)
        Q = Q[keep_col[col][Q].all(1)]
    else:
        Q = Q[(dsup <= support_m + max(cap_m, 0.0))[Q].all(1)]
    Q, V, clean = clean_sheet(V, Q)
    a, b, c = V[Q[:, 0]], V[Q[:, 1]], V[Q[:, 2]]
    nrm = np.cross(b - a, c - a)
    cen = V[Q].mean(1)
    outward = np.stack([cen[:, 0] - ax[0], cen[:, 1] - ax[1], np.zeros(len(cen))], 1)
    flip = (nrm * outward).sum(1) < 0
    Q[flip] = Q[flip][:, ::-1]
    rep = {"axis_xy": ax.tolist(), "verts": int(len(V)), "quads": int(len(Q)), "flipped": int(flip.sum()), "cleanup": clean, "z_range": [float(V[:, 2].min()), float(V[:, 2].max())],
           "radius_range_m": [float(np.hypot(*(V[:, :2] - ax).T).min()), float(np.hypot(*(V[:, :2] - ax).T).max())], "protrusion_cells_cut_back": int(prot.sum()), "protrusion_share": float(prot.mean()), "cap_mm": cap_m * 1000}
    return V, Q, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--faceset", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zlo", type=float, required=True)
    ap.add_argument("--zhi", type=float, required=True)
    ap.add_argument("--centre", required=True)
    ap.add_argument("--window-deg", type=float, default=60.0)
    ap.add_argument("--protrusion-cap-mm", type=float, default=3.0)
    ap.add_argument("--fallback-faceset", default="", help="face set whose radius (less --fallback-offset-mm) fills the cells the main set does not cover")
    ap.add_argument("--fallback-offset-mm", type=float, default=6.0)
    ap.add_argument("--column-support", action="store_true")
    ap.add_argument("--widen-cols", type=int, default=0)
    ap.add_argument("--support-faceset", default="")
    ap.add_argument("--dphi", type=float, default=3.0)
    ap.add_argument("--dz-mm", type=float, default=3.0)
    ap.add_argument("--sigma-phi", type=float, default=10.0)
    ap.add_argument("--sigma-z", type=float, default=2.5)
    ap.add_argument("--profile-form", action="store_true", help="intentional rolled band: low-order waist variation + one shared cross-section profile")
    ap.add_argument("--support-mm", type=float, default=8.0, help="a sheet vertex further than this from every Meshy master face is not on the cloth; ring garments with small ornament gaps (studs) use a larger value so the gap is bridged, never a hole")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    V, Q, rep = build(Path(a.inventory), Path(a.faceset), a.zlo, a.zhi, [float(x) for x in a.centre.split(",")], window_deg=a.window_deg, cap_m=a.protrusion_cap_mm / 1000.0, support_m=a.support_mm / 1000.0, profile_form=a.profile_form, dphi=a.dphi, dz=a.dz_mm / 1000.0, sigma_phi_deg=a.sigma_phi, sigma_z_mm=a.sigma_z,
                        fallback_faceset=Path(a.fallback_faceset) if a.fallback_faceset else None, fallback_offset_m=a.fallback_offset_mm / 1000.0, support_faceset=Path(a.support_faceset) if a.support_faceset else None, column_support=a.column_support, widen_cols=a.widen_cols)
    np.savez(out / f"{a.name}_sheet.npz", verts=V, quads=Q)
    (out / f"{a.name}_sheet.json").write_text(json.dumps(rep, indent=1), "utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
