"""Build the neck COLLAR as a clean structured band from the approved Meshy collar face set (host side; read-only on every avatar file).

    python -m tools.lordz_collar_field --inventory <source-inventory dir> --out <dir>

The Meshy collar is a ring of plates around the neck: in plan a pear (wider behind, narrower in front), open by a slit at the back, flaring slightly upward.  The face set also carries necklace beads and shoulder pieces outside the ring, so the ring is isolated by what it IS: per cell of a
cylindrical grid around the neck axis (azimuth phi, height z) the INNERMOST radius cluster is the collar's own wall, and its outer face (85th percentile) is the outer surface.  Everything else - gaps, the back slit, the top and bottom edges - comes from the data and from two measured analytic cuts
(flat top and flat bottom edge).  The sheet is periodic around the neck, sampled on the measured outer surface, cleaned like the vest (degenerate / folded quads, spikes, unsupported cells) and emitted as regular quads.  Outputs `collar_sheet.npz` (verts, quads) and a json report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from tools.lordz_vest_field import clean_sheet

AXIS_XY = np.array([0.0, 0.046])
Z_LO, Z_HI = 1.478, 1.526      # measured: the collar band; below it lie the necklace beads and the shoulder yoke (a wider ring, r 0.08-0.12)
R_MAX = 0.092
D_PHI, D_Z = 3.0, 0.003
MIN_CLUSTER = 4
CLUSTER_GAP = 0.006
SUPPORT_M = 0.008
SLIT_HALF_DEG = 6.0


def load_points(inventory: Path):
    fa = np.load(inventory / "master_face_attrs.npz")
    fi = np.load(inventory / "components/collar_gorget.npz")["face_idx"]
    return fa["cen"][fi].astype(np.float64), fa["cen"]


def build(inventory: Path):
    P, allcen = load_points(inventory)
    d = P[:, :2] - AXIS_XY
    r = np.hypot(d[:, 0], d[:, 1])
    phi = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))          # 0 front, +-180 back
    z = P[:, 2]
    keep = r <= R_MAX
    phi, r, z = phi[keep], r[keep], z[keep]
    nphi, nz = int(round(360 / D_PHI)), int(np.ceil((Z_HI - Z_LO) / D_Z)) + 1
    pi = np.mod(np.floor((phi + 180.0) / D_PHI).astype(int), nphi)
    zi = np.floor((z - Z_LO) / D_Z).astype(int)
    ok = (zi >= 0) & (zi < nz)
    R = np.full((nphi, nz), np.nan)
    key = pi[ok] * nz + zi[ok]
    order = np.argsort(key)
    key, rr = key[order], r[ok][order]
    cuts = np.nonzero(np.diff(key))[0] + 1
    for seg in np.split(np.arange(len(key)), cuts):
        a = key[seg[0]]
        rs = np.sort(rr[seg])
        if len(rs) < MIN_CLUSTER:
            continue
        brk = np.nonzero(np.diff(rs) > CLUSTER_GAP)[0]
        first = rs[: brk[0] + 1] if len(brk) else rs                  # the INNERMOST cluster: the collar's own wall (necklace beads and shoulder pieces lie further out)
        if len(first) >= MIN_CLUSTER:
            R[a // nz, a % nz] = np.percentile(first, 85)
    dom = np.isfinite(R)
    dom = ndi.binary_closing(np.pad(dom, ((nphi, nphi), (3, 3)), mode="wrap"), iterations=1)[nphi:-nphi, 3:-3]
    lab, n = ndi.label(np.pad(dom, ((nphi, nphi), (0, 0)), mode="wrap"))
    sizes = ndi.sum(np.pad(dom, ((nphi, nphi), (0, 0)), mode="wrap"), lab, range(1, n + 1))
    big = lab == (1 + int(np.argmax(sizes)))
    dom = big[nphi:-nphi, :] | big[:nphi, :] | big[2 * nphi:, :]
    # smooth radius (periodic in phi), never invent: only cells of the domain are used
    Rf = np.where(dom, R, np.nan)
    from tools.lordz_vest_field import fill_smooth
    Rs = ndi.gaussian_filter(ndi.median_filter(fill_smooth(np.pad(Rf, ((3, 3), (0, 0)), mode="wrap"), 200), size=3), 1.0)[3:-3, :]
    phis = -180.0 + (np.arange(nphi) + 0.5) * D_PHI
    zs = Z_LO + (np.arange(nz) + 0.5) * D_Z
    slit = (np.abs(np.abs(phis) - 180.0) < SLIT_HALF_DEG)[:, None] & np.ones((1, nz), bool)
    dom = dom & ~slit & (zs[None, :] <= Z_HI) & (zs[None, :] >= Z_LO)
    # quads between neighbouring domain cells (periodic in phi)
    vid = -np.ones((nphi, nz), np.int64)
    X = AXIS_XY[0] + Rs * np.sin(np.radians(phis))[:, None]
    Y = AXIS_XY[1] - Rs * np.cos(np.radians(phis))[:, None]
    Zg = np.broadcast_to(zs[None, :], Rs.shape)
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
    # support (any master class) and cleanup
    from scipy.spatial import cKDTree
    t = cKDTree(allcen)
    dsup, _ = t.query(V)
    Q = Q[(dsup <= SUPPORT_M)[Q].all(1)]
    Q, V, clean = clean_sheet(V, Q)
    # orient outward (away from the neck axis)
    a, b, c = V[Q[:, 0]], V[Q[:, 1]], V[Q[:, 2]]
    nrm = np.cross(b - a, c - a)
    cen = V[Q].mean(1)
    outward = np.stack([cen[:, 0] - AXIS_XY[0], cen[:, 1] - AXIS_XY[1], np.zeros(len(cen))], 1)
    flip = (nrm * outward).sum(1) < 0
    Q[flip] = Q[flip][:, ::-1]
    rep = {"axis_xy": AXIS_XY.tolist(), "verts": int(len(V)), "quads": int(len(Q)), "flipped": int(flip.sum()), "cleanup": clean, "z_range": [float(V[:, 2].min()), float(V[:, 2].max())], "radius_range_m": [float(np.hypot(*(V[:, :2] - AXIS_XY).T).min()), float(np.hypot(*(V[:, :2] - AXIS_XY).T).max())]}
    return V, Q, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    V, Q, rep = build(Path(a.inventory))
    np.savez(out / "collar_sheet.npz", verts=V, quads=Q)
    (out / "collar_sheet.json").write_text(json.dumps(rep, indent=1), "utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
