"""S6-T2 T6: cut the free-hanging lobes (waist band, hanging drape) off a combined garment generation.

The trousers generation fuses three things the design keeps apart: the trousers wall, the sash wrap (waist band + knot + hanging tail) and a side drape.  A hanging lobe lies OVER the wall, so a ray cast
inward from a lobe face meets another layer 3 to 80 mm beneath it; the wall itself is a single sheet.  `layer_seeds` finds those faces on a fitted shell, `lobe_faces` grows them to a smooth face mask on the
full-resolution generation (voxel majority, so the cut edge is clean rather than ragged), and `band_faces` takes the plain waist band above the lattice.  The removed lobes are replaced by their own
B3 generations (sash, panel); nothing removed here is a product part.

    python -m tools.phase.s6_lobes seeds <fitted shell npz> <body npz> <out seeds npz>
"""
from __future__ import annotations

import sys

import numpy as np
from scipy.spatial import cKDTree

LAYER_MIN_M, LAYER_MAX_M = 0.0015, 0.08         # another layer this far beneath a face (nearer than 1.5 mm is the same sheet)
VOXEL_M = 0.008


def _outward_normals(V, F, BV):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    C = V[F].mean(1)
    out = C - BV[cKDTree(BV).query(C)[1]]
    return C, n * np.sign((n * out).sum(1))[:, None]


def _cast(V, F, origins, dirs, tmin, tmax, chunk=400):
    A, B, Cc = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    E1, E2 = B - A, Cc - A
    best = np.full(len(origins), np.inf)
    for i0 in range(0, len(origins), chunk):
        o, d = origins[i0:i0 + chunk, None, :], dirs[i0:i0 + chunk, None, :]
        pv = np.cross(d, E2[None])
        det = (E1[None] * pv).sum(2)
        ok = np.abs(det) > 1e-12
        iv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
        tv = o - A[None]
        u = (tv * pv).sum(2) * iv
        qv = np.cross(tv, E1[None])
        v = (d * qv).sum(2) * iv
        t = (E2[None] * qv).sum(2) * iv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > tmin) & (t < tmax)
        best[i0:i0 + chunk] = np.where(hit, t, np.inf).min(1)
    return best


def layer_seeds(V, F, BV):
    """Face centroids of the fitted shell that have another layer beneath them (toward the body)."""
    C, n = _outward_normals(V, F, BV)
    d = _cast(V, F, C + n * 0.0005, -n, LAYER_MIN_M, LAYER_MAX_M)
    return C[np.isfinite(d)]


def _voxel_smooth(C, flag, voxel=VOXEL_M, thresh=0.5, rounds=2):
    """A face is in the lobe when most of the faces in its 3x3x3 voxel neighbourhood are."""
    lo = C.min(0) - voxel
    ij = np.floor((C - lo) / voxel).astype(np.int64)
    dims = ij.max(0) + 3
    key = (ij[:, 0] * dims[1] + ij[:, 1]) * dims[2] + ij[:, 2]
    uk, inv = np.unique(key, return_inverse=True)
    for _ in range(rounds):
        tot = np.bincount(inv, minlength=len(uk)).astype(float)
        sel = np.bincount(inv, weights=flag.astype(float), minlength=len(uk))
        k3 = np.stack([uk // (dims[1] * dims[2]), (uk // dims[2]) % dims[1], uk % dims[2]], 1)
        lookup = {tuple(r): i for i, r in enumerate(k3)}
        sm_t, sm_s = np.zeros(len(uk)), np.zeros(len(uk))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    idx = np.array([lookup.get((a + dx, b + dy, c + dz), -1) for a, b, c in k3])
                    ok = idx >= 0
                    sm_t[ok] += tot[idx[ok]]
                    sm_s[ok] += sel[idx[ok]]
        flag = (sm_s / np.maximum(sm_t, 1))[inv] >= thresh
    return flag


def lobe_faces(C, seeds, side_x_max=-0.08, z_min=0.55, radius=0.03):
    """Full-resolution face mask of the hanging lobe on the character's right hip: within `radius` of a layer seed, beyond `side_x_max`, above `z_min`, then voxel-smoothed."""
    d = cKDTree(seeds).query(C, distance_upper_bound=radius)[0]
    m = np.isfinite(d) & (C[:, 0] < side_x_max) & (C[:, 2] > z_min)
    return _voxel_smooth(C, m) & (C[:, 0] < side_x_max) & (C[:, 2] > z_min)


def _vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def flatten_lobe(W, G, lobe, BV, BF, field_smooth_m=0.0):
    """Lay the hanging lobe down on the wall: a lobe vertex keeps its place along the body surface and takes its height above the body from the harmonic (membrane) interpolation of the heights of the lobe's
    rim, so the patch is a smooth continuation of the wall that stays parallel to the body (it can neither bridge the hip nor dive into it).  Returns (new vertices, info).  Pure geometry on the welded shell."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    lobe_faces = G[lobe]
    other_faces = G[~lobe]
    touch_other = np.zeros(len(W), bool)
    touch_other[other_faces.reshape(-1)] = True
    in_lobe = np.zeros(len(W), bool)
    in_lobe[lobe_faces.reshape(-1)] = True
    free = in_lobe & ~touch_other
    bnd = in_lobe & touch_other
    bt = cKDTree(BV)
    BN = _vertex_normals(BV, BF)
    K = 6
    dist, bi = bt.query(W, k=K)                                   # distance to the body and a smoothed outward normal at the nearest body points (a lobe vertex slides along it, so no two vertices land on one spot)
    wgt = 1.0 / np.maximum(dist, 1e-4)
    nrm = (BN[bi] * wgt[..., None]).sum(1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    h_all = dist[:, 0]
    e = np.vstack([lobe_faces[:, [0, 1]], lobe_faces[:, [1, 2]], lobe_faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    fidx = -np.ones(len(W), np.int64)
    fidx[free] = np.arange(int(free.sum()))
    i, j = e[:, 0], e[:, 1]
    both = free[i] & free[j]
    ii, jj = fidx[i[both]], fidx[j[both]]
    n = int(free.sum())
    deg = np.bincount(np.concatenate([fidx[i[free[i]]], fidx[j[free[j]]]]), minlength=n).astype(float)
    A = coo_matrix((np.concatenate([-np.ones(len(ii)), -np.ones(len(ii)), deg]), (np.concatenate([ii, jj, np.arange(n)]), np.concatenate([jj, ii, np.arange(n)]))), shape=(n, n)).tocsr()
    rhs = np.zeros(n)
    fb = free[i] & bnd[j]
    np.add.at(rhs, fidx[i[fb]], h_all[j[fb]])
    bf = free[j] & bnd[i]
    np.add.at(rhs, fidx[j[bf]], h_all[i[bf]])
    h = spsolve(A.tocsc(), rhs)
    Wn = W.copy()
    fv = np.flatnonzero(free)
    Wn[fv] = W[fv] + (h - h_all[fv])[:, None] * nrm[fv]
    if field_smooth_m and field_smooth_m > 0:                     # the height is smooth (harmonic) but the direction is a per-vertex estimate from 6 body points: relax the displacement vector field itself (shared fit_ops.relax_vector_field)
        from tools.phase import fit_ops as FO
        Dn = FO.relax_vector_field(W, lobe_faces, Wn - W, free, field_smooth_m)
        Wn = W + Dn
    moved = np.linalg.norm(Wn[fv] - W[fv], axis=1) * 1000.0
    return Wn, {"free_vertices": n, "rim_vertices": int(bnd.sum()), "moved_mm_p50": float(np.percentile(moved, 50)), "moved_mm_max": float(moved.max())}


def band_faces(W, G, z_band):
    """The plain waist band above the lattice (the sash wrap's own sheet): every face with ANY vertex above `z_band`.  A centroid test leaves the long fold faces that reach up from below the plane as radial spikes
    (edges of 250 mm on a 9 mm mesh); the any-vertex test takes the whole fringe."""
    return W[G][:, :, 2].max(axis=1) > z_band


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 4 or a[0] != "seeds":
        print(__doc__)
        return 2
    s, b = np.load(a[1]), np.load(a[2])
    seeds = layer_seeds(s["V"].astype(np.float64), s["F"], b["V"].astype(np.float64))
    np.savez(a[3], seeds=seeds.astype(np.float32))
    print("seeds", len(seeds))
    return 0


if __name__ == "__main__":
    sys.exit(main())
