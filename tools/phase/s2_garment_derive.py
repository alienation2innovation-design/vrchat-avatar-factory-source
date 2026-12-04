"""supersedes: the procedural garment shells of tools/phase/y4_garments.py, y4_cloth.py, y4_jewelry.py, y4_trouser_rings.py, j5_bands.py (RETIRED by the STOP order: body-surface offset and hand-typed profiles are not a derivation, seq 47). Reads the approved master's garment surface directly; the exact_repair clearance push of y4_garments is reused unchanged.

STOP order S2: derive a garment piece FROM THE MASTER under Chronicle lord-z seq 47 (SOURCE_SURFACE_RETOPOLOGY).

    python -m tools.phase.s2_garment_derive <piece> --out <dir> --budget <tris> [--body-npz ...] [--skip-fit]

  1. bind_source   the master Meshy generation's GLB (builds/_vault/generation/meshy/01a051c4-.../model.glb, sha recorded) is the source; its garment faces are the faces whose albedo (sampled at the face's UV centroid) is
                   not lilac skin, inside the piece's volume; tiny floating shells are dropped; the kept face count and a hash of the kept face ids are recorded.
  2. align         the master and the ship body are one character with a rigid offset: a trimmed similarity ICP on the visible skin (feet, arms, torso) gives s, R, t (recorded); the garment moves with it, nothing else.
  3. retopologise  texture-aware quadric edge-collapse to the piece budget (the master's UVs ride along: the master's own albedo is the garment's texture), vertices projected onto the source surface (shrinkwrap);
                   the correspondence receipt is the distance of every vertex, edge midpoint and face centre of the retopologised mesh to the source surface (p50 / p95 / max in mm).
  4. fit           a local clearance push (y4_garments.exact_repair: >= 2.4 mm to the new body) only where the garment crosses the body; the displacement map (count, mean, p95, max in mm) is recorded.  Never a global offset.
  5. write         <piece>.npz (V, F, UV), <piece>.derivation.json (af-derivation-receipt/1, verified by tools/phase/writer_gate.verify_piece before any assemble).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
GLB = "C:/Projects/vrchat-avatar-factory/builds/_vault/generation/meshy/01a051c4-38f2-7539-a87d-8887d2bd5ded/model.glb"
GLB_SHA = "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037"
SCRATCH = Path("C:/s/stop")

#: piece -> volume in the ship body's frame (metres, z up, feet at 0, front = -y): z range, |x| limit, y limit.  Pieces are the master's own groupings of layered surfaces that cannot be separated by colour.
PIECES = {
    "lower": dict(z=(0.205, 1.02), ax=0.42, region="garments-lower", note="trousers + hip flaps + front/back panel + belt + sash tails (the master's layered lower garment)"),
    "upper": dict(z=(1.02, 1.62), ax=0.95, rule="rest", region="garments-upper", note="vest + front/back panels + collar + necklace + medallion (the master's connected upper garment)"),
    "head": dict(z=(1.62, 1.95), ax=0.5, rule="gold", shells=True, region="items-jewellery", note="forehead jewel and upper ear rings: the master's gold shells on the head (the eyes are the ship body's own)"),
    "cuffs": dict(z=(0.95, 1.62), ax=0.95, rule="bands", shells=True, region="items-jewellery", note="armbands, wrist cuffs and finger rings: the master's small separate shells away from the midline"),
    "anklets": dict(z=(0.0, 0.205), ax=0.42, region="items-jewellery", shells=True, note="anklet ring stacks"),
}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


_COLS = {}


def load_segmented():
    """The master's vertices/faces/UVs in z-up (feet 0), with per-face albedo colour and the skin mask.  Cached in scratch."""
    cache = SCRATCH / "master_seg.npz"
    if not cache.is_file():
        raise SystemExit("master_seg.npz missing: run the S2 segmentation first (%s)" % cache)
    d = np.load(cache)
    _COLS["col"] = d["col"]
    return d["P"].astype(np.float64), d["F"], d["UV"].astype(np.float64), d["skin"], d["col"]


def align_transform():
    t = np.load(SCRATCH / "master_to_body.npz")
    return float(t["s"]), t["R"], t["t"]


def components(F, nv):
    """Face connected components (faces sharing a vertex)."""
    import scipy.sparse as sp
    import scipy.sparse.csgraph as cg
    n = len(F)
    rows = np.repeat(np.arange(n), 3)
    inc = sp.csr_matrix((np.ones(3 * n, np.int8), (rows, F.reshape(-1))), shape=(n, nv))
    adj = (inc @ inc.T).tocsr()
    return cg.connected_components(adj, directed=False)[1]


def body_tree(body_npz):
    d = np.load(body_npz)
    return cKDTree(surface_samples(d["V"].astype(np.float64), d["F"], per_face=4))


def select(piece, P, F, skin, btree=None):
    """Garment faces of the piece volume: the faces whose master albedo is not lilac skin (the skin of the master body, its tail and feet, stays out)."""
    spec = PIECES[piece]
    C = P[F].mean(1)
    ax = spec["ax"]
    lo, hi = (ax if isinstance(ax, tuple) else (0.0, ax))
    vol = (C[:, 2] >= spec["z"][0]) & (C[:, 2] < spec["z"][1]) & (np.abs(C[:, 0]) >= lo) & (np.abs(C[:, 0]) < hi) & (C[:, 1] < 0.55)
    m = vol & ~skin
    lab = components(F[m], len(P))
    cnt = np.bincount(lab)
    keep_face = cnt[lab] >= 300
    idx = np.flatnonzero(m)[keep_face]
    rule = spec.get("rule")
    if rule:
        lab = components(F[idx], len(P))
        n = lab.max() + 1
        cx = np.zeros(n)
        ext = np.zeros(n)
        for k in range(n):
            pts = P[F[idx[lab == k]]].reshape(-1, 3)
            cx[k] = np.abs(pts[:, 0].mean())
            ext[k] = (pts.max(0) - pts.min(0)).max()
        band_like = (cx > 0.20) & (ext < 0.26)
        want = band_like[lab] if rule == "bands" else ~band_like[lab]
        if rule == "gold":
            cc = _COLS["col"][idx].astype(float)
            gold = np.zeros(n, bool)
            for k in range(n):
                m_ = cc[lab == k].mean(0)
                gold[k] = (m_[0] > 100) and (m_[0] - m_[2] > 45) and (m_[0] >= m_[1] * 0.9)
            want = gold[lab]
        idx = idx[want]
        if rule == "rest":
            # the upper garment is the connected garment on the torso: drop what lies in the A-pose arm / hand volume
            Cc = P[F[idx]].mean(1)
            idx = idx[np.abs(Cc[:, 0]) < 0.36]
    return idx


def submesh(P, F, UV, idx):
    Fi = F[idx]
    used, inv = np.unique(Fi.reshape(-1), return_inverse=True)
    return P[used], inv.reshape(-1, 3), UV[used], used


def weld(V, F, tol=1e-6):
    """Merge the UV-seam duplicates (same position): the master is one closed manifold split only by its UV atlas."""
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    W = V[first]
    G = inv.reshape(-1)[F]
    ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])
    return W, G[ok]


def write_obj(path, V, F, UV):
    with open(path, "w") as f:
        for v in V:
            f.write("v %.6f %.6f %.6f\n" % tuple(v))
        for u in UV:
            f.write("vt %.6f %.6f\n" % tuple(u))
        for a, b, c in F + 1:
            f.write("f %d/%d %d/%d %d/%d\n" % (a, a, b, b, c, c))


def read_obj(path):
    V, UV, faces = [], [], []
    for ln in open(path):
        if ln.startswith("v "):
            V.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("vt "):
            UV.append([float(x) for x in ln.split()[1:3]])
        elif ln.startswith("f "):
            faces.append([tuple(int(i) if i else 0 for i in (t.split("/") + ["", ""])[:2]) for t in ln.split()[1:4]])
    V, UV = np.array(V), np.array(UV)
    key = {}
    outV, outUV, F = [], [], []
    for tri in faces:
        row = []
        for vi, ti in tri:
            k = (vi - 1, ti - 1)
            if k not in key:
                key[k] = len(outV)
                outV.append(V[vi - 1])
                outUV.append(UV[ti - 1] if ti else (0, 0))
            row.append(key[k])
        F.append(row)
    return np.array(outV), np.array(F), np.array(outUV)


def decimate(V, F, budget):
    """Geometry-only quadric edge collapse of the WELDED source surface to `budget` triangles (the UVs are re-made and the source albedo / normal baked afterwards: tools/phase/s2_bake.py)."""
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(V, np.float64), face_matrix=np.asarray(F, np.int32)))
    ms.apply_filter("meshing_remove_duplicate_vertices")
    ms.apply_filter("meshing_remove_unreferenced_vertices")
    ms.apply_filter("meshing_decimation_quadric_edge_collapse", targetfacenum=int(budget), qualitythr=0.5, preserveboundary=True, boundaryweight=3.0, preservenormal=True,
                    optimalplacement=True, planarquadric=True, autoclean=True)
    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix()


def decimate_by_component(V, F, budget, min_tris=120):
    """Separate thin shells (rings, bands) are decimated one by one with a budget proportional to their size, so a collapse never bridges the gap between two shells."""
    lab = components(F, len(V))
    n = lab.max() + 1
    sizes = np.bincount(lab)
    outV, outF, base = [], [], 0
    for k in range(n):
        Fk = F[lab == k]
        used, inv = np.unique(Fk.reshape(-1), return_inverse=True)
        tgt = int(max(min_tris, round(budget * sizes[k] / sizes.sum())))
        if len(Fk) <= tgt:
            v, f = V[used], inv.reshape(-1, 3)
        else:
            v, f = decimate(V[used], inv.reshape(-1, 3), tgt)
        outV.append(v)
        outF.append(f + base)
        base += len(v)
    return np.vstack(outV), np.vstack(outF)


def transfer_field(P, F, skin, btree_pts, bV, bF, decay_m=0.06, max_mm=30.0, n_samples=12000, seed=7, zmax=1.55):
    """Body-to-body transfer: where the master's visible SKIN differs from the ship body, the cloth moves with it.  D = (nearest ship-body point - master skin point) at sampled skin faces (head and hands excluded,
    mismatches over `max_mm` treated as pose differences and dropped); a garment vertex takes the Gaussian-weighted mean of the D of the skin samples around it, which fades to zero beyond `decay_m` of any skin sample
    (the legs, where no skin shows, take nothing from it and rely on the local clearance fit)."""
    C = P[F].mean(1)
    sel = np.flatnonzero(skin & (C[:, 2] < zmax) & (C[:, 2] > 0.0) & (np.abs(C[:, 0]) < 0.9))
    rng = np.random.default_rng(seed)
    S = C[rng.choice(sel, min(n_samples, len(sel)), replace=False)]
    d, i = btree_pts[0].query(S)
    D = btree_pts[1][i] - S
    ok = np.linalg.norm(D, axis=1) < max_mm / 1000.0
    S, D = S[ok], D[ok]
    tree = cKDTree(S)

    def apply(X):
        dist, idx = tree.query(X, k=24)
        w = np.exp(-(dist / decay_m) ** 2)
        den = w.sum(1)
        mean = (w[..., None] * D[idx]).sum(1) / np.maximum(den, 1e-12)[:, None]
        conf = np.minimum(1.0, den / 3.0)                      # confidence: few nearby skin samples -> partial transfer
        return mean * conf[:, None]
    return apply, {"skin_samples": int(len(S)), "decay_m": decay_m, "mean_sample_mm": float(np.linalg.norm(D, axis=1).mean() * 1000)}


def surface_samples(V, F, per_face=3, seed=0):
    rng = np.random.default_rng(seed)
    tri = V[F]
    bary = rng.dirichlet([1, 1, 1], size=(len(F), per_face))
    return np.vstack([V, tri.mean(1), np.einsum("nkj,njd->nkd", bary, tri).reshape(-1, 3)])


def correspondence(lo_V, lo_F, hi_V, hi_F):
    """Distance (mm) of the low mesh's vertices, edge midpoints and face centres to the source surface (dense samples of the source)."""
    tree = cKDTree(surface_samples(hi_V, hi_F, per_face=4))
    mids = np.vstack([0.5 * (lo_V[lo_F[:, a]] + lo_V[lo_F[:, b]]) for a, b in ((0, 1), (1, 2), (2, 0))] + [lo_V[lo_F].mean(1)])
    d_all = tree.query(np.vstack([lo_V, mids]))[0] * 1000.0
    return d_all


def winding_inside(S, BV, BF, chunk=160):
    """Generalised winding number of the closed body at each point (Van Oosterom-Strackee solid angles): > 0.5 is inside.  The normal-based sign of clearance.signed_clearance misreads points buried in a bump."""
    A0, B0, C0 = BV[BF[:, 0]], BV[BF[:, 1]], BV[BF[:, 2]]
    out = np.zeros(len(S))
    for s0 in range(0, len(S), chunk):
        p = S[s0:s0 + chunk, None, :]
        a, b, c = A0[None] - p, B0[None] - p, C0[None] - p
        la, lb, lc = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2), np.linalg.norm(c, axis=2)
        num = np.einsum("mnk,mnk->mn", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("mnk,mnk->mn", a, b) * lc + np.einsum("mnk,mnk->mn", b, c) * la + np.einsum("mnk,mnk->mn", c, a) * lb
        out[s0:s0 + chunk] = (2.0 * np.arctan2(num, den)).sum(1) / (4.0 * np.pi)
    return out


class ColumnInside:
    """Inside test for a closed mesh by z-column ray parity (no rtree).  `inside` casts the ray at the query's OWN xy: the triangles whose bounding box covers the query's 2 mm grid cell are tested exactly (barycentric) and the
    crossings below the point are counted.  `inside_cell` is the earlier reading, which evaluated the crossings at the CELL CENTRE: it flips the sign of points within a millimetre or so of a steep wall (measured on the replay's
    own surfaces: 1,009 of the fitted source's 1,404 'inside' vertices were outside, up to 1.25 mm from the body; docs/r14/evidence/f4/support-trace/sign-audit-surfaces-m9.json).  It is kept so the legacy reading can be reproduced."""

    def __init__(self, V, F, cell=0.002):
        self.cell = cell
        self._build_pairs(np.asarray(V, float), np.asarray(F, np.int64), cell)
        self._build_cells(V, F, cell)

    def _build_pairs(self, V, F, cell):
        self.V3, self.F3 = V, F
        self.o = V[:, :2].min(0) - 2 * cell
        self.shape = np.ceil((V[:, :2].max(0) + 2 * cell - self.o) / cell).astype(int) + 1
        tri = V[F]
        lo = np.floor((tri[:, :, :2].min(1) - self.o) / cell).astype(np.int64)
        hi = np.floor((tri[:, :, :2].max(1) - self.o) / cell).astype(np.int64)
        nx, ny = hi[:, 0] - lo[:, 0] + 1, hi[:, 1] - lo[:, 1] + 1
        cnt = nx * ny
        tid = np.repeat(np.arange(len(F)), cnt)
        start = np.cumsum(cnt) - cnt
        k = np.arange(int(cnt.sum())) - np.repeat(start, cnt)
        ix = lo[tid, 0] + k % nx[tid]
        iy = lo[tid, 1] + k // nx[tid]
        cid = ix * self.shape[1] + iy
        order = np.argsort(cid, kind="stable")
        self.pair_cell, self.pair_tri = cid[order], tid[order]

    TIE_BREAK_M = np.array([1.37e-7, 0.91e-7])      # a query whose xy lies exactly on a shared body edge (aligned grids) would count both neighbours or neither: shifted by 0.1 micron it counts exactly one

    def inside(self, S):
        S = np.array(S, float)
        S[:, :2] += self.TIE_BREAK_M
        ij = np.floor((S[:, :2] - self.o) / self.cell).astype(np.int64)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < self.shape[0]) & (ij[:, 1] < self.shape[1])
        cid = np.where(ok, ij[:, 0] * self.shape[1] + ij[:, 1], -1)
        lo = np.searchsorted(self.pair_cell, cid, side="left")
        hi = np.searchsorted(self.pair_cell, cid, side="right")
        cnt = np.where(ok, hi - lo, 0)
        q = np.repeat(np.arange(len(S)), cnt)
        start = np.cumsum(cnt) - cnt
        t = self.pair_tri[np.repeat(lo, cnt) + np.arange(int(cnt.sum())) - np.repeat(start, cnt)]
        a, b, c = self.V3[self.F3[t, 0]], self.V3[self.F3[t, 1]], self.V3[self.F3[t, 2]]
        d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        good = np.abs(d) > 1e-14
        d = np.where(good, d, 1.0)
        px, py = S[q, 0], S[q, 1]
        u = ((px - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (py - a[:, 1])) / d
        v = ((b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (px - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
        hit = good & (u >= 0) & (v >= 0) & (u + v < 1)
        zc = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
        below = hit & (zc < S[q, 2])
        n_below = np.bincount(q[below], minlength=len(S))
        return ok & ((n_below % 2) == 1)

    def _build_cells(self, V, F, cell):
        self.o = V[:, :2].min(0) - 2 * cell
        self.shape = np.ceil((V[:, :2].max(0) + 2 * cell - self.o) / cell).astype(int) + 1
        tri = V[F]
        cells, zs = [], []
        for a, b, c in tri:
            lo = np.floor((np.minimum(np.minimum(a, b), c)[:2] - self.o) / cell).astype(int)
            hi = np.ceil((np.maximum(np.maximum(a, b), c)[:2] - self.o) / cell).astype(int)
            gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
            q = np.c_[gx.ravel(), gy.ravel()] * cell + self.o + 0.5 * cell
            d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(d) < 1e-14:
                continue
            u = ((q[:, 0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (q[:, 1] - a[1])) / d
            v = ((b[0] - a[0]) * (q[:, 1] - a[1]) - (q[:, 0] - a[0]) * (b[1] - a[1])) / d
            k = (u >= 0) & (v >= 0) & (u + v < 1)
            if k.any():
                z = a[2] + u[k] * (b[2] - a[2]) + v[k] * (c[2] - a[2])
                ij = np.c_[gx.ravel()[k], gy.ravel()[k]]
                cells.append(ij[:, 0] * self.shape[1] + ij[:, 1])
                zs.append(z)
        cells, zs = np.concatenate(cells), np.concatenate(zs)
        self.big = 1000.0
        key = cells * self.big + (zs + 10.0)
        self.keys = np.sort(key)

    def inside_cell(self, S):
        ij = np.floor((S[:, :2] - self.o) / self.cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < self.shape[0]) & (ij[:, 1] < self.shape[1])
        cid = np.where(ok, ij[:, 0] * self.shape[1] + ij[:, 1], 0)
        lo = np.searchsorted(self.keys, cid * self.big)
        pos = np.searchsorted(self.keys, cid * self.big + (S[:, 2] + 10.0))
        return ok & (((pos - lo) % 2) == 1)


_COL = {}
from tools.phase import surface_distance as SD_     # noqa: E402


def _cached(V, F, kind, make):
    """One helper per body array, kept with a reference to the array so a recycled id() can never serve another body's helper."""
    key = (id(V), len(V), kind)
    hit = _COL.get(key)
    if hit is None or hit[0] is not V:
        _COL[key] = hit = (V, make())
    return hit[1]


def robust_signed_clearance(S, V, F):
    """clearance.signed_clearance with the EXACT sign (ray parity at the point's own xy, negative inside the body) and, near the body, the EXACT distance.  The sample-based magnitude of clearance.signed_clearance is the distance to the
    nearest body SAMPLE: on a large flat face it reads several millimetres where the point is half a millimetre off the surface (a vertex 0.46 mm outside read -6.9 mm with the old cell-centre sign).  A sample is on the surface, so the
    sample distance is an upper bound; the point-to-triangle distance (nearest sample's owner face and its neighbours) replaces it wherever it is smaller."""
    S = np.asarray(S, float)
    d = np.abs(_ORIG_SIGNED(S, V, F))
    md = _cached(V, F, "md", lambda: SD_.MeshDistance(np.asarray(V, float), np.asarray(F, np.int64), exact=False))
    d = np.minimum(d, md.distance(S))
    inside = _cached(V, F, "col", lambda: ColumnInside(np.asarray(V, float), np.asarray(F))).inside(S)
    return np.where(inside, -d, d)


def legacy_required_push_mm(S, V, F, min_mm=2.4):
    """T4's required push as the earlier estimator read it (nearest-sample distance, cell-centre parity sign): kept beside the exact reading as evidence of the instrument change, never as the gate."""
    from tools.phase import clearance as CL
    d = np.abs((_ORIG_SIGNED or CL.signed_clearance)(np.asarray(S, float), V, F))
    ins = ColumnInside(np.asarray(V, float), np.asarray(F)).inside_cell(np.asarray(S, float))
    return float(np.maximum(0.0, min_mm - np.where(ins, -d, d) * 1000.0).max())


_ORIG_SIGNED = None


def install_robust_sign():
    global _ORIG_SIGNED
    from tools.phase import clearance as CL
    if _ORIG_SIGNED is None:
        _ORIG_SIGNED = CL.signed_clearance
        CL.signed_clearance = robust_signed_clearance


def vertex_adjacency(F, n):
    import scipy.sparse as sp
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    return A


def fit_smooth(V, F, BV, BF, min_mm=2.4, iters=60, smooth_rounds=40, direction="sample"):
    """Local clearance fit: the displacement field that lifts every vertex to >= min_mm off the body is made SMOOTH over the garment (so a hip that sits inside the new body bulges the cloth, it does not tear it) and
    is zero wherever the garment already clears the body.  Returns (V', required push per vertex in mm before smoothing)."""
    install_robust_sign()
    from tools.phase import clearance as CL
    from tools.phase import y4_garments as GAR
    from scipy.spatial import cKDTree
    A = vertex_adjacency(F, len(V))
    deg = np.asarray(A.sum(1)).ravel()
    smp = surface_samples(BV, BF, per_face=4)
    tree = cKDTree(smp)
    X = V.copy()
    D = np.zeros_like(V)
    need0 = None
    for r in range(iters):
        sc = CL.signed_clearance(X, BV, BF) * 1000.0
        need = np.maximum(0.0, min_mm - sc)
        if need0 is None:
            need0 = need.copy()
        if need.max() < 0.05:
            break
        if direction == "body_normal":                                 # shared fit_ops: the exact outward body normal (the direction to the nearest SAMPLE is oblique on a curved body)
            from tools.phase import fit_ops as FO
            away = np.zeros_like(X)
            short = need > 0
            if short.any():
                away[short] = FO.body_normal(X[short], BV, BF, CL.vertex_normals(BV, BF, smooth=1))[1]
        else:
            _, i = tree.query(X)
            away = X - smp[i]
            away *= np.where(sc >= 0, 1.0, -1.0)[:, None]
            away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
        push = need[:, None] / 1000.0 * away
        mask = need > 0
        # diffuse the push over the garment mesh so the surface moves as a cloth, keeping the violators at least at their own push
        S = push.copy()
        for _ in range(smooth_rounds):
            S = 0.5 * S + 0.5 * (A @ S) / np.maximum(deg, 1)[:, None]
            S[mask] = np.where((S[mask] * away[mask]).sum(1)[:, None] >= (need[mask][:, None] / 1000.0), S[mask], S[mask] + (need[mask][:, None] / 1000.0 - (S[mask] * away[mask]).sum(1)[:, None]) * away[mask])
        X = X + S
    return X, need0


def face_floor(V, F, BV, BF, min_mm=3.0, rounds=30, per_face=20):
    """Interior floor: sample `per_face` points inside every triangle (large retopo triangles bridge bumps that the vertex/centre/edge-midpoint floor cannot see); a triangle with a sample inside the body or closer than
    `min_mm` pushes its three vertices out by the worst shortfall, away from the nearest body surface sample.  Returns (V', rounds used, remaining violating samples)."""
    install_robust_sign()
    from tools.phase import clearance as CL
    from scipy.spatial import cKDTree
    smp = surface_samples(BV, BF, per_face=4)
    tree = cKDTree(smp)
    rng = np.random.default_rng(11)
    bary = rng.dirichlet([1.5, 1.5, 1.5], size=per_face)
    X = V.copy()
    left = 0
    for r in range(rounds):
        # per face: `per_face` interior points plus 15 points along its three edges (a rim edge between two vertices that clear the body can still dip toward it; interior samples rarely land on an edge)
        tt = np.array([0.2, 0.4, 0.5, 0.6, 0.8])
        inner = np.einsum("kj,fjd->fkd", bary, X[F])
        edge = np.concatenate([X[F[:, a]][:, None, :] * (1 - tt)[None, :, None] + X[F[:, b]][:, None, :] * tt[None, :, None] for a, b in ((0, 1), (1, 2), (2, 0))], axis=1)
        P = np.concatenate([inner, edge], axis=1).reshape(-1, 3)
        nper = per_face + 15
        sc = CL.signed_clearance(P, BV, BF) * 1000.0
        need = np.maximum(0.0, min_mm - sc)
        left = int((need > 0).sum())
        if left == 0 and not (CL.signed_clearance(X, BV, BF) * 1000.0 < min_mm).any():
            return X, r, 0
        bad = np.flatnonzero(need > 0)
        _, i = tree.query(P[bad])
        away = (P[bad] - smp[i]) * np.where(sc[bad] >= 0, 1.0, -1.0)[:, None]
        away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
        fidx = bad // nper
        push = np.zeros_like(X)
        wsum = np.zeros(len(X))
        for k in range(3):
            np.add.at(push, F[fidx, k], away * (need[bad, None] + 0.3) / 1000.0)
            np.add.at(wsum, F[fidx, k], 1.0)
        X = X + push / np.maximum(wsum, 1)[:, None] * 1.5
        # the vertices themselves (thin straps and chains sit on the body; their vertices need the same floor)
        scv = CL.signed_clearance(X, BV, BF) * 1000.0
        bv = np.flatnonzero(scv < min_mm)
        if len(bv):
            _, iv = tree.query(X[bv])
            av = (X[bv] - smp[iv]) * np.where(scv[bv] >= 0, 1.0, -1.0)[:, None]
            av /= np.maximum(np.linalg.norm(av, axis=1), 1e-9)[:, None]
            X[bv] = X[bv] + av * ((min_mm - scv[bv] + 0.3) / 1000.0)[:, None]
            left += int(len(bv))
    return X, rounds, left


def run(piece, out, budget, body_npz, skip_fit, max_push_mm=8.0, no_transfer=False):
    from tools.phase import writer_gate
    writer_gate.begin("tools/phase/s2_garment_derive.py", region=PIECES[piece]["region"], candidate=str(out),
                      derivation={"kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": GLB_SHA})
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    P, F, UV, skin, col = load_segmented()
    s, R, t = align_transform()
    P = s * (P @ R.T) + t
    idx = select(piece, P, F, skin, body_tree(body_npz))
    hiV, hiF, hiUV, used = submesh(P, F, UV, idx)
    face_ids_sha = hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest()
    np.savez(out / (piece + ".source.npz"), V=hiV.astype(np.float32), F=hiF.astype(np.int32), UV=hiUV.astype(np.float32))      # the UV-carrying source submesh the bake reads
    print("source faces kept", len(idx), "verts", len(hiV), "sha", face_ids_sha[:12], "%.0fs" % (time.time() - t0), flush=True)
    wV, wF = weld(hiV, hiF)
    loV, loF = (decimate_by_component if PIECES[piece].get("shells") else (lambda a, b, c: decimate(a, b, c)))(wV, wF, budget)
    loUV = np.zeros((len(loV), 2))
    print("retopo", len(loF), "tris (welded source %d)" % len(wF), "%.0fs" % (time.time() - t0), flush=True)
    d = correspondence(loV, loF, wV, wF)
    corr = {"samples": int(len(d)), "p50_mm": float(np.percentile(d, 50)), "p95_mm": float(np.percentile(d, 95)), "max_mm": float(d.max()), "tolerance_mm": 0.5}
    print("correspondence", corr, flush=True)
    np.savez(out / (piece + ".prefit.npz"), V=loV.astype(np.float32), F=loF.astype(np.int32))        # the retopologised surface before the body fit: the bake's low mesh
    transfer = {"skipped": True}
    if not skip_fit and not no_transfer:
        bd = np.load(body_npz)
        bsmp = surface_samples(bd["V"].astype(np.float64), bd["F"], per_face=4)
        Praw, Fraw, _UV, skin_raw, _c = load_segmented()
        Pal = s * (Praw @ R.T) + t
        apply, transfer = transfer_field(Pal, Fraw, skin_raw, (cKDTree(bsmp), bsmp), bd["V"], bd["F"], zmax=(1.95 if piece == "head" else 1.55))
        T = apply(loV)
        transfer.update({"applied_mean_mm": float(np.linalg.norm(T, axis=1).mean() * 1000), "applied_p95_mm": float(np.percentile(np.linalg.norm(T, axis=1) * 1000, 95)), "applied_max_mm": float(np.linalg.norm(T, axis=1).max() * 1000)})
        loV = loV + T
        print("transfer", transfer, flush=True)
    fit = {"skipped": True}
    V2 = loV.copy()
    if not skip_fit:
        from tools.phase import y4_garments as GAR
        body = GAR.load_body(body_npz)
        BV, BF = body
        V2, need0 = fit_smooth(loV, loF, BV, BF)
        V2, hist = GAR.exact_repair(V2, loF, BV, BF, min_mm=2.4, rounds=40)          # the exact floor for what the smooth field left
        V2, ff_rounds, ff_left = face_floor(V2, loF, BV, BF)
        hist = list(hist) + [("face_floor_rounds", ff_rounds, "left", ff_left)]
        disp = np.linalg.norm(V2 - loV, axis=1) * 1000.0
        moved = disp > 0.05
        fit = {"moved_vertices": int(moved.sum()), "of": int(len(V2)), "mean_mm": float(disp[moved].mean()) if moved.any() else 0.0, "p95_mm": float(np.percentile(disp[moved], 95)) if moved.any() else 0.0,
               "max_mm": float(disp.max()), "required_push_p95_mm": float(np.percentile(need0[need0 > 0], 95)) if (need0 > 0).any() else 0.0, "required_push_max_mm": float(need0.max()),
               "violating_vertices_before": int((need0 > 0).sum()), "max_allowed_mm": max_push_mm, "within_limit": bool(disp.max() <= max_push_mm), "repair_history_tail": hist[-3:]}
        print("fit", fit, flush=True)
    npz = out / (piece + ".npz")
    np.savez(npz, V=V2.astype(np.float32), F=loF.astype(np.int32), UV=loUV.astype(np.float32))
    receipt = {"schema": "af-derivation-receipt/1", "piece": piece, "note": PIECES[piece]["note"], "kind": "SOURCE_SURFACE_RETOPOLOGY", "chronicle": "lord-z seq 47 (derive), seq 55 (final target governs)",
               "source_path": GLB, "source_sha256": GLB_SHA, "source_task": "meshy 01a051c4-38f2-7539-a87d-8887d2bd5ded (the approved master's generation)",
               "kept_source_faces": int(len(idx)), "kept_face_ids_sha256": face_ids_sha, "alignment": {"s": s, "R": R.tolist(), "t": t.tolist(), "method": "trimmed similarity ICP on master skin vs ship body, median 6.9 mm"},
               "budget_tris": int(budget), "triangles": int(len(loF)), "correspondence": corr, "body_transfer": transfer, "fit": fit, "npz_sha256": sha256_file(npz), "elapsed_s": round(time.time() - t0, 1)}
    (out / (piece + ".derivation.json")).write_text(json.dumps(receipt, indent=1), encoding="utf-8", newline="\n")
    return receipt


def finalize(piece, out):
    """Attach the bake's UVs (seams split) to the fitted piece: <piece>.npz (V, F, UV) + texture hashes in the receipt.  The piece's npz_sha256 is re-stamped, so the receipt verifies the FINAL bytes."""
    out = Path(out)
    if piece == "trousers":
        from tools.phase import coarse_review as CR
        CR.require_final_reviewed(out, piece)
    z = np.load(out / (piece + ".npz"))
    V, F = z["V"].astype(np.float64), z["F"]
    lu = np.load(out / (piece + ".loopuv.npz"))
    uv = lu["loop_uv"].astype(np.float64)
    assert len(uv) == F.size, "loop UV count %d != corners %d" % (len(uv), F.size)
    key = np.c_[F.reshape(-1), np.round(uv * 1e5).astype(np.int64)]
    uniq, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V2 = V[F.reshape(-1)[first]]
    UV2 = uv[first]
    F2 = inv.reshape(-1).reshape(-1, 3)
    np.savez(out / (piece + ".npz"), V=V2.astype(np.float32), F=F2.astype(np.int32), UV=UV2.astype(np.float32))
    rp = out / (piece + ".derivation.json")
    r = json.loads(rp.read_text(encoding="utf-8"))
    bk = json.loads((out / (piece + ".bake.json")).read_text(encoding="utf-8"))
    r["textures"] = {k: {"path": v["path"], "sha256": sha256_file(v["path"]), "nonblack_share": v["nonblack_share"]} for k, v in bk.items()}
    # bake hit evidence: of the texels that fall inside the UV islands, the share that the bake actually wrote (albedo not black; normal not the flat default), per map
    from PIL import Image, ImageDraw
    res = Image.open(out / (piece + "_albedo.png")).size[0]
    mask = Image.new("L", (res, res), 0)
    dm = ImageDraw.Draw(mask)
    uv3 = uv.reshape(-1, 3, 2)
    for tri in uv3:
        dm.polygon([(float(u) * res, (1.0 - float(v)) * res) for u, v in tri], fill=255)
    isl = np.asarray(mask) > 0
    alb = np.asarray(Image.open(out / (piece + "_albedo.png")).convert("RGB")).astype(int)
    nrm = np.asarray(Image.open(out / (piece + "_normal.png")).convert("RGB")).astype(int)
    hit_a = float(((alb.sum(axis=2) > 12) & isl).sum() / max(isl.sum(), 1))
    hit_n = float(((np.abs(nrm - np.array([128, 128, 255])).sum(axis=2) > 6) & isl).sum() / max(isl.sum(), 1))
    r["bake_hits"] = {"island_texels": int(isl.sum()), "albedo_hit_share": hit_a, "normal_nonflat_share": hit_n, "note": "texels inside the UV islands that the bake wrote; albedo_hit_share < 0.99 means misses (black texels inside an island)"}
    r["texture_source"] = "baked from the master's own albedo (the source submesh's UVs) onto the retopologised surface's new UVs; tangent normal baked from the source geometry"
    r["vertices_with_uv_seams"] = int(len(V2))
    r["npz_sha256"] = sha256_file(out / (piece + ".npz"))
    rp.write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("piece", choices=sorted(PIECES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--finalize", action="store_true", help="attach the bake's UVs to an already derived + baked piece")
    ap.add_argument("--body-npz", default="C:/s/z1/lod-z2.npz")
    ap.add_argument("--skip-fit", action="store_true")
    ap.add_argument("--no-transfer", action="store_true")
    a = ap.parse_args(argv)
    if a.finalize:
        r = finalize(a.piece, a.out)
        print(json.dumps({"piece": a.piece, "triangles": r["triangles"], "verts": r["vertices_with_uv_seams"], "textures": r["textures"]}, indent=1))
        return
    r = run(a.piece, a.out, a.budget, a.body_npz, a.skip_fit, no_transfer=a.no_transfer)
    print(json.dumps({k: r[k] for k in ("piece", "triangles", "correspondence", "fit")}, indent=1))


if __name__ == "__main__":
    main()
