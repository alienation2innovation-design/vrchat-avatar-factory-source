"""Source-preserving carrier: welded source mesh, protection locks and the whole-avatar colour, shading and island checks.

Extracted VERBATIM from tools/relay_fidelity_wholebody.py and tools/relay_source_semantics.py (product-neutral code; Relay's file is hash-guarded by Phase 5 Amendment 6 and is left untouched).  tests/unit/qa/test_carrier_extraction_parity.py proves
the definitions here are AST-identical to the originals, so the two cannot drift.  No Relay coordinate, region or setting lives here: every threshold is a named constant carried from the declared
factory policy and every region is derived from the avatar's own source."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from factory.qa import face_appearance as APP
from factory.qa import face_carrier_defects as D
from factory.qa import face_graft_checks as G
from factory.qa import face_preflight as PF

# declared factory policy constants (identical to Phase 5 Amendment 6; never changed after seeing a result)
BORDER_SAMPLES = (0.2, 0.4, 0.5, 0.6, 0.8)
CREASE_DEG = 15.0
SHADE_NB_MM = 0.5
SHADE_DEG = 25.0
EPS_MM = 0.5


def source_mesh(S):
    """Welded source mesh with per-corner attributes: positions (nw,3), faces over welded ids, corner UV / normals, the source face id of every kept face."""
    wid = G.weld_ids(S.P)
    nw = int(wid.max()) + 1
    Pw = np.zeros((nw, 3))
    Pw[wid] = S.P
    Fw = wid[S.F_oriented]
    ok = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    return Pw, Fw[ok], S.UV[S.F_oriented[ok]], S.N[S.F_oriented[ok]], np.nonzero(ok)[0], wid


def colour_border_locks(S, Fw, cuv, nv) -> np.ndarray:
    """Welded vertices at a visible colour border: an edge whose end colours, or any of BORDER_SAMPLES points along it (against the linear mix of the end colours), differ by more than the existing BAD_ERR bound."""
    smat = S.single_material()
    c = np.asarray(smat.albedo(cuv.reshape(-1, 2))).reshape(len(Fw), 3, 4)
    locks = np.zeros(nv, bool)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        border = APP._err(c[:, a], c[:, b]) > APP.BAD_ERR
        for t in BORDER_SAMPLES:
            cm = np.asarray(smat.albedo((1 - t) * cuv[:, a] + t * cuv[:, b]))
            border |= APP._err(cm, (1 - t) * c[:, a] + t * c[:, b]) > APP.BAD_ERR
        locks[Fw[border][:, [a, b]].reshape(-1)] = True
    return locks


def crease_locks(Pw, Fw, nv, deg=CREASE_DEG) -> np.ndarray:
    """Welded vertices where the incident source faces' geometric normals differ by more than `deg` (creases that smooth vertex normals hide)."""
    n = np.cross(Pw[Fw[:, 1]] - Pw[Fw[:, 0]], Pw[Fw[:, 2]] - Pw[Fw[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    n = n / np.maximum(ln, 1e-30)[:, None]
    ok = ln > 1e-18
    acc = np.zeros((nv, 3))
    cnt = np.zeros(nv)
    for k in range(3):
        np.add.at(acc, Fw[ok, k], n[ok])
        np.add.at(cnt, Fw[ok, k], 1.0)
    m = acc / np.maximum(np.linalg.norm(acc, axis=1), 1e-30)[:, None]
    worst = np.ones(nv)
    for k in range(3):
        d = (m[Fw[ok, k]] * n[ok]).sum(axis=1)
        np.minimum.at(worst, Fw[ok, k], d)
    return worst < np.cos(np.radians(deg))


def colour_check(S, arr) -> dict:
    """Foreign-colour faces over the whole avatar: the carrier colour is the SOURCE texture at the candidate's own UV, compared with the source colour at the matched point and (the neighbourhood rule) around it."""
    from tools import relay_fidelity_graft as GR
    smat = S.single_material()
    F = arr["F"]
    P = arr["P"]
    nF = len(F)
    pos = np.einsum("sk,fkc->fsc", GR.BARY, P[F]).reshape(-1, 3)
    uv = np.einsum("sk,fkc->fsc", GR.BARY, arr["cuv"]).reshape(-1, 2)
    nrm = np.einsum("sk,fkc->fsc", GR.BARY, arr["cn"]).reshape(-1, 3)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    res = S.query(pos, nrm, max_distance=0.02, facing_min=0.0, chunk=150_000)
    hit = ~res["miss"]
    err = np.full(len(pos), 2.0)
    hi = np.nonzero(hit)[0]
    c_hi = np.asarray(smat.albedo(uv[hi]))
    err[hi] = APP._err(smat.albedo(S.uv_at(res["tri"][hi], res["bary"][hi])), c_hi)
    over = np.nonzero(err > APP.BAD_ERR)[0]
    nb = np.full((len(over), len(GR.NEIGHBOUR_OFFSETS)), np.inf)
    if len(over):
        c_over = np.asarray(smat.albedo(uv[over]))
        mp = res["point"][over]
        ns = S.normal_at(res["tri"][over], res["bary"][over])
        t1 = np.cross(ns, np.array([0.3, 0.5, 0.8]))
        t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
        t2 = np.cross(ns, t1)
        for k, (a, b) in enumerate(GR.NEIGHBOUR_OFFSETS):
            r2 = S.query(mp + (a * t1 + b * t2) * G.NB_MM * 1e-3, None, max_distance=0.005, facing_min=-2.0, chunk=150_000)
            h2 = ~r2["miss"]
            if h2.any():
                nb[h2, k] = APP._err(smat.albedo(S.uv_at(r2["tri"][h2], r2["bary"][h2])), c_over[h2])
    flag = np.zeros(len(pos), bool)
    flag[over] = G.corrupt_samples(err[over], nb, APP.BAD_ERR)
    faces = G.faces_with_any(flag, len(GR.BARY))
    return {"faces": faces, "count": int(faces.sum()), "samples": int(len(pos)), "samples_over_bound": int(len(over))}


def island_census(P, F, UV) -> dict:
    """UV islands of a carrier (corners agreeing in position and UV are one vertex): count and per-island area; compared with the source's."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    wid = G.weld_ids(P.reshape(-1, 3))
    uvk = np.round(UV / 1e-5).astype(np.int64)
    _, uvw = np.unique(np.concatenate([wid[:, None], uvk], axis=1), axis=0, return_inverse=True)
    uvw = uvw.reshape(-1)
    Fi = uvw[F]
    n = int(uvw.max()) + 1
    r = np.concatenate([Fi[:, 0], Fi[:, 1], Fi[:, 2]])
    c = np.concatenate([Fi[:, 1], Fi[:, 2], Fi[:, 0]])
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    return {"face_island": lab[Fi[:, 0]], "islands": int(lab.max()) + 1}


def shading_check(S, arr) -> dict:
    """Per-face shading-normal comparison with the source at the matched point (normal map applied in the glTF tangent frame, as the viewer does), over the whole avatar."""
    from factory.qa import face_carrier_bake as CB
    from tools import relay_fidelity_graft as GR
    smat = S.single_material()
    P, F = arr["P"], arr["F"]
    dpdu, ok_c, _ = CB.tri_frames(P, F, arr["UV"])
    pos = np.einsum("sk,fkc->fsc", GR.BARY, P[F]).reshape(-1, 3)
    uv = np.einsum("sk,fkc->fsc", GR.BARY, arr["cuv"]).reshape(-1, 2)
    nrm = CB._unit(np.einsum("sk,fkc->fsc", GR.BARY, arr["cn"]).reshape(-1, 3))
    tri = np.repeat(np.arange(len(F)), len(GR.BARY))
    res = S.query(pos, nrm, max_distance=0.02, facing_min=0.0, chunk=150_000)
    hit = ~res["miss"]
    hi = np.nonzero(hit)[0]
    Tc, Bc, _ = CB.frame(nrm[hi], dpdu[tri[hi]], ok_c[tri[hi]])
    ts_c = smat.normal_ts(uv[hi])
    c_n = nrm[hi] if ts_c is None else CB._unit(ts_c[:, 0:1] * Tc + ts_c[:, 1:2] * Bc + ts_c[:, 2:3] * nrm[hi])
    suv = S.uv_at(res["tri"][hi], res["bary"][hi])
    Ts, Bs, _ = S.frame_at(res["tri"][hi], res["bary"][hi])
    Ns = S.normal_at(res["tri"][hi], res["bary"][hi])
    ts_s = smat.normal_ts(suv)
    s_n = Ns if ts_s is None else CB._unit(ts_s[:, 0:1] * Ts + ts_s[:, 1:2] * Bs + ts_s[:, 2:3] * Ns)
    ang = np.degrees(np.arccos(np.clip((c_n * s_n).sum(1), -1.0, 1.0)))
    # NEIGHBOURHOOD RULE: a sample whose normal differs by more than SHADE_DEG is flagged only if NO source shading normal within SHADE_NB_MM of the matched point is within SHADE_DEG of it
    over = np.nonzero(ang > SHADE_DEG)[0]
    if len(over):
        mp = res["point"][hi[over]]
        ns = Ns[over]
        t1 = np.cross(ns, np.array([0.3, 0.5, 0.8]))
        t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
        t2 = np.cross(ns, t1)
        best = ang[over].copy()
        for a_, b_ in GR.NEIGHBOUR_OFFSETS:
            r2 = S.query(mp + (a_ * t1 + b_ * t2) * SHADE_NB_MM * 1e-3, None, max_distance=0.005, facing_min=-2.0, chunk=150_000)
            h2 = ~r2["miss"]
            if not h2.any():
                continue
            suv2 = S.uv_at(r2["tri"][h2], r2["bary"][h2])
            Ts2, Bs2, _ = S.frame_at(r2["tri"][h2], r2["bary"][h2])
            Ns2 = S.normal_at(r2["tri"][h2], r2["bary"][h2])
            ts2 = smat.normal_ts(suv2)
            n2 = Ns2 if ts2 is None else CB._unit(ts2[:, 0:1] * Ts2 + ts2[:, 1:2] * Bs2 + ts2[:, 2:3] * Ns2)
            a2 = np.degrees(np.arccos(np.clip((c_n[over][h2] * n2).sum(1), -1.0, 1.0)))
            best[np.nonzero(h2)[0]] = np.minimum(best[np.nonzero(h2)[0]], a2)
        ang = ang.copy()
        ang[over] = best
    full = np.zeros(len(pos))
    full[hi] = ang
    faces = (full.reshape(-1, len(GR.BARY)) > SHADE_DEG).any(axis=1)
    return {"faces": faces, "count": int(faces.sum()), "p99_deg": float(np.percentile(ang, 99)), "p9999_deg": float(np.percentile(ang, 99.99)), "max_deg": float(ang.max()), "samples": int(len(pos))}


def islands(S):
    """(per-face island id, per-vertex uv-weld id).  Faces are connected when they share a vertex that agrees in position and UV."""
    wid = G.weld_ids(S.P)
    uvk = np.round(S.UV / 1e-5).astype(np.int64)
    key = np.concatenate([wid[:, None], uvk], axis=1)
    _, uvw = np.unique(key, axis=0, return_inverse=True)
    uvw = uvw.reshape(-1)
    F = S.F_oriented
    n = int(uvw.max()) + 1
    r = np.concatenate([uvw[F[:, 0]], uvw[F[:, 1]], uvw[F[:, 2]]])
    c = np.concatenate([uvw[F[:, 1]], uvw[F[:, 2]], uvw[F[:, 0]]])
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    return lab[uvw[F[:, 0]]], uvw
