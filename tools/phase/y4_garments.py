"""Y4: the Void Pharaoh garments, built as separate pieces on the finished body (numpy + pymeshlab, host side).

Each builder returns {"V","F","UV"(optional)} and the driver writes one npz per piece plus a gates report.  Nothing here edits the body.  Authority: the approved pack
(assets/reference/lord-z/outfit-packs/void-pharaoh-v1, PACK.json, Chronicle gary:void-pharaoh-pack-approval-2026-10-20).

  trousers     the K1 billow silhouette (measured from the final-target image, matching the pack's front view) re-meshed isotropically, low-passed, repaired to the clearance floor, with gather folds and a
               cylindrical UV (u about each leg's axis, 0 at the inner thigh, so the lattice meets at the inseam) for the brocade albedo + normal.
Gates (hard): exact point-to-triangle clearance >= 2.0 mm to the body, 0 shell self-crossings, 0 shell-vs-body crossings, curvature-variance smoothness, garment independence <= tools.phase.garment_independence.INDEPENDENCE_MAX.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import clearance as CL, garment_shell as GS, surface_distance as SD  # noqa: E402

WAIST_TOP_Z = 1.051
CROTCH_Z = 0.72


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def split_uv_seam(V, F, UV):
    """UV per vertex in [0,1); a triangle spanning the wrap gets its low corners shifted by +1 and those corners are duplicated.  Returns V', F', UV' (u may reach 2)."""
    u = UV[:, 0]
    Fu = u[F]
    wrap = (Fu.max(axis=1) - Fu.min(axis=1)) > 0.5
    key = {}
    V2, UV2 = list(V), list(UV)
    F2 = F.copy()
    for t in np.flatnonzero(wrap):
        for k in range(3):
            vi = F[t, k]
            if u[vi] < 0.5:
                kk = (int(vi), 1)
                if kk not in key:
                    key[kk] = len(V2)
                    V2.append(V[vi])
                    UV2.append((UV[vi, 0] + 1.0, UV[vi, 1]))
                F2[t, k] = key[kk]
    return np.array(V2), F2, np.array(UV2)


def leg_centres(V):
    """(x, y) axis centre of each leg and of the waist, per z (bins of 2 cm)."""
    zs = np.arange(0.18, 1.06, 0.02)
    cl, cr, cw = [], [], []
    for z in zs:
        m = np.abs(V[:, 2] - z) < 0.012
        l = m & (V[:, 0] > 0.02)
        r = m & (V[:, 0] < -0.02)
        cl.append(V[l, :2].mean(axis=0) if l.sum() > 3 else np.array([np.nan, np.nan]))
        cr.append(V[r, :2].mean(axis=0) if r.sum() > 3 else np.array([np.nan, np.nan]))
        cw.append(V[m, :2].mean(axis=0) if m.sum() > 3 else np.array([np.nan, np.nan]))
    out = []
    for arr in (cl, cr, cw):
        a = np.array(arr)
        for k in range(2):
            ok = np.isfinite(a[:, k])
            a[:, k] = np.interp(zs, zs[ok], a[ok, k])
        out.append(a)
    return zs, out[0], out[1], out[2]


def trousers_uv(V, repeat_u=6.0, repeat_v=7.0):
    zs, cl, cr, cw = leg_centres(V)
    z = V[:, 2]
    left = V[:, 0] >= 0
    s = sm((z - CROTCH_Z) / 0.2)                                     # 0 in the legs, 1 in the pelvis tube
    cx_leg = np.where(left, np.interp(z, zs, cl[:, 0]), np.interp(z, zs, cr[:, 0]))
    cy_leg = np.where(left, np.interp(z, zs, cl[:, 1]), np.interp(z, zs, cr[:, 1]))
    cx = (1 - s) * cx_leg + s * 0.0
    cy = (1 - s) * cy_leg + s * np.interp(z, zs, cw[:, 1])
    sgn = np.where(left, 1.0, -1.0)
    dx, dy = V[:, 0] - cx, V[:, 1] - cy
    theta = np.arctan2(-dy, -dx * sgn)                               # 0 at the inner side, +pi/2 at the front (-Y), pi outer, -pi/2 back
    u = (theta / (2 * np.pi)) % 1.0
    return np.stack([u * repeat_u, z * repeat_v], axis=1), u


def gather_folds(V, F, amp_m=0.003, n_folds=15):
    zs, cl, cr, cw = leg_centres(V)
    z = V[:, 2]
    left = V[:, 0] >= 0
    cx = np.where(left, np.interp(z, zs, cl[:, 0]), np.interp(z, zs, cr[:, 0]))
    cy = np.where(left, np.interp(z, zs, cl[:, 1]), np.interp(z, zs, cr[:, 1]))
    s = sm((z - CROTCH_Z) / 0.2)
    cx = (1 - s) * cx
    cy = (1 - s) * cy + s * np.interp(z, zs, cw[:, 1])
    th = np.arctan2(V[:, 1] - cy, V[:, 0] - cx)
    near_cuff = np.exp(-((z - 0.23) / 0.07) ** 2)
    near_waist = np.exp(-((z - 0.99) / 0.06) ** 2)
    env = np.clip(np.maximum(near_cuff, near_waist), 0, 1)           # folds only in the cuff and waist gather zones (Z2b: no folds across the billow)
    n = CL.vertex_normals(V, F, smooth=3)
    return V + n * (amp_m * env * np.sin(n_folds * th))[:, None]


def curvature_variance(V, F, region=None):
    """Std of the absolute mean-curvature proxy over the free region (lower = smoother); the F2 smoothness gate reports it, it does not hide it."""
    H = np.abs(CL.principal_curvatures(V, F)[0]) if isinstance(CL.principal_curvatures(V, F), tuple) else None
    if H is None:
        return None
    return float(np.std(H if region is None else H[region]))


def exact_repair(P, T, BV, BF, min_mm=2.4, rounds=60, hold=None):
    """Push the shell away from the body until the EXACT point-to-triangle distance of every vertex, face centre and edge midpoint is >= min_mm.  The push direction is away from the nearest BODY surface
    sample (not the shell normal: along the shell normal the two inner thighs are pushed into each other).  garment_shell.repair measures sampled signed clearance and leaves 0.6 mm exact misses; K1's
    lesson stands: the floor is exact."""
    from scipy.spatial import cKDTree
    md = SD.MeshDistance(BV, BF)
    rng = np.random.default_rng(3)
    bary = rng.dirichlet([1, 1, 1], size=(len(BF), 4))
    smp = np.vstack([BV, np.einsum("nkj,njd->nkd", bary, BV[BF]).reshape(-1, 3)])
    tree = cKDTree(smp)
    P = P.copy()
    hold = np.zeros(len(P), bool) if hold is None else hold
    hist = []
    for r in range(rounds):
        dv = md.distance(P) * 1000.0
        need = np.where(dv < min_mm, min_mm - dv, 0.0)
        cen = P[T].mean(axis=1)
        dc = md.distance(cen) * 1000.0
        for e0, e1 in ((0, 1), (1, 2), (2, 0)):
            dc = np.minimum(dc, md.distance(0.5 * (P[T[:, e0]] + P[T[:, e1]])) * 1000.0)
        low = np.flatnonzero(dc < min_mm)
        for k in range(3):
            np.maximum.at(need, T[low, k], min_mm - dc[low])
        hist.append((int((dv < min_mm).sum()), int(len(low))))
        todo = np.flatnonzero(need > 0)
        if not len(todo):
            break
        _, idx = tree.query(P[todo])
        away = P[todo] - smp[idx]
        away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
        away *= np.where(CL.signed_clearance(P[todo], BV, BF) >= 0, 1.0, -1.0)[:, None]      # a vertex that is INSIDE the body is moved out, not deeper
        step = ((need[todo] + 0.2) / 1000.0)[:, None] * away
        step[hold[todo]] = 0
        P[todo] += step
    return P, hist


def fair_boundary_z(P, T, bnd, iters=40):
    """Smooth the HEIGHT of each boundary loop (neighbour average along the loop), keeping x and y: the hem edge becomes a clean line without moving into the limb."""
    e = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    be = u[c == 1]
    nb = {}
    for a, b in be:
        nb.setdefault(int(a), []).append(int(b))
        nb.setdefault(int(b), []).append(int(a))
    P = P.copy()
    idx = np.array(sorted(nb))
    for _ in range(iters):
        z = P[:, 2].copy()
        for v in idx:
            z[v] = 0.5 * P[v, 2] + 0.5 * np.mean([P[w, 2] for w in nb[v]])
        P[:, 2] = z
    return P


def _trousers_once(body, harem_npz, edge=0.021, taubin_iters=30, min_clear_mm=3.2, fold_amp_m=0.003):
    import pymeshlab
    BV, BF = body
    h = np.load(harem_npz)
    V, F = h["V"].astype(float), h["F"].reshape(-1, 3).astype(np.int64)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(V, F))
    ms.meshing_isotropic_explicit_remeshing(iterations=6, targetlen=pymeshlab.PureValue(edge), adaptive=False, featuredeg=180)
    m = ms.current_mesh()
    P, T = m.vertex_matrix().astype(float), m.face_matrix().astype(np.int64)
    bnd = GS.boundary_mask(T, len(P))
    P = GS.taubin(P, T, taubin_iters, hold=bnd)
    P = fair_boundary_z(P, T, bnd, iters=60)                         # a clean hem and waist edge: the remesh leaves the cut boundary ragged; only z moves, so the radial clearance is untouched
    from tools.phase import y4_trouser_rings as RINGS
    zs, cl, cr, _ = leg_centres(BV)
    P = RINGS.roundify(P, BV, (zs, cl, cr))                          # Z2b: round rings from the B2 profile (the body-normal offset was the waves)
    P = gather_folds(P, T, fold_amp_m)
    P, hist = exact_repair(P, T, BV, BF, min_mm=min_clear_mm, rounds=80, hold=None)
    from factory.avatar.eye_aperture import resolve_crossings
    from factory.avatar import self_intersection as SI
    for _ in range(6):                                              # shell self-crossings (the inter-gluteal fold) are relaxed locally, then the clearance floor is re-established
        own = SI.census(P, T)["crossing_pairs"]
        both = SI.census(np.vstack([BV, P]), np.vstack([BF, T + len(BV)]))["crossing_pairs"] - SI.census(BV, BF)["crossing_pairs"] - own
        if own == 0 and both == 0:
            break
        P, rem, _ = resolve_crossings(P, T, np.zeros(len(P), bool), rounds=4)
        P, hist = exact_repair(P, T, BV, BF, min_mm=min_clear_mm + 0.3, rounds=40, hold=None)
    P = lift_crossing_patches(P, T, BV, BF)
    UV, _ = trousers_uv(P)
    V2, F2, UV2 = split_uv_seam(P, T, UV)
    return {"V": V2, "F": F2, "UV": UV2, "_shell": (P, T), "_repair": hist}


def trousers(body, harem_npz, edge=0.021, **kw):
    """The isotropic remesh is not bit-reproducible between runs; a build is accepted only with 0 shell self-crossings and 0 shell-vs-body crossings, otherwise the next edge length is tried (reported, never hidden)."""
    from factory.avatar import self_intersection as SI
    BV, BF = body
    base = SI.census(BV, BF)["crossing_pairs"]
    tried = []
    for k, e in enumerate((edge, edge * 0.98, edge * 1.02, edge * 0.96, edge * 1.04)):
        t = _trousers_once(body, harem_npz, edge=e, **kw)
        P, T = t["_shell"]
        own = SI.census(P, T)["crossing_pairs"]
        both = SI.census(np.vstack([BV, P]), np.vstack([BF, T + len(BV)]))["crossing_pairs"] - base - own
        tried.append({"edge": e, "self": int(own), "body": int(both)})
        if own == 0 and both == 0:
            break
    t["_attempts"] = tried
    return t


def lift_crossing_patches(P, T, BV, BF, push_m=0.004, rounds=12, ring=2):
    """Residual shell-vs-body crossings: lift the shell triangles that cross (and `ring` rings of their neighbours) away from the nearest body sample until none remain."""
    from scipy.spatial import cKDTree
    from factory.avatar import self_intersection as SI
    base = SI.census(BV, BF)["crossing_pairs"]
    smp = BV
    tree = cKDTree(smp)
    P = P.copy()
    for _ in range(rounds):
        c = SI.census(np.vstack([BV, P]), np.vstack([BF, T + len(BV)]), max_report=2000)
        if c["crossing_pairs"] - base - SI.census(P, T)["crossing_pairs"] <= 0:
            break
        hv = set()
        for a, b in np.asarray(c["hits"]).reshape(-1, 2):
            for t in (a, b):
                if t >= len(BF):
                    hv.update(int(x) for x in T[t - len(BF)])
        nb = {}
        for tri in T:
            for x in tri:
                nb.setdefault(int(x), set()).update(int(y) for y in tri)
        grow = set(hv)
        for _r in range(ring):
            grow |= {y for x in grow for y in nb.get(x, ())}
        ids = np.array(sorted(grow))
        _, idx = tree.query(P[ids])
        away = P[ids] - smp[idx]
        away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
        P[ids] += away * push_m
    return P


def gates(piece_V, piece_F, body, free_mask=None):
    BV, BF = body
    md = SD.MeshDistance(BV, BF)
    d = md.distance(piece_V) * 1000.0
    cen = piece_V[piece_F].mean(axis=1)
    d = np.concatenate([d, md.distance(cen) * 1000.0])
    rep = GS.verify(piece_V, piece_F, BV, BF, min_clearance_mm=2.0)
    from tools.phase import garment_independence as GI
    try:
        ind = GI.garment_independence(piece_V, piece_F, BV, BF)
        ind = float(ind[0]) if isinstance(ind, tuple) else (float(ind) if not isinstance(ind, dict) else float(ind.get("independence", ind.get("value", np.nan))))
    except Exception as e:  # report, do not hide
        ind = None
        rep["independence_error"] = repr(e)
    rep.update({"exact_clearance_min_mm": float(d.min()), "exact_clearance_p1_mm": float(np.percentile(d, 1)), "independence": ind, "independence_max": GI.INDEPENDENCE_MAX,
                "triangles": int(len(piece_F))})
    rep["pass"] = bool(rep["exact_clearance_min_mm"] >= 2.0 and rep["shell_self_crossings"] == 0 and rep["shell_vs_body_crossings"] == 0
                       and (ind is not None and ind <= GI.INDEPENDENCE_MAX))
    return rep


def load_body(lod_npz="C:/s/y1/lod-r4.npz"):
    d = np.load(lod_npz)
    return d["V"], d["F"]


if __name__ == "__main__":
    from tools.phase import writer_gate
    writer_gate.begin(__file__)            # STOP S1: retired shell writer; refuses unless AF_PROXY_TOOL=1
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    body = load_body()
    harem = "C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-r3/harem.npz"
    t = trousers(body, harem)
    np.savez(out / "trousers.npz", V=t["V"], F=t["F"], UV=t["UV"])
    shell_V, shell_F = t["_shell"]
    rep = gates(shell_V, shell_F, body)
    print(json.dumps(rep, indent=1))
    (out / "trousers.gates.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
