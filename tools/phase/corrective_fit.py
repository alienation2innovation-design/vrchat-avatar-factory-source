"""Fit additions to a garment's EXISTING driven corrective shape keys so that a piece stops clipping a surface in the posed states the keys are driven for, from a Unity `AFGarment -afDump` directory.  Pure numpy/scipy; avatar-agnostic.

    python -m tools.phase.corrective_fit --dump DIR --garment-json garment.json --piece x,y,z --against body|host --host x,y,z --poses crouch,sit,zero --keys keys.json --clearance-mm 3 --out fit.npz --report fit.json

--supports is the npz written by tools/phase/key_support_dump.py on the EXACT blend (rest_blender (n,3) and mask_<key> (n,) per corrective key: where the key already moves the vertex); the fit is refused unless every welded vertex of the piece finds its Blender vertex within 0.1 mm.

WHY.  The correctives of a pose (here Corr_Knee*/Corr_Hip* for the trousers and CorrB_* for the banner) are driven by the real FX controller at weights the dump records.  Where cloth still ends up inside the body (or a piece behind the cloth it should stand in front of) in those driven states, the needed outward displacement
is known per vertex and pose: `target(v, pose)` = (depth + clearance) along the outward normal of the nearest triangle of the surface it must clear (distance to a triangle and the side of ITS normal; an open or layered surface has no solid inside, so this is a local-side screen, not a solid clearance).
Each corrective key is a rest-space delta that the skinning then rotates, so the world push of key k at vertex v in pose P is  w_k(P) * R_P(v) * delta_k(v)  with R_P(v) the local rotation rest -> posed of the vertex's one-ring (orthogonal Procrustes).  Per vertex, a ridge least squares over ALL listed poses finds the smallest
additions that deliver the targets in the clipping poses AND zero push in the poses where nothing clipped (so a pose that did not need the push does not receive it).  Additions exist only where a key already moves the vertex (its support), so the set of vertices each key moves is unchanged.
Before anything is written the fit is SCREENED: the targets are re-evaluated on the predicted posed positions (posed + sum_k w_k R delta_k) and the residual clipping is reported per pose.  The screen is the same detector as the targets, not a Unity measurement; the Unity regression decides."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from tools.phase import unity_dump_metrics as UD


def parse_weights(s):
    """'Corr_Knee90_L=61, Corr_Hip90_L=3' -> {name: 0.61, ...} (percent -> fraction)."""
    out = {}
    for m in re.finditer(r"([A-Za-z0-9_]+)=([0-9.]+)", s or ""):
        out[m.group(1)] = float(m.group(2)) / 100.0
    return out


def welded_graph(tri, wid):
    nbr = {}
    for a, b, c in tri:
        for u, v in ((a, b), (b, c), (c, a)):
            ru, rv = int(wid[u]), int(wid[v])
            if ru != rv:
                nbr.setdefault(ru, set()).add(rv)
                nbr.setdefault(rv, set()).add(ru)
    return {k: sorted(v) for k, v in nbr.items()}


def local_rotations(rest_w, posed_w, nbr, ids):
    """Orthogonal Procrustes rotation (rest ring -> posed ring) at each welded vertex id in `ids`; identity where the ring is degenerate."""
    R = np.tile(np.eye(3), (len(ids), 1, 1))
    for i, v in enumerate(ids):
        ns = nbr.get(int(v), [])
        if len(ns) < 3:
            continue
        X = rest_w[ns] - rest_w[v]
        Y = posed_w[ns] - posed_w[v]
        U, _, Vt = np.linalg.svd(X.T @ Y)
        d = np.sign(np.linalg.det(U @ Vt)) or 1.0
        D = np.diag([1, 1, d])
        R[i] = (U @ D @ Vt).T                                   # rotation taking a rest vector to a posed vector
    return R


def side_targets(points, surf_V, surf_F, clearance_m, k=8):
    """(target (n,3), side (n,), dist (n,)): for each point the outward push that puts it `clearance_m` outside the nearest triangle's plane side: (clearance - signed) * n_out, 0 when already clear.  signed = +dist outside, -dist inside (side of the triangle's own normal)."""
    from scipy.spatial import cKDTree
    from tools.phase import surface_clearance as SC
    tb = cKDTree(surf_V)
    inc = {}
    for t, f in enumerate(surf_F):
        for v in f:
            inc.setdefault(int(v), []).append(t)
    tri = surf_V[surf_F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    out = np.zeros((len(points), 3))
    side = np.zeros(len(points))
    dist = np.zeros(len(points))
    for i, p in enumerate(points):
        _, nb = tb.query(p, k=k)
        ts = sorted({t for b in np.atleast_1d(nb) for t in inc.get(int(b), [])})
        d, s = SC._unsigned(surf_V, surf_F[ts], p[None])
        j = int(np.argmin(np.linalg.norm(p - SC.closest_point_triangle(np.repeat(p[None], len(ts), 0), tri[ts][:, 0], tri[ts][:, 1], tri[ts][:, 2])[0], axis=1)))
        n_out = nrm[ts][j]
        signed = float(d[0]) * (1.0 if s[0] >= 0 else -1.0)
        side[i], dist[i] = s[0], d[0]
        if signed < clearance_m:
            out[i] = (clearance_m - signed) * n_out
    return out, side, dist


def vertex_normal_targets(points, surf_V, surf_F, clearance_m):
    """Unity's own inside test (AFGarment `inside_body_fraction`): nearest surface VERTEX, inside when dot(point - vertex, vertex normal) < 0.  Returns (target (n,3), side (n,), dist (n,)):
    target = (clearance - s) * n for a point with s < clearance (s = that dot product), 0 otherwise; side = sign(s).  Vertex normals are area-weighted from the triangles (the dump carries no normals)."""
    from scipy.spatial import cKDTree
    N = np.zeros_like(surf_V)
    fn = np.cross(surf_V[surf_F[:, 1]] - surf_V[surf_F[:, 0]], surf_V[surf_F[:, 2]] - surf_V[surf_F[:, 0]])
    for k in range(3):
        np.add.at(N, surf_F[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    d, j = cKDTree(surf_V).query(points)
    sdist = np.einsum("ij,ij->i", points - surf_V[j], N[j])
    tgt = np.where((sdist < clearance_m)[:, None], (clearance_m - sdist)[:, None] * N[j], 0.0)
    return tgt, np.sign(sdist), np.abs(sdist)


def smooth_field(F, nbr, ids, iters=3, lam=0.5):
    pos = {int(v): i for i, v in enumerate(ids)}
    G = F.copy()
    for _ in range(iters):
        H = G.copy()
        for v, ns in nbr.items():
            if v in pos:
                nn = [pos[n] for n in ns if n in pos]
                if nn:
                    H[pos[v]] = G[pos[v]] + lam * (G[nn].mean(axis=0) - G[pos[v]])
        G = H
    return G


def relax_targets(posed_w, rest_pose_w, E, keep, ids, tgt, r_cap=1.5, iters=600, c_pen=1.0, c_str=2.0, c_sm=0.05, c_reg=0.002, step=0.03):
    """Turn raw per-vertex push targets into a push field that also respects the cloth: minimise
        c_pen * sum_v max(0, |t_v| - p_v . n_v)^2        (clear the surface, n_v = the target's own direction)
      + c_str * sum_e max(0, |q_a - q_b| / rest_e - max(r_cap, r_e0))^2   (no edge past the larger of r_cap and what it already is; q = posed + p)
      + c_sm  * sum_e |p_a - p_b|^2 + c_reg * sum_v |p_v|^2
    by damped gradient descent from p = t.  Vertices may slide tangentially, which is how pushed cloth avoids stretching.  `E` indexes WELDED ids (rows of posed_w), `ids` are the welded ids the field covers."""
    n = len(ids)
    pos = {int(v): i for i, v in enumerate(ids)}
    mask = np.array([(int(a) in pos and int(b) in pos) for a, b in E])
    Ea = np.array([[pos[int(a)], pos[int(b)]] for a, b in E[mask]])
    rl = np.linalg.norm(rest_pose_w[E[mask][:, 0]] - rest_pose_w[E[mask][:, 1]], axis=1)
    kp = rl > 0.002
    Ea, rl = Ea[kp], rl[kp]
    Q0 = posed_w[ids]
    r0 = np.linalg.norm(Q0[Ea[:, 0]] - Q0[Ea[:, 1]], axis=1) / rl
    rmax = np.maximum(r_cap, r0)
    tl = np.linalg.norm(tgt, axis=1)
    nrm = np.where(tl[:, None] > 1e-12, tgt / np.maximum(tl, 1e-12)[:, None], 0.0)
    p = tgt.copy()
    for _ in range(iters):
        g = c_reg * 2 * p
        pn = np.einsum("ij,ij->i", p, nrm)
        short = np.maximum(0.0, tl - pn) * (tl > 0)                       # metres still to go
        g += -2 * c_pen * short[:, None] * nrm
        Q = Q0 + p
        d = Q[Ea[:, 0]] - Q[Ea[:, 1]]
        L = np.linalg.norm(d, axis=1)
        viol = np.maximum(0.0, L - rmax * rl)                              # metres past the allowed length
        gs = (2 * c_str * viol / np.maximum(L, 1e-12))[:, None] * d
        np.add.at(g, Ea[:, 0], gs)
        np.add.at(g, Ea[:, 1], -gs)
        dp = p[Ea[:, 0]] - p[Ea[:, 1]]
        np.add.at(g, Ea[:, 0], 2 * c_sm * dp)
        np.add.at(g, Ea[:, 1], -2 * c_sm * dp)
        p = p - step * g
    return p


def fit(rest_w, nbr, ids, pose_data, weights, supports, ridge=1e-4, skin=None):
    """pose_data[pose] = (posed_w, target (n,3) world push); weights[pose] = {key: w}; supports[key] = bool mask over `ids`.  Returns {key: (n,3) rest-space delta} and the per-pose predicted push."""
    keys = sorted(supports)
    poses = sorted(pose_data)
    # the rotation a rest-space delta is turned by is the SKINNING rotation: from a dump with the correctives OFF when one is given (a rigid-rotation key such as the banner's swing keys would otherwise be folded into the estimate)
    Rs = {p: local_rotations(rest_w, (skin or {}).get(p, pose_data[p][0]), nbr, ids) for p in poses}
    out = {k: np.zeros((len(ids), 3)) for k in keys}
    for i in range(len(ids)):
        ks = [k for k in keys if supports[k][i]]
        if not ks:
            continue
        A, b = [], []
        for p in poses:
            row = np.zeros((3, 3 * len(ks)))
            for j, k in enumerate(ks):
                w = weights[p].get(k, 0.0)
                if w:
                    row[:, 3 * j:3 * j + 3] = w * Rs[p][i]
            A.append(row)
            b.append(pose_data[p][1][i])
        A, b = np.vstack(A), np.concatenate(b)
        if not b.any():
            continue
        x = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ b)
        for j, k in enumerate(ks):
            out[k][i] = x[3 * j:3 * j + 3]
    return out, Rs


def predicted_push(deltas, weights_p, R):
    P = np.zeros((R.shape[0], 3))
    for k, D in deltas.items():
        w = weights_p.get(k, 0.0)
        if w:
            P += w * np.einsum("nij,nj->ni", R, D)
    return P


def expand_seam_twins(rest_blender, bidx, masks, tol=1e-4, piece=None, weights=None, weight_tol=1e-5):
    """UV-seam twins of the mapped piece vertices: a Blender mesh may hold several vertices at one position (a seam split), but the welded dump maps each position to ONE of them, so the others would silently receive no delta
    (dr-0053's 75-vertex seam gap).  Matching positions and support masks do NOT establish identity: coincident vertices may belong to separate cloth layers or carry different deformation bindings.  A candidate is a GENUINE twin
    only when ALL hold: every support mask agrees with its primary's; it lies inside the DECLARED piece (`piece`: full-mesh bool rows, from the bindings export) and so does its primary; its skin-weight row equals the primary's
    within `weight_tol` (`weights`: full-mesh (n,G), same export).  Without `piece` and `weights` no twin is emitted at all (counted as unvalidated) — a twin is never guessed.  A candidate that matches NOTHING cleanly, or whose
    primary is ambiguous (two primaries at the same position with different data), stays separate and is counted as rejected.  A vertex that is itself mapped (a primary) is never anyone's twin.

        (twin_idx, twin_src_row, rejected) = expand_seam_twins(rest_blender_full, bidx, {mask name: full-mesh bool array}, tol, piece=rows, weights=W)
    """
    from scipy.spatial import cKDTree
    rest_blender = np.asarray(rest_blender, float)
    bidx = np.asarray(bidx, np.int64)
    primaries = set(int(v) for v in bidx)
    tree = cKDTree(rest_blender)
    names = sorted(masks)
    if piece is None or weights is None:
        # nothing to validate identity against: refuse to twin anything rather than guess (the caller's report shows the count)
        cand = sum(len([t for t in tree.query_ball_point(rest_blender[v], tol) if int(t) != int(v) and int(t) not in primaries]) for v in bidx)
        return np.array([], np.int64), np.array([], np.int64), int(cand)
    piece = np.asarray(piece, bool)
    weights = np.asarray(weights, float)
    taken = {}
    twin_idx, twin_src, rejected = [], [], 0
    for row, v in enumerate(bidx):
        v = int(v)
        for t in tree.query_ball_point(rest_blender[v], tol):
            t = int(t)
            if t == v or t in primaries:
                continue
            ok = (piece[t] and piece[v]
                  and all(bool(masks[m][t]) == bool(masks[m][v]) for m in names)
                  and float(np.abs(weights[t] - weights[v]).max(initial=0.0)) <= weight_tol)
            if not ok:
                rejected += 1
                continue
            if t in taken:
                if taken[t] != row:                                                            # two primaries claim the same coincident vertex: ambiguous, refuse it entirely
                    prev = taken[t]
                    if prev >= 0:
                        k = twin_idx.index(t)
                        twin_idx.pop(k)
                        twin_src.pop(k)
                        rejected += 2
                        taken[t] = -1
                continue
            taken[t] = row
            twin_idx.append(t)
            twin_src.append(row)
    return np.array(twin_idx, np.int64), np.array(twin_src, np.int64), rejected


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--garment-json", required=True)
    ap.add_argument("--piece", required=True, help="x,y,z (Unity rest space) on the piece to fix")
    ap.add_argument("--against", choices=("body", "host"), required=True)
    ap.add_argument("--host", help="x,y,z on the host piece (when --against host)")
    ap.add_argument("--poses", required=True)
    ap.add_argument("--supports", required=True, help="npz from tools/phase/key_support_dump.py")
    ap.add_argument("--key-prefix", default="", help="only the keys whose name starts with this (Corr_ for the trousers, CorrB_ for the banner)")
    ap.add_argument("--skin-dump", default="", help="a dump taken with -afCorrMode none (<pose>_none_V.f32): the pure skinning, for the rotations")
    ap.add_argument("--detector", choices=("triangle", "vertex-normal"), default="triangle", help="how inside/clearance is judged: nearest-triangle side (default) or Unity's own nearest-vertex-normal test (the metric a numeric criterion quotes)")
    ap.add_argument("--relax-cstr", type=float, default=2.0)
    ap.add_argument("--relax-iters", type=int, default=600)
    ap.add_argument("--relax-rcap", type=float, default=1.5)
    ap.add_argument("--relax", action="store_true", help="turn the raw targets into a cloth-aware push field (relax_targets) before the key fit")
    ap.add_argument("--clearance-mm", type=float, default=3.0)
    ap.add_argument("--smooth-iters", type=int, default=3)
    ap.add_argument("--max-push-mm", type=float, default=0.0, help="cap each vertex's target push (0 = none): a deep pinch is only partly relieved rather than stretching its neighbours")
    ap.add_argument("--delta-smooth-iters", type=int, default=0, help="Laplacian passes over each key's fitted deltas (within the support) before they are written")
    ap.add_argument("--ridge", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--bindings", default="", help="bindings npz from tools/phase/garment_bindings_export.py (weights + piece rows): REQUIRED for seam-twin expansion; without it no twin is emitted")
    ap.add_argument("--piece-name", default="", help="the declared toggle piece (e.g. trousers) whose piece_<name> rows own the twins")
    ap.add_argument("--new-keys", default="", help="NEW:HOST pairs (comma list), e.g. CorrS_Hip110_R:Corr_Hip110_R — fit deltas for a key that does not exist yet, riding its HOST key's blend-tree child as an `also` shape: the new key's per-pose controller weight IS the host's observed weight; its support is the DECLARED bindings piece (--bindings/--piece-name) when given, else the whole fitted piece")
    a = ap.parse_args(argv)
    g, n, tri, rest = UD.load(a.dump)
    gj = json.loads(Path(a.garment_json).read_text(encoding="utf-8"))
    wmap = {p["pose"]: parse_weights(p.get("driven_weights_over_0_5")) for p in gj["poses"]}
    for pair in a.new_keys.split(","):
        if ":" in pair:
            new, host = pair.split(":")
            for pose, w in wmap.items():
                w[new] = w.get(host, 0.0)                                                     # an `also` shape rides its host's blend-tree child: same clip, same weight, observed per pose in the dump
    bind = np.fromfile(Path(a.dump) / "bind_V.f32", np.float32).reshape(-1, 3).astype(np.float64)   # the mesh's own vertices (AFGarment writes them): the frame the shape-key deltas live in
    if len(bind) != len(rest):
        raise SystemExit("REFUSED: bind_V.f32 has %d vertices, the dump %d" % (len(bind), len(rest)))
    wid = UD.welded_ids(bind)
    sel = UD.piece_triangles(tri, rest, [float(x) for x in a.piece.split(",")])      # the point is in the posed rest the capture reports
    verts = np.unique(tri[sel].ravel())
    ids = np.unique(wid[verts])                              # welded ids of the piece
    rest_w = np.zeros((int(wid.max()) + 1, 3))
    rest_w[wid] = bind                                       # rings for the local rotation are in the BIND frame: rotation(bind -> posed) is the skinning rotation a delta in that frame is turned by
    nbr = welded_graph(tri[sel], wid)
    body_tri = np.asarray(g["body_triangles"], np.int64).reshape(-1, 3)
    host_tri = None
    if a.against == "host":
        hsel = UD.piece_triangles(tri, rest, [float(x) for x in a.host.split(",")])
        host_tri = tri[hsel]
    from scipy.spatial import cKDTree
    sup = np.load(a.supports)
    rest_b = sup["rest_blender"]
    # the axis conversion between the mesh frame in the dump and the blend's local frame: the signed permutation that lands the bind vertices on the blend's rest vertices (found, not assumed)
    import itertools
    tree_b = cKDTree(rest_b)
    best = None
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for r_, (c_, s_) in enumerate(zip(perm, sg)):
                M[r_, c_] = s_
            e = float(tree_b.query(rest_w[ids] @ M.T)[0].mean())
            if best is None or e < best[0]:
                best = (e, M)
    M = best[1]
    dd, bidx = tree_b.query(rest_w[ids] @ M.T)
    if dd.max() > 1e-4:
        raise SystemExit("REFUSED: %d welded vertices have no Blender vertex within 0.1 mm (largest %.4f m): the dump is not of this blend" % (int((dd > 1e-4).sum()), dd.max()))
    supports = {k[len("mask_"):]: sup[k][bidx] for k in sup.files if k.startswith("mask_" + a.key_prefix)}
    if a.key_prefix == "Corr_":
        supports = {k: v for k, v in supports.items() if not k.startswith("CorrB_")}
    new_hosts = dict(pair.split(":") for pair in a.new_keys.split(",") if ":" in pair)
    new_support = None
    if new_hosts and a.bindings and a.piece_name:
        bnd0 = np.load(a.bindings)
        if ("piece_" + a.piece_name) in bnd0.files:
            new_support = np.asarray(bnd0["piece_" + a.piece_name], bool)[bidx]               # the DECLARED piece's rows mapped into welded space: flood connectivity cannot scope a piece welded onto its host
            if not new_support.any():
                raise SystemExit("REFUSED: bindings piece %r owns none of the fitted vertices" % a.piece_name)
    for new in new_hosts:
        if new in supports:
            raise SystemExit("REFUSED: --new-keys %s already has a support mask (it is not new)" % new)
        supports[new] = new_support.copy() if new_support is not None else np.ones(len(ids), bool)   # without bindings piece rows the support falls back to the whole fitted piece
    poses = a.poses.split(",")
    d = Path(a.dump)
    pose_data, screen = {}, {}
    clr = a.clearance_mm / 1000.0
    for pose in poses:
        P = np.fromfile(d / ("%s_driven_V.f32" % pose), np.float32).reshape(-1, 3).astype(np.float64)
        posed_w = np.zeros_like(rest_w)
        posed_w[wid] = P
        if a.against == "body":
            B = np.fromfile(d / ("%s_driven_body.f32" % pose), np.float32).reshape(-1, 3).astype(np.float64)
            tgt, side, dist = (vertex_normal_targets if a.detector == "vertex-normal" else side_targets)(posed_w[ids], B, body_tri, clr)
        else:
            # the host's own vertices in this pose; indices into the garment vertex array, so re-index to a compact surface
            hv = np.unique(host_tri.ravel())
            remap = {int(v): i for i, v in enumerate(hv)}
            HF = np.array([[remap[int(v)] for v in t] for t in host_tri])
            tgt, side, dist = side_targets(posed_w[ids], P[hv], HF, clr)
        pose_data[pose] = (posed_w, tgt)
        screen[pose] = {"before_inside": int((side < 0).sum()), "before_needing_push": int((np.linalg.norm(tgt, axis=1) > 0).sum()), "before_max_push_mm": round(float(np.linalg.norm(tgt, axis=1).max()) * 1000, 2)}
    # rest lengths for the stretch screen are the dump's own posed rest (what the Unity metric divides by)
    rest_pose_w = np.zeros_like(rest_w)
    rest_pose_w[wid] = rest
    ed = sorted({(min(int(wid[u]), int(wid[v])), max(int(wid[u]), int(wid[v]))) for t in tri[sel] for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if wid[u] != wid[v]})
    E = np.array(ed)
    rl = np.linalg.norm(rest_pose_w[E[:, 0]] - rest_pose_w[E[:, 1]], axis=1)
    keep = rl > 0.002
    if a.relax:
        for pose in poses:
            posed_w, tgt = pose_data[pose]
            pose_data[pose] = (posed_w, relax_targets(posed_w, rest_pose_w, E, keep, ids, tgt, r_cap=a.relax_rcap, iters=a.relax_iters, c_str=a.relax_cstr))
    # smooth each pose's target field over the cloth graph so the repair is a bump, not a spike: direction from the smoothed field, magnitude never below the original target
    for pose in poses:
        posed_w, tgt = pose_data[pose]
        if a.smooth_iters:
            sm = smooth_field(tgt, nbr, ids, a.smooth_iters)
            ln = np.linalg.norm(sm, axis=1)
            mag = np.maximum(ln, np.linalg.norm(tgt, axis=1))
            dirn = np.where(ln[:, None] > 1e-12, sm / np.maximum(ln, 1e-12)[:, None], tgt / np.maximum(np.linalg.norm(tgt, axis=1), 1e-12)[:, None])
            tgt = dirn * mag[:, None]
        if a.max_push_mm > 0:
            ln = np.linalg.norm(tgt, axis=1)
            tgt = tgt * np.minimum(1.0, (a.max_push_mm / 1000.0) / np.maximum(ln, 1e-12))[:, None]
        pose_data[pose] = (posed_w, tgt)
    skin = None
    if a.skin_dump:
        skin = {}
        for pose in poses:
            Pn = np.fromfile(Path(a.skin_dump) / ("%s_none_V.f32" % pose), np.float32).reshape(-1, 3).astype(np.float64)
            w_ = np.zeros_like(rest_w)
            w_[wid] = Pn
            skin[pose] = w_
    deltas, Rs = fit(rest_w, nbr, ids, pose_data, wmap, supports, a.ridge, skin)
    if a.delta_smooth_iters:
        for k in deltas:
            sm = smooth_field(deltas[k], nbr, ids, a.delta_smooth_iters)
            deltas[k] = np.where(supports[k][:, None], sm, 0.0)
    pos = {int(v): i for i, v in enumerate(ids)}
    for pose in poses:
        pp = predicted_push(deltas, wmap[pose], Rs[pose])
        posed_w, tgt = pose_data[pose]
        after = posed_w.copy()
        after[ids] = posed_w[ids] + pp
        if a.against == "body":
            B = np.fromfile(d / ("%s_driven_body.f32" % pose), np.float32).reshape(-1, 3).astype(np.float64)
            _, side_after, dist_after = (vertex_normal_targets if a.detector == "vertex-normal" else side_targets)(after[ids], B, body_tri, clr)
        else:
            P = np.fromfile(d / ("%s_driven_V.f32" % pose), np.float32).reshape(-1, 3).astype(np.float64)
            hv = np.unique(host_tri.ravel())
            remap = {int(v): i for i, v in enumerate(hv)}
            HF = np.array([[remap[int(v)] for v in t] for t in host_tri])
            _, side_after, dist_after = side_targets(after[ids], P[hv], HF, clr)
        r0 = np.linalg.norm(posed_w[E[:, 0]] - posed_w[E[:, 1]], axis=1)[keep] / rl[keep]
        r1 = np.linalg.norm(after[E[:, 0]] - after[E[:, 1]], axis=1)[keep] / rl[keep]
        screen[pose].update({"predicted_inside_after": int((side_after < 0).sum()), "edges_over_2x_before": int((r0 > 2).sum()), "edges_over_2x_predicted": int((r1 > 2).sum()), "max_ratio_before": round(float(r0.max()), 2), "max_ratio_predicted": round(float(r1.max()), 2),
                             "predicted_push_mm_max": round(float(np.linalg.norm(pp, axis=1).max()) * 1000, 2), "target_push_mm_max": round(float(np.linalg.norm(tgt, axis=1).max()) * 1000, 2)})
    all_masks = {k: sup[k] for k in sup.files if k.startswith("mask_")}
    piece_rows = weights_arr = None
    if a.bindings:
        bnd = np.load(a.bindings)
        weights_arr = bnd["weights"]
        piece_rows = bnd["piece_" + a.piece_name] if a.piece_name and ("piece_" + a.piece_name) in bnd.files else None
    twin_idx, twin_src, twin_rejected = expand_seam_twins(rest_b, bidx, all_masks, piece=piece_rows, weights=weights_arr)   # twins need validated piece ownership + identical bindings; without them none are emitted
    bidx_out = np.concatenate([bidx, twin_idx]) if len(twin_idx) else bidx
    twin_of = np.concatenate([np.full(len(bidx), -1, np.int64), bidx[twin_src]]) if len(twin_idx) else np.full(len(bidx), -1, np.int64)
    out_deltas = {k: (np.concatenate([v, v[twin_src]]) if len(twin_idx) else v) for k, v in deltas.items()}
    np.savez(a.out, rest_blender=rest_b[bidx_out], blender_index=bidx_out, twin_of=twin_of, axis_matrix=M, **{("delta_" + k): v @ M.T for k, v in out_deltas.items()})   # deltas leave in the BLEND's frame
    rep = {"piece_vertices_welded": int(len(ids)), "seam_twins_added": int(len(twin_idx)), "coincident_rejected": int(twin_rejected), "twin_validation": ("bindings:%s" % (a.piece_name or "weights-only")) if a.bindings else "none (no twins emitted)",
           "keys": {k: {"support": int(supports[k].sum()), "max_delta_mm": round(float(np.linalg.norm(deltas[k], axis=1).max()) * 1000, 2), "vertices_changed": int((np.linalg.norm(deltas[k], axis=1) > 0).sum())} for k in sorted(deltas)}, "screen": screen,
           "note": "the screen re-uses the target detector on predicted pushes; the Unity regression decides"}
    Path(a.report).write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(rep["screen"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
