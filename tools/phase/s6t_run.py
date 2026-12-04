"""supersedes: the registration-by-uniform-scale + push-fit path of tools/phase/s6_garment_derive.run (S6 pilot: 37.6 mm push, pinholes, cuffs off the ankles, body showing at the tail exit; Gary, lord-z seq 413).

S6-T pipeline.  Order of operations:
  align (height anchors only) -> cut the generation's closing lids (flat waist top, the two cuff-hole lids) -> fit BY PROFILE (tools/phase/s6_profile.py) -> tail port -> decimate the OPEN shell (boundary kept)
  -> rim census (4 loops) -> local clearance repair (push cap 8 mm) -> receipts.
"""
from __future__ import annotations

import json
import hashlib
import io
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from tools.phase import s2_garment_derive as D
from tools.phase import s6_garment_derive as S6
from tools.phase import s6_profile as PR
from tools.phase import s6_refit as RF
from tools.phase import s6_shell as SH
from tools.phase import deformation_integrity as DI
from tools.phase import garment_support as GS
from tools.phase.displacement import Ledger


class ClothLedger(Ledger):
    """Stop a damaging repair at its existing displacement-ledger boundary."""
    def __init__(self, vertices, faces):
        super().__init__(vertices)
        self.faces = DI.checked_faces(faces, len(vertices))

    def step(self, name, vertices):
        kw = {}
        if GUARD.get("collapse_budget_m2") is not None:                  # the same one-product-triangle budget as the fit stages (cumulative)
            kw["collapse_budget_m2"] = max(0.0, GUARD["collapse_budget_m2"] - GUARD["collapse_spent_m2"])
        integrity = DI.require_intact(self.last, vertices, self.faces, stage="post-fit/" + name, **kw)
        GUARD["collapse_spent_m2"] = GUARD.get("collapse_spent_m2", 0.0) + integrity.get("sub_resolution_collapsed_area_m2", 0.0)
        result = super().step(name, vertices)
        self.steps[-1]["integrity"] = integrity
        return result

PROFILE_PARAMS = dict(additive=True, pelvis=dict(z_smooth=3, th_dilate=1, th_smooth=2, clear_m=0.026), z_lo=0.10, z_leg_hi=0.84, z_pel_lo=0.76, z_hi=1.06, cuff_top=0.245, cuff_m=0.005, clear_m=0.020, f_min=0.4, f_max=2.2, z_smooth=6, z_smooth_cuff=1, th_dilate=3, th_smooth=4, th_dilate_cuff=1, th_smooth_cuff=3, cuff_corr_smooth=3)
PUSH_CAP_MM = 8.0
FITTED_Z0 = 0.79                                                 # the fitted (waist and hip) zone starts here (the hybrid law's z_full)
SPLIT_MM = 2.0
ROOT_MARGIN_M = 0.04
MIN_RIM_LOOP = 8
SLIVER_LOOP_MAX = 16


def weld_map(V, F, tol=1e-6):
    """(W, inv, G): welded vertices, the split->welded map, and ALL faces re-indexed (so face i of G is face i of F)."""
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    return V[first], inv, inv[F]


GUARD = {}                                      # stage evidence for the narrow flatten exemption, set by run_t (see stage_flatten); empty = no exemption anywhere
COLLECT = None                                  # preflight only: a list that receives each stage's refusal report instead of stopping the run
SNAPS = None                                    # preflight only: stage name -> the stage's output (and "_start": the first stage's input), in memory, for locating what a refusal is about


def stage_flatten(stage):
    """The narrow, evidence-bound exemption for the stages whose law flattens cloth ON PURPOSE (tools/phase/deformation_integrity: a collapse is exempt only if the faces end inside the law's own landing band of the body-offset
    surface, keep their extent along the surface, and form groups no larger than 30 mm).  Profile and standoff: the hug fit, landing band -0.5 mm .. 2 x off_m + 0.5 mm (off_m / cos 60 deg for a tilted normal).  Envelope: the cap,
    landing band floor - 0.5 mm .. E(z) + 1 mm.  Every other stage (silhouette, lobe flatten, source-fit, post-fit) has no exemption."""
    g = GUARD
    if not g or "bo" not in g or stage not in ("profile", "standoff-snap", "envelope"):
        return {}
    bo, off = g["bo"], g["off_m"]
    if stage == "envelope":
        from tools.phase import s6t_envelope as EV
        knots = g["knots"]
        band = lambda pts: (np.full(len(pts), off - 0.0005), EV.cap_height(pts[:, 2], knots) + 0.001)       # noqa: E731
        zone = (knots[0][0], 2.0)
    else:
        band = (-0.0005, 2.0 * off + 0.0005)
        zone = (g["z_fit"], 2.0)
    return {"flatten_zone": zone, "flatten_surface": bo.standoff, "flatten_normal": bo.normal, "flatten_band_m": band}


def scoped_faces(W_after, faces, z_band):
    """The faces the pipeline KEEPS: s6_lobes.band_faces removes every face with any vertex above the planned rim cut `z_band` (the plan's declared, recorded waist cut), so damage there cannot reach the candidate and the guard judges the
    rest.  Judged on the stage's own output; a face straddling the plane is out of scope exactly as the cut treats it."""
    return faces[np.asarray(W_after)[faces][:, :, 2].max(axis=1) <= z_band]


def check_deformation(before, after, faces, stage, out):
    """Persist the first damaging operation and stop before a later stage runs."""
    if SNAPS is not None:
        SNAPS.setdefault("_start", np.array(before))
        SNAPS[stage] = np.array(after)
    kw = stage_flatten(stage)
    whole_post = stage == "post-fit"                            # the whole-sequence check from the prefit to the result COVERS the post-fit steps' own collapses (they are the same faces counted again): it is judged against what was spent BEFORE post-fit
    if GUARD.get("collapse_budget_m2") is not None:             # one product triangle of unexplained collapse in total across the stages, never per stage (see deformation_integrity collapse_budget_m2)
        spent = GUARD.get("collapse_spent_pre_post", GUARD["collapse_spent_m2"]) if whole_post else GUARD["collapse_spent_m2"]
        kw["collapse_budget_m2"] = max(0.0, GUARD["collapse_budget_m2"] - spent)
    try:
        rep = DI.require_intact(before, after, faces, stage=stage, **kw)
        if whole_post:
            GUARD["collapse_spent_m2"] = GUARD.get("collapse_spent_pre_post", 0.0) + rep.get("sub_resolution_collapsed_area_m2", 0.0)
        else:
            GUARD["collapse_spent_m2"] = GUARD.get("collapse_spent_m2", 0.0) + rep.get("sub_resolution_collapsed_area_m2", 0.0)
        return rep
    except DI.DeformationError as exc:
        if COLLECT is not None:
            COLLECT.append(exc.report)
            return {**exc.report, "collected": True}
        if out is not None:
            (Path(out) / "deformation-failure.json").write_text(json.dumps(exc.report, indent=2) + "\n", encoding="utf-8", newline="\n")
        raise


def checked_post(loV, loF, BV, BF, parts, hybrid, lobes, shape_cfg, out):
    GUARD["collapse_spent_pre_post"] = GUARD.get("collapse_spent_m2", 0.0)
    try:
        return run_post(loV, loF, BV, BF, parts, hybrid, lobes, shape_cfg)
    except DI.DeformationError as exc:
        if out is not None:
            (Path(out) / "deformation-failure.json").write_text(json.dumps(exc.report, indent=2) + "\n", encoding="utf-8", newline="\n")
        raise


def body_parts(lod_r4_npz="C:/s/y1/lod-r4.npz"):
    a = np.load(lod_r4_npz, allow_pickle=True)
    names = [str(x) for x in a["parts"]]
    return {n: a["part_mask"][:, i].astype(bool) for i, n in enumerate(names)}


def offset_to_body(X, idx, BV, BF, md, vn, target_mm, rounds=4, minimal=False):
    """f4: place the vertices X[idx] at `target_mm` (scalar or per-vertex) from the body along the SMOOTH body normal at their exact closest point (surface_distance.closest_on_mesh).  The earlier holds moved a vertex along
    the line to the nearest SAMPLE and flipped it when the sampled sign said 'inside': at the concave crease where the tail root meets the back one rim vertex stayed 0.35 mm from the body (T3 min) while exact distance and
    sampled sign disagreed.  The exact closest point and its interpolated outward normal do not."""
    from tools.phase import surface_distance as SD
    if minimal:                                                   # shared fit_ops: along the normal, by the difference only (a vertex on its target does not slide)
        from tools.phase import fit_ops as FO
        return FO.hold_clearance_minimal(X, idx, BV, BF, vn, target_mm, md=md, rounds=rounds)
    X = X.copy()
    t = np.broadcast_to(np.asarray(target_mm, float), (len(idx),)) / 1000.0
    for _ in range(rounds):
        Q, N = SD.closest_on_mesh(BV, BF, vn, X[idx], md)
        X[idx] = Q + N * t[:, None]
    return X


def hold_rim(V, F, loop, BV, BF, target_mm, rounds=8, minimal=False):
    """Move the vertices of one boundary loop to `target_mm` from the body (offset along the smooth body normal at the exact closest point: offset_to_body)."""
    from tools.phase import clearance as CL
    from tools.phase import surface_distance as SD
    md = SD.MeshDistance(BV, BF)
    return offset_to_body(V, np.asarray(loop), BV, BF, md, CL.vertex_normals(BV, BF, smooth=1), target_mm, minimal=minimal)


def smooth_waist_rim(V, F, iters=40, lam=0.5, fixed_xy=None, fixed_r=0.0):
    """The waist rim is where a plane cut met the wrap's folds: a zig-zag.  Smooth the rim loop along itself (positions only, the loop's own neighbours) and report the rim's roughness before/after."""
    loops = SH.boundary_loops(F)
    loop = max(loops, key=lambda l: float(V[l][:, 2].mean()))
    X = V.copy()
    p = X[loop]
    rough0 = float(np.linalg.norm(p - 0.5 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0)), axis=1).mean() * 1000)
    mu = -0.53                   # Taubin lambda|mu: smoothing that does not shrink the loop (plain Laplacian smoothing shrank the rim 17 mm and enforce_standoff then moved it back: a 35 mm path under an 8 mm cap, T9)
    free = np.ones(len(p), bool) if fixed_xy is None else np.linalg.norm(p[:, :2] - np.asarray(fixed_xy)[None, :], axis=1) >= fixed_r      # the tail notch keeps its own rim rule
    for _ in range(iters):
        for k_ in (lam, mu):
            q = p + k_ * (0.5 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0)) - p)
            p = np.where(free[:, None], q, p)
    rough1 = float(np.linalg.norm(p - 0.5 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0)), axis=1).mean() * 1000)
    X[loop] = p
    return X, {"loop_vertices": int(len(loop)), "roughness_before_mm": rough0, "roughness_after_mm": rough1}


def cuff_rims(V, F, BV, BF, target_mm=3.8, minimal=False):
    """The two cuff rim loops (boundary loops below the knee): pulled to `target_mm` from the ankle all round.  Returns (V', {side: clearance band})."""
    from tools.phase import surface_distance as SD
    md = SD.MeshDistance(BV, BF)
    X = V.copy()
    out = {}
    for l in SH.boundary_loops(F):
        if len(l) < MIN_RIM_LOOP:
            continue
        c = X[l].mean(0)
        if c[2] < 0.30:
            name = "L" if c[0] > 0 else "R"
            before = md.distance(X[l]) * 1000.0
            X = hold_rim(X, F, l, BV, BF, target_mm, minimal=minimal)
            after = md.distance(X[l]) * 1000.0
            out[name] = {"loop_vertices": int(len(l)), "clearance_before_mm": [float(before.min()), float(np.percentile(before, 50)), float(before.max())], "clearance_after_mm": [float(after.min()), float(np.percentile(after, 50)), float(after.max())],
                         "loop": [int(x) for x in l]}
    return X, out


def tail_rim(V, F, BV, BF, parts, target_mm=2.8, roll_mm=1.8, roll_reach_mm=8.0, within_m=None, band=None, minimal=False):
    """Find the tail-port loop (the boundary loop nearest the tail root), pull its vertices to `target_mm` from the body, roll its edge outward and report the loop's clearance band.
    `within_m`: the loop is the waist rim with the tail notch (T6 cut the band off), so only the part of it within `within_m` of the root is the tail rim; the clearance target blends back to each vertex's own over the
    next 0.06 m, so the rest of the waist rim keeps its place (pulling a rim 40 mm off the body onto it makes 100-mm spikes)."""
    from tools.phase import clearance as CL
    from tools.phase import surface_distance as SD
    loops = [l for l in SH.boundary_loops(F) if len(l) >= MIN_RIM_LOOP]          # a 1-2 vertex remnant of the retopology is not a rim
    tail = BV[parts["tail"]]
    root = tail[tail[:, 2] > tail[:, 2].max() - 0.03].mean(0)
    loop = min(loops, key=lambda l: float(np.linalg.norm(V[l] - root, axis=1).min()))      # the loop that reaches the root (its centroid is no guide: the notch is a small part of the waist rim)
    md = SD.MeshDistance(BV, BF)
    smp = D.surface_samples(BV, BF, per_face=4)
    tree = cKDTree(smp)
    X = V.copy()
    before = md.distance(X[loop]) * 1000.0
    if within_m is None:
        blend = np.zeros(len(loop))
    else:
        rr = np.linalg.norm(X[loop][:, :2] - root[:2], axis=1)
        blend = np.clip((rr - within_m) / 0.06, 0.0, 1.0)
    own = np.full(len(loop), float(target_mm)) if band is None else np.clip(before, band[0] + band[2], band[1] - band[2])       # band = (lo, hi, margin) mm: a vertex already inside the band keeps its clearance, one outside moves to the nearest edge of the band less the margin
    tgt = (1.0 - blend) * own + blend * before                                       # per-vertex clearance target (blend 1 = keep the vertex where it is)
    vn = CL.vertex_normals(BV, BF, smooth=1)
    X = offset_to_body(X, loop, BV, BF, md, vn, tgt, minimal=minimal)             # f4: exact-closest-point offset (see offset_to_body)
    # rolled edge: a bead along the rim, outward along the surface normal, fading over `roll_reach_mm` (only along the part that is the tail rim)
    n = CL.vertex_normals(X, F, smooth=1)
    rim_tree = cKDTree(X[loop][blend < 1.0])
    dd = rim_tree.query(X)[0] * 1000.0
    h = roll_mm * np.clip(1.0 - dd / roll_reach_mm, 0.0, 1.0) ** 2
    X = X + n * (h / 1000.0)[:, None]
    X = offset_to_body(X, loop, BV, BF, md, vn, tgt, minimal=minimal)                              # hold the rim at the target clearance AFTER the roll (the bead moves it)
    after = md.distance(X[loop]) * 1000.0
    notch = blend == 0.0                                                               # the tail rim proper (the blend zone beyond it is the waist rim keeping its own clearance)
    return X, {"loop_vertices": int(len(loop)), "notch_vertices": int(notch.sum()), "clearance_before_mm": [float(before[notch].min()), float(before[notch].mean()), float(before[notch].max())],
               "clearance_after_mm": [float(after[notch].min()), float(after[notch].mean()), float(after[notch].max())], "target_mm": target_mm, "roll_mm": roll_mm, "roll_reach_mm": roll_reach_mm,
               "within_m": within_m, "loop_index_vertices": [int(x) for x in loop], "notch_index_vertices": [int(x) for x in np.asarray(loop)[notch]]}


def refine_notch_edges(V, F, parts, BV, md_hi, max_len_m=0.007, within_m=0.12, rounds=5, cuff_max_len_m=0.012):
    """f4: split every edge of the TAIL-NOTCH rim loop (the boundary loop that reaches the tail root, within `within_m` of it) longer than `max_len_m`, the new vertex snapped onto the source shell (which already carries the
    rim at its clearance).  Why: a rim edge 26 mm long across the convex root bulge has its midpoint 0.6 mm from the body while both ends stand 2.8 mm off; the exact floor then pushes the free neighbour of that face out of
    the bulge by 70 mm (the spikes at the tail port) or, with the rim not held, drags the rim to 10.9 mm (f3's T3).  Short rim edges follow the bulge.  Returns (V', F', n_split)."""
    from tools.phase import s6_refit as RF
    tail = BV[parts["tail"]]
    root = tail[tail[:, 2] > tail[:, 2].max() - 0.03].mean(0)
    Vl = [v for v in np.asarray(V, np.float64)]
    Fl = [tuple(int(x) for x in f) for f in F]
    total = 0
    for _ in range(rounds):
        farr, arr = np.asarray(Fl, np.int64), np.asarray(Vl)
        loops = [l for l in SH.boundary_loops(farr) if len(l) >= MIN_RIM_LOOP]
        if not loops:
            break
        loop = np.asarray(min(loops, key=lambda l: float(np.linalg.norm(arr[l] - root, axis=1).min())))
        parts_E = []
        E = np.stack([loop, np.roll(loop, -1)], 1)
        mid = 0.5 * (arr[E[:, 0]] + arr[E[:, 1]])
        ln = np.linalg.norm(arr[E[:, 0]] - arr[E[:, 1]], axis=1)
        sel0 = np.flatnonzero((ln > max_len_m) & (np.linalg.norm(mid[:, :2] - root[:2], axis=1) < within_m))
        Es, Ms = [E[sel0]], [mid[sel0]]
        if cuff_max_len_m:                                       # the two cuff rims: an edge of 20 mm across the ankle's curvature sags into the body and the floors then push its vertices off the 2-6 mm band (T2: 6.9 mm)
            for l in loops:
                if arr[l][:, 2].mean() < 0.30:
                    l = np.asarray(l)
                    Ec = np.stack([l, np.roll(l, -1)], 1)
                    lc = np.linalg.norm(arr[Ec[:, 0]] - arr[Ec[:, 1]], axis=1)
                    sc = np.flatnonzero(lc > cuff_max_len_m)
                    Es.append(Ec[sc])
                    Ms.append(0.5 * (arr[Ec[sc, 0]] + arr[Ec[sc, 1]]))
        E = np.concatenate(Es)
        mid = np.concatenate(Ms)
        sel = np.arange(len(E))
        if not len(sel):
            break
        Vl, Fl, n = RF._split_edges(Vl, Fl, E[sel], mid[sel], md_hi.tree, md_hi.S)
        total += n
        if not n:
            break
    return np.asarray(Vl), np.asarray(Fl, np.int32), total


def spread_delta(V, idx, delta, radius_m):
    """Spread the displacement `delta` (at vertices `idx`) to every vertex of V within `radius_m` of them: the nearest source vertex's displacement, weighted by a smoothstep of the distance (1 at the source vertex, 0 at the radius).
    A rim moved on its own would leave a step in the row beside it; this makes the move a smooth band."""
    idx = np.asarray(idx, np.int64)
    out = np.zeros_like(V)
    tree = cKDTree(V[idx])
    d, i = tree.query(V, distance_upper_bound=radius_m)
    ok = np.isfinite(d)
    s_ = 1.0 - d[ok] / radius_m
    out[ok] = (s_ * s_ * (3 - 2 * s_))[:, None] * np.asarray(delta, float)[i[ok]]
    return out


def harmonic_spread(V, F, idx, delta, radius_m):
    """Spread the displacement `delta` at vertices `idx` over the surface as the SMOOTHEST field that attains it there and vanishes `radius_m` away (a graph-Laplace / harmonic interpolation on the mesh): the strain between the
    seeds and the radius is bounded by |delta| / radius, so no edge is torn however much the seeds move (spread_delta takes the nearest seed's value, which jumps between neighbouring seeds).  Returns a displacement per vertex."""
    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.sparse.linalg import spsolve
    V = np.asarray(V, float)
    idx = np.asarray(idx, np.int64)
    d_seed, _ = cKDTree(V[idx]).query(V)
    inside = d_seed < radius_m
    nodes = np.flatnonzero(inside)
    pos = -np.ones(len(V), np.int64)
    pos[nodes] = np.arange(len(nodes))
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = e[inside[e[:, 0]] & inside[e[:, 1]]]
    a, b = pos[e[:, 0]], pos[e[:, 1]]
    n = len(nodes)
    A = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    A = ((A + A.T) > 0).astype(float).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    L = csr_matrix((deg, (np.arange(n), np.arange(n))), shape=(n, n)) - A
    fixed = np.zeros(n, bool)
    val = np.zeros((n, 3))
    sv = pos[idx]
    ok = sv >= 0
    fixed[sv[ok]] = True
    val[sv[ok]] = np.asarray(delta, float)[ok]
    outer = d_seed[nodes] > 0.92 * radius_m
    fixed |= outer & ~fixed
    from scipy.sparse.csgraph import connected_components
    _, comp = connected_components(A, directed=False)
    free = np.flatnonzero(~fixed & np.isin(comp, comp[fixed]))      # a patch inside the radius that no seed reaches along the surface (another layer, the far side of a gap) has no boundary condition: its Laplacian is singular, so it stays still
    out = np.zeros_like(V)
    if len(free):
        Lff = L[free][:, free].tocsc()
        rhs = -L[free][:, np.flatnonzero(fixed)] @ val[fixed]
        sol = np.column_stack([spsolve(Lff, rhs[:, c]) for c in range(3)])
        val[free] = sol
    out[nodes] = val
    return out


def clearance_repair_field(V, idx, BV, BF, law, clear_target_mm=3.0, exclude=None, F=None):
    """Lift every vertex of `idx` that is closer than `clear_target_mm` to the body (inside it counts) out along the away direction, as a smooth displacement FIELD (s6t_envelope.continuous_displacement on `law['clear_cell_m']`,
    gain `clear_gain`, `clear_rounds` rounds recomputing the need).  `exclude`: boolean per vertex of V, the owned tail-root zone (the port rule decides there; the field would have to lift cloth that is 40 mm inside the root bulge).
    Returns the new vertex array and the number of vertices still short.  Shared by the source-fit stage and the pre-port repair."""
    from tools.phase import clearance as CL
    from tools.phase import s2_garment_derive as D_
    from tools.phase import s6t_envelope as EV
    D_.install_robust_sign()
    V = np.asarray(V, float).copy()
    idx = np.asarray(idx, np.int64)
    smp = D_.surface_samples(BV, BF, per_face=4)
    bt = cKDTree(smp)
    gt = idx[bt.query(V[idx])[0] < 0.012]
    if law.get("lift") == "body_normal" and F is not None:       # shared fit_ops: the short vertices move along the exact outward body normal by their shortfall, spread harmonically (no splat onto neighbours that already clear)
        from tools.phase import fit_ops as FO
        gt = gt if exclude is None else gt[~exclude[gt]]
        V, left = FO.lift_along_body_normal(V, F, gt, BV, BF, CL.vertex_normals(BV, BF, smooth=1), clear_target_mm, lambda P: CL.signed_clearance(P, BV, BF) * 1000.0, harmonic_spread, float(law["lift_radius_m"]), rounds=int(law["clear_rounds"]))
        return V, left
    for _ in range(int(law["clear_rounds"])):
        sc = CL.signed_clearance(V[gt], BV, BF) * 1000.0
        need = np.maximum(0.0, clear_target_mm - sc)
        if exclude is not None:
            need = np.where(exclude[gt], 0.0, need)
        v_ = np.flatnonzero(need > 0.05)
        if not len(v_):
            break
        _, i2 = bt.query(V[gt][v_])
        away = V[gt][v_] - smp[i2]
        away *= np.where(sc[v_] >= 0, 1.0, -1.0)[:, None]
        away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
        prop = np.zeros_like(V)
        prop[gt[v_]] = away * need[v_][:, None] / 1000.0 * float(law["clear_gain"])
        V = V + EV.continuous_displacement(V, prop, float(law["clear_cell_m"]))
        gt = idx[bt.query(V[idx])[0] < 0.012]
    left_need = np.maximum(0.0, clear_target_mm - CL.signed_clearance(V[gt], BV, BF) * 1000.0) if len(gt) else np.zeros(0)
    if exclude is not None and len(gt):
        left_need = np.where(exclude[gt], 0.0, left_need)
    left = int((left_need > 0.05).sum())
    return V, left


def loop_smooth(d, window):
    """Circular moving average of a per-vertex displacement along an ordered boundary loop."""
    k = window // 2
    pad = np.concatenate([d[-k:], d, d[:k]]) if k else d
    ker = np.ones(window) / window
    return np.stack([np.convolve(pad[:, c], ker, mode="valid") for c in range(3)], 1) if k else d


def source_fit(hV, hF, BV, BF, parts, rim_radius_m=0.012, clear_target_mm=3.0, clear_radius_m=0.008, rounds=10, law=None):
    """HYBRID FIT LAW, source stage (T9).  The rim placement and the clearance repair belong to the SURFACE the retopology follows, not to a pile of stages after it: a stage after the retopology counts against the 8 mm
    cumulative-displacement cap (Ledger), and a rim that has to move 5 mm in three stages is 15 mm of path.  Here, on the fitted source shell: the cuff rims are brought to their ankle clearance, the tail-port rim to its
    clearance with its rolled edge, the waist rim smoothed without shrinking, and every vertex under `clear_target_mm` from the body lifted out, each as a smooth band (spread_delta).
    `law` (cycle 3, the intent plan's `source_fit_law`): the tail rim's move is smoothed along the loop (`rim_window` vertices) and spread as a harmonic field over `rim_radius_m`, and the clearance repair is a smooth displacement FIELD
    (`clear_cell_m`, `clear_gain`, `clear_rounds`): the 8-12 mm nearest-seed bands moved the rim up to 28 mm and the 34,000 vertices inside the body up to 17 mm with gradients of 2, which tore 70,000 face edges (attempt 1).  Returns (V', info)."""
    from tools.phase import clearance as CL
    from tools.phase import s2_garment_derive as D_
    D_.install_robust_sign()
    V = np.asarray(hV, float).copy()
    info = {}
    loops = [l for l in SH.boundary_loops(hF) if len(l) >= MIN_RIM_LOOP]
    cuff = [l for l in loops if V[l].mean(0)[2] < 0.30]
    X = V.copy()
    for l in cuff:
        X = hold_rim(X, hF, l, BV, BF, 3.8)
    moved = np.unique(np.concatenate(cuff)) if cuff else np.zeros(0, np.int64)
    if len(moved):
        V = V + spread_delta(V, moved, (X - V)[moved], rim_radius_m)
        info["cuff_rims_moved_max_mm"] = float(np.linalg.norm((X - hV)[moved], axis=1).max() * 1000.0)
    tail_ = BV[parts["tail"]]
    root_xy = tail_[tail_[:, 2] > tail_[:, 2].max() - 0.03].mean(0)[:2]
    X, wr = smooth_waist_rim(V, hF, fixed_xy=root_xy, fixed_r=0.14)
    wl = max(loops, key=lambda l: float(V[l][:, 2].mean()))
    V = V + spread_delta(V, wl, (X - V)[wl], rim_radius_m)
    info["waist_rim"] = wr
    X, rim = tail_rim(V, hF, BV, BF, parts, within_m=0.12)
    loop_t = np.asarray(rim["loop_index_vertices"], np.int64)
    d_all = X - V
    d_loop = np.zeros_like(V)
    d_loop[loop_t] = d_all[loop_t]
    sp = spread_delta(V, loop_t, d_all[loop_t], rim_radius_m)
    take = np.linalg.norm(sp, axis=1) > np.linalg.norm(d_all, axis=1)
    if law:
        V = V + harmonic_spread(V, hF, loop_t, loop_smooth(d_all[loop_t], int(law["rim_window"])), float(law["rim_radius_m"]))
    else:
        V = V + np.where(take[:, None], sp, d_all)
    info["tail_rim"] = {k: v for k, v in rim.items() if k != "loop_index_vertices"}
    smp = D_.surface_samples(BV, BF, per_face=4)
    bt = cKDTree(smp)
    gt_idx = np.flatnonzero(bt.query(V)[0] < 0.012)
    worst0 = None
    for r_ in range(int(law["clear_rounds"]) if law else rounds):
        sc = CL.signed_clearance(V[gt_idx], BV, BF) * 1000.0
        need = np.maximum(0.0, clear_target_mm - sc)
        if worst0 is None:
            worst0 = float(need.max())
        v_ = np.flatnonzero(need > 0.05)
        if not len(v_):
            break
        _, i2 = bt.query(V[gt_idx][v_])
        away = V[gt_idx][v_] - smp[i2]
        away *= np.where(sc[v_] >= 0, 1.0, -1.0)[:, None]
        away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
        if law:
            from tools.phase import s6t_envelope as EV
            prop = np.zeros_like(V)
            prop[gt_idx[v_]] = away * need[v_][:, None] / 1000.0 * float(law["clear_gain"])
            V = V + EV.continuous_displacement(V, prop, float(law["clear_cell_m"]))
        else:
            V = V + spread_delta(V, gt_idx[v_], away * need[v_][:, None] / 1000.0, clear_radius_m)
        gt_idx = np.flatnonzero(bt.query(V)[0] < 0.012)
    info["clearance"] = {"target_mm": clear_target_mm, "worst_shortfall_before_mm": worst0, "rounds": r_ + 1, "violating_after": int((np.maximum(0.0, clear_target_mm - CL.signed_clearance(V[gt_idx], BV, BF) * 1000.0) > 0.05).sum())}
    info["moved_max_mm"] = float(np.linalg.norm(V - hV, axis=1).max() * 1000.0)
    return V, info


def crotch_apex_lift(V, F, floor_z, cfg):
    """Lift the dip of the crotch seam (where the two legs first meet) to floor_z + margin by a smooth local displacement field; every other vertex byte-identical.  The seam crest per 2 mm of y is the lowest seam vertex there; where it is under the
    target, lift(y, z, x) = need(y) * ramp_below(z) * ramp_above(z) * w_x(x): need is the shortfall smoothed along y (never below a lightly smoothed copy), the ramps are smoothsteps of the crest (l_below_m under it, l_above_m over it), w_x a Gaussian of |x| (sigma_x_m).
    Returns (V', info)."""
    from scipy import ndimage as ndi
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    t = V[F]
    cross = np.flatnonzero((t[:, :, 0].min(1) < 0) & (t[:, :, 0].max(1) > 0) & (t[:, :, 2].min(1) < 0.90))
    info = {"target_z": None, "vertices_lifted": 0, "max_lift_mm": 0.0, "seam_crest_min_z_before": None}
    if not len(cross):
        return V, info
    ids = np.unique(F[cross].reshape(-1))
    ids = ids[np.abs(V[ids, 0]) < 0.012]
    if not len(ids):
        return V, info
    bin_ = 0.002
    y, z = V[ids, 1], V[ids, 2]
    edges = np.arange(y.min() - bin_, y.max() + 2 * bin_, bin_)
    b = np.digitize(y, edges)
    yc = np.array([y[b == k].mean() for k in np.unique(b)])
    zc = np.array([z[b == k].min() for k in np.unique(b)])
    target = float(floor_z) + float(cfg["margin_above_floor_m"])
    yg = np.arange(yc.min(), yc.max() + bin_, bin_)
    crest = np.interp(yg, yc, zc)
    need = np.maximum(0.0, target - crest)
    info.update({"target_z": target, "seam_crest_min_z_before": float(crest.min())})
    if not (need > 0).any():
        return V, info
    sy, sx = float(cfg["sigma_y_m"]), float(cfg["sigma_x_m"])
    need_s = np.maximum(ndi.gaussian_filter1d(need, sy / bin_, mode="nearest"), ndi.gaussian_filter1d(need, 0.4 * sy / bin_, mode="nearest"))
    ss = lambda u: (lambda q: q * q * (3 - 2 * q))(np.clip(u, 0.0, 1.0))      # noqa: E731
    sel = np.flatnonzero((np.abs(V[:, 0]) < 3 * sx) & (V[:, 2] > 0.60) & (V[:, 2] < 1.0))
    ys, zs, xs = V[sel, 1], V[sel, 2], V[sel, 0]
    cr = np.interp(ys, yg, crest, left=target, right=target)
    d = np.interp(ys, yg, need_s, left=0.0, right=0.0) * ss((zs - (cr - cfg["l_below_m"])) / cfg["l_below_m"]) * (1.0 - ss((zs - cr) / cfg["l_above_m"])) * np.exp(-(xs / sx) ** 2)
    out = V.copy()
    out[sel, 2] += d
    info.update({"vertices_lifted": int((d > 1e-6).sum()), "max_lift_mm": float(d.max() * 1000.0)})
    return out, info


def flatten_flaps(P, F, bo, cfg, exclude_xy=None):
    """Fitted-waistband zone: a fold or trim flap that stands more than `onset_m` above the cloth wall under it is eased toward `cap_m` (t up to `onset_m` is kept, beyond it cap - (cap - onset) * exp-like tanh easing, continuous in t).
    The envelope's spatial field averages a thin ridge with the hugging cloth around it (a 20 mm cell, 375 flap vertices among thousands of wall vertices) and leaves it 20+ mm proud (T8 / T10b: 17-26 samples of z 0.95-1.0, front right,
    outer 23-29 mm).  Here the compression is a per-vertex amount on the SURFACE: `wall` = the innermost standoff per 1 cm patch, min-filtered 3x3x3 (as the envelope); the amount is relaxed over the mesh `smooth_iters` times
    (its jumps between patch cells would otherwise tear the cloth: 880 edges stretched past 4x unrelaxed) and applied along the relaxed body normal.  Returns (P', info)."""
    from scipy import ndimage as ndi
    from scipy.sparse import coo_matrix
    P = np.asarray(P, float)
    F = np.asarray(F, np.int64)
    used = np.unique(F.reshape(-1))
    _, i = bo.tree.query(P[used])
    S, N = bo.S[i], bo.N[i]
    sd = ((P[used] - S) * N).sum(1)
    cell = 0.01
    lo = S.min(0) - 2 * cell
    ijk = np.floor((S - lo) / cell).astype(int)
    dims = ijk.max(0) + 3
    flat = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    wall = np.full(int(np.prod(dims)), np.inf)
    np.minimum.at(wall, flat, sd)
    wall = ndi.minimum_filter(wall.reshape(dims), size=3).reshape(-1)[flat]
    t = np.maximum(sd - wall, 0.0)
    on, cap_ = float(cfg["onset_m"]), float(cfg["cap_m"])
    ramp = float(cfg.get("z_ramp_m", 0.03))
    wz = np.clip((P[used, 2] - (float(cfg["z_lo"]) - ramp)) / max(ramp, 1e-9), 0.0, 1.0)
    wz = wz * wz * (3.0 - 2.0 * wz)                                   # the zone starts with a smoothstep, not a cliff: a hard height cut tore the cloth along the line
    seed = (t > on) & (wz > 0)
    if exclude_xy is not None:                                          # the tail-root zone is owned by the port rule (its bulge stands 30+ mm off by design of the opening)
        seed &= np.linalg.norm(P[used, :2] - np.asarray(exclude_xy)[None, :], axis=1) >= float(cfg["exclude_r_m"])
    info = {"seeds": int(seed.sum()), "onset_m": on, "cap_m": cap_, "z_lo": float(cfg["z_lo"]), "smooth_iters": int(cfg["smooth_iters"])}
    if not seed.any():
        info["max_compress_mm"] = 0.0
        return P.copy(), info
    c = np.zeros(len(P))
    c[used[seed]] = wz[seed] * ((t[seed] - on) - (cap_ - on) * np.tanh((t[seed] - on) / (cap_ - on)))          # t kept as is up to `onset_m`, then eased toward `cap_m` with a continuous slope: no cliff between neighbours
    nrm = np.zeros((len(P), 3))
    nrm[used] = N
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(P), len(P))).tocsr()
    A = ((A + A.T) > 0).astype(float)
    deg = np.asarray(A.sum(1)).ravel() + 1.0
    for _ in range(int(cfg["smooth_iters"])):
        c = (A @ c + c) / deg
        nrm = (A @ nrm + nrm) / deg[:, None]
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)[:, None]
    info["max_compress_mm"] = float(c.max() * 1000.0)
    return P - c[:, None] * nrm, info


def collapse_guard(V, X, F, min_ratio, rounds=10, keep=None):
    """Back off the IN-PLANE part of the move of every vertex of a face whose area would fall under `min_ratio` of its area before (the rim hold slides rim vertices along the surface, which shears a thin rim face to nothing); the part along the surface
    normal, which is what the clearance band needs, is kept.  Repeats until no face is under the ratio.  Returns (X', faces still under the ratio, vertices backed off)."""
    from tools.phase import clearance as CL
    X = np.asarray(X, float).copy()
    V = np.asarray(V, float)
    n = CL.vertex_normals(V, F, smooth=1)
    a0 = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    touched = np.zeros(len(V), bool)
    for _ in range(rounds):
        a1 = np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1)
        bad = (a0 > 1e-10) & (a1 < min_ratio * a0)
        if not bad.any():
            break
        vs = np.unique(F[bad].reshape(-1))
        d = X[vs] - V[vs]
        dn = (d * n[vs]).sum(1)[:, None] * n[vs]
        X[vs] = V[vs] + dn + 0.5 * (d - dn)
        touched[vs] = True
    a1 = np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1)
    return X, int(((a0 > 1e-10) & (a1 < min_ratio * a0)).sum()), int(touched.sum())


def tail_rim_smooth(V, F, BV, BF, parts, law, within_m=None):
    """tail_rim with the RIM CURVE smoothed first.  The rim hold projects every rim vertex to its exact 2.8 mm offset; where the retopologised rim kinks (neighbouring vertices 1.9 mm apart and 10 mm apart in clearance) the projections land
    far apart and the rim's own edges stretch 6x.  The loop's positions are smoothed along the loop (`rim_window` vertices), the hold then projects THAT curve to the offset (so T3's [2.0, 3.5] mm still holds exactly), and the move that
    results is spread over the surface as a harmonic field (`rim_radius_m`).  `law`: post_fit_law."""
    from tools.phase import surface_distance as SD
    V = np.asarray(V, float)
    band = None
    if law.get("band_mm"):
        band = (float(law["band_mm"][0]), float(law["band_mm"][1]), float(law["band_margin_mm"]))
    mini = law.get("rim_hold") == "minimal"
    _X0, rim0 = tail_rim(V, F, BV, BF, parts, within_m=within_m, band=band, minimal=mini)
    loop = np.asarray(rim0["loop_index_vertices"], np.int64)
    Vs = V.copy()
    sm = loop_smooth(V[loop], int(law["rim_window"]))
    if band is not None:                                          # smooth the curve only where a vertex is outside the band (and the window around it): a rim already in band is not moved
        c = SD.MeshDistance(BV, BF).distance(V[loop]) * 1000.0
        bad = (c < band[0]) | (c > band[1])
        k = int(law["rim_window"]) // 2
        near = np.zeros(len(loop), bool)
        for sh in range(-k, k + 1):
            near |= np.roll(bad, sh)
        sm = np.where(near[:, None], sm, V[loop])
    Vs[loop] = sm
    X, rim = tail_rim(Vs, F, BV, BF, parts, within_m=within_m, band=band, minimal=mini)
    X2 = V + harmonic_spread(V, F, loop, (X - V)[loop], float(law["rim_radius_m"]))
    guard = None
    nv = np.asarray(rim["notch_index_vertices"], np.int64)
    if law.get("collapse_guard_ratio"):
        smp = D.surface_samples(BV, BF, per_face=4)
        tree = cKDTree(smp)
        md_ = SD.MeshDistance(BV, BF)
        for rnd in range(6):                                      # back off the in-plane slide of collapsing faces, then put any rim vertex that left the band back with a move along the body normal only; repeat until neither is needed
            X2, left, backed = collapse_guard(V, X2, F, float(law["collapse_guard_ratio"]))
            c = md_.distance(X2[nv]) * 1000.0
            lo_, hi_ = (band[0] + band[2], band[1] - band[2]) if band else (2.0, 3.5)
            tgt_ = np.clip(c, lo_, hi_)
            out = np.flatnonzero(np.abs(tgt_ - c) > 1e-6)
            if not len(out):
                break
            _, i_ = tree.query(X2[nv[out]])
            u = X2[nv[out]] - smp[i_]
            u /= np.maximum(np.linalg.norm(u, axis=1), 1e-9)[:, None]
            X2[nv[out]] += u * ((tgt_[out] - c[out]) / 1000.0)[:, None]
        guard = {"faces_still_under_ratio": left, "vertices_backed_off": backed, "rounds": rnd + 1, "rim_vertices_out_of_band_at_end": int(len(out))}
    a = SD.MeshDistance(BV, BF).distance(X2[nv]) * 1000.0
    return X2, {**rim, "clearance_after_mm": [float(a.min()), float(a.mean()), float(a.max())], "smoothed_along_loop_vertices": int(law["rim_window"]), "collapse_guard": guard}


def post_fit(loV, loF, BV, BF, parts, hybrid, lobes, step_hook=None, notch_hold=False, midline=False):
    """Stage 6: the local clearance repair, rim holds and floors on the retopologised shell, every stage counted by the cumulative-displacement Ledger.  Returns (V2, ledger, need0, rim, cuff_rim, waist_rim, ffr, ffl)."""
    from tools.phase import y4_garments as GAR
    # 6. local clearance repair, push capped
    from tools.phase import displacement as DP
    hold_mask, hold_idx, hold_pos = None, None, None
    led = ClothLedger(loV, loF)                                   # each repair is checked before the next repair may use it
    rims_first = bool(hybrid and hybrid.get("source_fit"))
    if rims_first:                                                # the rims are the binding constraint: place them FIRST, so the floors that follow find them in place (a floor that pushes a rim out and a hold that pulls it back is path, not progress: T9)
        _unused, need0 = D.fit_smooth(loV, loF, BV, BF)           # the shortfall of the shell as retopologised (T4's required push), measured before anything moves
        law = (hybrid or {}).get("post_fit_law")
        if law:                                                   # cycle 3 post-fit: the vertices the retopology left on or in the body are lifted as a smooth FIELD first (the per-vertex floors below then find almost nothing to do), and the rims
            V2, _left = clearance_repair_field(loV, np.arange(len(loV)), BV, BF, law, clear_target_mm=float(law["target_mm"]), F=loF)      # are placed LAST on the smoothed rim curve, so nothing that follows moves them off their 2.0-3.5 mm band
            led.step("clearance_field", V2)
            V2, rim = tail_rim_smooth(V2, loF, BV, BF, parts, law, within_m=0.12 if lobes else None)
        else:
            V2, rim = tail_rim(loV, loF, BV, BF, parts, within_m=0.12 if lobes else None)
        led.step("tail_rim", V2)
        V2, cuff_rim = cuff_rims(V2, loF, BV, BF, minimal=bool(law and law.get("rim_hold") == "minimal"))
        led.step("cuff_rims", V2)
        if notch_hold:                                            # f4: the notch rim AND both cuff rims are HELD where their rim rules put them (2.8 / 3.8 mm) through every floor that follows: f3's exact_repair pushed one neighbour out of the root bulge and dragged the notch to 10.9 mm (T3); the floors pushed cuff-rim vertices to 6.9-7.4 mm (T2)
            hold_idx = np.concatenate([np.asarray(rim["notch_index_vertices"], np.int64)] + [np.asarray(v_["loop"], np.int64) for v_ in cuff_rim.values()])
            hold_mask = np.zeros(len(V2), bool)
            hold_mask[hold_idx] = True
            hold_pos = V2[hold_idx].copy()
        V2, _n = D.fit_smooth(V2, loF, BV, BF, direction="body_normal" if (law and law.get("lift") == "body_normal") else "sample")
        if hold_mask is not None:
            V2[hold_idx] = hold_pos
        led.step("fit_smooth", V2)
    else:
        V2, need0 = D.fit_smooth(loV, loF, BV, BF)
        led.step("fit_smooth", V2)
    V2, hist = GAR.exact_repair(V2, loF, BV, BF, min_mm=2.4, rounds=40, hold=hold_mask)
    led.step("exact_repair_2.4", V2)
    V2 = S6.despike(V2, loV, loF)
    if hold_mask is not None:
        V2[hold_idx] = hold_pos
    led.step("despike", V2)
    V2, ffr, ffl = D.face_floor(V2, loF, BV, BF)
    if hold_mask is not None:
        V2[hold_idx] = hold_pos
    led.step("face_floor", V2)
    if not rims_first:
        # tail port rim: pulled to 2-3 mm off the body all round and given a rolled edge (a small bead along the rim), then the floors re-checked
        V2, rim = tail_rim(V2, loF, BV, BF, parts, within_m=0.12 if lobes else None)
        led.step("tail_rim", V2)
        V2, cuff_rim = cuff_rims(V2, loF, BV, BF)
        led.step("cuff_rims", V2)
    if hybrid and hybrid.get("source_fit"):                      # the rim was smoothed on the source shell (source_fit): smoothing it again here moves the whole tail notch and costs the ledger 10 mm each way
        waist_rim = {"smoothed_in": "source_fit"}
    else:
        V2, waist_rim = smooth_waist_rim(V2, loF)
        led.step("smooth_waist_rim", V2)
    if hybrid:                                                   # the rim rows lift off the body in the retopology and the rim smoothing: bring the fitted zone back to its offset (not the tail notch, which has its own 2-3.5 mm rule)
        from tools.phase import s6_hybrid as HY
        root_xy = BV[parts["tail"]][BV[parts["tail"]][:, 2] > BV[parts["tail"]][:, 2].max() - 0.03].mean(0)[:2]
        V2, enf2 = HY.enforce_standoff(V2, BV, BF, hybrid["off_m"], hybrid["z_full"], hybrid["z_zero"], snap=None if hybrid.get("source_fit") else hybrid.get("snap"), skip_xy=root_xy, skip_r=0.12, eps=hybrid.get("eps", 0.0))      # source_fit: the snap (layer compression) was applied once to the source; applying it again to the retopologised shell compressed the layers a second time (8 mm moves on vertices 18 mm proud)
        waist_rim["hybrid_enforce"] = enf2
        led.step("enforce_standoff", V2)
    V2, ffr3, ffl3 = D.face_floor(V2, loF, BV, BF, min_mm=3.0, rounds=40, per_face=48)
    if hold_mask is not None:
        V2[hold_idx] = hold_pos
    led.step("face_floor_3.0", V2)                      # the rims moved: re-check every face against the floor
    V2, hist_final = GAR.exact_repair(V2, loF, BV, BF, min_mm=2.2, rounds=40, hold=hold_mask)
    led.step("exact_repair_2.2", V2)
    if midline:                                                  # f4 / T12: the walls between the legs stay out of the |x| <= 10 mm slab below the crotch apex (tools/phase/s6t_shape.midline_clamp)
        from tools.phase import s6t_shape as SHP
        V2, n_mid = SHP.midline_clamp(V2, BV, BF)
        waist_rim["midline_clamp_moved"] = n_mid
        led.step("midline_clamp", V2)                               # and the EXACT floor last: the sampled floor above reads a rim lying 3 mm off the torso as clear while the exact distance is under 1 mm
    return V2, led, need0, rim, cuff_rim, waist_rim, ffr, ffl


PINHOLE_EDGES = 12                                              # a retopology pinhole is a few edges; the tail port is never that small (f3: 69, f4: >= 26 after the rim coarsening)


def _collapse_keep_port(V, F, max_edges, root, protect_m=0.12):
    """RF.collapse_small_loops, except a loop that reaches within `protect_m` of the tail root is the designed port and is never collapsed (plan distance: the port hole sits 8 cm from the root point, which is the mean of the tail's top 3 cm)."""
    from tools.phase import s6_refit as RF_
    V = np.asarray(V, np.float64).copy()
    F = np.asarray(F, np.int64).copy()
    n = 0
    for loop in SH.boundary_loops(F):
        if 3 <= len(loop) <= max_edges:
            l = [int(x) for x in loop]
            if float(np.linalg.norm(V[l][:, :2] - root[:2], axis=1).min()) < protect_m and V[l][:, 2].mean() > 0.75:
                continue
            V[l[0]] = V[l].mean(0)
            for x in l[1:]:
                F[F == x] = l[0]
            n += 1
    if n:
        keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
        F = F[keep]
    return V, F.astype(np.int32), n


def retopologise(hV, hF, budget, BV, BF, parts, t0=None, refine_limit_mm=3.6):
    """Stage 5 of run_t, as a function (so a tuning replay from a saved fitted source shell runs EXACTLY the writer's retopology): decimate the open shell, shrinkwrap, clean, refit/split/refine, collapse sliver loops (never the
    tail port), fidelity.  Returns (loV, loF, cen0, corr, md_hi, topo).  f4: the tail-port loop is protected from the hole fills (a 26-edge port was fan-filled into a hub and the exact floor then threw the hub 70-150 mm out:
    the shards of the f4 first attempt)."""
    t0 = time.time() if t0 is None else t0
    tail_ = BV[parts["tail"]]
    root = tail_[tail_[:, 2] > tail_[:, 2].max() - 0.03].mean(0)
    loV, loF = D.decimate(hV, hF, budget)
    # shrinkwrap: a quadric-collapsed vertex sits at an error-minimising position, which on a thin ring (the cuff) lies INSIDE the wall.  Every vertex is moved onto the nearest point of the source surface.
    src_tree = cKDTree(D.surface_samples(hV, hF, per_face=6))
    src_pts = D.surface_samples(hV, hF, per_face=6)
    loV = src_pts[src_tree.query(loV)[1]]
    loV, loF, topo = SH.clean_topology(loV, loF, hole_edges=PINHOLE_EDGES)
    for _ in range(3):                                           # a filled pinhole can leave a non-manifold edge: clean until stable
        if SH.census(loF)["nonmanifold_edges"] == 0:
            break
        loV, loF, t2 = SH.clean_topology(loV, loF, hole_edges=PINHOLE_EDGES)
        topo["nonmanifold_faces_removed"] += t2["nonmanifold_faces_removed"]
        topo["filled_holes"] += t2["filled_holes"]
    cen0 = SH.census(loF)
    cen0["cleanup"] = topo
    print("retopo %d tris; rim census %s  %.0fs" % (len(loF), {k: cen0[k] for k in ("loops", "loop_sizes", "pass")}, time.time() - t0), flush=True)
    # 5b. fidelity: exact distance to the (profile-fitted) generation.  Refit centres the chord-sag error; the worst edges are split (a few hundred triangles) and the shell refit again.  The rims are the rim rules' own.
    from tools.phase import surface_distance as SD
    md_hi = SD.MeshDistance(hV, hF, per_face=6)
    fixed = np.zeros(len(loV), bool)
    for lp in SH.boundary_loops(loF):
        fixed[lp] = True
    loV, refit1 = RF.refit(loV, loF, hV, hF, fixed=fixed, rounds=8, snap=(md_hi.tree, md_hi.S))
    loV, loF, n_split = RF.split_worst(loV, loF, md_hi, md_hi.tree, md_hi.S, thresh_mm=SPLIT_MM, rounds=6, max_new=1500)
    loV, loF, topo3 = SH.clean_topology(loV, loF, hole_edges=PINHOLE_EDGES)
    for _ in range(3):
        if SH.census(loF)["nonmanifold_edges"] == 0:
            break
        loV, loF, _t = SH.clean_topology(loV, loF, hole_edges=PINHOLE_EDGES)
    fixed = np.zeros(len(loV), bool)
    for lp in SH.boundary_loops(loF):
        fixed[lp] = True
    loV, loF, n_rim = RF.coarsen_rims(loV, loF)
    fixed = np.zeros(len(loV), bool)
    for lp in SH.boundary_loops(loF):
        fixed[lp] = True
    loF, n_flips = RF.flip_slivers(loV, loF)
    loV = RF.relax_slivers(loV, loF, fixed, (md_hi.tree, md_hi.S))
    loF, n_flips2 = RF.flip_slivers(loV, loF)
    for _ in range(4):                                           # a rim collapse or a flip can leave a non-manifold edge: clean until stable
        if SH.census(loF)["nonmanifold_edges"] == 0:
            break
        loV, loF, _t = SH.clean_topology(loV, loF, hole_edges=PINHOLE_EDGES)
        fixed = np.zeros(len(loV), bool)
        for lp in SH.boundary_loops(loF):
            fixed[lp] = True
    loV, refit2 = RF.refit(loV, loF, hV, hF, fixed=fixed, rounds=6, snap=(md_hi.tree, md_hi.S))
    loV, loF, n_ref, ref_hist = RF.refine_worst(loV, loF, md_hi, md_hi.tree, md_hi.S, limit_mm=float(refine_limit_mm), fixed=np.pad(fixed, (0, 0)))
    n_split += n_ref
    print("refine_worst: +%d vertices, max history %s" % (n_ref, [round(x, 2) for x in ref_hist]), flush=True)
    loV, n_sep = RF.separate_coincident(loV)
    if n_sep:
        print("coincident vertices separated:", n_sep, flush=True)
    for _ in range(3):
        if SH.census(loF)["nonmanifold_edges"] == 0:
            break
        loV, loF, _t = SH.clean_topology(loV, loF, hole_edges=PINHOLE_EDGES)
    loV, loF, n_tiny = _collapse_keep_port(loV, loF, 8, root)      # a pinhole left by the collapses (T1: no boundary but the designed rims)
    if n_tiny:
        used_, inv_ = np.unique(loF.reshape(-1), return_inverse=True)
        loV, loF = loV[used_], inv_.reshape(-1, 3).astype(np.int32)
        print("tiny boundary loops collapsed:", n_tiny, flush=True)
    for _ in range(4):                                           # the census runs on the WELDED mesh (the npz carries UV-seam duplicates): a fold the index-space clean-up cannot see is removed here, with no hole fill
        W_, _i_, G_ = weld_map(loV, loF)
        if SH.census(loF)["nonmanifold_edges"] == 0 and SH.census(G_)["nonmanifold_edges"] == 0:
            break
        loV, loF, _rm = SH.drop_nonmanifold(loV, loF)
        W_, _i_, G_ = weld_map(loV, loF)
        if SH.census(G_)["nonmanifold_edges"]:
            Gk, _rm2 = G_, 0
            loV, loF, _rm = SH.drop_nonmanifold(W_, G_)
        loV, loF, _nc = _collapse_keep_port(loV, loF, 4, root)
        used_, inv_ = np.unique(loF.reshape(-1), return_inverse=True)
        loV, loF = loV[used_], inv_.reshape(-1, 3).astype(np.int32)
    for _ in range(4):                                           # f3: weld coincident duplicates (a pinch made of two vertices that rounded to one position is a loop of 1-4 edges in the welded census) and collapse any leftover
        W_, _i_, G_ = weld_map(loV, loF)                         # sliver loop of at most 16 vertices (a crack along the tail-port edge was a 12-vertex loop); the designed rims are all longer (cuffs 30+, port 45, waist 80+)
        loV, loF = W_, G_.astype(np.int32)
        loV, loF, n_c = _collapse_keep_port(loV, loF, SLIVER_LOOP_MAX, root)
        keep_f = (loF[:, 0] != loF[:, 1]) & (loF[:, 1] != loF[:, 2]) & (loF[:, 0] != loF[:, 2])
        loF = loF[keep_f]
        used_, inv_ = np.unique(loF.reshape(-1), return_inverse=True)
        loV, loF = loV[used_], inv_.reshape(-1, 3).astype(np.int32)
        loV, loF, _rm = SH.drop_nonmanifold(loV, loF) if SH.census(loF)["nonmanifold_edges"] else (loV, loF, 0)
        if not n_c and SH.census(loF)["nonmanifold_edges"] == 0:
            break
    cen0 = SH.census(loF)
    cen0["cleanup"] = topo
    corr, _P, _d = RF.fidelity(loV, loF, md_hi)
    corr.update({"tolerance_mm": S6.FIDELITY["p95_mm"], "max_tolerance_mm": S6.FIDELITY["max_mm"], "splits": int(n_split), "rim_collapses": int(n_rim), "sliver_flips": [int(n_flips), int(n_flips2)], "refit": {"first": refit1, "second": refit2},
                 "gate": "garment_source_fidelity (S5 D3) with the exact point-to-triangle distance: p95 <= 1.5 mm and max <= 4 mm, measured before the local fit"})
    corr["pass"] = bool(corr["p95_mm"] <= S6.FIDELITY["p95_mm"] and corr["max_mm"] <= S6.FIDELITY["max_mm"])
    print("fidelity", {k: round(v, 2) if isinstance(v, float) else v for k, v in corr.items() if k not in ("gate", "refit")}, flush=True)
    return loV, loF, cen0, corr, md_hi, topo


def apply_shard_relax(loV, loF, md_hi, cfg):
    """Lord Z trousers wiring of the shared fit_ops.relax_outliers on the retopologised shell: rim vertices (the boundary loops, which have their own rules) stay; the reference for the fidelity pull-back is the fitted source the retopology followed."""
    from tools.phase import fit_ops as FO
    fixed = np.zeros(len(loV), bool)
    for lp in SH.boundary_loops(loF):
        fixed[lp] = True
    X, info = FO.relax_outliers(loV, loF, lambda P: md_hi.distance(P) * 1000.0, dev_mm=float(cfg["dev_mm"]), cap_mm=float(cfg["cap_mm"]), ref_cap_mm=float(cfg["ref_cap_mm"]), iters=int(cfg["iters"]), fixed=fixed)
    return X, info


def apply_waist_rim_smooth(loV, loF, BV, parts, cfg):
    """The waist rim of the retopologised shell is a zig-zag where the plane cut met the fold faces (clay at the back-right of the waist); smooth the loop along itself without shrinking it (Taubin, smooth_waist_rim), the tail notch kept fixed
    (it has its own rim rule).  Returns (V', info)."""
    tail_ = BV[parts["tail"]]
    root_xy = tail_[tail_[:, 2] > tail_[:, 2].max() - 0.03].mean(0)[:2]
    X, info = smooth_waist_rim(loV, loF, iters=int(cfg["iters"]), fixed_xy=root_xy, fixed_r=float(cfg["fixed_r_m"]))
    d = X - loV
    n = np.linalg.norm(d, axis=1)
    cap = float(cfg["cap_mm"]) / 1000.0
    over = n > cap
    if over.any():                                                 # the rim may not leave the fitted source by more than the fidelity budget allows: the smoothing is capped per vertex
        X = loV + np.where(over[:, None], d * (cap / np.maximum(n, 1e-12))[:, None], d)
    info["max_move_mm"] = float(np.linalg.norm(X - loV, axis=1).max() * 1000.0)
    return X, info


def apply_outline_match(loV, loF, hV, hF, cfg, BV, parts):
    """Lord Z trousers wiring of the shared fit_ops.outline_match: the retopologised shell's outline extent (+-x, +-y; up is +z) is brought onto the fitted source's over the plan's declared heights, the tail-port zone excluded
    (judged by the opening checks).  `cfg`: hybrid.outline_match.  Returns (V', {max move}).  The heights are absolute; fit_ops takes them from the reference's lowest point."""
    from tools.phase import fit_ops as FO
    from tools.phase import visual_defects as VD_
    tail_ = BV[parts["tail"]]
    txy = tail_[tail_[:, 2] > tail_[:, 2].max() - 0.03].mean(0)[:2]

    def exclude(V_, F_):
        c = V_[F_][:, :, :2].mean(1)
        return np.hypot(c[:, 0] - txy[0], c[:, 1] - txy[1]) <= VD_.EXCLUDE_R_M
    zmin = float(np.asarray(hV)[:, 2].min())
    out = FO.outline_match(loV, loF, hV, hF, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], (float(cfg["z_lo"]) - zmin, float(cfg["z_hi"]) - zmin), exclude=exclude, rounds=int(cfg["rounds"]), damp=float(cfg["damp"]),
                           cap_m=float(cfg["cap_m"]), per_round_m=float(cfg["per_round_m"]), taper_m=float(cfg["taper_m"]))
    return out, {"max_move_mm": float(np.linalg.norm(out - loV, axis=1).max() * 1000.0), "moved_vertices_over_0p05mm": int((np.linalg.norm(out - loV, axis=1) > 5e-5).sum())}


def run_post(loV, loF, BV, BF, parts, hybrid, lobes, shape_cfg):
    """The post-fit half of run_t as a function (also the entry of `repost`): post_fit, the final-bytes rim clearance, the displacement ledger.  Returns (V2, fit)."""
    V2, led, need0, rim, cuff_rim, waist_rim, ffr, ffl = post_fit(loV, loF, BV, BF, parts, hybrid, lobes, notch_hold=bool(shape_cfg and shape_cfg.get("notch_hold")), midline=bool(shape_cfg and shape_cfg.get("midline")))
    from tools.phase import displacement as DP
    from tools.phase import surface_distance as SD2
    md_b = SD2.MeshDistance(BV, BF)                              # the rim clearances of the FINAL bytes (the hold's own number is the clearance at the time of the hold; the floors that follow can move a rim)
    nv = np.asarray(rim["notch_index_vertices"], np.int64)
    fin = md_b.distance(V2[nv]) * 1000.0
    rim["clearance_final_bytes_mm"] = [float(fin.min()), float(fin.mean()), float(fin.max())]      # reported beside the hold's own clearance_after_mm (which T3 reads); the floors after the hold can move a rim
    disp = np.linalg.norm(V2 - loV, axis=1) * 1000.0
    fit = {"tail_rim": rim, "waist_rim": waist_rim, "cuff_rims": {k: {kk: vv for kk, vv in v.items() if kk != "loop"} for k, v in cuff_rim.items()}, "required_push_p95_mm": float(np.percentile(need0[need0 > 0], 95)) if (need0 > 0).any() else 0.0, "required_push_max_mm": float(need0.max()), "required_push_max_mm_legacy_estimator": D.legacy_required_push_mm(loV, BV, BF), "violating_vertices_before": int((need0 > 0).sum()),
           "applied_displacement_p95_mm": float(np.percentile(disp, 95)), "applied_displacement_max_mm": float(disp.max()), "push_cap_mm": PUSH_CAP_MM,
           "within_cap": bool(need0.max() <= PUSH_CAP_MM), "face_floor_rounds": ffr, "face_floor_left": ffl,
           "displacement": led.report(DP.zones_for(V2, SH.boundary_loops(loF), float((hybrid or {}).get("z_full") or FITTED_Z0)), cap_mm=PUSH_CAP_MM)}      # the displacement ledger's fitted zone starts where the hybrid law is at full fit: with --intent that IS zone C of the approved record, never a second writer constant
    print("fit", {k: round(v, 2) if isinstance(v, float) else v for k, v in fit.items() if k != "tail_rim"}, flush=True)
    return V2, fit


def repost(piece_dir, piece="trousers", body_npz="C:/s/z1/lod-z2.npz"):
    """Re-run ONLY the post-fit stage on a derived candidate's saved prefit mesh (same source, same retopology, same bake, same textures), rewrite <piece>.npz and the receipt's fit section, and re-attach the bake's UVs.
    Used when a post-fit defect is fixed after the candidate was rendered (f4: the tail-rim hold); the receipt records `post_fit_revision`.  The derivation's other fields are untouched."""
    from tools.phase import s2_garment_derive as D_
    d = Path(piece_dir)
    r = json.loads((d / (piece + ".derivation.json")).read_text(encoding="utf-8"))
    z = np.load(d / (piece + ".prefit.npz"))
    loV, loF = z["V"].astype(np.float64), z["F"]
    bd = np.load(body_npz)
    BV, BF = bd["V"].astype(np.float64), bd["F"]
    D_.install_robust_sign()                                     # run_t installs it in source_fit; the post-fit stage depends on it
    parts = body_parts()
    reg = r["registration"]
    V2, fit = checked_post(loV, loF, BV, BF, parts, reg["hybrid"], reg["lobes_cut"] and {"z_band": reg["lobes_cut"]["z_band"]}, reg.get("shape_cfg"), d)
    check_deformation(loV, V2, loF, "post-fit-replay", d)
    npz = d / (piece + ".npz")
    np.savez(npz, V=V2.astype(np.float32), F=loF.astype(np.int32), UV=np.zeros((len(V2), 2), np.float32))
    r["fit"] = fit
    r["npz_sha256"] = S6.sha256_file(npz)
    r["post_fit_revision"] = {"what": "post-fit stage re-run on the saved prefit mesh with the exact-closest-point rim holds (offset_to_body) and the notch hold", "prefit_sha256": S6.sha256_file(d / (piece + ".prefit.npz"))}
    (d / (piece + ".derivation.json")).write_text(json.dumps(r, indent=1, default=float), encoding="utf-8", newline="\n")
    return D_.finalize(piece, d)


def finish_from_prefit(prefit, expect_sha, upstream_dir, out, glb, budget, body_npz, dry_run=True, piece="trousers", lobes=None, hybrid=None, reg=None, ext=None, profile_over=None, env=None, shape_cfg=None, intent=None, params=None, authorization=None):
    """Finish the garment from an attempt's saved prefit WITHOUT repeating its construction (2026-10-25).  ONE code path for the replay and the attempt: `dry_run=True` takes no writer gate and writes nothing (returns everything in memory);
    `dry_run=False` takes the gate FIRST (it counts as the attempt) and then writes the successor into the fresh `out`.
      1. the prefit's bytes must be `expect_sha`;
      2. the receipt's upstream fields are not invented: the fit chain is replayed in memory (deterministic production functions, the writer's parameters) and must reproduce the attempt's saved source shell, its source-fit result and its
         retopology BIT-FOR-BIT (float32), else the function refuses (a receipt that cannot be reproduced is not written);
      3. post-fit runs on the saved prefit under the production guards (the same `checked_post` the full writer calls), then the final-bytes guard from the prefit to the result;
      4. live: the successor `trousers.npz`, hash-checked copies of the attempt's source files, and a derivation receipt that says what it is (`resumed_from`)."""
    from tools.phase import budget_ledger as BL
    import shutil
    import tempfile
    prefit, upstream, out = Path(prefit), Path(upstream_dir), Path(out)
    sha = S6.sha256_file(prefit)
    if sha != expect_sha:
        raise ValueError("the prefit's sha256 %s is not the authorized %s" % (sha, expect_sha))
    need = [upstream / (piece + ".source.npz"), upstream / (piece + ".fitted_source.npz"), upstream / (piece + "_source_albedo.png")]
    for p_ in need:
        if not p_.is_file():
            raise FileNotFoundError("the upstream attempt left no %s" % p_.name)
    BL.require_allocation(piece, budget)
    if not dry_run:
        from tools.phase import writer_gate
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("the successor goes into a FRESH output location: %s is not empty" % out)
        writer_gate.begin("tools/phase/s6t_run.py", region=S6.ANCHORS[piece]["region"], candidate=str(out), derivation={"kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": S6.sha256_file(glb)})
    t0 = time.time()
    scratch = Path(tempfile.mkdtemp(prefix="postfit-replay-"))
    kw = dict(piece=piece, out=scratch, glb=glb, budget=budget, body_npz=body_npz, params=params, lobes=lobes, hybrid=hybrid, reg=reg, ext=ext, profile_over=profile_over, env=env, shape_cfg=shape_cfg, intent=intent)
    ch = preflight(**kw)
    if ch["refusals"]:
        raise DI.DeformationError(ch["refusals"][0])
    BV, BF, parts = ch["BV"], ch["BF"], body_parts()
    repro = {}
    up_src = np.load(upstream / (piece + ".source.npz"))
    Vs = ch["Ws"][ch["inv"]].astype(np.float32)
    repro["source_shell_max_abs_diff_m"] = float(np.abs(Vs - up_src["V"]).max()) if Vs.shape == up_src["V"].shape else None
    used, inv2 = np.unique(ch["Fh"].reshape(-1), return_inverse=True)
    hV, hF = ch["Ws"][used], inv2.reshape(-1, 3)
    prior = hV.copy()
    hV1, sf = source_fit(hV, hF, BV, BF, parts, law=(hybrid or {}).get("source_fit_law"))
    check_deformation(prior, hV1, hF, "source-fit", scratch)
    up_fit = np.load(upstream / (piece + ".fitted_source.npz"))["V"]
    repro["fitted_source_max_abs_diff_m"] = float(np.abs(hV1.astype(np.float32) - up_fit).max()) if up_fit.shape == hV1.shape else None
    loV, loF, cen0, corr, md_hi, topo = retopologise(hV1, hF, budget, BV, BF, parts, t0, refine_limit_mm=float((hybrid or {}).get("refine_limit_mm", 3.6)))
    if shape_cfg and shape_cfg.get("notch_hold"):
        loV, loF, n_notch_split = refine_notch_edges(loV, loF, parts, BV, md_hi)
    else:
        n_notch_split = 0
    saved = np.load(prefit)
    same = loV.astype(np.float32).shape == saved["V"].shape and np.array_equal(loV.astype(np.float32), saved["V"]) and np.array_equal(loF.astype(np.int32), saved["F"])
    repro["prefit_reproduced_bit_for_bit"] = bool(same)
    bad = [k for k in ("source_shell_max_abs_diff_m", "fitted_source_max_abs_diff_m") if repro[k] is None or repro[k] > 1e-5] + ([] if same else ["prefit"])
    if bad:
        raise RuntimeError("the replay does not reproduce the attempt's saved bytes (%s: %s): a receipt for it would not be truthful" % (", ".join(bad), json.dumps(repro)))
    loV, loF = saved["V"].astype(np.float64), saved["F"]                  # the AUTHORIZED bytes themselves (equal to the replay, verified above)
    stage_integrity = list(ch["stage_integrity"])
    V2, fit = checked_post(loV, loF, BV, BF, parts, hybrid, lobes, shape_cfg, scratch)
    stage_integrity.append(check_deformation(loV, V2, loF, "post-fit", scratch))
    rec = json.loads(S6.BINDING.read_text(encoding="utf-8"))["garments"].get(piece, {}) if S6.BINDING.is_file() else {}
    hybrid_info = dict(ch["hybrid_info"])
    hybrid_info["source_fit"] = sf
    A = ch["A"]
    receipt = {"schema": "af-derivation-receipt/1", "piece": piece, "kind": "SOURCE_SURFACE_RETOPOLOGY", "chronicle": "lord-z seq 47 (derive), seq 55 (final target governs), seq 395 (Beeruz master is not a source), seq 413 (S6-T)",
               "source_path": str(glb).replace("\\", "/"), "source_sha256": ch["src_sha"], "source_task": rec.get("meshy_task"), "design_authority_sheet": rec.get("design_authority_sheet"), "sheet_sha256": rec.get("sheet_sha256"),
               "registration": {"piecewise": ch["pw"], "s0": float(ch["s_z"] if ch["s_xy"] == ch["s_z"] else ch["s0"]), "s0_legacy": float(ch["s0"]), "s_xy": float(ch["s_xy"]), "s_z": float(ch["s_z"]), "landmarks": ch["lm"], "reg": reg, "waist_extension": None, "profile_over": profile_over,
                                "centre_src": [float(ch["cx"]), float(ch["cy"])], "zmin_src": float(ch["zmin"]), "y0": ch["y0"], "anchors": A, "openings": ch["oinfo"], "tail_port_faces": int(ch["port"].sum()), "filled_pinholes": ch["filled"], "lobes_cut": ch["lobe_info"],
                                "hybrid": hybrid_info, "shape": ch["shape_info"], "legs_separated": ch["leg_info"], "shape_cfg": shape_cfg, "notch_edges_split": n_notch_split},
               "intent": intent, "deformation_integrity": stage_integrity,
               "resumed_from": {"mode": "POST_FIT_FROM_SAVED_PREFIT", "prefit_sha256": sha, "upstream_dir": str(upstream.resolve()), "reproduction": repro, "authorization": authorization,
                                "statement": "the fit chain, source-fit and retopology of the upstream attempt were REPLAYED in memory and reproduce its saved bytes; only post-fit and the final-bytes guard ran for this successor"},
               "geometry_sources": {"original_generation": {"path": str(Path(glb).resolve()), "sha256": ch["src_sha"], "role": "ORIGINAL_GENERATION"},
                                    "edited_source": {"path": str((out / (piece + ".source.npz")).resolve()), "sha256": S6.sha256_file(upstream / (piece + ".source.npz")), "role": "EDITED_SOURCE"},
                                    "fitted_source": {"path": str((out / (piece + ".fitted_source.npz")).resolve()), "sha256": S6.sha256_file(upstream / (piece + ".fitted_source.npz")), "role": "EDITED_FITTED_SOURCE"},
                                    "prefit": {"path": str((out / (piece + ".prefit.npz")).resolve()), "sha256": sha, "role": "PREFIT"}},
               "profile": {"params": ch["params"], "f_range": [float(min(m["f"].min() for m in ch["model"]["models"].values())), float(max(m["f"].max() for m in ch["model"]["models"].values()))]},
               "budget_tris": int(budget), "allocation": BL.require_allocation(piece, len(loF)) if len(loF) <= BL.allocation_for(piece)["delivery_tris"] else {"refused": "delivered %d exceeds the allocation %d" % (len(loF), BL.allocation_for(piece)["delivery_tris"])},
               "triangles": int(len(loF)), "correspondence": corr, "rim_census": cen0, "fit": fit, "elapsed_s": round(time.time() - t0, 1)}
    result = {"dry_run": dry_run, "receipt": receipt, "V2": V2, "loV": loV, "loF": loF, "BV": BV, "BF": BF, "parts": parts, "repro": repro, "fit": fit, "stage_integrity": stage_integrity}
    if dry_run:
        shutil.rmtree(scratch, ignore_errors=True)
        return result
    out.mkdir(parents=True, exist_ok=True)
    for n in need + [prefit, upstream / (piece + ".fitted_source.npz")]:
        shutil.copy2(n, out / n.name)
    if S6.sha256_file(out / prefit.name) != sha:
        raise RuntimeError("the copied prefit differs from the authorized bytes")
    npz = out / (piece + ".npz")
    np.savez(npz, V=V2.astype(np.float32), F=loF.astype(np.int32), UV=np.zeros((len(V2), 2), np.float32))
    receipt["npz_sha256"] = S6.sha256_file(npz)
    (out / (piece + ".derivation.json")).write_text(json.dumps(receipt, indent=1, default=float), encoding="utf-8", newline="\n")
    shutil.rmtree(scratch, ignore_errors=True)
    result["npz"] = str(npz)
    return result


def preflight(**kw):
    """The writer's fit chain (registration, profile, standoff, envelope, port and lobe cut, silhouette passes) run IN MEMORY under the same guards, collecting every stage's refusal instead of stopping at the first.  It takes no writer gate,
    counts nowhere in the repair ledger and returns before the first geometry file would be saved: it is a host diagnostic, never a candidate.  `out` only receives failure JSON."""
    global COLLECT, SNAPS
    COLLECT, SNAPS = [], {}
    try:
        r = run_t(**kw, preflight=True)
        r["snaps"] = SNAPS
        return r
    finally:
        COLLECT, SNAPS = None, None


class _RunOutputs:
    """Identical serialization for production files and full replay memory bytes."""
    def __init__(self, root, dry_run):
        self.root, self.dry_run = Path(root), dry_run
        self.artifacts, self.hashes = {}, {}

    def save(self, name, data):
        self.hashes[name] = hashlib.sha256(data).hexdigest()
        if self.dry_run:
            self.artifacts[name] = data
        else:
            (self.root / name).write_bytes(data)

    def npz(self, name, **arrays):
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        self.save(name, buf.getvalue())

    def image(self, name, image):
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        self.save(name, buf.getvalue())


def run_t(piece, out, glb, budget, body_npz, params=None, lobes=None, hybrid=None, reg=None, ext=None, profile_over=None, env=None, shape_cfg=None, intent=None, preflight=False, dry_run=False):
    """reg: None = the legacy height-anchor registration (candidate D).  reg={'xy': 'legacy'|'uniform'} = LANDMARK registration (tools/phase/s6t_landmarks): the vertical scale puts the generation's crotch on the body's
    crotch (cuff bottom stays on z_bottom); 'legacy' keeps the previous horizontal scale (the profile fit owns the widths), 'uniform' scales x/y like z.  ext: {'row_m': ...} builds the constructed waistband strip up to the
    landmark rim (tools/phase/s6t_waist).  profile_over: extra profile params (z_smooth, th_dilate, clear_m, clear_ramp, ...).
    intent: the receipt block built by tools/phase/intent_plan.receipt_block (2026-10-24).  It is ONLY ECHOED into the receipt (`receipt['intent']`): the writer's zone/placement parameters were derived from the intent record by the caller (s6t_make --intent),
    and the detectors re-derive the plan from the record and compare it with this echo and with the receipt's own hybrid/lobe values.  shape_cfg['ease'] (intent-bound) makes the shape stage continue through the gather corridor.
    dry_run=True executes this entire production path but keeps every output in memory, takes no writer gate and creates no output directory. It refuses partial/preflight mode and returns arrays, serialized artifacts and the receipt."""
    invocation = locals().copy()                                  # exactly the bound function arguments, before any local value or geometry option is changed
    from tools.phase.trousers_full_replay import invocation_fingerprint
    invocation_sha256 = invocation_fingerprint(invocation)
    from tools.phase import writer_gate
    from tools.phase import y4_garments as GAR
    from tools.phase import budget_ledger as BL
    if dry_run and (preflight or any((hybrid or {}).get(k) for k in ("stop_after_source", "stop_after_hv"))):
        raise ValueError("full dry run must be complete; preflight and stop-after modes are refused")
    BL.require_allocation(piece, budget)                          # AC-1: no allocation, no triangles (the decimation target must already be inside the piece's delivery allocation)
    params = {**(params or PROFILE_PARAMS), **(profile_over or {})}
    hybrid_info = None
    if hybrid:                                                   # HYBRID FIT LAW (garment-production 2.2.0): the waist and hips are the body's own offset (the pelvis ring family carries it), the billow keeps the profile's growth-only fit
        params = {**params, "z_pel_lo": hybrid.get("z_pel_lo", 0.70), "z_leg_hi": hybrid.get("z_leg_hi", 0.78),
                  **({"leg_fade": tuple(hybrid["leg_fade"])} if "leg_fade" in hybrid else {}), **({"pel_fade": tuple(hybrid["pel_fade"])} if "pel_fade" in hybrid else {}),
                  "pelvis": {**params.get("pelvis", {}), "refine_iters": hybrid.get("refine_iters", 8),
                             "fit": {"z_k": 0, "th_dilate": 0, "th_smooth": 1, "corr_smooth": 1, **{k: hybrid[k] for k in ("z_full", "z_zero", "off_m", "z_k", "th_dilate", "th_smooth", "corr_smooth", "h0_m", "h1_m", "rg_z_smooth", "rg_th_smooth", "eps") if k in hybrid},
                                     **({"z_zero": hybrid["pel_fit_zero"]} if "pel_fit_zero" in hybrid else {})}}}      # cycle 3: the pelvis hug ramp starts where the intent says (pel_fit_zero), not at the standoff law's z_zero
        hybrid_info = dict(hybrid)
    A = S6.ANCHORS[piece]
    src_sha = S6.sha256_file(glb)
    if not preflight and not dry_run:
        writer_gate.begin("tools/phase/s6t_run.py", region=A["region"], candidate=str(out), derivation={"kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": src_sha},
                          invocation_sha256=invocation_sha256)
    t0 = time.time()
    out = Path(out)
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
    diagnostic_out = None if dry_run else out
    outputs = _RunOutputs(out, dry_run)
    V, F, UV, tex = S6.load_generation(glb)
    bd = np.load(body_npz)
    BV, BF = bd["V"].astype(np.float64), bd["F"]
    parts = body_parts()
    # 1. align: height anchors and centring only (the horizontal proportions are the profile fit's job)
    zmin, zmax = V[:, 2].min(), V[:, 2].max()
    s0 = (A["z_top"] - A["z_bottom"]) / (zmax - zmin)
    s_xy, s_z, lm = s0, s0, None            # receipt note: registration.s0 is the UNIFORM scale actually applied (s_z when xy is uniform), so a reader that rebuilds the alignment from s0 alone (trousers_instruments.aligned_raw_source) gets the same raw source
    if reg:
        from tools.phase import s6t_landmarks as LM
        lm = LM.body_landmarks(BV, parts, A["z_bottom"])
        s_z = (lm["z_top_reg"] - A["z_bottom"]) / (zmax - zmin)
        s_xy = s0 if reg.get("xy", "legacy") == "legacy" else s_z
        params = {**params, "z_hi": max(params.get("z_hi", 1.06), lm["z_rim"] + 0.05)}
    cx, cy = 0.5 * (V[:, 0].min() + V[:, 0].max()), 0.5 * (V[:, 1].min() + V[:, 1].max())
    y0 = S6.body_leg_centre_y(BV)
    pw = None
    if reg and reg.get("piecewise"):                                 # f4: cuff zone and ankle gather at the ORIGINAL scale, the landmark map applied smoothly above (tools/phase/s6t_landmarks.piecewise_registration)
        from tools.phase import s6t_landmarks as LM
        pw = LM.piecewise_registration(A["z_bottom"], A["z_top"], zmax - zmin, lm["z_crotch"] + float(reg.get("crotch_offset_m", 0.0)), lm["z_top_reg"], **{k_: v_ for k_, v_ in reg["piecewise"].items() if k_ in ("z_a", "w1", "w2")} if isinstance(reg["piecewise"], dict) else {})
        Va = LM.apply_piecewise(V, zmin, pw, cx, cy, y0)
        s_z, s_xy = pw["s_ref"], pw["s_ref"]
    else:
        Va = np.stack([(V[:, 0] - cx) * s_xy, (V[:, 1] - cy) * s_xy + y0, (V[:, 2] - zmin) * s_z + A["z_bottom"]], axis=1)
    W, inv, G = weld_map(Va, F)
    # 2. the closing lids of the generation (waist top, cuff holes)
    keep, oinfo = SH.open_generation(W, G, A, None)
    keep0 = keep.copy()
    if hybrid and "leg_fade" in hybrid and "pel_fade" in hybrid:      # cycle 3: the leg families need two legs and the pelvis family one tube; a window that contradicts the garment's own measured fork is refused before any fit
        z_two, z_one = GS.garment_fork(W, G[keep])
        GS.require_windows_fit_fork(hybrid["leg_fade"], hybrid["pel_fade"], z_two, z_one)
        hybrid_info["garment_fork"] = {"z_two_legs_to": z_two, "z_one_tube_from": z_one}
    # 3. fit by profile
    used0 = np.unique(G[keep].reshape(-1))                                      # the profile is read from the OPEN shell only (a closing lid must not read as a surface)
    # Profile and silhouette share garment_support's explicit tail-root exclusion.
    try:
        parts, crotch_z = GS.with_upper_legs(BV, BF, parts)      # the geometric legs the labels call torso, from the body's own topology (garment_support)
        model = PR.build(W[used0], BV, parts, params, BF=BF)
        Ws = W.copy()
        Ws[used0] = PR.apply(W[used0], model)
    except PR.ProfileSupportError as exc:
        failure = {"stage": "profile", "pass": False, "problem": str(exc), "support": exc.support}
        if diagnostic_out is not None:
            (out / "body-support-failure.json").write_text(json.dumps(failure, indent=2, default=lambda a: a.tolist()) + "\n", encoding="utf-8", newline="\n")
        raise
    GUARD.clear()
    z_band_ = lobes["z_band"] if lobes else None
    gf = (lambda Wa: scoped_faces(Wa, G[keep], z_band_)) if (hybrid and hybrid.get("guard_scope") == "RETAINED_SHELL" and z_band_ is not None) else (lambda Wa: G[keep])      # noqa: E731
    if hybrid:
        from tools.phase import s6_hybrid as HY
        bo_ = HY.BodyOffset(BV, BF, smooth_m=float(hybrid.get("normal_smooth_m", 0.0)))
        if hybrid.get("env_floor"):                              # cycle 3: the narrow flatten exemption and the product-resolution collapse budget are available only on the intent route, which declares the corrected laws
            GUARD.update(bo=bo_, off_m=hybrid["off_m"], z_fit=params["pelvis"]["fit"]["z_zero"], knots=[tuple(k) for k in env["knots"]] if env else None)
            tri = W[G[keep]]
            shell_area = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2.0)
            from tools.phase import budget_ledger as BLG
            GUARD.update(collapse_budget_m2=shell_area / BLG.allocation_for(piece)["delivery_tris"], collapse_spent_m2=0.0)
    stage_integrity = [check_deformation(W, Ws, gf(Ws), "profile", diagnostic_out)]
    Vs = Ws[inv]
    if hybrid:                                                   # the radial ring model cannot see where the body is not star-shaped about the waist axis: a local safeguard pushes those vertices out to the offset
        prior = Ws.copy()
        Ws, enf = HY.enforce_standoff(Ws, BV, BF, hybrid["off_m"], hybrid["z_full"], hybrid["z_zero"], bo=bo_, snap=hybrid.get("snap"), eps=hybrid.get("eps", 0.0))
        stage_integrity.append(check_deformation(prior, Ws, gf(Ws), "standoff-snap", diagnostic_out))
        Vs = Ws[inv]
        hybrid_info["enforce"] = enf
        if env:                                                  # f3: the billow envelope (tools/phase/s6t_envelope): one monotone taper from the knee billow to the waist
            from tools.phase import s6t_envelope as EV
            prior = Ws.copy()
            try:
                Ws, env_info = EV.cap_outer_standoff(Ws, bo_, env["knots"], layer_cap=env.get("layer_cap"), faces=G[keep], floor_m=hybrid["off_m"] if hybrid.get("env_floor") else None, field_cell=hybrid.get("env_field_cell_m"))
            except DI.DeformationError as exc:
                if diagnostic_out is not None:
                    (out / "deformation-failure.json").write_text(json.dumps(exc.report, indent=2) + "\n", encoding="utf-8", newline="\n")
                raise
            stage_integrity.append(check_deformation(prior, Ws, gf(Ws), "envelope", diagnostic_out))
            hybrid_info["guard_scope_result"] = {"kind": hybrid.get("guard_scope") or "WHOLE_OPEN_SHELL", "z_band": z_band_, "faces_out_of_scope": int(len(G[keep]) - len(gf(Ws)))}
            hybrid_info["collapse_budget"] = {"basis": "retained shell area / delivery triangle allocation = one product triangle, cumulative across the stages", "budget_m2": GUARD.get("collapse_budget_m2"), "spent_m2_so_far": GUARD.get("collapse_spent_m2")}
            Vs = Ws[inv]
            hybrid_info["envelope"] = env_info
            print("billow envelope:", env_info, flush=True)
        print("hybrid standoff safeguard:", enf, flush=True)
    if hybrid and hybrid.get("pre_port_clearance") and hybrid.get("source_fit_law"):      # cycle 3: cloth that lies INSIDE the body is lifted out BEFORE the port rule runs; the port deletes what is inside the body near the root, and
        prior = Ws.copy()                                                                      # with the cloth still inside it took a 10,950-face T-shaped opening (skin showing across the lower back) for a 33 mm tail
        tp_ = SH.tail_profile(BV, parts["tail"])
        in_root = np.zeros(len(Ws), bool)
        for z_, x_, y_, rad_ in tp_:
            m_ = np.abs(Ws[:, 2] - z_) < 0.006
            in_root |= m_ & (np.hypot(Ws[:, 0] - x_, Ws[:, 1] - y_) < rad_ + float(hybrid["pre_port_root_margin_m"]))
        Ws, left_ = clearance_repair_field(Ws, np.unique(G[keep].reshape(-1)), BV, BF, hybrid["source_fit_law"], exclude=in_root)
        stage_integrity.append(check_deformation(prior, Ws, gf(Ws), "pre-port-clearance", diagnostic_out))
        Vs = Ws[inv]
        hybrid_info["pre_port_clearance_result"] = {"vertices_still_short": left_}
    # 4. tail port on the fitted shell
    tp = SH.tail_profile(BV, parts["tail"])
    C = Ws[G].mean(1)
    d_port = np.full(len(G), np.inf)
    for z, x, y, rad in tp:
        m = np.abs(C[:, 2] - z) < 0.006
        if m.any():
            d_port[m] = np.minimum(d_port[m], np.linalg.norm(C[m, :2] - np.array([x, y]), axis=1) - (rad + 0.003))
    port = d_port < 0
    # the tail root is a bulge of the body that the garment wall cannot clear (the pelvis wall would have to bulge 70 mm): near the root axis, every face that is inside the body or within 6 mm of it joins the port
    R_ROOT, Z_ROOT = 0.10, (0.80, 0.97)
    near = np.zeros(len(G), bool)
    for z, x, y, rad in tp:
        m = (np.abs(C[:, 2] - z) < 0.006) & (np.linalg.norm(C[:, :2] - np.array([x, y]), axis=1) < R_ROOT)
        near |= m
    near &= (C[:, 2] > Z_ROOT[0]) & (C[:, 2] < Z_ROOT[1]) & keep
    ci_ = D.ColumnInside(BV, BF)
    tree_ = cKDTree(D.surface_samples(BV, BF, per_face=4))
    ni = np.flatnonzero(near)
    root = np.zeros(len(G), bool)
    root[ni] = ci_.inside(C[ni]) | (tree_.query(C[ni])[0] * 1000.0 < (2.4 if hybrid else 6.0))      # a hugging wall (3.8 mm) is inside 6 mm everywhere: only the faces on the root bulge (inside, or within 2.4 mm) join the port
    port |= root
    keep &= ~port
    lobe_info = None
    if lobes:                                                    # T6: the sash wrap and the hanging drape come off the trousers; their own B3 generations replace them
        from tools.phase import s6_lobes as LB
        seeds = np.load(lobes["seeds"])["seeds"].astype(np.float64)
        lobe = LB.lobe_faces(C, seeds) & keep
        band = LB.band_faces(Ws, G, lobes["z_band"]) & keep
        keep &= ~band
        lobe &= keep
        prior = Ws.copy()
        Ws, flat = LB.flatten_lobe(Ws, G, lobe & keep, BV, BF, field_smooth_m=float((hybrid or {}).get("lobe_flatten_field_smooth_m", 0.0)))
        stage_integrity.append(check_deformation(prior, Ws, G[keep], "lobe-flatten", diagnostic_out))
        Vs = Ws[inv]
        lobe_info = {"seeds_sha256": S6.sha256_file(lobes["seeds"]), "seed_count": int(len(seeds)), "z_band": lobes["z_band"], "lobe_faces": int(lobe.sum()), "band_faces": int(band.sum()), "flatten": flat}
        print("lobes: band cut %d faces; drape %d faces laid on the wall %s" % (band.sum(), lobe.sum(), flat), flush=True)
    shape_info = None
    if hybrid and hybrid.get("flap_flatten"):                    # after the lobe cut and the port: only the flaps that remain in the RETAINED shell (the band above the cut carries 30-46 mm drape that the cut removes; flattening it first stretched 797 edges 36x)
        prior = Ws.copy()
        _t = BV[parts["tail"]]
        Ws, ff_info = flatten_flaps(Ws, G[keep], bo_, hybrid["flap_flatten"], exclude_xy=_t[_t[:, 2] > _t[:, 2].max() - 0.03].mean(0)[:2])
        stage_integrity.append(check_deformation(prior, Ws, G[keep], "flap-flatten", diagnostic_out))
        Vs = Ws[inv]
        hybrid_info["flap_flatten"] = ff_info
        print("flap flatten:", ff_info, flush=True)
    if shape_cfg and shape_cfg.get("profile"):                    # f4: the billow follows the approved sheet profile (tools/phase/s6t_shape)
        from tools.phase import s6t_shape as SHP
        used_k = np.unique(G[keep].reshape(-1))
        SHP.Z_TOL_RAMP = tuple(shape_cfg.get("tol_ramp", SHP.Z_TOL_RAMP))
        ease = shape_cfg.get("ease")
        if ease:                                                  # intent-bound: a finer grid up to the end of the fade, exact plane sections of the shell and the body (tools/phase/s6t_shape.build_targets)
            zs_ = np.round(np.arange(0.24, float(shape_cfg["z_out"][1]) + 0.0101, float(ease.get("grid_step_m", 0.002))), 4)
            passes = int(ease.get("passes", 1))                    # a steep step in the shell (the hybrid law's ramp) is only corrected to within 2-3 mm by one pass; the second pass measures the residual on the shaped shell and removes it
        else:
            passes = 1
        for _pass in range(passes):
            if ease:
                T_ = SHP.build_targets(zs_, Ws, BV, parts, Va, lm["z_crotch"], lm["z_cuff"], ease=ease, BF=BF, shell_F=G[keep])
            else:
                T_ = SHP.build_targets(np.round(np.arange(0.24, 0.951, 0.01), 3), Ws[used_k], BV, parts, Va, lm["z_crotch"], lm["z_cuff"])
            prior = Ws.copy()
            Ws, shape_info = SHP.shape_to_profile(Ws, T_, y0, z_in=tuple(shape_cfg.get("z_in", (0.235, 0.25))), z_in_depth=tuple(shape_cfg.get("z_in_depth", (0.45, 0.55))), z_out=tuple(shape_cfg.get("z_out", (hybrid["z_zero"], hybrid["z_full"]) if hybrid else (0.80, 0.815))), ease=ease)
            if ease and ease.get("clearance_limit"):
                Ws, n_lim = SHP.limit_to_clearance(prior, Ws, BV, BF, G[keep], ease["clearance_limit"])
                shape_info["clearance_limited_vertices"] = n_lim
            stage_integrity.append(check_deformation(prior, Ws, G[keep], "silhouette-%d" % (_pass + 1), diagnostic_out))
            if ease:
                print("silhouette shaping pass %d/%d: max shift %.1f mm%s" % (_pass + 1, passes, shape_info["max_shift_mm"], (", %d vertices held off the body" % shape_info["clearance_limited_vertices"]) if "clearance_limited_vertices" in shape_info else ""), flush=True)
        Vs = Ws[inv]
        print("silhouette shaping: max shift %.1f mm" % shape_info["max_shift_mm"], flush=True)
    leg_info = None
    if shape_cfg and shape_cfg.get("midline"):                    # f4 / T12: the legs are separated BEFORE the retopology (a web across the gap is made by the decimation otherwise)
        from tools.phase import s6t_shape as SHP
        prior = Ws.copy()
        Ws, keep, leg_info = SHP.separate_legs(Ws, G, keep, BV)
        stage_integrity.append(check_deformation(prior, Ws, G[keep], "leg-separation", diagnostic_out))
        Vs = Ws[inv]
        print("legs separated:", leg_info, flush=True)
    keep = SH.prune_peninsulas(G, keep)
    idx = np.flatnonzero(keep)
    lab = D.components(G[idx], len(Ws))
    cnt = np.bincount(lab)
    keep[idx[cnt[lab] < 500]] = False
    Fh = G[keep]
    Fh, filled = SH.fill_small_holes(Fh, 40)
    print("opened: tail port faces %d; kept %d of %d faces; filled pinholes %s  %.0fs" % (int(port.sum()), len(Fh), len(G), filled, time.time() - t0), flush=True)
    if preflight:                                                # in memory only: nothing above wrote a geometry file; the first one would be the source below.  The return carries everything the receipt needs from the fit chain
        return {"preflight": True, "refusals": list(COLLECT or []), "stage_integrity": stage_integrity, "tail_port_faces": int(port.sum()), "faces_kept": int(keep.sum()), "hybrid_info": hybrid_info, "Ws": Ws, "G": G, "keep": keep, "W": W, "BV": BV, "BF": BF,
                "port": port, "root": root, "band": band if lobes else None, "keep0": keep0, "Fh": Fh, "filled": filled, "inv": inv, "F": F, "oinfo": oinfo, "pw": pw, "s0": s0, "s_xy": s_xy, "s_z": s_z, "lm": lm, "cx": cx, "cy": cy, "zmin": zmin, "y0": y0, "A": A, "reg": reg,
                "lobe_info": lobe_info, "shape_info": shape_info, "leg_info": leg_info, "params": params, "model": model, "src_sha": src_sha}
    ext_info = None
    src_V, src_F, src_UV = Vs, F[keep], UV
    if ext:
        if not (reg and lobes):
            raise RuntimeError("the waist extension needs the landmark registration and the lobe cut (the rim it extends is the band cut)")
        from tools.phase import s6t_waist as WX
        bo_x = HY.BodyOffset(BV, BF) if hybrid else None
        if bo_x is None:
            raise RuntimeError("the waist extension needs the hybrid fit law (its body offset)")
        Cg = Va[F].mean(1)
        uvp, uvinfo = WX.plain_uv(UV, F, Cg, tex, lobes["z_band"] + 0.005, lm["z_top_reg"] - 0.03)
        Fh, hole_fill = WX.fill_high_holes(Ws, Fh)
        Ws, Fh, ext_info, strip = WX.build_strip(Ws, Fh, bo_x, lm["z_rim"], hybrid["off_m"], row_m=ext.get("row_m", 0.008))
        ext_info["hole_fill"] = hole_fill
        ext_info["plain_uv"] = {"uv": [float(uvp[0]), float(uvp[1])], **uvinfo}
        sv = strip["rows"].reshape(-1, 3)
        src_V = np.vstack([Vs, sv])
        src_F = np.vstack([F[keep], (strip["tris"] + len(Vs)).astype(F.dtype)])
        src_UV = np.vstack([UV, np.tile(np.asarray(uvp, np.float32), (len(sv), 1))])
        if ext.get("lattice"):                                   # f4: the strip continues the diamond lattice (own texture patch below the atlas; tools/phase/s6t_waist.lattice_strip)
            ls = WX.lattice_strip(strip, Vs, F[keep], UV, tex)
            src_V = np.vstack([Vs, ls["V"]])
            src_F = np.vstack([F[keep], (ls["F"] + len(Vs)).astype(F.dtype)])
            src_UV = np.vstack([ls["UV_gen"], ls["UV"]])
            tex = ls["tex"]
            ext_info["lattice"] = ls["info"]
            print("lattice strip: period %.4f m cost %.2f  atlas %s" % (ls["info"]["period_m"], ls["info"]["period_cost"], ls["info"]["atlas_px"]), flush=True)
        print("waist extension (PROVISIONAL):", {k: v for k, v in ext_info.items() if k != "plain_uv"}, flush=True)
    outputs.npz(piece + ".source.npz", V=src_V.astype(np.float32), F=src_F.astype(np.int32), UV=src_UV.astype(np.float32))
    outputs.image(piece + "_source_albedo.png", tex)
    if hybrid and hybrid.get("stop_after_source"):               # a tuning aid: the fitted source shell only (no retopology, no receipt)
        return {"stopped": "source"}
    used, inv2 = np.unique(Fh.reshape(-1), return_inverse=True)
    hV, hF = Ws[used], inv2.reshape(-1, 3)
    if hybrid and hybrid.get("crotch_lift"):                    # the dip of the crotch seam is lifted to the T12 join floor before the clearance repair sees it (the lifted cloth near the body's crotch ceiling is then cleared by the same repair)
        from tools.phase import trousers_instruments as TI_
        prior = hV.copy()
        hV, cl_info = crotch_apex_lift(hV, hF, lm["z_crotch"] - TI_.HUG_MM / 1000.0 - TI_.BRIDGE_SLACK_M, hybrid["crotch_lift"])
        stage_integrity.append(check_deformation(prior, hV, hF, "crotch-lift", diagnostic_out))
        hybrid_info["crotch_lift"] = cl_info
        print("crotch lift:", cl_info, flush=True)
    if hybrid and hybrid.get("source_fit"):
        prior = hV.copy()
        hV, sf = source_fit(hV, hF, BV, BF, parts, law=hybrid.get("source_fit_law"))
        stage_integrity.append(check_deformation(prior, hV, hF, "source-fit", diagnostic_out))
        hybrid_info["source_fit"] = sf
        print("source_fit:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in sf.items() if k in ("cuff_rims_moved_max_mm", "moved_max_mm")}, sf["clearance"], "  %.0fs" % (time.time() - t0), flush=True)
    fitted_path = out / (piece + ".fitted_source.npz")
    outputs.npz(piece + ".fitted_source.npz", V=hV.astype(np.float32), F=hF.astype(np.int32))
    if hybrid and hybrid.get("stop_after_hv"):                   # a tuning aid: the fitted source shell the retopology follows (no retopology, no receipt)
        return {"stopped": "fitted_source"}
    # 5. retopologise the OPEN shell (boundary preserved)  [stage function: retopologise()]
    loV, loF, cen0, corr, md_hi, topo = retopologise(hV, hF, budget, BV, BF, parts, t0, refine_limit_mm=float((hybrid or {}).get("refine_limit_mm", 3.6)))
    outputs.npz(piece + ".prefit.npz", V=loV.astype(np.float32), F=loF.astype(np.int32))
    n_notch_split = 0
    if shape_cfg and shape_cfg.get("notch_hold"):
        loV, loF, n_notch_split = refine_notch_edges(loV, loF, parts, BV, md_hi)
        print("tail-notch rim edges split: %d" % n_notch_split, flush=True)
    if hybrid and hybrid.get("shard_relax"):                     # the retopology of the thin flap folds leaves sharp shards (clay at the flap ends); outliers only, capped, within the fidelity pull-back
        loV, sr_info = apply_shard_relax(loV, loF, md_hi, hybrid["shard_relax"])
        hybrid_info["shard_relax"] = sr_info
        print("shard relax: %s" % sr_info, flush=True)
    if hybrid and hybrid.get("rim_smooth"):
        loV, rs_info = apply_waist_rim_smooth(loV, loF, BV, parts, hybrid["rim_smooth"])
        hybrid_info["rim_smooth"] = rs_info
        print("waist rim smooth: %s" % rs_info, flush=True)
    if hybrid and hybrid.get("outline_match"):                   # inside the retopology's own correction: the T9 baseline is the matched shell, the move is capped at 1 mm
        loV, om_info = apply_outline_match(loV, loF, hV, hF, hybrid["outline_match"], BV, parts)
        hybrid_info["outline_match"] = om_info
        print("outline match: %s" % om_info, flush=True)
    outputs.npz(piece + ".prefit.npz", V=loV.astype(np.float32), F=loF.astype(np.int32))
    V2, fit = checked_post(loV, loF, BV, BF, parts, hybrid, lobes, shape_cfg, diagnostic_out)
    stage_integrity.append(check_deformation(loV, V2, loF, "post-fit", diagnostic_out))
    npz = out / (piece + ".npz")
    outputs.npz(piece + ".npz", V=V2.astype(np.float32), F=loF.astype(np.int32), UV=np.zeros((len(V2), 2), np.float32))
    rec = json.loads(S6.BINDING.read_text(encoding="utf-8"))["garments"].get(piece, {}) if S6.BINDING.is_file() else {}
    receipt = {"schema": "af-derivation-receipt/1", "piece": piece, "kind": "SOURCE_SURFACE_RETOPOLOGY", "chronicle": "lord-z seq 47 (derive), seq 55 (final target governs), seq 395 (Beeruz master is not a source), seq 413 (S6-T)",
               "source_path": str(glb).replace("\\", "/"), "source_sha256": src_sha, "source_task": rec.get("meshy_task"), "design_authority_sheet": rec.get("design_authority_sheet"), "sheet_sha256": rec.get("sheet_sha256"),
               "registration": {"piecewise": pw, "s0": float(s_z if s_xy == s_z else s0), "s0_legacy": float(s0), "s_xy": float(s_xy), "s_z": float(s_z), "landmarks": lm, "reg": reg, "waist_extension": ext_info, "profile_over": profile_over, "centre_src": [float(cx), float(cy)], "zmin_src": float(zmin), "y0": y0, "anchors": A, "openings": oinfo, "tail_port_faces": int(port.sum()), "filled_pinholes": filled, "lobes_cut": lobe_info, "hybrid": hybrid_info, "shape": shape_info, "legs_separated": leg_info, "shape_cfg": shape_cfg, "notch_edges_split": n_notch_split},
               "intent": intent, "deformation_integrity": stage_integrity,
               "geometry_sources": {"original_generation": {"path": str(Path(glb).resolve()), "sha256": src_sha, "role": "ORIGINAL_GENERATION"},
                                    "edited_source": {"path": str((out / (piece + ".source.npz")).resolve()), "sha256": outputs.hashes[piece + ".source.npz"], "role": "EDITED_SOURCE"},
                                    "fitted_source": {"path": str(fitted_path.resolve()), "sha256": outputs.hashes[piece + ".fitted_source.npz"], "role": "EDITED_FITTED_SOURCE"},
                                    "prefit": {"path": str((out / (piece + ".prefit.npz")).resolve()), "sha256": outputs.hashes[piece + ".prefit.npz"], "role": "PREFIT"}},
               "profile": {"params": params, "f_range": [float(min(m["f"].min() for m in model["models"].values())), float(max(m["f"].max() for m in model["models"].values()))]},
               "budget_tris": int(budget), "allocation": BL.require_allocation(piece, len(loF)) if len(loF) <= BL.allocation_for(piece)["delivery_tris"] else {"refused": "delivered %d exceeds the allocation %d" % (len(loF), BL.allocation_for(piece)["delivery_tris"])}, "triangles": int(len(loF)), "correspondence": corr, "rim_census": cen0, "fit": fit, "npz_sha256": outputs.hashes[piece + ".npz"], "elapsed_s": round(time.time() - t0, 1)}
    if dry_run:
        return {"dry_run": True, "receipt": receipt, "artifacts": outputs.artifacts, "V2": V2, "loV": loV, "loF": loF, "BV": BV, "BF": BF}
    (out / (piece + ".derivation.json")).write_text(json.dumps(receipt, indent=1, default=float), encoding="utf-8", newline="\n")
    return receipt
