"""Crotch junction measurements for the trousers: the T12 instrument (`trousers_instruments.crotch_profile` judges `measure()` against the unchanged join floor; Gary adopted the replacement of the slab minimum).

Two different facts that the literal T12 slab minimum conflates:

  centre-plane crossing   a face whose vertices lie on both sides of x = 0 (the lowest one is `first_crossing_z`).  It says cloth reaches the midline; it does not say the two legs are one piece
                          (one leg's own inner wall can straddle x = 0).
  contour connectivity    exact plane sections of the mesh, joined by shared edges: ONE connected contour holding material beyond +-SIDE_M on both sides is a verified connection of the two legs; two contours,
                          one on each side, are two legs.  `join_z` is the lowest section height with a connected contour spanning both sides.

`leg_gap` measures the distance between the two leg contours over a declared region only: from the lowest height both contours exist up to JUNCTION_MARGIN_M below the join (the walls converge at the intended
junction, which must not count as contact), at section heights STEP_M apart.  A web or interpenetration shows as a single contour, or a gap far under the wedge, in the region.  Everything is measured on the mesh given:
a coarse mesh reads the gap up to half an edge length too large (reported as `sample_spacing_mm`)."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SIDE_M = 0.05                     # material this far beyond the midline on both sides marks a contour that holds both legs
MIN_POINTS = 30                   # smaller contours (trim flaps, slivers) are not a leg
STEP_M = 0.005
REFINE_M = 0.0005                 # the join height is resolved to half a millimetre
LEG_GAP_Z_FLOOR_M = 0.30          # the leg-gap region starts here (both leg contours exist from the cuffs up; validated against the source, the replay and the rejected webs from this height)
JUNCTION_MARGIN_M = 0.01          # the gap region stops this far below the join (the join itself is judged by its own height)
WEDGE_CAP_M = 0.010               # far below the join the required gap stops growing at 10 mm (legs that stay 20 mm apart are not in contact)
WEDGE_SLOPE = 0.05                # proposed contact limit: the legs open at least 5 mm per 100 mm below the join.  The source's own inseam wedge opens 0.083-0.096 mm per mm at every measured height (z 0.30-0.78), so the limit is 60 % of the source's tightest ratio.  Required gap at height z: min(WEDGE_SLOPE * (join - z), WEDGE_CAP_M)


WELD_M = 1e-6


def welded(V, F):
    """Merge vertices that coincide (UV-seam and attribute splits) so that contours connect across them; no geometry changes."""
    V = np.asarray(V, float)
    key = np.round(V / WELD_M).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    return V[first], inv[np.asarray(F, np.int64)]


def section(V, F, z):
    """Exact edge/plane intersections: (points P, labels per point) where a label is one connected contour.  V, F must already be welded (`measure` welds)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    above = V[F, 2] > z
    cross = above.any(1) & ~above.all(1)
    Fc, pc = F[cross], above[cross]
    edges, fid = [], []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        m = pc[:, a] != pc[:, b]
        edges.append(np.sort(Fc[m][:, [a, b]], axis=1))
        fid.append(np.flatnonzero(m))
    if not sum(len(e) for e in edges):
        return np.zeros((0, 3)), np.zeros(0, int)
    e, f = np.vstack(edges), np.concatenate(fid)
    ue, ei = np.unique(e, axis=0, return_inverse=True)
    order = np.argsort(f, kind="stable")
    pairs = ei[order].reshape(-1, 2)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(ue), len(ue)))
    _, labels = connected_components(graph, directed=False)
    a, b = V[ue[:, 0]], V[ue[:, 1]]
    P = a + ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None] * (b - a)
    return P, labels


def contours(V, F, z, min_points=MIN_POINTS):
    P, lab = section(V, F, z)
    out = []
    for k in np.unique(lab):
        q = P[lab == k]
        if len(q) >= min_points:
            out.append({"points": q, "xmin": float(q[:, 0].min()), "xmax": float(q[:, 0].max()), "n": int(len(q))})
    return out


def spans_both(c, side_m=SIDE_M):
    return c["xmin"] < -side_m and c["xmax"] > side_m


def first_crossing_z(V, F):
    """Lowest face vertex among the faces that cross x = 0 (centre-plane crossing; NOT proof of a connection)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    t = V[F]
    ids = np.flatnonzero((t[:, :, 0].min(1) < 0) & (t[:, :, 0].max(1) > 0))
    return float(t[ids][:, :, 2].min()) if len(ids) else None


def _spans_below(V, F, z):
    """True when the surface restricted to the faces lying entirely at or below z has ONE connected component holding material beyond +-SIDE_M on both sides."""
    keep = (V[F, 2].max(1) <= z)
    if not keep.any():
        return False
    Fk = F[keep]
    used, inv = np.unique(Fk, return_inverse=True)
    inv = inv.reshape(Fk.shape)
    n = len(used)
    g = coo_matrix((np.ones(2 * len(Fk)), (np.concatenate([inv[:, 0], inv[:, 1]]), np.concatenate([inv[:, 1], inv[:, 2]]))), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    x = V[used, 0]
    lo = np.full(lab.max() + 1, np.inf)
    hi = np.full(lab.max() + 1, -np.inf)
    np.minimum.at(lo, lab, x)
    np.maximum.at(hi, lab, x)
    return bool(((lo < -SIDE_M) & (hi > SIDE_M)).any())


def join_z(V, F, z_lo=0.40, z_hi=1.00, step=STEP_M):
    """Height at which the two legs first become ONE piece: the lowest z at which the garment surface below z (the faces lying entirely at or below it) holds a single connected component with material beyond +-SIDE_M
    on both sides, None when no height up to z_hi does.  Raising z only adds faces, so the test is monotone and is found by bisection (resolved to REFINE_M).  Sub-level connectivity, not a plane section, so a flat web
    that no plane crosses is still a join.  It reads at most one triangle height too high (a face is counted once it is entirely below z).  `step` is kept for the callers' signature."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    if not _spans_below(V, F, z_hi):
        return None
    lo, hi = float(z_lo), float(z_hi)
    if _spans_below(V, F, lo):
        return lo
    while hi - lo > REFINE_M / 2:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if _spans_below(V, F, mid) else (mid, hi)
    return round(float(hi), 4)


def _split_legs(cs):
    left = [c for c in cs if c["xmax"] <= SIDE_M and c["xmin"] < -SIDE_M]
    right = [c for c in cs if c["xmin"] >= -SIDE_M and c["xmax"] > SIDE_M]
    return left, right


def leg_gap(V, F, z_join, z_floor, margin=JUNCTION_MARGIN_M, step=STEP_M, slope=WEDGE_SLOPE):
    """The inseam wedge: at every section height from z_floor up to `margin` below the join the two leg contours must be two contours, one on each side, and their distance must be at least slope * (join - z): the legs
    may converge toward the junction, but never faster than the proposed wedge, and never touch below it.  A web or interpenetration is a single contour or a gap far under the wedge."""
    top = z_join - margin if z_join is not None else None
    if top is None or top < z_floor:
        return {"status": "UNMEASURED", "problem": "no join height or no region below it", "rows": []}
    rows, spacing = [], []
    for z in np.round(np.arange(z_floor, top + 1e-9, step), 4):
        cs = contours(V, F, z)
        if any(spans_both(c) for c in cs):
            rows.append({"z": float(z), "gap_mm": None, "ratio": None, "single_contour": True})
            continue
        L, R = _split_legs(cs)
        if not L or not R:
            rows.append({"z": float(z), "gap_mm": None, "ratio": None, "single_contour": False, "problem": "a leg contour is not on its own side"})
            continue
        pl = np.vstack([c["points"][:, :2] for c in L])
        pr = np.vstack([c["points"][:, :2] for c in R])
        gap = float(cKDTree(pr).query(pl)[0].min())
        rows.append({"z": float(z), "gap_mm": gap * 1000.0, "ratio": gap / max(min(slope * (z_join - z), WEDGE_CAP_M), 1e-9), "single_contour": False})
        spacing.append(float(np.median(cKDTree(pl).query(pl, k=2)[0][:, 1]) * 1000.0))
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
    single = [r["z"] for r in rows if r["single_contour"]]
    unmeasured = [r["z"] for r in rows if r["ratio"] is None and not r["single_contour"]]
    min_ratio = min(ratios) if ratios else None
    ok = bool(min_ratio is not None and min_ratio >= 1.0 and not single and not unmeasured)
    status = "PASS" if ok else ("UNMEASURED" if unmeasured and not single and (min_ratio is None or min_ratio >= 1.0) else "FAIL")
    return {"status": status, "min_gap_over_required": min_ratio, "wedge_slope": slope, "wedge_cap_mm": WEDGE_CAP_M * 1000.0, "min_gap_mm": min([r["gap_mm"] for r in rows if r["gap_mm"] is not None], default=None), "region_z": [float(z_floor), float(top)],
            "single_contour_heights": single, "unmeasured_heights": unmeasured, "sample_spacing_mm": float(np.median(spacing)) if spacing else None, "rows": rows}


def measure(V, F, z_floor=LEG_GAP_Z_FLOOR_M):
    """The proposed checks on one mesh: join height (contour connectivity), the centre-plane crossing, and the leg gap below the junction."""
    V, F = welded(V, F)
    j = join_z(V, F)
    return {"first_centre_plane_crossing_z": first_crossing_z(V, F), "join_z_contour_connectivity": j, "leg_gap": leg_gap(V, F, j, z_floor)}
