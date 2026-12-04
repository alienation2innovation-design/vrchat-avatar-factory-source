"""Eyelid closure math (pure numpy; no bpy): move the upper lid margin onto the measured lower margin, keep it on the eye's own shell, fall off geodesically.

WHY THE METRIC IS NOT THE HISTORIC ONE. The probe of 28fc7569 measured the CURRENT closed pose with TWO different questions, and they disagree on purpose:
  * paired 3D gap (upper vertex to the lower arc at the SAME arc-length parameter): 14.55 mm L / 17.80 mm R at Blink, because the two arcs are not parameterised alike;
  * nearest 3D distance from each upper margin vertex to the lower margin polyline (what a viewer sees as a gap): 5.3 mm L / 8.3 mm R max, mean ~2 mm, with the vertices next to one corner
    never moving at all (their delta is exactly 0) -- the 'triangular green gaps'.
The first is a pairing artefact, the second is the seam. This module closes the SECOND: after closure every upper margin vertex lies within `gap` of the lower margin polyline.

THE TARGET. For each interior upper vertex the target is the point of the closed lower polyline NEAREST its current closed position (kept ordered and spaced), pushed `gap`
radially OUTWARD from the eye centre. The lower lid, the corners and the eyeball are not moved; the target sits on the lower lid's own margin, which already clears the
eye sphere (min 2.5 mm L / 3.0 mm R at rest), so the closed lid is on its own shell and never inside the eye. Correction = target - (rest + old delta).
Skin around the margin follows with a GEODESIC falloff over the exterior mesh graph (never through the interior socket faces), from the upper margin only.
"""
from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np


class ClosureRefused(Exception):
    pass


def refuse(why):
    raise ClosureRefused(why)


def arc_params(points):
    pts = np.asarray(points, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0:
        refuse("zero-length arc")
    return np.concatenate([[0.0], np.cumsum(seg)]) / total


def sample_polyline(points, params, t):
    pts = np.asarray(points, dtype=np.float64)
    t = min(max(float(t), 0.0), 1.0)
    k = int(np.searchsorted(params, t, side="right") - 1)
    k = min(max(k, 0), len(pts) - 2)
    span = params[k + 1] - params[k]
    w = 0.0 if span <= 0 else (t - params[k]) / span
    return pts[k] * (1 - w) + pts[k + 1] * w


def nearest_on_polyline(point, poly):
    """Distance from `point` to a polyline (list of 3D points)."""
    p = np.asarray(point, dtype=np.float64)
    poly = np.asarray(poly, dtype=np.float64)
    a, b = poly[:-1], poly[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-18), 0.0, 1.0)
    closest = a + ab * t[:, None]
    d = np.linalg.norm(p - closest, axis=1)
    return float(d.min())


def project_param(point, poly, params):
    """Arc-length parameter in [0,1] of the point of `poly` nearest to `point`."""
    p = np.asarray(point, dtype=np.float64)
    poly = np.asarray(poly, dtype=np.float64)
    a, b = poly[:-1], poly[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-18), 0.0, 1.0)
    d = np.linalg.norm(p - (a + ab * t[:, None]), axis=1)
    k = int(np.argmin(d))
    return float(params[k] + t[k] * (params[k + 1] - params[k]))


def monotone_spaced(params, dmin):
    """Fix the end parameters at 0 and 1, make the interior strictly increasing with spacing >= dmin (left pass then right pass). Refuses if dmin cannot fit."""
    s = [float(x) for x in params]
    n = len(s)
    if dmin * (n - 1) >= 1.0:
        refuse("seam spacing %.4f cannot fit %d vertices on one lid" % (dmin, n))
    s[0], s[-1] = 0.0, 1.0
    for i in range(1, n - 1):
        s[i] = max(s[i], s[i - 1] + dmin)
    for i in range(n - 2, 0, -1):
        s[i] = min(s[i], s[i + 1] - dmin)
    if any(s[i + 1] - s[i] < dmin - 1e-12 for i in range(n - 1)) or s[1] < 0:
        refuse("could not place the margin vertices with the required spacing")
    return s


def seam_metrics(P, upper, lower, centre, radius):
    """What a viewer sees: nearest 3D distance upper-vertex -> lower polyline (and the reverse), plus the paired-by-arclength gap (the OLD probe metric, kept for comparison)."""
    U, L = P[upper], P[lower]
    near = [nearest_on_polyline(u, L) for u in U]
    rev = [nearest_on_polyline(v, U) for v in L]
    pu, pl = arc_params(U), arc_params(L)
    paired = [float(np.linalg.norm(U[i] - sample_polyline(L, pl, pu[i]))) for i in range(len(U))]
    clear = np.linalg.norm(P[np.concatenate([upper, lower])] - centre, axis=1) - radius
    return {"nearest_upper_to_lower": {"max": max(near), "mean": float(np.mean(near)), "per_vertex": near}, "nearest_lower_to_upper_max": max(rev),
            "paired_arclength": {"max": max(paired), "mean": float(np.mean(paired))}, "rim_clearance_min": float(clear.min())}


def geodesic(adj, rest, sources, limit):
    """Multi-source Dijkstra over `adj` {v: [w,...]} with rest-position edge lengths. Returns {v: (distance, source)} for v within `limit`."""
    best = {}
    heap = [(0.0, s, s) for s in sources]
    heapq.heapify(heap)
    while heap:
        d, v, src = heapq.heappop(heap)
        if v in best:
            continue
        best[v] = (d, src)
        for w in adj.get(v, ()):
            if w in best:
                continue
            nd = d + float(np.linalg.norm(rest[v] - rest[w]))
            if nd <= limit:
                heapq.heappush(heap, (nd, w, src))
    return best


def segment_clearance(a, b, centre, radius):
    """Distance from the segment a-b to the eye sphere surface (negative = the segment cuts into the sphere)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ab = b - a
    t = min(max(float(np.dot(centre - a, ab)) / max(float(np.dot(ab, ab)), 1e-18), 0.0), 1.0)
    return float(np.linalg.norm(centre - (a + ab * t))) - radius


def edge_clearance_problems(closed_old, closed_new, changed, adj, centre, radius, floor=0.0005):
    """Every edge touching a changed vertex must clear the eye sphere at least as well as before, and never worse than `floor` unless it already was (no NEW cap/eye intersection).
    Returns (problems, min_old, min_new)."""
    centre = np.asarray(centre, dtype=np.float64)
    problems, mo, mn = [], 1e9, 1e9
    seen = set()
    for a in changed:
        for b in adj.get(a, ()):
            key = (min(a, b), max(a, b))
            if key in seen:
                continue
            seen.add(key)
            co_ = segment_clearance(closed_old[a], closed_old[b], centre, radius)
            cn_ = segment_clearance(closed_new[a], closed_new[b], centre, radius)
            mo, mn = min(mo, co_), min(mn, cn_)
            if cn_ < min(co_, floor) - 1e-9:
                problems.append((key, co_, cn_))
    return problems, mo, mn


def falloff(d, rho):
    s = min(max(d / rho, 0.0), 1.0)
    return 1.0 - s * s * (3.0 - 2.0 * s)


def _solve(rest, old_delta, upper, lower, centre, radius, adj, interior_vertices, *, gap, rho, max_move, min_clear, dmin_frac, lam):
    """Return (new_delta, report) for ONE eye. `upper`/`lower` are vertex-id lists ordered corner A -> corner B with shared corner vertices at both ends.

    Only `old_delta` rows of vertices within the falloff of the upper margin change; everything else is returned bit-identical.
    """
    rest = np.asarray(rest, dtype=np.float64)
    old_delta = np.asarray(old_delta, dtype=np.float64)
    if upper[0] != lower[0] or upper[-1] != lower[-1]:
        refuse("the two arcs do not share their corner vertices (%s/%s vs %s/%s)" % (upper[0], upper[-1], lower[0], lower[-1]))
    closed = rest + old_delta
    centre = np.asarray(centre, dtype=np.float64)
    low_closed = closed[lower]
    pl_closed = arc_params(low_closed)
    # WHERE on the lower margin each upper vertex lands: the point NEAREST its current closed position (what a viewer sees as the gap), kept strictly ordered and
    # evenly enough spaced that vertices which are far from the margin do not bunch. Arc-length pairing is NOT used: on the measured arcs it demands 12+ mm lateral
    # shear because the two arcs are not parameterised alike (that is the 14-18 mm "paired gap" of the old probe metric).
    near = [project_param(closed[v], low_closed, pl_closed) for v in upper]
    uniform = [i / (len(upper) - 1) for i in range(len(upper))]
    ts = monotone_spaced([(1.0 - lam) * n_ + lam * u_ for n_, u_ in zip(near, uniform)], dmin_frac / (len(upper) - 1))
    corr = {}
    for i, v in enumerate(upper[1:-1], start=1):
        t = sample_polyline(low_closed, pl_closed, ts[i])
        out = t - centre
        t = t + gap * out / np.linalg.norm(out)
        corr[v] = t - closed[v]
    big = max(float(np.linalg.norm(c)) for c in corr.values())
    if big > max_move:
        refuse("a margin vertex would move %.2f mm (> %.2f mm limit): the seam target is not near the current closed lid" % (big * 1e3, max_move * 1e3))
    sources = list(corr)
    interior = set(int(v) for v in interior_vertices)
    rim = set(int(v) for v in upper) | set(int(v) for v in lower)
    allowed = {v: [w for w in ws if (w not in interior or w in rim)] for v, ws in adj.items() if (v not in interior or v in rim)}
    # the lower margin and the corners are zero-correction anchors so the skin below the eye cannot be dragged by the upper lid
    anchors = [v for v in lower]
    labelled = geodesic(allowed, rest, sources + anchors, rho)
    new = old_delta.copy()
    changed = {}
    for v, (d, src) in labelled.items():
        if src in corr and v not in interior or (v in corr):
            w = 1.0 if v in corr else falloff(d, rho)
            if w <= 0:
                continue
            new[v] = old_delta[v] + w * corr[src]
            step = float(np.linalg.norm(new[v] - old_delta[v]))
            if step > 0.0:
                changed[v] = step
    after = rest + new
    if not changed:
        refuse("the closure changed nothing: the lid already meets the lower margin")
    moved = np.array(sorted(changed))
    clear = np.linalg.norm(after[moved] - centre, axis=1) - radius
    bad = moved[clear < min_clear]
    if len(bad):
        refuse("%d changed vertices would sit < %.2f mm from the eye sphere (e.g. %d at %.2f mm)" % (len(bad), min_clear * 1e3, bad[0], float(clear[clear < min_clear][0]) * 1e3))
    bad_edges, e_old, e_new = edge_clearance_problems(closed, after, sorted(changed), adj, centre, radius)
    if bad_edges:
        refuse("%d edges would cut into the eye sphere more than before (e.g. %s: %.2f -> %.2f mm)" % (len(bad_edges), bad_edges[0][0], bad_edges[0][1] * 1e3, bad_edges[0][2] * 1e3))
    metrics_after = seam_metrics(after, upper, lower, centre, radius)
    report = {"gap_m": gap, "falloff_m": rho, "margin_vertices_corrected": len(corr), "changed_vertices": len(changed),
              "max_change_m": max(changed.values()), "min_changed_clearance_m": float(clear.min()), "changed_ids": sorted(int(v) for v in changed), "edge_clearance_min_old_m": e_old, "edge_clearance_min_new_m": e_new,
              "targets_on_lower_margin_plus_gap": True, "lambda_uniform": lam, "target_params": [round(t, 5) for t in ts], "target_params_raw_nearest": [round(t, 5) for t in near], "metrics_after": metrics_after}
    return new, report


def close_lid(rest, old_delta, upper, lower, centre, radius, adj, interior_vertices, *, gap=0.0002, rho=0.008, max_move=0.012, min_clear=0.002, dmin_frac=0.3,
              lambdas=(0.0, 0.25, 0.5, 0.75, 1.0)):
    """Solve with several blends of nearest-position vs even spacing of the margin vertices along the lower margin and keep the best.

    Every candidate lands its targets on the lower margin (upper->lower nearest <= gap by construction); what differs is COVERAGE: a pure nearest mapping bunches the vertices
    that start far from the margin and leaves long upper chords that cut across the lower margin (lower->upper distance). The kept candidate minimises
    max(upper->lower, lower->upper), then the largest vertex move. Candidates that violate the move/clearance limits are dropped; if none survives the stage refuses.
    """
    tried, best = [], None
    for lam in lambdas:
        try:
            new, rep = _solve(rest, old_delta, upper, lower, centre, radius, adj, interior_vertices, gap=gap, rho=rho, max_move=max_move, min_clear=min_clear, dmin_frac=dmin_frac, lam=lam)
        except ClosureRefused as exc:
            tried.append({"lambda": lam, "refused": str(exc)})
            continue
        m = rep["metrics_after"]
        score = (max(m["nearest_upper_to_lower"]["max"], m["nearest_lower_to_upper_max"]), rep["max_change_m"])
        tried.append({"lambda": lam, "upper_to_lower_max_m": m["nearest_upper_to_lower"]["max"], "lower_to_upper_max_m": m["nearest_lower_to_upper_max"], "max_change_m": rep["max_change_m"]})
        if best is None or score < best[0]:
            best = (score, new, rep)
    if best is None:
        refuse("no margin-spacing candidate satisfied the move/clearance limits: %s" % tried)
    best[2]["candidates"] = tried
    return best[1], best[2]
