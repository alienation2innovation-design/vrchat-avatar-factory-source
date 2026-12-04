"""Explicit, creator-style REGION RETOPOLOGY core (pure python, no Blender): the numbers and index lists a writer turns into geometry.

Why this exists: a transition between two boundary loops of very different density must be built the way a topology artist builds it, NOT by handing two unequal loops to a bridge operator.  Bridging unequal
loops puts the reduction triangles at the same angular positions row after row (a vertical ZIPPER); recorded as a known failure of this pipeline (contracts/recipes/clean-base-production.json).

The method (every property below is tested):
  1. MATCHED RINGS FIRST.  `count_schedule` turns (n_lo, n_hi) into ring counts where every consecutive pair differs by at most `max_step_ratio` (default 1.10, inside the repair_quality limit 1.15); counts HOLD between
     reductions, so most strips are pure quads.
  2. STAGGERED SITES.  A reduction of d vertices is d isolated sites, evenly spread around the ring; the phase shifts from step to step (golden-ratio offset), and no site is adjacent to another or to the previous step's site.
  3. EXPLICIT STRIPS.  `strip_faces` returns the faces of an annulus between ring A (n_a) and ring B (n_b <= n_a): quads wherever counts agree, exactly (n_a - n_b) triangles at the sites, each merging two neighbouring
     A vertices into one B vertex.  Closed, manifold, no duplicated or degenerate faces.
  4. REPORT.  `step_report` measures count ratio and edge spacing of every ring pair so `repair_quality.repair_topology_problems` can refuse a bad construction BEFORE anything is written.
"""
from __future__ import annotations

import math

import numpy as np

GOLDEN = 0.6180339887498949


def loop_winding_z(points) -> dict:
    """Signed +Z winding evidence for one closed loop.

    ``edge_cross_sum_z`` is the directive's sum of cross products of
    consecutive edge vectors.  Polygon signed area is retained as a stable
    fallback for locally noisy source loops; both must describe the same
    orientation for ordinary planar rims.
    """
    points = np.asarray(points, float)
    if len(points) < 3:
        raise ValueError("a rim loop needs at least three vertices")
    edges = np.roll(points, -1, axis=0) - points
    edge_cross = float(np.cross(edges, np.roll(edges, -1, axis=0))[:, 2].sum())
    area2 = float(np.cross(points, np.roll(points, -1, axis=0))[:, 2].sum())
    signed = edge_cross if abs(edge_cross) > 1e-18 else area2
    if abs(signed) <= 1e-18:
        raise ValueError("loop_direction_undefined")
    return {
        "direction": "CCW" if signed > 0.0 else "CW",
        "sign": 1 if signed > 0.0 else -1,
        "edge_cross_sum_z": edge_cross,
        "polygon_area2_z": area2,
    }


def back_midline_index(points, axis_xy=(0.0, 0.0)) -> int:
    """Nearest sagittal sample on the +Y/back half of a closed rim."""
    points = np.asarray(points, float)
    rel_x = points[:, 0] - float(axis_xy[0])
    rel_y = points[:, 1] - float(axis_xy[1])
    back_floor = 0.5 * float(rel_y.max())
    candidates = np.flatnonzero(rel_y >= back_floor)
    if not len(candidates):
        raise ValueError("loop has no +Y back-midline sample")
    order = np.lexsort((-rel_y[candidates], np.abs(rel_x[candidates])))
    return int(candidates[int(order[0])])




def count_schedule(n_lo: int, n_hi: int, max_step_ratio: float = 1.10, hold: int = 1) -> list:
    """Ring vertex counts from n_lo to n_hi (either direction), each consecutive ratio <= max_step_ratio, with `hold` equal-count rings between changes.
    The list includes both ends; len-1 = number of strips."""
    if n_lo <= 0 or n_hi <= 0:
        raise ValueError("counts must be positive")
    if n_lo == n_hi:
        return [n_lo] * (hold + 1 if hold else 2)
    hi, lo = max(n_lo, n_hi), min(n_lo, n_hi)
    base_steps = max(1, math.ceil(math.log(hi / lo) / math.log(max_step_ratio) - 1e-12))
    for steps in range(base_steps, base_steps + 8):           # rounding can push one step just over the ratio: take the fewest steps that satisfy it
        seq = [float(n_lo)] + [n_lo * (n_hi / n_lo) ** (k / steps) for k in range(1, steps + 1)]
        counts = [int(round(x)) for x in seq]
        counts[0], counts[-1] = n_lo, n_hi
        if all(counts[i - 1] != counts[i] and max(counts[i - 1], counts[i]) / min(counts[i - 1], counts[i]) <= max_step_ratio + 1e-9 for i in range(1, len(counts))):
            break
    else:
        raise ValueError("no ring-count schedule satisfies the step ratio; raise max_step_ratio")
    out = [counts[0]]
    for i in range(1, len(counts)):
        out.extend([out[-1]] * hold)
        out.append(counts[i])
    out.extend([out[-1]] * hold)                                  # the last strip is equal-count quads into the sparse interface loop
    return out


def reduction_sites(n: int, d: int, step_index: int, avoid=(), jitter: int = 2) -> list:
    """Indices i in range(n - 1) of the A edges (i, i+1) that collapse: d isolated sites (>= 3 vertices apart), never across the ring seam.
    Sites stay within +-`jitter` vertices of an EVENLY spaced comb, so the cumulative merge count never drifts from its linear ideal by more than about one vertex (strips stay near-vertical, see `strip_slant`);
    the comb's phase and each site's offset are SEARCHED against `avoid` (angular positions, as fractions of the ring, of every earlier reduction, weighted by recency) so the triangles of different steps do not
    stack into a vertical zipper."""
    if d < 0 or 3 * d > n:
        raise ValueError("a single strip can remove at most n/3 vertices (isolated sites)")
    if d == 0:
        return []
    span = n - 1
    prev = [(w, [f * n for f in fr]) for w, fr in enumerate(reversed(list(avoid)))]

    def pdist(i, pts):
        return min((min(abs(i - p), n - abs(i - p)) for p in pts), default=n)
    best, best_cost = None, None
    for t in range(24):
        phase = ((step_index * GOLDEN) + t / 24.0) % 1.0
        chosen, cost = [], 0.0
        ok = True
        for m in range(d):
            ideal = (m + phase) * span / d
            cand = []
            for off in range(-jitter, jitter + 1):
                i = int(round(ideal)) + off
                if i < 0 or i > span - 1 or (chosen and i - chosen[-1] < 3):
                    continue
                c = sum(1.0 / (1 + w) for w, pts in prev if pdist(i, pts) < 1.5)
                cand.append((c, abs(off), i))
            if not cand:
                ok = False
                break
            c, _, i = min(cand)
            chosen.append(i)
            cost += c
        if ok and (best_cost is None or cost < best_cost - 1e-12):
            best, best_cost = chosen, cost
    if best is None:
        raise ValueError("could not place isolated reduction sites")
    return best


def strip_slant(merged, n_a: int, n_b: int) -> float:
    """largest horizontal offset, in A vertices, between an A vertex and the B vertex it connects to when both rings are laid out uniformly by index (0 for a hold strip)"""
    worst = 0.0
    for j, m in enumerate(merged):
        for i in m:
            worst = max(worst, abs(i / n_a - j / n_b) * n_a)
    return worst


def strip_faces(n_a: int, n_b: int, step_index: int = 0, shift: int = 0, avoid=()) -> tuple:
    """Faces joining ring A (n_a vertices) to ring B (n_b <= n_a), both in the same rotational order.  Returns (faces, merged): faces are tuples of ('a', i) / ('b', j); merged[j] lists the A indices
    B vertex j stands for (1, or 2 at a reduction site).  Equal counts give pure quads; `shift` rotates which B vertex pairs with A vertex 0 (the writer picks it to minimise angular error).
    To go from fewer to more vertices, build the strip from the denser ring (swap the roles)."""
    if n_b > n_a:
        raise ValueError("strip_faces reduces from A to B; swap the rings to increase density")
    d = n_a - n_b
    sites = set(reduction_sites(n_a, d, step_index, avoid))
    b_of_a, merged = [], []
    i = k = 0
    while i < n_a:
        if i in sites:
            b_of_a += [k, k]
            merged.append([i, i + 1])
            i += 2
        else:
            b_of_a.append(k)
            merged.append([i])
            i += 1
        k += 1
    if k != n_b or len(b_of_a) != n_a:
        raise ValueError("internal stitching error")
    faces = []
    for i in range(n_a):
        j = (i + 1) % n_a
        bi, bj = (b_of_a[i] + shift) % n_b, (b_of_a[j] + shift) % n_b
        faces.append((('a', i), ('a', j), ('b', bi)) if b_of_a[i] == b_of_a[j] else (('a', i), ('a', j), ('b', bj), ('b', bi)))
    return faces, merged


def ring_perimeter(P) -> float:
    P = np.asarray(P, float)
    return float(np.linalg.norm(P - np.roll(P, -1, 0), axis=1).sum())


def spacing_mm(P) -> float:
    """mean edge spacing of a closed ring in mm (perimeter / count); a stair-stepped boundary is measured on its smoothed ring, not on its zigzag"""
    P = np.asarray(P, float)
    return ring_perimeter(P) / len(P) * 1000.0


def step_report(rings: list, name: str, survivor_max_mm: float = 0.0) -> dict:
    """{'bands': {'name:k': {...}}} in the schema repair_topology_problems reads: one entry per consecutive ring pair."""
    bands = {}
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        bands[f"{name}:{k}"] = {"boundary_loops": [len(a), len(b)], "edge_lower_mm": spacing_mm(a), "edge_upper_mm": spacing_mm(b), "max_displacement_of_survivors_mm": float(survivor_max_mm)}
    return {"schema": "af-region-retopo/1", "bands": bands}


def validate_strip(faces, n_a: int, n_b: int) -> list:
    """Problems with an annulus strip (empty = a closed manifold annulus whose A and B boundary edges are each used exactly once)."""
    from collections import Counter
    out = []
    edges = Counter()
    seen = set()
    for f in faces:
        if len(set(f)) != len(f):
            out.append(f"degenerate face {f}")
        key = tuple(sorted(f))
        if key in seen:
            out.append(f"duplicate face {f}")
        seen.add(key)
        for x in range(len(f)):
            e = tuple(sorted((f[x], f[(x + 1) % len(f)])))
            edges[e] += 1
    for e, c in edges.items():
        ra, rb = e[0][0], e[1][0]
        if ra == rb:
            if c != 1:
                out.append(f"ring edge {e} used {c} times (must be once)")
        elif c != 2:
            out.append(f"cross edge {e} used {c} times (must be twice)")
    tri = sum(1 for f in faces if len(f) == 3)
    if tri != abs(n_a - n_b) and not (n_a == n_b and tri == 0):
        out.append(f"{tri} triangles for a count change of {abs(n_a - n_b)}")
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# SEAM MEASUREMENTS on the rows the writer ACTUALLY wrote.  A transition can pass every count/spacing/slant check and still be a visible LEDGE where the new surface meets the surviving surface
# (nk3, REJECTED_VISUAL_NECK_LEDGE).  These measure the written seam, never planned rows.
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

ENDPOINT_EPS_MM = 1e-6            # interface vertices are SHARED with the surviving surface: any plan error above numerical epsilon is a substitution bug
# FROZEN 2026-10-14 from measured evidence (tools: seam_measures over mesh.npz pairs).  Reference accepted-technical loft seam rb21->rb22: dihedral p95 18.0 / max 37.2, kink p95 17.7 / max 43.0 (kink = circumference-projected travel direction, see seam_measures).
# REJECTED nk3 (rb23->nk3): dihedral p95 151.7 / max 178.3, kink p95 73.3 / max 178.8 (fold-back at the chin-side seam on inherited folded survivor faces, z 1.49-1.52).  Limits sit above the reference and far below nk3;
# they change only through a declared amendment with independent controls, never to admit a candidate.
SEAM_LIMITS = {"dihedral_p95_deg": 30.0, "dihedral_max_deg": 60.0, "tangent_kink_p95_deg": 35.0, "tangent_kink_max_deg": 75.0}


def endpoint_plan_error_mm(planned, written) -> float:
    """largest distance (mm) between a planned interface row and the row actually written; must be ~0 for both interface loops"""
    p, w = np.asarray(planned, float), np.asarray(written, float)
    if p.shape != w.shape:
        return float("inf")
    return float(np.linalg.norm(p - w, axis=1).max() * 1000.0) if len(p) else 0.0


def project_off_circumference(t, c):
    """remove from tangent rows `t` their component along the boundary circumference direction rows `c`; renormalised"""
    t, c = np.asarray(t, float), np.asarray(c, float)
    c = c / np.maximum(np.linalg.norm(c, axis=1), 1e-12)[:, None]
    out = t - (t * c).sum(1)[:, None] * c
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]


def _face_normal(co, f):
    p = co[list(f)]
    n = np.zeros(3)
    for i in range(len(p)):
        n += np.cross(p[i], p[(i + 1) % len(p)])
    L = np.linalg.norm(n)
    return n / L if L > 1e-18 else n


def seam_measures(co, faces, new_face_mask):
    """Dihedral and tangent-kink angles (degrees) along the seam: edges shared by exactly one NEW face and one surviving face.
    dihedral = angle between the two face normals across a seam edge.
    kink     = at every seam vertex, the angle between the surviving surface's travel direction INTO the seam and the new surface's direction OUT of it, both taken from the faces' non-seam edges
               and with the component along the seam (boundary circumference) removed, so a stair-stepped boundary is not mistaken for a surface kink (0 = straight through)."""
    co = np.asarray(co, float)
    mask = np.asarray(new_face_mask, bool)
    edge_faces = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            e = tuple(sorted((int(f[k]), int(f[(k + 1) % len(f)]))))
            edge_faces.setdefault(e, []).append(fi)
    normals = {}
    dih, seam_edge_set = [], set()
    for e, fl in edge_faces.items():
        if len(fl) != 2 or mask[fl[0]] == mask[fl[1]]:
            continue
        seam_edge_set.add(e)
        fo, fn = (fl[0], fl[1]) if not mask[fl[0]] else (fl[1], fl[0])
        for fi in (fo, fn):
            if fi not in normals:
                normals[fi] = _face_normal(co, faces[fi])
        dih.append(float(np.degrees(np.arccos(np.clip(normals[fo] @ normals[fn], -1, 1)))))
    nbrs = {}                                                            # seam vertex -> {'old': [neighbour ids over non-seam edges of old faces], 'new': [...], 'seam': [...]}
    for e in seam_edge_set:
        for v, w in (e, e[::-1]):
            nbrs.setdefault(v, {"old": set(), "new": set(), "seam": set()})["seam"].add(w)
    for fi, f in enumerate(faces):
        side = "new" if mask[fi] else "old"
        f = [int(x) for x in f]
        for i, v in enumerate(f):
            if v in nbrs:
                for w in (f[i - 1], f[(i + 1) % len(f)]):
                    if tuple(sorted((v, w))) not in seam_edge_set:
                        nbrs[v][side].add(w)
    kink = []
    for v, d in nbrs.items():
        if not d["old"] or not d["new"] or len(d["seam"]) < 2:
            continue
        sv = list(d["seam"])
        circ = co[sv[0]] - co[sv[1]]
        L = np.linalg.norm(circ)
        if L < 1e-12:
            continue
        circ = circ / L
        t_in = -np.mean([co[w] - co[v] for w in d["old"]], axis=0)       # travel direction when arriving at the seam over the surviving surface
        t_out = np.mean([co[w] - co[v] for w in d["new"]], axis=0)
        t_in, t_out = t_in - (t_in @ circ) * circ, t_out - (t_out @ circ) * circ
        n1, n2 = np.linalg.norm(t_in), np.linalg.norm(t_out)
        if n1 > 1e-12 and n2 > 1e-12:
            kink.append(float(np.degrees(np.arccos(np.clip(t_in @ t_out / (n1 * n2), -1, 1)))))

    def pct(x, q):
        return float(np.percentile(x, q)) if len(x) else 0.0
    return {"seam_edges": len(seam_edge_set), "dihedral_p95_deg": pct(dih, 95), "dihedral_max_deg": max(dih, default=0.0), "tangent_kink_p95_deg": pct(kink, 95), "tangent_kink_max_deg": max(kink, default=0.0)}


def seam_problems(report, limits=None) -> list:
    """problems found in a `seam_measures` report (empty = no visible ledge by these instruments); unfrozen limits refuse rather than pass"""
    lim = limits if limits is not None else SEAM_LIMITS
    out = []
    for k, v in lim.items():
        if v is None:
            out.append(f"seam limit {k} is not frozen: the seam cannot be certified")
        elif report.get(k, float("inf")) > v:
            out.append(f"seam {k} {report.get(k):.2f} exceeds {v}")
    return out


def seam_outliers(co, faces, new_face_mask, over_deg: float = 60.0, limit: int = 12) -> list:
    """the seam edges whose dihedral exceeds `over_deg`: midpoint (m), dihedral, vertex ids and sizes of the surviving and new face; worst first"""
    co = np.asarray(co, float)
    mask = np.asarray(new_face_mask, bool)
    ef = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            ef.setdefault(tuple(sorted((int(f[k]), int(f[(k + 1) % len(f)])))), []).append(fi)
    out = []
    for e, fl in ef.items():
        if len(fl) == 2 and mask[fl[0]] != mask[fl[1]]:
            fo, fn = (fl[0], fl[1]) if not mask[fl[0]] else (fl[1], fl[0])
            d = float(np.degrees(np.arccos(np.clip(_face_normal(co, faces[fo]) @ _face_normal(co, faces[fn]), -1, 1))))
            if d > over_deg:
                out.append({"mid_m": co[list(e)].mean(0).round(5).tolist(), "dihedral_deg": round(d, 1), "edge": list(e), "old_face": [int(x) for x in faces[fo]], "new_face": [int(x) for x in faces[fn]]})
    return sorted(out, key=lambda r: -r["dihedral_deg"])[:limit]


# ---- the NEW surface's own quality (Codex d5ce#4: a clean seam says nothing about folds INSIDE the replacement) -------------------------------------------------------------------------------------
# Limits frozen from measured evidence (rb23 / rb23-loft / nkH3, builds/_work/base-v1/cand-c4): ordinary body surface edges (torso and neck base, 18,304 edges): dihedral p95 17.0 / p99 35.0;
# the REJECTED rb23 junction loft: p95 44.5 / p99 128.7 / max 177; the refused nkH3 loft (interior folds at the neck-shoulder bend): p95 13.7 / p99 43.4 / max 166.4.
INTERIOR_LIMITS = {"dihedral_p95_deg": 25.0, "dihedral_p99_deg": 40.0, "dihedral_max_deg": 75.0}


def interior_measures(co, faces, new_face_mask):
    """Dihedral angles (degrees) over edges shared by TWO NEW faces, plus the smallest new-face area (mm^2) and the count of new faces under 0.1 mm^2"""
    co = np.asarray(co, float)
    mask = np.asarray(new_face_mask, bool)
    edge_faces = {}
    for fi, f in enumerate(faces):
        if not mask[fi]:
            continue
        for k in range(len(f)):
            e = tuple(sorted((int(f[k]), int(f[(k + 1) % len(f)]))))
            edge_faces.setdefault(e, []).append(fi)
    normals, areas, dih = {}, [], []
    for fi, f in enumerate(faces):
        if mask[fi]:
            pts = co[[int(x) for x in f]]
            n = np.zeros(3)
            for i in range(len(pts)):
                n += np.cross(pts[i], pts[(i + 1) % len(pts)])
            a = float(np.linalg.norm(n))
            normals[fi] = n / max(a, 1e-18)
            areas.append(a / 2 * 1e6)
    for e, fl in edge_faces.items():
        if len(fl) == 2:
            dih.append(float(np.degrees(np.arccos(np.clip(normals[fl[0]] @ normals[fl[1]], -1, 1)))))

    def pct(x, q):
        return float(np.percentile(x, q)) if len(x) else 0.0
    return {"interior_edges": len(dih), "dihedral_p95_deg": pct(dih, 95), "dihedral_p99_deg": pct(dih, 99), "dihedral_max_deg": max(dih, default=0.0),
            "edges_over_60_deg": int(sum(d > 60 for d in dih)), "min_face_area_mm2": min(areas, default=0.0), "faces_under_0p1_mm2": int(sum(a < 0.1 for a in areas))}


def interior_problems(report, limits=None) -> list:
    lim = limits if limits is not None else INTERIOR_LIMITS
    out = []
    for k, v in lim.items():
        if v is None:
            out.append(f"interior limit {k} is not frozen: the new surface cannot be certified")
        elif report.get(k, float("inf")) > v:
            out.append(f"interior {k} {report.get(k):.2f} exceeds {v}")
    return out


def interior_outliers(co, faces, new_face_mask, over_deg: float = 60.0, limit: int = 12) -> list:
    co = np.asarray(co, float)
    mask = np.asarray(new_face_mask, bool)
    edge_faces = {}
    for fi, f in enumerate(faces):
        if mask[fi]:
            for k in range(len(f)):
                edge_faces.setdefault(tuple(sorted((int(f[k]), int(f[(k + 1) % len(f)])))), []).append(fi)
    out = []
    for e, fl in edge_faces.items():
        if len(fl) == 2:
            n1, n2 = _face_normal(co, faces[fl[0]]), _face_normal(co, faces[fl[1]])
            d = float(np.degrees(np.arccos(np.clip(n1 @ n2, -1, 1))))
            if d > over_deg:
                out.append({"mid_m": [round(float(x), 5) for x in (co[e[0]] + co[e[1]]) / 2], "dihedral_deg": round(d, 1), "edge": list(e)})
    out.sort(key=lambda o: -o["dihedral_deg"])
    return out[:limit]


# ---- the head-side INTERFACE LOOP (Codex d5ce#4): validated before any neck is attempted -----------------------------------------------------------------------------------------------------------
# Frozen from measured evidence (builds/_work/base-v1/cand-c4, loops of the same chin/neck interface):
#   rb23's own junction loop (the defective boundary that produced the seam folds): edge 0.35-34 mm, 29 acute + 29 reflex corners, turning up to 175 deg;
#   the mask-selection staircase (what every refused nk4-nkG build met): turning p95 131 / max 147 deg, survivor-side angle sum 34-325 deg, neighbour edge ratio up to 13;
#   knife-cut loops (ifcJ2_0_0, accepted): turning p95 25.4 / max 58.4 deg, survivor angle sum 151-238 deg, min survivor corner 11.7 deg, neighbour edge ratio p95 2.5 / max 3.5, zero survivor folds or slivers.
# (kind, limit): "max" = the measured value may not exceed it, "min" = it may not fall below it.
INTERFACE_LIMITS = {
    "turn_deg_p95": ("max", 30.0), "turn_deg_max": ("max", 65.0),
    "survivor_angle_sum_min": ("min", 120.0), "survivor_angle_sum_max": ("max", 245.0), "survivor_corner_min_deg": ("min", 8.0),
    "edge_neighbor_ratio_p95": ("max", 3.0), "edge_neighbor_ratio_max": ("max", 5.0), "edge_mm_min": ("min", 0.5),
    "survivor_fold_edges_near": ("max", 0), "survivor_sliver_faces_near": ("max", 0),
    "lower_survivor_fold_edges_near": ("max", 0), "lower_survivor_sliver_faces_near": ("max", 0),
    "self_intersections": ("max", 0), "pre_existing_vertices_moved": ("max", 0), "cut_vertex_surface_deviation_mm_max": ("max", 0.01),
}


def interface_problems(report, limits=None) -> list:
    """problems in an interface-loop report; a limit that is None, or a metric that is missing, refuses rather than passes"""
    lim = limits if limits is not None else INTERFACE_LIMITS
    out = []
    for k, spec in lim.items():
        kind, v = spec
        if v is None:
            out.append(f"interface limit {k} is not frozen: the interface cannot be certified")
        elif k not in report:
            out.append(f"interface metric {k} was not measured")
        elif (kind == "max" and report[k] > v) or (kind == "min" and report[k] < v):
            out.append(f"interface {k} {report[k]} violates {kind} {v}")
    return out


def stall_rule(history, window: int = 3, improve_frac: float = 0.10, segment_tol_m: float = 0.045) -> dict:
    """STALL RULE (Codex d5ce#4): when `window` consecutive variants fail the SAME metric in the SAME localized segment without meaningful improvement, stop sweeping parameters and classify the
    boundary/interface as DEFECTIVE: route it to interface construction instead of generating more variants.
    history: ordered list of {"variant", "metric", "segment": [x, y, z] metres, "value"} for FAILING variants only (lower is better).  Improvement is (first - last) / first over the window."""
    h = list(history)
    if len(h) < window:
        return {"stalled": False, "reason": f"only {len(h)} failing variants recorded"}
    for end in range(len(h), window - 1, -1):
        w = h[end - window:end]
        if len({x["metric"] for x in w}) != 1:
            continue
        seg = [np.asarray(x["segment"], float) for x in w]
        if max(float(np.linalg.norm(s - seg[0])) for s in seg) > segment_tol_m:
            continue
        first, last = float(w[0]["value"]), float(w[-1]["value"])
        gain = (first - last) / first if first else 0.0
        if gain < improve_frac:
            return {"stalled": True, "classification": "DEFECTIVE_INTERFACE", "route": "interface construction (stop the parameter sweep)", "metric": w[0]["metric"],
                    "segment": [round(float(c), 4) for c in seg[0]], "variants": [x["variant"] for x in w], "improvement": round(gain, 4)}
    return {"stalled": False, "reason": "no window of consecutive same-metric same-segment failures without improvement"}
