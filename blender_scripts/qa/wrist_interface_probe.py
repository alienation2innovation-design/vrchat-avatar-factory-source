"""W1 -- where a replacement hand would actually attach, measured.

READ-ONLY. This opens the current PC master, measures it, and writes
JSON. It saves no .blend, authors no geometry and touches no weights,
so it is a reader and not a blend writer. It still takes the capacity-1
Blender lease in `launch()`, because the lease is what makes "exactly
one process had this master open" a checkable fact rather than a hope.

WHY THIS EXISTS. The factory has never measured Lord Zyvrax's wrist.
What it has is `anatomy.find_limb_joint`, which bins the outstretched
arm along X and takes the largest single-bin fall in the Y-Z bounding
diagonal. That function's own docstring says what it found: "the gold
cuff bulges the diagonal to 0.214 m and the bare wrist immediately
behind the hand reads 0.145 m". It detects a SLEEVE HEM. A costume
boundary is not a bone boundary, and every wrist quantity derived from
it inherits whatever the difference is.

So this probe reports six things per side, LEFT AND RIGHT DERIVED
INDEPENDENTLY AND NEVER MIRRORED:

  1. the historical cutoff, re-run on today's subject;
  2. the cuff, located by MATERIAL rather than by silhouette, and
     reported as a BAND because a hem is not a plane;
  3. the real forearm girth minimum, from cross-section PERIMETER and
     AREA -- a bounding-box diagonal is not a girth;
  4. the interface ring: the loop a hand would attach to;
  5. the bounds outside which a hand rebuild may not write, in the
     three classes `region_contract.verify_freeze` already consumes;
  6. the distance between 1/2 and 3, in mm. That number is the point.

FOUR TRAPS INHERITED FROM `hand_master_probe.py`, AND ONE OF ITS OWN.

* TOPOLOGY BEFORE WELDING IS THE FILE FORMAT, NOT THE MODEL. The hand
  probe read 216 shells and 59,488 boundary edges off a hand with no
  holes; they were UV islands. A plane cut through a seam-split mesh
  breaks its contour into arcs at every seam, so the cross sections
  here are taken on a welded copy.
* A CONTOUR COUNT IS NOT A DIGIT COUNT. Size is carried alongside every
  component and no component is discarded by a constant.
* ONE UNION-FIND. Components come from
  `lb_retopo.anatomy.cross_section_components`; this module adds
  ORDERING on top of that grouping and does not re-implement it. A
  second copy of that arithmetic is how two instruments start
  disagreeing about the same mesh.
* NO SUBSTITUTION AND NO MIRROR. A side that cannot be measured FAILS.
  The 49.34 mm substituted thumb is the failure this factory is still
  paying for.
* THE SHAPE THAT SHIPS IS THE BASIS, NOT THE BASE MESH. Measured
  2026-09-03 on this exact subject: 3,059 of 28,353 vertices have a
  `mesh.vertices[].co` that differs from the `Basis` shape-key block,
  worst 13.388 mm. With 62 relative keys all at value 0 the shape that
  deforms, renders and exports is the Basis. This probe therefore
  measures the BASIS and reports the base mesh as a CONTROL, so the two
  can never be quoted as one measurement.

WHAT THIS PROBE IS NOT. The interface ring it reports is a
MEASUREMENT, not an approval. No hand exists to attach to it.

Usage:
    python blender_scripts/qa/wrist_interface_probe.py --launch \\
        --subject <blend> --out <json>

    blender --background --factory-startup \\
        --python blender_scripts/qa/wrist_interface_probe.py -- \\
        --subject <blend> --out <json>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "blender_scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "blender_scripts"))

from authoring.lb_retopo.anatomy import (        # noqa: E402
    cross_section_components,
    find_limb_joint,
)
from authoring.lb_retopo.common import (         # noqa: E402
    MAT_CLASS_ID,
    REGIONS,
)

SCHEMA = "af-wrist-interface/1"

#: Anything the costume is made of. `lb_matclass` already stores these
#: per vertex on the subject, so the cuff does not have to be
#: re-derived from pixels.
COSTUME_CLASSES = (
    MAT_CLASS_ID["cloth_green"],
    MAT_CLASS_ID["cloth_dark"],
    MAT_CLASS_ID["gold"],
)
SKIN_CLASS = MAT_CLASS_ID["skin"]

#: Hysteresis for the cuff band. Chosen, stated, and NOT a gate: the
#: band is reported with its whole profile so a reader can move these
#: and see what happens. `HIGH` is "still mostly costume", `LOW` is
#: "effectively bare".
CUFF_COSTUME_HIGH = 0.50
CUFF_COSTUME_LOW = 0.05

#: A station is eligible to be the interface ring only if the plane cut
#: ONE closed contour there (so it is not slicing the thumb as well as
#: the palm) and that contour is essentially bare skin.
RING_MIN_SKIN_FRACTION = 0.90

#: How much of the forearm, proximal of the ring, a hand rebuild may
#: blend into. Stated here rather than buried: it is the BUFFER width
#: `region_contract` grades its allowance across.
INTERFACE_BUFFER_MM = 10.0

#: Two boundaries are "close" below this. It decides nothing -- the
#: distance itself is the deliverable -- but a word is easier to read
#: than a float, and the float is always reported beside it.
AGREEMENT_TOLERANCE_MM = 5.0

MUTABLE = "ZYVRAX_LIMB_MUTABLE_REGION"
BUFFER = "ZYVRAX_LIMB_TRANSITION_BUFFER"
IMMUTABLE = "ZYVRAX_IMMUTABLE_REGION"


# =====================================================================
# pure geometry -- no bpy, importable and testable off-Blender
# =====================================================================


def weld_indices(points, epsilon):
    """Merge coincident vertices by position, KEEPING THE INDEX MAP.

    `hand_master_probe.weld` uses `bmesh.ops.remove_doubles` and returns
    only how many vertices went away. That is enough to answer "was the
    mesh split", and it is not enough here: every downstream answer in
    this lane -- which vertices are in the interface ring, which region
    label they carry, which material class -- has to be expressed in
    ORIGINAL mesh indices, because that is the only numbering a later
    authoring lane can act on. A weld that loses the map turns a ring of
    vertex identities into a ring of anonymous points.

    So this welds in numpy and returns `inverse`, the original -> welded
    map. Each welded group's representative position is the FIRST
    original vertex in mesh order, which is deterministic.

    THE QUANTISATION IS HONEST ABOUT ITS EDGE. Points are snapped to an
    `epsilon` grid, so two points 0.9*epsilon apart can still land in
    different cells. That is why `probe` runs
    `bmesh.ops.remove_doubles` at the same epsilon as a CORROBORATING
    instrument and reports both counts: a disagreement then lands in the
    record instead of in a silently different surface.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must be (n, 3)")
    if not (epsilon > 0.0):
        raise ValueError("epsilon must be positive")
    keys = np.round(pts / float(epsilon)).astype(np.int64)
    _unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel().astype(np.int64)
    groups = int(inverse.max()) + 1 if len(inverse) else 0
    first = np.full(groups, -1, dtype=np.int64)
    if len(inverse):
        # Reverse order so the LOWEST original index wins each group.
        first[inverse[::-1]] = np.arange(len(inverse) - 1, -1, -1)
    return inverse, pts[first], first, int(len(pts) - groups)


def weld_triangles(triangles, inverse):
    """Remap triangles onto welded indices, dropping ones that
    collapsed. Returns (triangles, dropped)."""
    tris = np.asarray(triangles, dtype=np.int64)
    if not len(tris):
        return tris.reshape(0, 3), 0
    remapped = np.asarray(inverse, dtype=np.int64)[tris]
    degenerate = ((remapped[:, 0] == remapped[:, 1])
                  | (remapped[:, 1] == remapped[:, 2])
                  | (remapped[:, 2] == remapped[:, 0]))
    return remapped[~degenerate], int(degenerate.sum())


def station_of(points, origin, direction):
    """Signed distance of each point along `direction` from `origin`.

    This is the arm-axis coordinate the whole lane is expressed in. It
    is NOT abs(X): the historical rule used abs(X), and this probe
    reproduces that separately in its own frame so the two are never
    silently mixed.
    """
    d = np.asarray(direction, dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n <= 0.0:
        raise ValueError("direction must be non-zero")
    return (np.asarray(points, dtype=np.float64)
            - np.asarray(origin, dtype=np.float64)) @ (d / n)


def station_bins(values, lo, hi, bins):
    """Uniform stations over [lo, hi], and each value's bin.

    Returns (edges, centres, index). `index` is -1 for anything outside
    the window: OUTSIDE IS NOT CLAMPED INTO THE END BINS, which is what
    `np.digitize` plus a clip would do and which quietly loads the first
    and last station with the entire rest of the body.
    """
    if int(bins) < 1:
        raise ValueError("bins must be >= 1")
    if not (float(hi) > float(lo)):
        raise ValueError("hi must exceed lo")
    bins = int(bins)
    edges = np.linspace(float(lo), float(hi), bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    vals = np.asarray(values, dtype=np.float64)
    index = np.digitize(vals, edges) - 1
    index = np.where(index == bins, bins - 1, index)      # the hi edge is in
    index = np.where((vals < float(lo)) | (vals > float(hi)), -1, index)
    return edges, centres, index.astype(np.int64)


def order_contour(segments, tol=1e-9):
    """Walk unordered 3-D segments into an ordered polyline.

    Returns (ordered_points, closed). `closed` is True only when every
    node has exactly two neighbours, the walk consumed all of them, and
    it returned to its start. An open arc, a figure-eight and a pair of
    disjoint loops all come back False, and a caller that wants an AREA
    must check it -- a shoelace over an unordered bag of points is a
    number with no meaning, which is the trap this function closes.
    """
    segs = [(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
            for a, b in segments]
    if not segs:
        return np.zeros((0, 3)), False

    def key(p):
        return (round(float(p[0]) / tol), round(float(p[1]) / tol),
                round(float(p[2]) / tol))

    position, adjacency = {}, {}
    for a, b in segs:
        ka, kb = key(a), key(b)
        position.setdefault(ka, a)
        position.setdefault(kb, b)
        if ka == kb:
            continue
        adjacency.setdefault(ka, []).append(kb)
        adjacency.setdefault(kb, []).append(ka)
    if not adjacency:
        return np.zeros((0, 3)), False

    degrees = {k: len(v) for k, v in adjacency.items()}
    ends = sorted(k for k, d in degrees.items() if d == 1)
    start = ends[0] if ends else sorted(adjacency)[0]

    walk, seen = [start], {start}
    current, previous = start, None
    while True:
        nxt = None
        for candidate in adjacency.get(current, ()):
            if candidate == previous:
                continue
            if candidate not in seen:
                nxt = candidate
                break
        if nxt is None:
            break
        walk.append(nxt)
        seen.add(nxt)
        previous, current = current, nxt

    closed = bool(not ends
                  and len(walk) == len(adjacency)
                  and all(d == 2 for d in degrees.values())
                  and walk[0] in adjacency.get(walk[-1], ()))
    return np.array([position[k] for k in walk], dtype=np.float64), closed


def contour_girth(loop_points, plane_normal, closed=True):
    """Perimeter and enclosed area of one ordered contour.

    A GIRTH IS A PERIMETER, NOT A BOUNDING DIAGONAL. The historical
    wrist rule measured the Y-Z bounding box of a bin of vertices, which
    a gold cuff inflates and a flat wrist does not. Perimeter and area
    are both reported because they fail differently: a slot-shaped
    section and a round one of the same area have very different
    perimeters, and the other way about.

    `area_m2` is None on an open contour. It is not estimated.
    """
    pts = np.asarray(loop_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        return {"perimeter_m": 0.0, "area_m2": None,
                "points": int(len(pts)), "closed": bool(closed)}
    ring = np.vstack([pts, pts[:1]]) if closed else pts
    perimeter = float(np.linalg.norm(np.diff(ring, axis=0), axis=1).sum())
    area = None
    if closed and len(pts) >= 3:
        n = np.asarray(plane_normal, dtype=np.float64)
        n = n / np.linalg.norm(n)
        seed = (np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9
                else np.array([0.0, 1.0, 0.0]))
        u = np.cross(n, seed)
        u = u / np.linalg.norm(u)
        v = np.cross(n, u)
        centred = pts - pts.mean(axis=0)
        x, y = centred @ u, centred @ v
        area = float(abs(0.5 * np.sum(x * np.roll(y, -1)
                                      - np.roll(x, -1) * y)))
    return {"perimeter_m": perimeter, "area_m2": area,
            "points": int(len(pts)), "closed": bool(closed)}


def section_at(points, triangles, origin, normal, tol=1e-9):
    """Every contour a plane cuts, ordered, with girth and membership.

    Grouping is `anatomy.cross_section_components` -- the ONE union-find
    in this repository. What is added here is the ordering a perimeter
    and an area need, plus the vertex indices each contour passes
    between, so a ring can be named in mesh identities instead of in
    anonymous points.
    """
    pts = np.asarray(points, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64)
    origin = np.asarray(origin, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)

    groups, crossed = cross_section_components(pts, tris, origin, normal)
    if not groups:
        return []

    signed = (pts - origin) @ normal
    root_of, cut = {}, {}
    for root, keys in groups.items():
        for edge in keys:
            root_of[edge] = root
            a, b = edge
            sa, sb = signed[a], signed[b]
            delta = sb - sa
            t = 0.5 if abs(delta) < 1e-30 else -sa / delta
            cut[edge] = pts[a] + (pts[b] - pts[a]) * t

    positive = signed[tris] > 0.0
    edges_of = ((0, 1), (1, 2), (2, 0))
    segments = {}
    for index in crossed:
        tri = tris[index]
        keys = []
        for i, j in edges_of:
            if positive[index, i] != positive[index, j]:
                a, b = int(tri[i]), int(tri[j])
                keys.append((a, b) if a < b else (b, a))
        if len(keys) != 2:
            continue
        segments.setdefault(root_of[keys[0]], []).append(
            (cut[keys[0]], cut[keys[1]]))

    out = []
    for root, keys in groups.items():
        ordered, closed = order_contour(segments.get(root, ()), tol=tol)
        girth = contour_girth(ordered, normal, closed=closed)
        members = sorted({int(v) for edge in keys for v in edge})
        span = (ordered.max(axis=0) - ordered.min(axis=0)
                if len(ordered) else np.zeros(3))
        out.append({
            "edges": len(keys),
            "perimeter_m": girth["perimeter_m"],
            "area_m2": girth["area_m2"],
            "closed": girth["closed"],
            "points": girth["points"],
            "diagonal_m": float(np.linalg.norm(span)),
            "centroid": ([float(v) for v in ordered.mean(axis=0)]
                         if len(ordered) else None),
            "vertices": members,
        })
    out.sort(key=lambda row: row["perimeter_m"], reverse=True)
    return out


def costume_fraction(matclass, costume=COSTUME_CLASSES):
    """Share of a vertex set that is cloth or gold.

    NaN on an empty set -- NOT 0.0, which would read as "bare skin" at
    every station the plane happened to miss entirely.
    """
    values = np.asarray(matclass)
    if not len(values):
        return float("nan")
    return float(np.isin(values, list(costume)).sum()) / float(len(values))


def cuff_extremes(stations, matclass, belongs, window,
                  hem_station=None, quantiles=(0.90, 0.95, 0.99, 1.0)):
    """The cuff hem WITHOUT binning, as a check on the banded answer.

    `locate_cuff_band` reads a per-station fraction, and at a 1.3 mm
    station width a band holds single-digit vertex counts -- so its
    fractions are quantised into halves and thirds and one vertex moves
    them a lot. This looks at the costume vertices' own station
    distribution instead: no bins and no fraction threshold.

    IT IS RESTRICTED TO THE SEARCH WINDOW, and the first version was
    not. Over the whole limb the costume cloud runs to the shoulder and
    the skin cloud runs to the deltoid, so the "overlap" came out at
    623 mm -- a true statement that the arm has cloth at one end and
    skin at the other, and no statement at all about a hem.

    QUANTILES, NOT EXTREMES, and several of them. `classify_colours`
    maps ANY vertex whose value is below 0.13 to `cloth_dark`, hue
    ignored, so shadowed skin between the digits is labelled costume.
    Those strays sit distal of the real hem and would drag a plain
    maximum out into the fingers. Reporting the quantile ladder makes
    the tail visible instead of letting it set the answer, and
    `strays_distal_of_hem` counts it outright.
    """
    values = np.asarray(stations, dtype=np.float64)
    labels = np.asarray(matclass)
    lo, hi = float(window[0]), float(window[1])
    keep = (np.asarray(belongs, dtype=bool)
            & (values >= lo) & (values <= hi))
    is_costume = keep & np.isin(labels, list(COSTUME_CLASSES))
    is_skin = keep & (labels == SKIN_CLASS)
    costume, skin = values[is_costume], values[is_skin]
    if not len(costume) or not len(skin):
        return {"measured": False,
                "why": (f"inside the window this side has {len(costume)} "
                        f"costume and {len(skin)} skin vertices; a hem "
                        f"needs both")}
    out = {
        "measured": True,
        "window_m": [lo, hi],
        "costume_vertices": int(len(costume)),
        "skin_vertices": int(len(skin)),
        "costume_quantile_station_m": {
            str(q): float(np.quantile(costume, q)) for q in quantiles},
        "skin_quantile_station_m": {
            str(round(1.0 - q, 6)): float(np.quantile(skin, 1.0 - q))
            for q in quantiles},
        "hem_from_quantiles": {
            "band_width_mm_at_quantile": {
                str(q): (float(np.quantile(costume, q))
                         - float(np.quantile(skin, round(1.0 - q, 6))))
                * 1000.0
                for q in quantiles},
            "reading": ("costume q(x) minus skin q(1-x). POSITIVE means "
                        "the two clouds INTERLEAVE over that distance, "
                        "which is what makes a hem a band and not a "
                        "plane; NEGATIVE means they are cleanly "
                        "separated by that much. THE LADDER IS THE "
                        "ANSWER, not any one rung: a single rung at "
                        "q=0.99 is decided by a handful of vertices and "
                        "on this subject those are the mislabelled "
                        "shadow ones."),
        },
    }
    if hem_station is not None:
        distal = int((costume > float(hem_station)).sum())
        out["strays_distal_of_hem"] = {
            "hem_station_m": float(hem_station),
            "costume_labelled_vertices_distal_of_it": distal,
            "share_of_costume": distal / float(len(costume)),
            "most_likely_cause": ("classify_colours sends every vertex "
                                  "with value < 0.13 to cloth_dark "
                                  "regardless of hue, so shadow between "
                                  "the digits is labelled costume"),
        }
    return out


def locate_cuff_band(rows, high=CUFF_COSTUME_HIGH, low=CUFF_COSTUME_LOW):
    """Where costume gives way to skin, going DISTAL. A BAND, not a
    number.

    `rows` are per-station dicts carrying `station_m` and
    `costume_fraction`, ordered proximal -> distal. The band's proximal
    edge is the LAST station still at or above `high`; its distal edge
    is the FIRST station beyond that at or below `low`. Stations with no
    vertices (NaN) are skipped rather than read as bare.

    Returns `measured` False with a reason when no such transition
    exists. A hem that never appears is not a hem at zero.
    """
    usable = [r for r in rows
              if r.get("costume_fraction") is not None
              and not math.isnan(float(r["costume_fraction"]))]
    if not usable:
        return {"measured": False,
                "why": "no station on this side carried any vertex"}
    above = [r for r in usable if float(r["costume_fraction"]) >= high]
    if not above:
        peak = max(float(r["costume_fraction"]) for r in usable)
        return {"measured": False,
                "why": (f"no station reached costume_fraction >= {high}; "
                        f"the maximum in the window was {peak}")}
    proximal = above[-1]
    beyond = [r for r in usable
              if float(r["station_m"]) > float(proximal["station_m"])]
    distal = next((r for r in beyond
                   if float(r["costume_fraction"]) <= low), None)
    if distal is None:
        return {"measured": False,
                "why": (f"costume never fell to <= {low} distal of station "
                        f"{proximal['station_m']}; the arm stays dressed to "
                        f"the end of the search window")}
    return {
        "measured": True,
        "high": high,
        "low": low,
        "band_proximal_station_m": float(proximal["station_m"]),
        "band_distal_station_m": float(distal["station_m"]),
        "band_width_mm": (float(distal["station_m"])
                          - float(proximal["station_m"])) * 1000.0,
        "band_proximal_costume_fraction": float(proximal["costume_fraction"]),
        "band_distal_costume_fraction": float(distal["costume_fraction"]),
    }


def forearm_minimum(rows, *, require_single_contour=True):
    """The girth minimum: least cross-section PERIMETER in the window.

    A station is eligible only if the plane cut a single CLOSED contour
    there, unless `require_single_contour` is off. Two contours means
    the plane is through the thumb as well as the palm, and the smaller
    of those would happily be the "minimum".
    """
    eligible = [r for r in rows
                if r.get("perimeter_m")
                and (not require_single_contour or r.get("contours") == 1)
                and r.get("closed")]
    if not eligible:
        return {"measured": False,
                "why": ("no station in the window cut a single closed "
                        "contour, so no girth minimum exists to report")}
    best = min(eligible, key=lambda r: float(r["perimeter_m"]))
    return {
        "measured": True,
        "station_m": float(best["station_m"]),
        "perimeter_m": float(best["perimeter_m"]),
        "area_m2": best.get("area_m2"),
        "diagonal_m": best.get("diagonal_m"),
        "eligible_stations": len(eligible),
        "rule": ("least cross-section perimeter among stations cutting "
                 "exactly one closed contour"),
    }


def select_ring_station(rows, *, min_skin_fraction=RING_MIN_SKIN_FRACTION,
                        distal_of=None):
    """The interface ring's station.

    THE RULE, stated so it can be argued with: among stations that
    (a) cut exactly ONE closed contour, (b) are at least
    `min_skin_fraction` bare skin, and (c) lie distal of `distal_of`
    when one is given -- take the least perimeter.

    (a) keeps the plane off the thumb. (b) keeps the ring out of the
    cuff, because a ring that lands in gold is a ring through a sleeve.
    (c) lets a caller insist the ring is past the hem even when a
    narrower section exists underneath it.

    Returns `measured` False with a reason rather than falling back. A
    fallback here is exactly how the historical rule ended up on a
    sleeve.
    """
    reasons = []
    pool = list(rows)
    if distal_of is not None:
        pool = [r for r in pool if float(r["station_m"]) >= float(distal_of)]
        if not pool:
            reasons.append(f"no station distal of {distal_of}")
    single = [r for r in pool if r.get("contours") == 1 and r.get("closed")]
    if not single:
        reasons.append("no station cut exactly one closed contour")
    skin = [r for r in single
            if r.get("skin_fraction") is not None
            and float(r["skin_fraction"]) >= float(min_skin_fraction)]
    if not skin:
        reasons.append(f"no single-closed-contour station was >= "
                       f"{min_skin_fraction} skin")
        return {"measured": False, "why": "; ".join(reasons),
                "min_skin_fraction": float(min_skin_fraction)}
    best = min(skin, key=lambda r: float(r["perimeter_m"]))
    return {
        "measured": True,
        "station_m": float(best["station_m"]),
        "perimeter_m": float(best["perimeter_m"]),
        "area_m2": best.get("area_m2"),
        "skin_fraction": float(best["skin_fraction"]),
        "candidates": len(skin),
        "min_skin_fraction": float(min_skin_fraction),
        "rule": ("least perimeter among single-closed-contour stations "
                 "that are >= min_skin_fraction skin and distal of the "
                 "cuff band"),
    }


def compare_boundaries(cuff, minimum, *, label,
                       tolerance_mm=AGREEMENT_TOLERANCE_MM,
                       independent=True, why_not_independent=None):
    """How far apart two boundaries are, and whether that is a finding.

    THE NEGATIVE CASE THIS FUNCTION EXISTS FOR. `find_limb_joint` falls
    back to a plain minimum when it finds no adequate drop. On that path
    the "cuff" IS a minimum by construction, so a zero distance is an
    IDENTITY and not an agreement, and calling it agreement would
    manufacture corroboration out of a fallback. `independent=False`
    therefore yields verdict NOT_INDEPENDENT whatever the distance is --
    and the distance is still reported, so nothing is hidden either.
    """
    if not (cuff and cuff.get("measured")):
        return {"measured": False, "label": label,
                "why": "the cuff boundary was not measured on this side"}
    if not (minimum and minimum.get("measured")):
        return {"measured": False, "label": label,
                "why": "the forearm minimum was not measured on this side"}
    distance_mm = (float(minimum["station_m"])
                   - float(cuff["station_m"])) * 1000.0
    if not independent:
        verdict = "NOT_INDEPENDENT"
    elif abs(distance_mm) <= float(tolerance_mm):
        verdict = "AGREE"
    else:
        verdict = "DISAGREE"
    return {
        "measured": True,
        "label": label,
        "cuff_station_m": float(cuff["station_m"]),
        "minimum_station_m": float(minimum["station_m"]),
        "distance_mm": distance_mm,
        "abs_distance_mm": abs(distance_mm),
        "tolerance_mm": float(tolerance_mm),
        "independent": bool(independent),
        "why_not_independent": why_not_independent,
        "verdict": verdict,
        "sign_means": ("positive: the forearm minimum is DISTAL of the "
                       "cuff boundary"),
    }


def combine_sides(left, right):
    """Both sides on their own evidence, or neither. NEVER a mirror.

    A side whose record says `measured` False stays exactly that: FAIL,
    with its own reason, and no number copied across from its partner.
    """
    sides = {"left": left, "right": right}
    failures = {name: (record or {}).get("why", "no record produced")
                for name, record in sides.items()
                if not (record or {}).get("measured")}
    return {
        "left": left,
        "right": right,
        "mirrored": False,
        "derivation": "each side measured from its own vertices only",
        "status": "FAIL" if failures else "PASS",
        "failed_sides": failures,
    }


def protected_bounds(stations, ring_station, buffer_mm=INTERFACE_BUFFER_MM):
    """Per-vertex write classes for a hand rebuild, in
    `region_contract`'s own three names.

    Distal of the ring is the hand -- MUTABLE. The `buffer_mm` of
    forearm immediately proximal of it is the seam a rebuild has to
    blend into -- BUFFER. Everything else on the character is
    IMMUTABLE. `verify_freeze(before, after, regions, shares)` consumes
    a per-vertex list of exactly these strings.
    """
    values = np.asarray(stations, dtype=np.float64)
    ring = float(ring_station)
    buffer_lo = ring - float(buffer_mm) / 1000.0
    classes = np.full(len(values), IMMUTABLE, dtype=object)
    classes[values >= ring] = MUTABLE
    classes[(values >= buffer_lo) & (values < ring)] = BUFFER
    return classes, {
        "ring_station_m": ring,
        "buffer_proximal_station_m": buffer_lo,
        "buffer_mm": float(buffer_mm),
        "rule": ("station >= ring is MUTABLE; [ring - buffer, ring) is "
                 "BUFFER; everything else is IMMUTABLE"),
        "counts": {
            MUTABLE: int((classes == MUTABLE).sum()),
            BUFFER: int((classes == BUFFER).sum()),
            IMMUTABLE: int((classes == IMMUTABLE).sum()),
        },
    }


def axis_crossing_station(origin, direction, plane_axis, plane_value):
    """Where the arm axis crosses the plane `coord[plane_axis] = value`.

    This is the only honest way to put the historical abs(X) cutoff and
    a station on the measured forearm axis onto one number line.
    Returns None when the axis is parallel to that plane, rather than a
    huge number that still looks like a measurement.
    """
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    if abs(float(d[plane_axis])) < 1e-9:
        return None
    o = np.asarray(origin, dtype=np.float64)
    return float((float(plane_value) - float(o[plane_axis]))
                 / float(d[plane_axis]))


# =====================================================================
# the Blender half
# =====================================================================


def _args(argv=None):
    argv = list(sys.argv if argv is None else argv)
    tail = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    out, i = {}, 0
    while i < len(tail):
        token = tail[i]
        if token.startswith("--"):
            name = token.lstrip("-").replace("-", "_")
            if i + 1 < len(tail) and not tail[i + 1].startswith("--"):
                out[name] = tail[i + 1]
                i += 2
                continue
            out[name] = True
        i += 1
    return out


def sha256_file(path):
    import hashlib                                     # noqa: PLC0415
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mesh_frames(obj):
    """(base mesh, Basis shape key) world positions, and their gap.

    Both, because on this subject they are DIFFERENT SHAPES, and the one
    that ships is the Basis.
    """
    mesh = obj.data
    count = len(mesh.vertices)
    base = np.empty(count * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", base)
    base = base.reshape(count, 3)

    basis = None
    if mesh.shape_keys and "Basis" in mesh.shape_keys.key_blocks:
        block = mesh.shape_keys.key_blocks["Basis"]
        raw = np.empty(count * 3, dtype=np.float64)
        block.data.foreach_get("co", raw)
        basis = raw.reshape(count, 3)

    matrix = np.array(obj.matrix_world, dtype=np.float64)
    ones = np.ones((count, 1))

    def to_world(local):
        return (np.hstack([local, ones]) @ matrix.T)[:, :3]

    base_w = to_world(base)
    basis_w = to_world(basis) if basis is not None else None
    gap = None
    if basis_w is not None:
        delta = np.linalg.norm(basis_w - base_w, axis=1) * 1000.0
        gap = {"differing_vertices": int((delta > 1e-6).sum()),
               "worst_mm": float(delta.max()),
               "worst_vertex": int(np.argmax(delta))}
    return base_w, basis_w, gap


def _triangles(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return tris.reshape(-1, 3)


def _int_attribute(obj, name):
    layer = obj.data.attributes.get(name)
    if layer is None:
        return None
    values = np.empty(len(obj.data.vertices), dtype=np.int32)
    layer.data.foreach_get("value", values)
    return values


def _bmesh_merged(obj, epsilon):
    """`bmesh.ops.remove_doubles` on a COPY, as a second opinion on the
    weld count. The copy is discarded; nothing is rendered or
    UV-measured from it."""
    import bmesh                                       # noqa: PLC0415
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    before = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=epsilon)
    merged = before - len(bm.verts)
    bm.free()
    return int(merged)


def _topology(obj):
    import bmesh                                       # noqa: PLC0415
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    totals = {
        "non_manifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
        "boundary_edges": sum(1 for e in bm.edges if e.is_boundary),
        "loose_verts": sum(1 for v in bm.verts if not v.link_edges),
    }
    bm.free()
    return totals


def _bone_points(armature_obj):
    matrix = np.array(armature_obj.matrix_world, dtype=np.float64)

    def world(v):
        return (matrix @ np.array([v[0], v[1], v[2], 1.0]))[:3]

    return {b.name: {"head": world(b.head_local), "tail": world(b.tail_local)}
            for b in armature_obj.data.bones}


def measure_side(side_name, sign, points, triangles, matclass, region,
                 bones, stations_count=160):
    """One side, from its own vertices. Nothing here reads the other."""
    hand = f"{side_name.capitalize()}Hand"
    lower = f"{side_name.capitalize()}LowerArm"
    if hand not in bones or lower not in bones:
        return {"measured": False,
                "why": (f"the rig has no {lower}/{hand} pair, so no arm "
                        f"axis can be defined on this side")}

    origin = bones[hand]["head"]
    direction = origin - bones[lower]["head"]
    length = float(np.linalg.norm(direction))
    if length <= 0.0:
        return {"measured": False,
                "why": (f"{lower} and {hand} share a head, so the forearm "
                        f"axis is undefined")}
    direction = direction / length
    hand_span = float(np.linalg.norm(
        bones[hand]["tail"] - bones[hand]["head"]))

    values = station_of(points, origin, direction)

    # The search window: the distal 60% of the forearm, carried 40% of a
    # hand-bone length past the wrist, so the palm is visible in the
    # profile and the minimum cannot simply be the window's own edge.
    lo = -0.60 * length
    hi = 0.40 * max(hand_span, 0.02)
    edges, centres, _index = station_bins(values, lo, hi, stations_count)
    half_bin = float(edges[1] - edges[0]) * 0.5

    # Which vertices belong to THIS side. Region labels first, because
    # they are the subject's own labelling; the signed-X fallback would
    # cut the body in half and call half the torso an arm.
    arm_id = [k for k, v in REGIONS.items() if v == f"arm_{side_name}"]
    hand_id = [k for k, v in REGIONS.items() if v == f"hand_{side_name}"]
    if region is not None and arm_id and hand_id:
        belongs = np.isin(region, [arm_id[0], hand_id[0]])
        membership = f"lb_region in (arm_{side_name}, hand_{side_name})"
    else:
        belongs = (points[:, 0] * sign) > 0.0
        membership = "sign of X (the subject carries no lb_region attribute)"

    rows = []
    for station in centres:
        plane = origin + direction * float(station)
        sections = section_at(points, triangles, plane, direction)
        # Only contours on THIS side of the body. A plane perpendicular
        # to the left forearm also slices the right one when the axis is
        # near-horizontal, and the largest contour would then be a torso.
        mine = [s for s in sections
                if s["centroid"] is not None
                and (s["centroid"][0] * sign) > 0.0]
        band = (np.abs(values - float(station)) <= half_bin) & belongs
        band_idx = np.nonzero(band)[0]
        labelled = matclass is not None and len(band_idx) > 0
        row = {
            "station_m": float(station),
            "contours": len(mine),
            "band_vertices": int(len(band_idx)),
            "costume_fraction": (costume_fraction(matclass[band_idx])
                                 if labelled else None),
            "skin_fraction": (float((matclass[band_idx] == SKIN_CLASS).sum())
                              / float(len(band_idx)) if labelled else None),
        }
        if mine:
            biggest = max(mine, key=lambda s: s["perimeter_m"])
            row.update({
                "contour_perimeters_m": [s["perimeter_m"] for s in mine],
                "perimeter_m": biggest["perimeter_m"],
                "area_m2": biggest["area_m2"],
                "diagonal_m": biggest["diagonal_m"],
                "closed": biggest["closed"],
                "contour_vertices": len(biggest["vertices"]),
                "_vertices": biggest["vertices"],
                "_centroid": biggest["centroid"],
            })
        else:
            row.update({"contour_perimeters_m": [],
                        "perimeter_m": None, "area_m2": None,
                        "diagonal_m": None, "closed": False,
                        "contour_vertices": 0,
                        "_vertices": [], "_centroid": None})
        rows.append(row)

    cuff = locate_cuff_band(rows)
    minimum = forearm_minimum(rows)
    ring = select_ring_station(
        rows,
        distal_of=(cuff["band_distal_station_m"] if cuff.get("measured")
                   else None))

    if ring.get("measured"):
        ring_row = min(rows, key=lambda r: abs(float(r["station_m"])
                                               - ring["station_m"]))
        plane_point = origin + direction * ring["station_m"]
        ring.update({
            "vertices": list(ring_row["_vertices"]),
            "vertex_count": len(ring_row["_vertices"]),
            "contour_points": ring_row.get("contour_vertices"),
            "centroid": ring_row["_centroid"],
            "plane_point": [float(v) for v in plane_point],
            "plane_normal": [float(v) for v in direction],
            "world_x_of_plane": float(plane_point[0]),
        })
        if cuff.get("measured"):
            ring["distance_from_cuff_band_distal_mm"] = (
                ring["station_m"] - cuff["band_distal_station_m"]) * 1000.0
            ring["distance_from_cuff_band_proximal_mm"] = (
                ring["station_m"] - cuff["band_proximal_station_m"]) * 1000.0
        if minimum.get("measured"):
            ring["distance_from_forearm_minimum_mm"] = (
                ring["station_m"] - minimum["station_m"]) * 1000.0
            # Say out loud whether the ring rule's extra constraints
            # actually moved the answer. A rule that never binds is a
            # rule nobody has tested, and quoting it as if it had
            # chosen something is how a fallback becomes a finding.
            ring["constraints_bound"] = bool(
                abs(ring["station_m"] - minimum["station_m"]) > 1e-12)

    protected = None
    if ring.get("measured"):
        classes, protected = protected_bounds(values, ring["station_m"])
        protected["world_x_writable_beyond"] = ring["world_x_of_plane"]
        protected["axis_origin"] = [float(v) for v in origin]
        protected["axis_direction"] = [float(v) for v in direction]
        protected["consumed_by"] = (
            "region_contract.verify_freeze(before, after, regions, shares) "
            "takes a per-vertex list of exactly these three strings")
        if region is not None:
            protected["region_labels"] = {
                name: {
                    REGIONS.get(int(r), str(int(r))): int(
                        ((classes == name) & (region == r)).sum())
                    for r in np.unique(region)
                    if int(((classes == name) & (region == r)).sum())
                }
                for name in (MUTABLE, BUFFER, IMMUTABLE)
            }
        protected["writable_world_x_range"] = (
            [float(points[classes == MUTABLE][:, 0].min()),
             float(points[classes == MUTABLE][:, 0].max())]
            if bool((classes == MUTABLE).any()) else None)
        # A half-space along one arm's axis is a crude classifier and
        # it should be made to say where it is crude. Anything it calls
        # writable that the subject's OWN labelling does not call this
        # arm or this hand is NAMED, not summarised: an unexplained
        # count in a freeze scope is how a stray vertex gets a licence.
        if region is not None and arm_id and hand_id:
            foreign = np.nonzero((classes == MUTABLE) & ~np.isin(
                region, [arm_id[0], hand_id[0]]))[0]
            protected["mutable_outliers"] = {
                "count": int(len(foreign)),
                "why_it_matters": ("these vertices are inside the "
                                   "writable half-space but carry "
                                   "another region's lb_region label"),
                "vertices": [
                    {"welded_index": int(v),
                     "lb_region": REGIONS.get(int(region[v]), int(region[v])),
                     "station_m": float(values[v]),
                     "world": [float(c) for c in points[v]]}
                    for v in foreign[:32]],
                "named": int(min(len(foreign), 32)),
            }

    slim = [{k: v for k, v in row.items() if not k.startswith("_")}
            for row in rows]
    multi = [{"station_m": r["station_m"], "contours": r["contours"],
              "contour_perimeters_m": r["contour_perimeters_m"]}
             for r in rows if r["contours"] > 1]
    return {
        "measured": True,
        "membership": membership,
        "axis": {
            "origin_bone": hand,
            "origin": [float(v) for v in origin],
            "direction": [float(v) for v in direction],
            "from_bone": lower,
            "forearm_length_m": length,
            "hand_bone_span_m": hand_span,
            "angle_to_global_x_deg": float(math.degrees(math.acos(
                min(1.0, max(-1.0, abs(float(direction[0]))))))),
        },
        "window": {"lo_m": float(lo), "hi_m": float(hi),
                   "stations": int(stations_count),
                   "station_width_mm": float(edges[1] - edges[0]) * 1000.0},
        "cuff_band": cuff,
        "cuff_extremes": (
            cuff_extremes(
                values, matclass, belongs, (lo, hi),
                hem_station=(cuff["band_distal_station_m"]
                             if cuff.get("measured") else None))
            if matclass is not None
            else {"measured": False,
                  "why": "the subject carries no lb_matclass attribute"}),
        "forearm_minimum": minimum,
        "interface_ring": ring,
        "protected_neighbours": protected,
        "multi_contour_stations": {
            "count": len(multi),
            "why_it_matters": ("more than one closed contour at a station "
                               "means the plane crossed a surface that "
                               "OVERHANGS the arm -- a flared sleeve, or "
                               "the thumb. The largest contour is then the "
                               "sleeve and not the wrist, which is why "
                               "these stations are excluded from the girth "
                               "minimum rather than silently averaged in"),
            "stations": multi,
        },
        "profile": slim,
    }


def probe(subject, out_path):
    import bpy                                         # noqa: PLC0415

    subject = Path(subject)
    report = {
        "schema": SCHEMA,
        "subject": {"path": subject.as_posix(),
                    "sha256": sha256_file(subject)},
        "blender": bpy.app.version_string,
    }
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)

    body = bpy.data.objects.get("Beeruz_Body")
    if body is None:
        raise SystemExit("the subject carries no Beeruz_Body mesh")
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not armatures:
        raise SystemExit("the subject carries no armature")
    bones = _bone_points(armatures[0])

    base_w, basis_w, gap = _mesh_frames(body)
    triangles = _triangles(body)
    matclass = _int_attribute(body, "lb_matclass")
    region = _int_attribute(body, "lb_region")

    report["mesh"] = {
        "object": body.name,
        "vertices": int(len(base_w)),
        "triangles": int(len(triangles)),
        "shape_keys": (len(body.data.shape_keys.key_blocks)
                       if body.data.shape_keys else 0),
        "has_lb_matclass": matclass is not None,
        "has_lb_region": region is not None,
        "topology_before_weld": _topology(body),
        "armature": armatures[0].name,
        "bones": len(bones),
    }
    report["frames"] = {
        "measured_frame": ("Basis shape key" if basis_w is not None
                           else "base mesh (no Basis key present)"),
        "why": ("with 62 relative keys at value 0 the shape that deforms, "
                "renders and exports is the Basis; the base mesh is "
                "reported as a control and the two are never one number"),
        "basis_vs_base_mesh": gap,
    }

    points = basis_w if basis_w is not None else base_w
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    epsilon = extent * 1e-6
    inverse, welded_points, first, merged = weld_indices(points, epsilon)
    welded_tris, dropped = weld_triangles(triangles, inverse)
    report["weld"] = {
        "epsilon_m": epsilon,
        "epsilon_rule": "1e-6 of the mesh's own bounding diagonal",
        "vertices_before": int(len(points)),
        "vertices_after": int(len(welded_points)),
        "merged_numpy": merged,
        "merged_bmesh_control": _bmesh_merged(body, epsilon),
        "triangles_before": int(len(triangles)),
        "triangles_after": int(len(welded_tris)),
        "degenerate_triangles_dropped": dropped,
        "note": ("cross sections are cut on the WELDED copy so a UV seam "
                 "cannot break a contour into arcs; the weld keeps an "
                 "original->welded index map, so every ring is reported "
                 "in ORIGINAL mesh indices"),
    }

    welded_matclass = matclass[first] if matclass is not None else None
    welded_region = region[first] if region is not None else None

    sides = {}
    for side_name, sign in (("left", 1), ("right", -1)):
        record = measure_side(side_name, sign, welded_points, welded_tris,
                              welded_matclass, welded_region, bones)
        if record.get("measured"):
            ring = record["interface_ring"]
            if ring.get("measured"):
                ring["vertices"] = [int(first[v]) for v in ring["vertices"]]
                ring["vertex_index_frame"] = (
                    "ORIGINAL Beeruz_Body vertex indices")
        sides[side_name] = record
    report["sides"] = combine_sides(sides["left"], sides["right"])

    # ---- deliverable 1: the historical rule, re-run and re-read ------
    x_max = float(np.abs(points[:, 0]).max())
    historical = {
        "rule": ("anatomy.find_limb_joint: 40 bins over 55-95% of global "
                 "max abs(X), largest single-bin fall in the Y-Z bounding "
                 "diagonal, plain minimum as the fallback"),
        "global_max_abs_x_m": x_max,
        "search_window_abs_x_m": [x_max * 0.55, x_max * 0.95],
        "recorded_0_2_0_value_abs_x_m": 0.58446,
        "comparability": (
            "the 0.58446 was measured on the 0.2.0 PROXY in the PRE-S5 "
            "frame. S5 translated the figure by "
            "[-0.000138, -0.124279, -0.950897] m, so X moved 0.138 mm and "
            "abs(X) is comparable to within that. The SUBJECT is not: "
            "c13_arm_length scaled the arm by 1.327154 about the shoulder "
            "(shoulder_to_wrist 431.084 -> 572.115 mm) and c16 resculpted "
            "the silhouette. The two numbers describe DIFFERENT ARMS in "
            "nearly the same frame -- do not difference them and call the "
            "result drift."),
        "both_sides_shared_a_bin": (
            "the 0.2.0 record reads 0.58446 on BOTH sides. That is not "
            "evidence of symmetry: find_limb_joint bins over a window "
            "derived from the GLOBAL max abs(X), so both sides get "
            "identical bin centres and an identical bin index returns an "
            "identical number. The two sides' diagonals differ (0.14456 "
            "vs 0.14517) inside the same bin."),
    }
    for side_name, sign in (("left", 1), ("right", -1)):
        joint, info = find_limb_joint(points, sign,
                                      lo_abs=x_max * 0.55,
                                      hi_abs=x_max * 0.95)
        info["joint_x_signed_m"] = (None if joint is None
                                    else float(joint) * sign)
        info["fell_back_to_plain_minimum"] = bool(
            info.get("measured")
            and float(info.get("joint_drop_m", 0.0)) == 0.0)
        historical[side_name] = info
    report["historical_cutoff"] = historical

    # ---- deliverable 6: the disagreement, measured -------------------
    disagreement = {}
    for side_name, sign in (("left", 1), ("right", -1)):
        side = sides[side_name]
        if not side.get("measured"):
            disagreement[side_name] = {"measured": False,
                                       "why": side.get("why")}
            continue
        axis = side["axis"]
        origin = np.asarray(axis["origin"])
        direction = np.asarray(axis["direction"])
        info = historical[side_name]
        entry = {}
        if info.get("measured"):
            crossing = axis_crossing_station(
                origin, direction, 0,
                float(info["joint_x_abs_m"]) * sign)
            fell_back = bool(info["fell_back_to_plain_minimum"])
            entry["historical_joint_x_abs_m"] = float(info["joint_x_abs_m"])
            entry["historical_station_m"] = crossing
            entry["historical_vs_forearm_minimum"] = compare_boundaries(
                {"measured": crossing is not None, "station_m": crossing},
                side["forearm_minimum"],
                label="S0 cuff cut vs measured forearm girth minimum",
                independent=not fell_back,
                why_not_independent=(
                    "find_limb_joint found no adequate drop and fell back "
                    "to a plain minimum, so both quantities are the same "
                    "construction and cannot corroborate each other"
                    if fell_back else None))
        else:
            entry["historical_vs_forearm_minimum"] = {
                "measured": False,
                "why": info.get("why", "find_limb_joint did not measure")}
        entry["material_cuff_vs_forearm_minimum"] = compare_boundaries(
            ({"measured": True,
              "station_m": side["cuff_band"]["band_distal_station_m"]}
             if side["cuff_band"].get("measured") else {"measured": False}),
            side["forearm_minimum"],
            label=("material cuff band (distal edge) vs forearm girth "
                   "minimum"))
        disagreement[side_name] = entry
    report["disagreement"] = disagreement

    report["what_this_is_not"] = (
        "The interface ring reported here is a MEASUREMENT, not an "
        "approval. Nothing in this lane looked at the surface and judged "
        "it good, no visual gate was held, and NO HAND EXISTS TO ATTACH "
        "to this ring -- the generated hand master is REJECTED (chronicle "
        "seq 436) and was not opened by this probe. The ring is where a "
        "replacement would have to meet the forearm if one were built.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # newline="" or git rewrites this file's line endings on the way in
    # and the sha256 recorded beside it stops matching the bytes on
    # disk. `Path.write_text()` emits CRLF on Windows by default.
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8", newline="\n")
    return report


def launch(subject, out_path, blender=None):
    """Run the probe inside the pinned Blender, holding the lease.

    The LAUNCHER holds the capacity-1 lease around the child process.
    This probe saves nothing, so the lease is not protecting a write; it
    is what makes "exactly one process had this master open" a checkable
    fact instead of an assumption.
    """
    import subprocess                                  # noqa: PLC0415
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from factory.supervisor import lease as _lease     # noqa: PLC0415

    if blender is None:
        import tomllib                                 # noqa: PLC0415
        config = tomllib.loads(
            (REPO / "config" / "factory.toml").read_text(encoding="utf-8"))
        section = config.get("blender", {}) or {}
        blender = section.get("exe")
    if not blender or not Path(str(blender)).is_file():
        raise SystemExit(f"pinned Blender not found: {blender!r}")

    command = [str(blender), "-b", "--factory-startup",
               "--python-exit-code", "1", "--python", str(Path(__file__).resolve()),
               "--", "--subject", str(subject), "--out", str(out_path)]
    with _lease.WriterLease(REPO, holder="w1-wrist-interface") as held:
        result = subprocess.run(command, capture_output=True, text=True)
    return result, held


def main():
    args = _args()
    if not args.get("subject") or not args.get("out"):
        raise SystemExit("usage: --subject <blend> --out <json>")
    if args.get("launch"):
        result, _held = launch(args["subject"], args["out"])
        sys.stdout.write(result.stdout[-4000:])
        sys.stderr.write(result.stderr[-4000:])
        raise SystemExit(result.returncode)
    probe(args["subject"], args["out"])
    sys.stdout.write("<<<W1_WRIST_INTERFACE_OK>>>\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
