"""Texel density of a UV layout, measured without Blender.

WHY THIS EXISTS. LB-PC1's atlas was judged on four axes inside
`blender_scripts/authoring/lb_retopo/s11_uvexperiment.py` --
utilisation, overlap, mm/texel, density spread -- but those numbers
only lived inside a Blender stage. A pack that buys utilisation by
scaling islands against each other, or a derivative that quietly
stretches UVs, had no host-side instrument. This module is that
instrument.

PURE HOST-SIDE PYTHON. Face UV rings and world areas arrive as dicts;
`bpy` is never imported. The authoring stage extracts; these formulas
judge. No numpy: the unit suite must run on the same bare install as
the rest of `factory.motion`.

THE FOUR AXES, named as s11 reports them:

  utilisation_pct                 sum of UV areas, as % of the unit square
  mm_per_texel_median             from the median face density at texture_px
  density_spread_p95_over_p05     1.0 is perfectly even; larger means
                                  some of the character is sharper
  overlap_pct_of_covered          fraction of covered texels claimed by
                                  more than one face (optional probe;
                                  ask with probe_resolution — triangles
                                  fan from face UVs when not supplied)
  max_faces_per_texel             peak occupancy in the probe raster
  worst_overlaps                  top face-pairs by shared texel count

Density = uv_area / world_area_m2   (UV^2 per m^2)
mm_per_texel = 1000 / (texture_px * sqrt(density))

THE DELIVERED / ADOPTED TABLES are the LB-PC1 measured numbers, kept
beside the formulas so a silent edit of either is a unit failure.
They are REFERENCE, not automatic gates: evaluate() only fires the
limits the caller names.
"""
from __future__ import annotations

import math
from typing import Iterable

SCHEMA = "af-texel-density/1"

PASS = "PASS"
FAIL = "FAIL"

#: A world-space face below this has no meaningful density; dropping it
#: is what keeps a zero-area sliver from becoming an infinite dens.
WORLD_AREA_FLOOR = 1e-12

#: LB-PC1 delivered layout (40deg, 1.8mm margin, no repack). From
#: docs/LB-PC1-PC-RETOPOLOGY.md / s11_uvexperiment.
DELIVERED_REFERENCE = {
    "utilisation_pct": 26.80,
    "overlap_pct_of_covered": 0.0477,
    "mm_per_texel_median": 0.8226,
    "density_spread_p95_over_p05": 1.17,
}

#: LB-PC1 adopted layout (40deg, 1.2mm margin, concave repack). Spread
#: stayed at 1.17; utilisation rose. Overlap did not.
ADOPTED_REFERENCE = {
    "utilisation_pct": 35.19,
    "overlap_pct_of_covered": 0.0423,
    "mm_per_texel_median": 0.7179,
    "density_spread_p95_over_p05": 1.17,
}


# ---------------------------------------------------------------------
# Geometry primitives
# ---------------------------------------------------------------------

def uv_ring_area(uv_ring) -> float:
    """Absolute UV area of a polygon, fan-triangulated from vertex 0.

    Same construction s11.face_measures uses: every corner after the
    first edge becomes a triangle with the ring origin. Absolute so a
    flipped winding cannot cancel a positive neighbour.
    """
    points = list(uv_ring or [])
    if len(points) < 3:
        return 0.0
    area = 0.0
    origin = points[0]
    for corner in range(1, len(points) - 1):
        b = points[corner]
        c = points[corner + 1]
        area += abs(
            (b[0] - origin[0]) * (c[1] - origin[1])
            - (c[0] - origin[0]) * (b[1] - origin[1])
        ) / 2.0
    return float(area)


def face_density(uv_area, world_area_m2):
    """UV^2 per m^2, or None when the face has no usable world area."""
    if uv_area is None or world_area_m2 is None:
        return None
    world = float(world_area_m2)
    if world <= WORLD_AREA_FLOOR:
        return None
    return float(uv_area) / world


def mm_per_texel(density, texture_px):
    """Millimetres per texel at `texture_px`, from a face density.

    Identical to s11: 1000 / (texture_px * sqrt(density)). None when
    density is missing or non-positive -- a zero-density face does not
    have a finite texel size.
    """
    if density is None or float(density) <= 0.0:
        return None
    px = float(texture_px)
    if px <= 0.0:
        raise ValueError("texture_px must be positive")
    return 1000.0 / (px * math.sqrt(float(density)))


def percentile(values, p: float) -> float:
    """Linear-interpolated percentile on a sorted copy.

    p in [0, 100]. A single sample returns itself; an empty list is a
    ValueError because a spread over nothing is not 1.0.
    """
    if not values:
        raise ValueError("percentile of an empty sample")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (float(p) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def _median(values) -> float:
    return percentile(values, 50.0)


# ---------------------------------------------------------------------
# Per-face / aggregate score
# ---------------------------------------------------------------------

def _face_row(face: dict) -> dict:
    uv_area = uv_ring_area(face.get("uv") or [])
    world = float(face.get("world_area_m2") or 0.0)
    dens = face_density(uv_area, world)
    row = {
        "uv_area": uv_area,
        "world_area_m2": world,
        "density": dens,
    }
    if "region" in face and face["region"] is not None:
        row["region"] = face["region"]
    return row


def _aggregate(rows, texture_px: float) -> dict:
    utilisation = sum(r["uv_area"] for r in rows)
    usable = [r for r in rows if r["density"] is not None]
    densities = [r["density"] for r in usable]
    out = {
        "utilisation_pct": round(utilisation * 100.0, 10),
        "face_count": len(rows),
        "usable_face_count": len(usable),
        "mm_per_texel_median": None,
        "density_spread_p95_over_p05": None,
        "density_p05_over_p95": None,
    }
    if not densities:
        return out
    median_dens = _median(densities)
    out["mm_per_texel_median"] = mm_per_texel(median_dens, texture_px)
    p05 = percentile(densities, 5.0)
    p95 = percentile(densities, 95.0)
    out["density_spread_p95_over_p05"] = (
        p95 / max(p05, 1e-18))
    out["density_p05_over_p95"] = (
        p05 / max(p95, 1e-18))
    return out


def _region_scores(rows, texture_px: float) -> dict:
    buckets: dict[str, list] = {}
    for row in rows:
        name = row.get("region")
        if name is None:
            continue
        buckets.setdefault(str(name), []).append(row)
    return {
        name: _aggregate(group, texture_px)
        for name, group in sorted(buckets.items())
    }


# ---------------------------------------------------------------------
# Overlap raster (pure-Python port of s7_uvprobe.rasterise)
# ---------------------------------------------------------------------

#: How many face-pairs s7 lists under worst_overlaps. Host-side we keep
#: the same budget; world centres are Blender-only and stay out.
WORST_OVERLAP_LIMIT = 20


def fan_uv_triangles(face_index, uv_ring):
    """Fan-triangulate a UV ring the way s11.face_measures / s7 do.

    Vertex 0 is the origin; every subsequent edge becomes a triangle.
    Degenerate rings (<3 corners) contribute nothing. Coordinates are
    returned as plain float tuples so the probe never mutates caller
    lists.
    """
    points = [(float(p[0]), float(p[1])) for p in (uv_ring or [])]
    if len(points) < 3:
        return []
    origin = points[0]
    out = []
    for corner in range(1, len(points) - 1):
        out.append((
            int(face_index),
            [origin, points[corner], points[corner + 1]],
        ))
    return out


def triangles_from_faces(faces) -> list:
    """Build the (face_index, tri) stream `rasterise_overlap` consumes.

    Face order IS the index space: the first face is 0. That matches
    how a Blender stage walks polygons and how evaluate() will later
    name a failing pair.
    """
    tris = []
    for index, face in enumerate(faces or []):
        tris.extend(fan_uv_triangles(index, face.get("uv") or []))
    return tris


def _point_in_triangle(px, py, tri) -> bool:
    (ax, ay), (bx, by), (cx, cy) = tri
    area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
    if abs(area) < 1e-12:
        return False
    w0 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / area
    w1 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / area
    w2 = 1.0 - w0 - w1
    return w0 >= 0.0 and w1 >= 0.0 and w2 >= 0.0


def rasterise_overlap(triangles: Iterable, resolution: int) -> dict:
    """Per-texel face count over a `resolution` x `resolution` probe.

    `triangles` is an iterable of `(face_index, [(u,v),(u,v),(u,v)])`.
    Returns covered / overlapped texel counts and the number of face
    pairs that share at least one texel -- the same facts s7 reports,
    without numpy.
    """
    res = int(resolution)
    if res <= 0:
        raise ValueError("probe resolution must be positive")

    counter = [[0 for _ in range(res)] for _ in range(res)]
    owner = [[-1 for _ in range(res)] for _ in range(res)]
    shared: dict[tuple[int, int], int] = {}

    for face_index, uv_tri in triangles:
        scaled = [(float(u) * res, float(v) * res) for u, v in uv_tri]
        us = [p[0] for p in scaled]
        vs = [p[1] for p in scaled]
        lo_x = max(0, int(math.floor(min(us))))
        lo_y = max(0, int(math.floor(min(vs))))
        hi_x = min(res, int(math.ceil(max(us))))
        hi_y = min(res, int(math.ceil(max(vs))))
        if hi_x <= lo_x or hi_y <= lo_y:
            continue
        for y in range(lo_y, hi_y):
            for x in range(lo_x, hi_x):
                if not _point_in_triangle(x + 0.5, y + 0.5, scaled):
                    continue
                prior = owner[y][x]
                if prior >= 0 and prior != int(face_index):
                    key = (min(prior, int(face_index)),
                           max(prior, int(face_index)))
                    shared[key] = shared.get(key, 0) + 1
                counter[y][x] += 1
                owner[y][x] = int(face_index)

    covered = 0
    overlapped = 0
    max_faces = 0
    for y in range(res):
        for x in range(res):
            n = counter[y][x]
            if n > max_faces:
                max_faces = n
            if n > 0:
                covered += 1
            if n > 1:
                overlapped += 1

    worst = sorted(shared.items(), key=lambda kv: (-kv[1], kv[0]))
    worst_overlaps = [
        {
            "faces": [int(a), int(b)],
            "shared_texels": int(texels),
        }
        for (a, b), texels in worst[:WORST_OVERLAP_LIMIT]
    ]

    return {
        "probe_resolution": res,
        "texels_covered": covered,
        "texels_overlapped": overlapped,
        "overlap_pct_of_covered": (
            round(overlapped / max(covered, 1) * 100.0, 10)),
        "overlapping_face_pairs": len(shared),
        "max_faces_per_texel": int(max_faces),
        "worst_overlaps": worst_overlaps,
        "texels_covered_pct": round(covered / float(res * res) * 100.0, 10),
    }


# ---------------------------------------------------------------------
# Public score / evaluate / compare
# ---------------------------------------------------------------------

def score(faces, texture_px, *, probe_resolution=None, triangles=None) -> dict:
    """Score a UV layout the way s11 scores one.

    `faces` -- iterable of dicts with `uv` (ring of [u,v]) and
    `world_area_m2`. Optional `region` groups faces for a per-region
    sub-score without changing the global.

    Overlap is OPTIONAL and opt-in: pass `probe_resolution` to include
    it. Triangles may be supplied explicitly (same shape as
    rasterise_overlap) or derived from each face's UV ring via the
    s11/s7 origin fan. A score that never asked for a probe must not
    invent a 0% overlap.
    """
    px = float(texture_px)
    if px <= 0.0:
        raise ValueError("texture_px must be positive")

    face_list = list(faces or [])
    rows = [_face_row(face) for face in face_list]
    out = {
        "schema": SCHEMA,
        "texture_px": px,
        **_aggregate(rows, px),
    }
    regions = _region_scores(rows, px)
    if regions:
        out["regions"] = regions

    if probe_resolution is not None:
        probe_tris = (
            list(triangles) if triangles is not None
            else triangles_from_faces(face_list))
        if not probe_tris:
            raise ValueError(
                "probe_resolution needs UV triangles; refusing to "
                "invent an empty probe that would read as 0% overlap")
        out.update(rasterise_overlap(probe_tris, probe_resolution))

    return out


def evaluate(scored: dict, *,
             max_density_spread=None,
             max_overlap_pct=None,
             max_mm_per_texel=None,
             min_utilisation_pct=None) -> dict:
    """Apply the limits the caller named. Unnamed limits do not fire.

    A layout with no usable faces fails every density limit that was
    asked for: missing evidence is not a pass.
    """
    failed = []

    def _check(fact, kind, limit, value):
        if value is None:
            failed.append({
                "fact": fact, "kind": kind, "limit": limit,
                "value": None, "why": "unmeasured",
            })
            return
        bad = (
            (kind == "le" and float(value) > float(limit))
            or (kind == "ge" and float(value) < float(limit))
        )
        if bad:
            failed.append({
                "fact": fact, "kind": kind, "limit": limit,
                "value": float(value),
            })

    if max_density_spread is not None:
        _check("density_spread_p95_over_p05", "le", max_density_spread,
               scored.get("density_spread_p95_over_p05"))
    if max_overlap_pct is not None:
        _check("overlap_pct_of_covered", "le", max_overlap_pct,
               scored.get("overlap_pct_of_covered"))
    if max_mm_per_texel is not None:
        _check("mm_per_texel_median", "le", max_mm_per_texel,
               scored.get("mm_per_texel_median"))
    if min_utilisation_pct is not None:
        _check("utilisation_pct", "ge", min_utilisation_pct,
               scored.get("utilisation_pct"))

    return {
        "schema": SCHEMA,
        "verdict": FAIL if failed else PASS,
        "failed": failed,
    }


def compare(master: dict, derivative: dict, *,
            max_spread_growth: float = 1.05) -> dict:
    """Refuse a derivative whose density spread grew past the budget.

    Decimation and retopo may change absolute mm/texel (different
    atlas fill is allowed). What they may not do is make the character
    uneven -- that is the failure s11 refused to reward with a higher
    utilisation number.
    """
    master_spread = master.get("density_spread_p95_over_p05")
    deriv_spread = derivative.get("density_spread_p95_over_p05")
    failed = []
    spread_grew = False

    if master_spread is None or deriv_spread is None:
        failed.append({
            "fact": "density_spread_p95_over_p05",
            "why": "unmeasured on master or derivative",
            "master": master_spread,
            "derivative": deriv_spread,
        })
    else:
        ceiling = float(master_spread) * float(max_spread_growth)
        if float(deriv_spread) > ceiling:
            spread_grew = True
            failed.append({
                "fact": "density_spread_p95_over_p05",
                "kind": "le",
                "limit": ceiling,
                "master": float(master_spread),
                "derivative": float(deriv_spread),
                "max_spread_growth": float(max_spread_growth),
            })

    return {
        "schema": SCHEMA,
        "verdict": FAIL if failed else PASS,
        "spread_grew": spread_grew,
        "failed": failed,
        "master_spread": master_spread,
        "derivative_spread": deriv_spread,
    }
