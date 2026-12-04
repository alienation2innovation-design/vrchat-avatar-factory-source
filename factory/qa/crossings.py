# -*- coding: utf-8 -*-
"""Self-intersections, defined (Gary's ruling, 2026-09-20).

A SELF-INTERSECTION is a deduplicated crossing between two NON-ADJACENT
faces. Everything else a bounding-volume overlap query returns is
something else and is reported under its own name:

  * an ordered duplicate (a, b) / (b, a) is ONE crossing;
  * two faces that share a vertex or an edge are neighbours -- an overlap
    between them is a FOLDED-NEIGHBOUR diagnostic, never a crossing;
  * the raw overlap total is kept as a figure and is never a gate;
  * two meshes of different topology are compared by LOCATION
    ATTRIBUTION -- a candidate crossing within `radius` of a source
    crossing is the source's own -- never by raw-count equality.

This module is the host-side reference. The Blender stages use the same
rules over a BVH (`hybrid_feature.overlap_pairs` for the crossings,
`local_repair.added_pairs` for the attribution); the fixtures in
`tests/unit/qa/test_crossings.py` pin the semantics here so the
definition cannot drift silently.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ATTRIBUTION_RADIUS_M = 0.006


@dataclass
class Crossings:
    raw_overlap_total: int
    folded_neighbour_pairs: int
    crossings: list = field(default_factory=list)      # sorted unique (a, b), a < b, non-adjacent
    centres: dict = field(default_factory=dict)         # face index -> centroid (x, y, z)

    @property
    def unique_nonadjacent(self) -> int:
        return len(self.crossings)


# ---------------------------------------------------------------------
# triangle-triangle intersection (Möller 1997, segment form)
# ---------------------------------------------------------------------
def _plane(tri):
    """Unit normal and offset. Codex found (2026-11-03) that the earlier
    version returned n from a raw (unnormalized) cross product, so its
    magnitude scaled with the SQUARE of the triangle's own edge length --
    at the sub-centimetre scale real mesh regions actually use, dv below
    (a dot product against n) shrinks well past the fixed eps=1e-9, which
    then zeroes out genuine signed distances and misses real crossings.
    Normalizing n makes dv an actual signed DISTANCE in the input's own
    units, so a fixed absolute eps means the same thing at any scale.
    Reproduced in test_triangles_cross_is_scale_invariant (four uniform
    scales of the same genuinely-crossing pair, 1/.1/.01/.001; the
    unnormalized version lost the crossing at .001 and below)."""
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    norm = np.linalg.norm(n)
    if norm > 0.0:
        n = n / norm
    return n, -float(n @ tri[0])


def _interval(tri, d_other, n_other, axis):
    """Parametric interval of `tri` on the intersection line, given the
    signed distances `d_other` of its vertices to the other plane.

    Codex found (2026-11-03) that the odd-vertex-to-index-0 reordering
    below only covers the generic case -- one vertex strictly isolated
    on one side, the other two strictly on the other -- and silently
    mishandled the case where a vertex lies EXACTLY on the other
    triangle's plane (d_other has an exact 0.0, which triangles_cross
    deliberately produces by snapping |d| < eps to 0.0). The old
    reordering logic sorted a zero in with whichever branch the sign
    products happened to fall into, picked the on-plane vertex as the
    "isolated" one, and both its interpolated endpoints collapsed to
    that vertex's own position -- turning a real crossing into a
    degenerate single-point interval depending on vertex order, which
    is exactly why relabelling the same triangle (same winding, same
    normal) changed the crossing verdict. A vertex sitting on the
    plane is one endpoint of the true interval already (no
    interpolation needed); the crossing edge is between the other two
    vertices only when THEY have opposite signs."""
    p = tri @ axis
    d = d_other
    zero = [i for i in range(3) if d[i] == 0.0]
    if len(zero) == 3:
        return None             # fully coplanar; triangles_cross already filters this
    if len(zero) == 2:
        i, j = zero
        return (min(p[i], p[j]), max(p[i], p[j]))
    if len(zero) == 1:
        z = zero[0]
        a, b = [i for i in range(3) if i != z]
        if d[a] * d[b] > 0:
            return (p[z], p[z])  # other two on the same side: touches only at z
        t_ab = p[b] + (p[a] - p[b]) * d[b] / (d[b] - d[a])
        return (min(t_ab, p[z]), max(t_ab, p[z]))
    # no vertex exactly on the plane: bring the odd vertex (alone on one side) to index 0
    if d[0] * d[1] > 0 and d[0] * d[2] > 0:
        return None
    if d[1] * d[2] > 0:
        order = (0, 1, 2)
    elif d[0] * d[2] > 0:
        order = (1, 0, 2)
    else:
        order = (2, 0, 1)
    p0, p1, p2 = p[list(order)]
    d0, d1, d2 = d[list(order)]
    t1 = p1 + (p0 - p1) * d1 / (d1 - d0)
    t2 = p2 + (p0 - p2) * d2 / (d2 - d0)
    return (min(t1, t2), max(t1, t2))


def triangles_cross(t1, t2, eps=1e-9) -> bool:
    """True when two triangles (3x3 arrays) properly intersect."""
    t1 = np.asarray(t1, dtype=np.float64); t2 = np.asarray(t2, dtype=np.float64)
    n2, d2 = _plane(t2)
    dv1 = t1 @ n2 + d2
    dv1[np.abs(dv1) < eps] = 0.0
    if np.all(dv1 > 0) or np.all(dv1 < 0):
        return False
    n1, d1 = _plane(t1)
    dv2 = t2 @ n1 + d1
    dv2[np.abs(dv2) < eps] = 0.0
    if np.all(dv2 > 0) or np.all(dv2 < 0):
        return False
    if np.all(dv1 == 0) or np.all(dv2 == 0):
        return False        # coplanar: touching, not a crossing, for this instrument
    axis = np.cross(n1, n2)
    if np.linalg.norm(axis) < eps:
        return False
    i1 = _interval(t1, dv1, n2, axis)
    i2 = _interval(t2, dv2, n1, axis)
    if i1 is None or i2 is None:
        return False
    return not (i1[1] < i2[0] - eps or i2[1] < i1[0] - eps)


# ---------------------------------------------------------------------
# the instrument
# ---------------------------------------------------------------------
def find_crossings(vertices, faces, candidate_pairs=None) -> Crossings:
    """Deduplicated non-adjacent crossings of a triangle mesh.

    `candidate_pairs` is the raw overlap list from any broad-phase (a BVH,
    or None for the brute-force all-pairs test used by the fixtures). It
    may contain ordered duplicates and adjacent pairs; both are counted
    and set aside, never returned as crossings.
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    n = len(F)
    if candidate_pairs is None:
        candidate_pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
    raw_total = len(candidate_pairs)
    folded, seen, crossings = 0, set(), []
    for a, b in candidate_pairs:
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        adjacent = bool(set(F[a].tolist()) & set(F[b].tolist()))
        if adjacent:
            folded += 1      # any overlap report between neighbours is a fold diagnostic, never a crossing
            continue
        if key in seen:
            continue
        seen.add(key)
        if triangles_cross(V[F[a]], V[F[b]]):
            crossings.append(key)
    crossings.sort()
    centres = {i: tuple(V[F[i]].mean(axis=0)) for p in crossings for i in p}
    return Crossings(raw_overlap_total=raw_total, folded_neighbour_pairs=folded, crossings=crossings, centres=centres)


def attribute_by_location(candidate: Crossings, source: Crossings, radius=ATTRIBUTION_RADIUS_M):
    """Split the candidate's crossings into those the source already
    carries (within `radius` of a source crossing) and those ADDED.
    Different topology is compared here, never by raw-count equality."""
    src = np.array([(np.array(source.centres[a]) + np.array(source.centres[b])) / 2 for a, b in source.crossings]) \
        if source.crossings else np.zeros((0, 3))
    added, inherited = [], []
    for a, b in candidate.crossings:
        c = (np.array(candidate.centres[a]) + np.array(candidate.centres[b])) / 2
        d = float(np.linalg.norm(src - c, axis=1).min()) if len(src) else float("inf")
        (inherited if d <= radius else added).append({"faces": (a, b), "centre": tuple(map(float, c)), "nearest_source_m": d})
    return {"added": added, "inherited": inherited, "added_count": len(added), "inherited_count": len(inherited),
            "source_unique": source.unique_nonadjacent, "candidate_unique": candidate.unique_nonadjacent,
            "raw_totals_reported_not_gated": {"candidate": candidate.raw_overlap_total, "source": source.raw_overlap_total},
            "folded_neighbour_pairs_reported_not_gated": {"candidate": candidate.folded_neighbour_pairs,
                                                          "source": source.folded_neighbour_pairs}}
