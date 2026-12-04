"""A seam is an ordered closed curve, cut from the approved surface.

WRITTEN BECAUSE THE FIRST VERSION MEASURED BANDS. It selected every
vertex within 6 mm of a plane and reported the mean radius: 247 vertices
for a wrist, a 238 mm "circumference" beside a 63 mm p90 radius, 15 mm of
radial spread at the neck. Those are statistics about a cloud. Two
regions cannot stitch to a cloud, and nothing in that measurement could
have told you whether the cloud was one surface or three.

What binds instead is the real thing: intersect the approved GLB's
triangles with an anatomically anchored plane, stitch the resulting
segments into ORDERED closed curves, choose the intended anatomical loop,
and resample it deterministically to the planned vertex count. Both
regions then consume the identical ordered points and the identical
digest, so a seam cannot quietly have two versions.

NESTED LOOPS ARE THE GARMENT. The master is one fused shell: at a wrist
the plane cuts the cuff ornament AND the arm beneath it, giving two
concentric curves. The attachment surface is the INNER one. Picking the
outer is how a seam ends up on a decoration instead of on the limb, and
it is the specific failure this module refuses by name.

Pure geometry. No `bpy`, no I/O, no avatar name -- so every branch is
exercised by the unit suite without launching anything.
"""
from __future__ import annotations

import hashlib
import json
import math

#: Two intersection endpoints closer than this are the same point. The
#: master is welded at 1 um, so this is two orders of magnitude looser
#: than the source and still far tighter than any real edge.
WELD_M = 1e-6

#: A curve that does not return to its start within this is not closed.
CLOSURE_M = 1e-5

#: A plane section is planar by construction; this bounds the arithmetic,
#: not a modelling choice.
MAX_PLANARITY_ERROR_MM = 0.5

#: Two candidate loops whose anchor distances are within this of each
#: other are UNRESOLVED. Choosing between them by a hair is how a seam
#: lands on an ornament.
AMBIGUOUS_MARGIN_M = 0.004

#: A seam ring is roughly circular. An OBLIQUE cut is not: slice a hand
#: at 45 degrees and the section is five times longer one way than the
#: other. Measured: the first wrist seams this module produced had
#: eccentricity 5.06, because the plane normal was the HAND bone's own
#: direction -- which in this rig points 45 degrees down and outward --
#: instead of the forearm axis. The picture showed it immediately; this
#: is so the next one does not need a picture.
MAX_ECCENTRICITY = 2.0


class SeamError(ValueError):
    """A seam that cannot be resolved is refused, never approximated."""


# --- the plane section ---------------------------------------------------

def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    if n == 0:
        raise SeamError("a zero-length normal is not a plane")
    return (a[0] / n, a[1] / n, a[2] / n)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def plane_segments(triangles, point, normal) -> list:
    """Every triangle-plane intersection segment, with its lineage.

    Returns `[{"a": (x,y,z), "b": (x,y,z), "triangle": index}, ...]`.
    A triangle lying IN the plane contributes nothing: it has no single
    crossing and including its edges would fork the stitch.
    """
    normal = _unit(normal)
    out = []
    for index, tri in enumerate(triangles):
        d = [_dot(_sub(v, point), normal) for v in tri]
        if all(abs(x) < WELD_M for x in d):
            continue                      # coplanar: no crossing
        if min(d) > 0 or max(d) < 0:
            continue                      # entirely one side
        hits = []
        for i in range(3):
            j = (i + 1) % 3
            di, dj = d[i], d[j]
            if abs(di) < WELD_M:
                hits.append(tri[i])
                continue
            if (di > 0) != (dj > 0) and abs(dj) >= WELD_M:
                t = di / (di - dj)
                hits.append(_add(tri[i], _mul(_sub(tri[j], tri[i]), t)))
        uniq = []
        for h in hits:
            if not any(_norm(_sub(h, u)) < WELD_M for u in uniq):
                uniq.append(h)
        if len(uniq) == 2:
            out.append({"a": tuple(uniq[0]), "b": tuple(uniq[1]),
                        "triangle": index})
    return out


def _key(point):
    return tuple(round(c / WELD_M) for c in point)


def stitch(segments) -> list:
    """Segments -> ordered curves. Each carries closure and lineage.

    Returns `[{"points": [...], "closed": bool, "triangles": [...]}, ...]`.
    A vertex where three or more segments meet is a FORK, and a fork is
    refused rather than resolved by picking one: on a plane section it
    means the plane grazed a coplanar face or the surface is
    non-manifold, and either way the curve through it is a guess.
    """
    adjacency = {}
    for seg in segments:
        for u, v in ((seg["a"], seg["b"]), (seg["b"], seg["a"])):
            adjacency.setdefault(_key(u), []).append(
                (v, seg["triangle"], _key(v)))
    forks = [k for k, rows in adjacency.items() if len(rows) > 2]
    if forks:
        raise SeamError(
            f"{len(forks)} vertices where three or more intersection "
            f"segments meet; the plane grazed a coplanar face or the "
            f"surface is non-manifold there, and any curve through a fork "
            f"is a guess")

    coords = {}
    for seg in segments:
        coords.setdefault(_key(seg["a"]), seg["a"])
        coords.setdefault(_key(seg["b"]), seg["b"])

    unused = {}
    for i, seg in enumerate(segments):
        unused[i] = seg
    seen_edges = set()
    curves = []

    def walk(start_key):
        points = [coords[start_key]]
        tris = []
        key = start_key
        prev = None
        while True:
            nxt = None
            for target, tri, tkey in adjacency.get(key, ()):
                edge = frozenset((key, tkey))
                if edge in seen_edges or tkey == prev:
                    continue
                nxt = (target, tri, tkey, edge)
                break
            if nxt is None:
                return points, tris, False
            target, tri, tkey, edge = nxt
            seen_edges.add(edge)
            tris.append(tri)
            if tkey == start_key:
                return points, tris, True
            points.append(target)
            prev, key = key, tkey

    # Start from a degree-1 vertex when one exists, so an open chain is
    # walked end to end rather than from its middle.
    order = ([k for k, rows in adjacency.items() if len(rows) == 1]
             + sorted(adjacency))
    started = set()
    for key in order:
        if key in started:
            continue
        if all(frozenset((key, tkey)) in seen_edges
               for _t, _i, tkey in adjacency.get(key, ())):
            continue
        points, tris, closed = walk(key)
        started.update(_key(p) for p in points)
        if len(points) >= 3:
            curves.append({"points": points, "closed": closed,
                           "triangles": sorted(set(tris))})
    return curves


# --- choosing the intended loop ------------------------------------------

def _basis(normal):
    normal = _unit(normal)
    seed = (0.0, 0.0, 1.0) if abs(normal[2]) < 0.9 else (1.0, 0.0, 0.0)
    u = _unit(_cross(normal, seed))
    return u, _cross(normal, u)


def _flat(points, origin, normal):
    u, v = _basis(normal)
    return [(_dot(_sub(p, origin), u), _dot(_sub(p, origin), v))
            for p in points]


def _centroid(points):
    n = float(len(points))
    return (sum(p[0] for p in points) / n,
            sum(p[1] for p in points) / n,
            sum(p[2] for p in points) / n)


def _contains(polygon2d, point2d) -> bool:
    x, y = point2d
    inside = False
    n = len(polygon2d)
    for i in range(n):
        x0, y0 = polygon2d[i]
        x1, y1 = polygon2d[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            t = (y - y0) / (y1 - y0)
            if x < x0 + t * (x1 - x0):
                inside = not inside
    return inside


def self_intersects(points, origin, normal) -> bool:
    """Do any two non-adjacent edges of the closed curve cross?"""
    flat = _flat(points, origin, normal)
    n = len(flat)

    def crosses(p, q, r, s):
        def side(a, b, c):
            return ((b[0] - a[0]) * (c[1] - a[1])
                    - (b[1] - a[1]) * (c[0] - a[0]))
        d1, d2 = side(p, q, r), side(p, q, s)
        d3, d4 = side(r, s, p), side(r, s, q)
        return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))

    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if crosses(flat[i], flat[(i + 1) % n], flat[j], flat[(j + 1) % n]):
                return True
    return False


def select_loop(curves, anchor, normal, *, label="seam") -> dict:
    """The intended anatomical loop, or a refusal that names the reason.

    Rules, in order:
      * zero closed curves -> refused;
      * curves that CONTAIN the anchor -> the INNERMOST wins, because on
        this fused master an outer concentric curve is the cuff or the
        ornament and the inner one is the limb beneath it;
      * no curve contains the anchor -> nearest centroid, and refused if
        a second is within AMBIGUOUS_MARGIN_M of it.
    """
    closed = [c for c in curves if c["closed"] and len(c["points"]) >= 3]
    if not closed:
        raise SeamError(
            f"{label}: the plane produced {len(curves)} curves and none is "
            f"closed; a seam with an end is not a seam")

    flat_anchor = _flat([anchor], anchor, normal)[0]
    containing = []
    for curve in closed:
        polygon = _flat(curve["points"], anchor, normal)
        if _contains(polygon, flat_anchor):
            containing.append((_perimeter(curve["points"]), curve))

    if containing:
        containing.sort(key=lambda row: row[0])
        chosen = containing[0][1]
        chosen["selection"] = (
            "innermost curve containing the anchor"
            if len(containing) > 1 else "the only curve containing the anchor")
        chosen["rejected"] = [
            {"perimeter_mm": round(p * 1000, 4),
             "why": ("a concentric outer curve at this station is the cuff "
                     "or the ornament, not the attachment surface")}
            for p, _c in containing[1:]]
        return chosen

    ranked = sorted(
        ((_norm(_sub(_centroid(c["points"]), anchor)), c) for c in closed),
        key=lambda row: row[0])
    if len(ranked) > 1 and (ranked[1][0] - ranked[0][0]) < AMBIGUOUS_MARGIN_M:
        raise SeamError(
            f"{label}: {len(ranked)} closed curves and the best two are "
            f"{ranked[0][0] * 1000:.2f} mm and {ranked[1][0] * 1000:.2f} mm "
            f"from the anchor -- within {AMBIGUOUS_MARGIN_M * 1000:.1f} mm "
            f"of each other. UNRESOLVED; choosing by a hair is how a seam "
            f"lands on an ornament")
    chosen = ranked[0][1]
    chosen["selection"] = "nearest centroid; the anchor is inside no curve"
    chosen["rejected"] = [{"centroid_distance_mm": round(d * 1000, 4)}
                          for d, _c in ranked[1:]]
    return chosen


# --- measuring and resampling --------------------------------------------

def _perimeter(points, closed=True):
    total = 0.0
    n = len(points)
    last = n if closed else n - 1
    for i in range(last):
        total += _norm(_sub(points[(i + 1) % n], points[i]))
    return total


def radii(points, centroid, normal):
    """Each point's distance from the axis through the centroid."""
    normal = _unit(normal)
    out = []
    for p in points:
        v = _sub(p, centroid)
        out.append(_norm(_sub(v, _mul(normal, _dot(v, normal)))))
    return out


def eccentricity(points, centroid, normal) -> float:
    r = radii(points, centroid, normal)
    lo = min(r)
    return max(r) / lo if lo > 0 else float("inf")


def planarity_error_mm(points, origin, normal) -> float:
    normal = _unit(normal)
    return max(abs(_dot(_sub(p, origin), normal)) for p in points) * 1000.0


def resample(points, count) -> list:
    """`count` points at equal arc length around the closed curve.

    Deterministic: it starts at the existing vertex nearest the curve's
    own first point and walks a fixed arc step, so the same curve and the
    same count always produce the same ordered list -- which is what
    makes the digest mean anything.
    """
    if count < 3:
        raise SeamError(f"a {count}-point seam is not a loop")
    n = len(points)
    lengths = [_norm(_sub(points[(i + 1) % n], points[i])) for i in range(n)]
    total = sum(lengths)
    if total <= 0:
        raise SeamError("a zero-length curve cannot be resampled")
    step = total / count
    out, cursor, travelled = [], 0, 0.0
    for k in range(count):
        want = k * step
        while travelled + lengths[cursor] < want - 1e-12:
            travelled += lengths[cursor]
            cursor = (cursor + 1) % n
        remain = want - travelled
        t = remain / lengths[cursor] if lengths[cursor] else 0.0
        a, b = points[cursor], points[(cursor + 1) % n]
        out.append(tuple(round(a[i] + (b[i] - a[i]) * t, 9) for i in range(3)))
    return out


def loop_digest(ordered_points) -> str:
    payload = [[round(float(v), 9) for v in p] for p in ordered_points]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_seam(triangles, anchor, normal, *, count, label="seam",
               shape_source="approved_glb") -> dict:
    """The whole pipeline: section, stitch, select, verify, resample.

    RAISES on every condition Gary named: zero loops, unresolved
    multiples, self-intersection, discontinuity, and a loop that is the
    ornament rather than the attachment surface.
    """
    segments = plane_segments(triangles, anchor, normal)
    if not segments:
        raise SeamError(f"{label}: the plane intersects no triangle")
    curves = stitch(segments)
    chosen = select_loop(curves, anchor, normal, label=label)
    points = chosen["points"]

    if self_intersects(points, anchor, normal):
        raise SeamError(f"{label}: the selected curve self-intersects")
    error = planarity_error_mm(points, anchor, normal)
    if error > MAX_PLANARITY_ERROR_MM:
        raise SeamError(
            f"{label}: planarity error {error:.4f} mm above "
            f"{MAX_PLANARITY_ERROR_MM} mm; a plane section that is not "
            f"planar is not a plane section")

    ordered = resample(points, count)
    centroid = _centroid(ordered)
    ecc = eccentricity(ordered, centroid, normal)
    if ecc > MAX_ECCENTRICITY:
        r = radii(ordered, centroid, normal)
        raise SeamError(
            f"{label}: the section is {ecc:.2f} times longer one way than "
            f"the other ({min(r) * 1000:.1f} mm to {max(r) * 1000:.1f} mm), "
            f"above {MAX_ECCENTRICITY}. A seam ring is roughly circular; "
            f"this is an OBLIQUE cut, which means the plane normal is not "
            f"the limb axis at this station")
    return {
        "ordered_points_m": [list(p) for p in ordered],
        "vertex_count": len(ordered),
        "centroid_m": [round(c, 9) for c in centroid],
        "normal": [round(c, 9) for c in _unit(normal)],
        "perimeter_mm": round(_perimeter(ordered) * 1000.0, 6),
        "planarity_error_mm": round(error, 6),
        "source_triangles": chosen["triangles"],
        "digest": loop_digest(ordered),
        "closed": True,
        "self_intersecting": False,
        "shape_source": shape_source,
        "selection": chosen["selection"],
        "rejected_curves": chosen.get("rejected", []),
        "eccentricity": round(ecc, 6),
        "radius_min_m": round(min(radii(ordered, centroid, normal)), 9),
        "radius_max_m": round(max(radii(ordered, centroid, normal)), 9),
        "raw_vertex_count": len(points),
        "anchor_m": [round(c, 9) for c in anchor],
    }


def reconcile(loop, offset) -> dict:
    """The same ordered curve in the other frame. Order is preserved.

    A copy, with the translation recorded, because a seam reported in a
    frame nobody named is how a 0.95 m mismatch becomes a shape claim.
    """
    moved = [[round(p[i] + float(offset[i]), 9) for i in range(3)]
             for p in loop["ordered_points_m"]]
    out = dict(loop)
    out["ordered_points_m"] = moved
    out["centroid_m"] = [round(c, 9) for c in _centroid(moved)]
    out["digest"] = loop_digest(moved)
    out["reconciled_by_m"] = [round(float(v), 9) for v in offset]
    out["reconciled_from_digest"] = loop["digest"]
    return out
