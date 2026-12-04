"""Self-intersection and garment collision, ONE definition for every candidate.

WHY (Gary, 2026-09-29): "Report total self-intersection, exposed
self-intersection and garment/body collision separately, using identical
definitions for both comparison candidates. Hidden is not the same as
repaired." The first comparison (08-mechanics-wrist-pivot.md) set the
TOTAL crossings of e98e90a6 beside the VISIBLE crossings of 365a8304, and
"visible" there meant "no cuff object on a radial ray" -- a test that is
undefined on e98e90a6, which has no cuff object at all. Two definitions in
one table is not a comparison.

THE DEFINITIONS (`DEFINITIONS`, recorded in every report):

  * a CROSSING is a pair of faces, sharing no vertex, whose triangles
    intersect; its size is the LENGTH of the intersection segment in mm (a
    length, not a depth). Faces are the candidate's own; a quad is judged by
    its first triangle, the approximation the replay has always used.
  * the ARM of a side is every body face whose vertices are all dominated
    by that side's UpperArm / LowerArm / Hand / digit bones, at rest.
  * KINDS: body_self (arm face x arm face), body_garment (arm face x a face
    of a separate garment object), garment_self (garment face x garment
    face). A candidate with no garment objects has body_garment =
    garment_self = 0 BY CONSTRUCTION, and the report says so rather than
    implying a garment that does not collide.
  * TOTAL is the sum over all kinds.
  * EXPOSED: a crossing whose midpoint can be SEEN -- a ray from it, started
    `EXPOSURE_START_MM` out, escapes the whole posed avatar (body + every
    garment) in at least one of the fixed `sphere_directions()`. The test
    uses no garment-specific geometry, so it means the same thing on a
    candidate whose cuff is painted skin and on one whose cuff is a
    separate shell. Hidden crossings stay in TOTAL: hidden is not repaired.

Blender-free; the driver is `blender_scripts/qa/unity_pose_replay.py
--collision 1`.
"""
from __future__ import annotations

import math

KINDS = ("body_self", "body_garment", "garment_self")
START_EDGE_FRACTION = 0.1
REACH_EXTENT_MULTIPLE = 2.0

DEFINITIONS = {
    "crossing": "face pair sharing no vertex whose triangles intersect; size = intersection segment length, mm "
                "(a quad is judged by its first triangle)",
    "arm": "body faces whose vertices are all dominated, at rest, by the side's UpperArm/LowerArm/Hand/digit bones",
    "kinds": {"body_self": "arm face x arm face", "body_garment": "arm face x separate garment object face",
              "garment_self": "garment face x garment face"},
    "total": "sum of all kinds",
    "exposed": "a crossing whose midpoint, offset %.2f x the arm's median rest edge length along the ray, has a "
               "ray escaping the whole posed avatar (body and every garment, reach %.1f x its bounding-box diagonal) "
               "in at least one of 42 fixed directions; no garment-specific geometry"
               % (START_EDGE_FRACTION, REACH_EXTENT_MULTIPLE),
    "hidden": "total - exposed; hidden is NOT repaired",
}


def sphere_directions():
    """42 unit directions: the icosahedron's 12 vertices and its 30 edge
    midpoints, projected to the sphere. Fixed, symmetric, candidate-free."""
    t = (1.0 + 5.0 ** 0.5) / 2.0
    base = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
            (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]

    def unit(v):
        n = math.sqrt(sum(c * c for c in v))
        return tuple(c / n for c in v)

    verts = [unit(v) for v in base]
    edge = min(math.dist(verts[0], verts[j]) for j in range(1, 12))
    mids = []
    for i in range(12):
        for j in range(i + 1, 12):
            if abs(math.dist(verts[i], verts[j]) - edge) < 1e-9:
                mids.append(unit(tuple((verts[i][k] + verts[j][k]) / 2.0 for k in range(3))))
    out = verts + mids
    assert len(out) == 42
    return out


def summarise(crossings, *, garment_objects):
    """Per side, per kind: total and exposed mm, and the hidden remainder.

    `crossings` is an iterable of `{"side", "kind", "length_mm", "exposed"}`.
    `garment_objects` lists the separate garment objects measured (empty for
    a candidate without them)."""
    out = {}
    for c in crossings:
        if c["kind"] not in KINDS:
            raise ValueError("unknown crossing kind %r" % c["kind"])
        side = out.setdefault(c["side"], {k: {"total_mm": 0.0, "exposed_mm": 0.0, "count": 0} for k in KINDS})
        row = side[c["kind"]]
        row["total_mm"] += float(c["length_mm"])
        row["count"] += 1
        if c["exposed"]:
            row["exposed_mm"] += float(c["length_mm"])
    for side, rows in out.items():
        for row in rows.values():
            row["total_mm"] = round(row["total_mm"], 2)
            row["exposed_mm"] = round(row["exposed_mm"], 2)
            row["hidden_mm"] = round(row["total_mm"] - row["exposed_mm"], 2)
        rows["total_mm"] = round(sum(rows[k]["total_mm"] for k in KINDS), 2)
        rows["exposed_mm"] = round(sum(rows[k]["exposed_mm"] for k in KINDS), 2)
        rows["hidden_mm"] = round(rows["total_mm"] - rows["exposed_mm"], 2)
    note = (None if garment_objects else
            "no separate garment objects: body_garment and garment_self are 0 by construction; any cuff is body "
            "surface and its crossings are in body_self")
    return {"sides": out, "garment_objects": list(garment_objects), "note": note, "definitions": DEFINITIONS}
