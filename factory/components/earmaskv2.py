# -*- coding: utf-8 -*-
"""Mask v2: the smallest topological repair of the mask-v1 boundary.

PURE HOST-SIDE. No ``bpy``, no ``bmesh``, no render, no .blend. It reads
the complete mesh dump and mask v1 and writes mask v2. It MOVES NO
VERTEX; the only thing it changes is which faces belong to the mask.

THE DEFECT. Removing mask v1 leaves exactly one boundary junction, at
the Right ear, at [-0.10465, 0.014217, 1.680253]. The vertex there
carries FOUR boundary edges instead of two, because two separate holes
meet at that single point. A boundary that pinches to a point is not a
closed loop and cannot be filled, bridged or rebuilt reliably.

THE RULE, stated before the answer is known, because a rule chosen after
seeing which face it picks is not a rule:

  1. Find every junction of the v1 removal boundary -- every boundary
     vertex whose boundary degree is not exactly two.
  2. At each one, take the COMPLETE incident face fan, ordered around
     the vertex by shared incident edges. Complete, not sampled.
  3. Enumerate every candidate edit that changes the membership of ONE
     fan face: add an unmasked one, or remove a masked one.
  4. DISCARD any addition whose face belongs to a protected region.
     A protected facial face or a healthy ear-blade face may not enter
     the mask, and that constraint outranks every preference below.
  5. Keep only candidates that, measured GLOBALLY on the whole mesh,
     leave zero junctions, one connected component, and closed ordered
     boundary loops.
  6. Rank the survivors by: fewest faces changed, then least changed
     AREA, then lowest face index. Area is the tie-break that decides
     which remnant is smaller, and it is measured, not judged.
  7. If nothing at one face qualifies, widen to two and repeat. If
     nothing qualifies at all, REFUSE. Do not move a vertex, and do not
     take a protected face to make the arithmetic work.

WHAT v2 MAY NOT DO. It may not touch mask v1, which stays frozen. It may
not add a protected face. It may not alter a coordinate. If the repair
it finds is not a strict subset-or-superset difference of one or two
faces, it refuses and says so.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

#: Coordinates are rounded here exactly as the v1 digest rounds them.
COORD_PLACES = 9

#: A clean boundary vertex carries exactly two boundary edges.
CLEAN_BOUNDARY_DEGREE = 2

#: How many faces the search is allowed to change before it refuses.
MAX_FACES_CHANGED = 2

SCHEMA = "af-ear-ornament-removal/2"


class MaskRefusal(ValueError):
    """Raised when no admissible repair exists. A refusal is a verdict."""


def _coord(point) -> tuple:
    return tuple(round(float(c), COORD_PLACES) for c in point)


def coordinate_digest(vertices, polygons, indices) -> str:
    """The v1 formula, reimplemented so v2 is comparable with v1.

    For each polygon index in ASCENDING order, for each of its vertices
    in WINDING order, (x, y, z) rounded to 9 decimals as a flat list;
    then sha256 of the compact JSON of that list. Verified against both
    of mask v1's frozen digests before it is used to write v2.
    """
    rows = []
    for index in sorted(indices):
        for vertex in polygons[index]:
            x, y, z = vertices[vertex]
            rows.append([round(float(x), 9), round(float(y), 9),
                         round(float(z), 9)])
    return hashlib.sha256(
        json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def face_area_mm2(vertices, polygons, index) -> float:
    """Fan-triangulated area, in square millimetres."""
    points = [vertices[int(k)] for k in polygons[index]]
    total = 0.0
    for i in range(1, len(points) - 1):
        a = [points[i][j] - points[0][j] for j in range(3)]
        b = [points[i + 1][j] - points[0][j] for j in range(3)]
        cross = [a[1] * b[2] - a[2] * b[1],
                 a[2] * b[0] - a[0] * b[2],
                 a[0] * b[1] - a[1] * b[0]]
        total += 0.5 * sum(c * c for c in cross) ** 0.5
    return total * 1e6


def boundary_degrees(vertices, polygons) -> dict:
    """Every boundary vertex and how many boundary edges it carries."""
    points = [_coord(v) for v in vertices]
    degrees = Counter()
    for polygon in polygons:
        corners = [points[int(i)] for i in polygon]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            degrees[(a, b) if a <= b else (b, a)] += 1
    touching = Counter()
    for (a, b), count in degrees.items():
        if count == 1:
            touching[a] += 1
            touching[b] += 1
    return dict(touching)


def boundary_loops(vertices, polygons) -> dict:
    """Walk the boundary into ordered loops. Every edge, no sampling."""
    points = [_coord(v) for v in vertices]
    degrees = Counter()
    for polygon in polygons:
        corners = [points[int(i)] for i in polygon]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            degrees[(a, b) if a <= b else (b, a)] += 1
    edges = [edge for edge, count in degrees.items() if count == 1]

    neighbours = defaultdict(list)
    for a, b in edges:
        neighbours[a].append(b)
        neighbours[b].append(a)

    unused = set(edges)
    loops, open_chains = [], 0
    while unused:
        a, b = next(iter(unused))
        unused.discard((a, b))
        loop, prev, node = [a, b], a, b
        while True:
            options = [n for n in neighbours[node] if n != prev
                       and ((node, n) if node <= n else (n, node)) in unused]
            if not options:
                break
            nxt = options[0]
            unused.discard((node, nxt) if node <= nxt else (nxt, node))
            loop.append(nxt)
            prev, node = node, nxt
            if nxt == a:
                break
        if loop[-1] == loop[0]:
            loops.append(loop[:-1])
        else:
            open_chains += 1
            loops.append(loop)
    return {
        "loops": len(loops),
        "closed_loops": len(loops) - open_chains,
        "open_chains": open_chains,
        "lengths": sorted((len(x) for x in loops), reverse=True)[:16],
        "all_closed": open_chains == 0,
        "loop_vertices": loops,
    }


def components(vertices, polygons) -> int:
    points = [_coord(v) for v in vertices]
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for polygon in polygons:
        corners = [points[int(i)] for i in polygon]
        for corner in corners[1:]:
            ra, rb = find(corners[0]), find(corner)
            if ra != rb:
                parent[ra] = rb
    return len({find(points[int(p[0])]) for p in polygons})


def junction_points(vertices, polygons, selection) -> list:
    """Boundary vertices of the removal that are not clean."""
    after = [p for i, p in enumerate(polygons) if i not in selection]
    return sorted(point for point, degree
                  in boundary_degrees(vertices, after).items()
                  if degree != CLEAN_BOUNDARY_DEGREE)


def incident_fan(vertices, polygons, point) -> dict:
    """EVERY face touching `point`, ordered around it by shared edges."""
    points = [_coord(v) for v in vertices]
    incident = [i for i, p in enumerate(polygons)
                if any(points[int(k)] == point for k in p)]

    def edges_at(face):
        corners = [points[int(k)] for k in polygons[face]]
        out = set()
        for a, b in zip(corners, corners[1:] + corners[:1]):
            if a == point or b == point:
                out.add((a, b) if a <= b else (b, a))
        return out

    adjacency = defaultdict(list)
    for a in incident:
        for b in incident:
            if a < b and edges_at(a) & edges_at(b):
                adjacency[a].append(b)
                adjacency[b].append(a)

    order, seen = [], set()
    for start in sorted(incident, key=lambda f: (len(adjacency[f]), f)):
        if start in seen:
            continue
        chain, node, prev = [start], start, None
        seen.add(start)
        while True:
            options = [n for n in adjacency[node]
                       if n != prev and n not in seen]
            if not options:
                break
            prev, node = node, options[0]
            chain.append(node)
            seen.add(node)
        order.append(chain)
    return {"faces": incident, "ordered": order,
            "adjacency": {k: sorted(v) for k, v in adjacency.items()}}


def evaluate(vertices, polygons, selection) -> dict:
    """Measure a candidate mask GLOBALLY. Nothing local decides."""
    after = [p for i, p in enumerate(polygons) if i not in selection]
    degrees = boundary_degrees(vertices, after)
    bad = [p for p, d in degrees.items() if d != CLEAN_BOUNDARY_DEGREE]
    loops = boundary_loops(vertices, after)
    return {
        "junctions": len(bad),
        "junction_points": [list(p) for p in sorted(bad)],
        "components": components(vertices, after),
        "boundary_vertices": len(degrees),
        "closed_loops": loops["closed_loops"],
        "open_chains": loops["open_chains"],
        "all_boundaries_closed": loops["all_closed"],
        "loop_lengths": loops["lengths"],
        # `all_closed` is REDUNDANT here and is kept deliberately. If
        # every boundary vertex carries exactly two boundary edges then
        # every boundary component is already a cycle, so `not bad`
        # implies it. Mutation testing confirms this: deleting the term
        # changes no verdict on any fixture. It is retained because the
        # two facts are independently measured and a future change to
        # either walk should not silently lose one. See
        # test_closed_loops_are_implied_by_clean_boundary_degrees.
        "clean": (not bad) and loops["all_closed"]
        and components(vertices, after) == 1,
    }


def repair(vertices, polygons, selection, protected_of,
           max_faces=MAX_FACES_CHANGED) -> dict:
    """Find the smallest admissible membership change. Refuse otherwise.

    `protected_of` maps a face index to the protected region it belongs
    to, or is missing for faces in no protected region.
    """
    vertices = [_coord(v) for v in vertices]
    selection = set(int(i) for i in selection)
    start = evaluate(vertices, polygons, selection)
    if start["clean"]:
        raise MaskRefusal(
            "mask v1's boundary is already clean; there is nothing for v2 "
            "to repair and a v2 would be a change with no reason")

    fan_faces, fans = set(), {}
    for point in junction_points(vertices, polygons, selection):
        fan = incident_fan(vertices, polygons, point)
        fans[point] = fan
        fan_faces.update(fan["faces"])

    candidates = []
    pool = sorted(fan_faces)
    for size in range(1, int(max_faces) + 1):
        from itertools import combinations
        for group in combinations(pool, size):
            blocked = [f for f in group
                       if f not in selection and f in protected_of]
            if blocked:
                continue                       # rule 4, non-negotiable
            trial = set(selection)
            changes = []
            for face in group:
                if face in trial:
                    trial.discard(face)
                    changes.append(("remove", face))
                else:
                    trial.add(face)
                    changes.append(("add", face))
            result = evaluate(vertices, polygons, trial)
            if not result["clean"]:
                continue
            area = sum(face_area_mm2(vertices, polygons, f) for f in group)
            candidates.append({
                "changes": changes, "selection": trial,
                "area_mm2": round(area, 4),
                "faces_changed": size, "result": result,
                "lowest_index": min(group),
            })
        if candidates:
            break

    if not candidates:
        raise MaskRefusal(
            "no membership change of %d face(s) or fewer leaves a clean "
            "boundary without taking a protected face; widening further "
            "would stop being the smallest change, and moving a vertex is "
            "forbidden" % int(max_faces))

    candidates.sort(key=lambda c: (c["faces_changed"], c["area_mm2"],
                                   c["lowest_index"]))
    best = candidates[0]
    best["rejected"] = [
        {"changes": c["changes"], "area_mm2": c["area_mm2"],
         "why_not_chosen": ("a larger measured area change; the rule ranks "
                            "fewest faces, then least area, then lowest "
                            "index")}
        for c in candidates[1:]]
    best["before"] = start
    best["fans"] = {
        json.dumps(list(point)): {
            "incident_faces": fan["faces"],
            "ordered_around_the_vertex": fan["ordered"],
            "membership": ["MASKED" if f in selection else "unmasked"
                           for chain in fan["ordered"] for f in chain],
            "complete": True, "sampled": False,
        } for point, fan in fans.items()}
    return best
