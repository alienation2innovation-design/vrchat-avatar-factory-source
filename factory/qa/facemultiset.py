# -*- coding: utf-8 -*-
"""Before/after comparison for the T4 ear-ornament removal.

PURE HOST-SIDE. This module imports no ``bpy``, no ``bmesh`` and no
``mathutils``, and it opens no ``.blend``. It is handed two plain mesh
dumps -- the head before the removal and the head after it -- and it
decides whether what happened between them is exactly the operation that
was authorised.

WHY FACE IDENTITY IS COORDINATE-BASED AND NOT INDEX-BASED
---------------------------------------------------------
An earlier gate in this campaign reported that 8,310 unselected faces had
been deleted while the operation deleted 144. It keyed face identity on
VERTEX INDICES, and Blender renumbers vertices whenever orphans are
removed, so every surviving face appeared to be a different face. The
number was enormous, it moved when the code changed, and it was
meaningless.

So a face here is identified by the WORLD COORDINATES of its corners, in
winding order, rotated to a canonical starting corner. Rotation is used
rather than sorting because sorting would discard winding, and reversing
a polygon's corners leaves every coordinate untouched while flipping the
face. Two faces that genuinely coincide stay distinguishable by count:
the census is a MULTISET, because a mesh can legitimately -- or
illegitimately -- carry the same face twice, and a set would silently
merge them. That has happened here too: duplicated geometry once read as
multiplicity 4.

WHAT THE MULTISET PROVES IN ONE COMPARISON
------------------------------------------
Let B be the face multiset before, A after, and S the frozen selection.
Requiring ``A == B - S`` exactly proves, simultaneously:

* every selected face is gone (nothing of S survives in A);
* exactly ``len(S)`` faces were removed and no others;
* no unselected face moved, because moving any corner of a surviving
  face changes that face's key and it would appear as one missing key
  plus one surplus key;
* nothing was added.

The four separate claims in the brief are one measurement, which is the
point -- four independently computed numbers can each be right while the
operation is wrong.

WHAT THIS MODULE DOES NOT DO
----------------------------
It approves nothing. It runs no Blender. It does not decide whether the
result LOOKS right; Gary judges appearance.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

#: Coordinates are compared at this many decimal places. Nine places on
#: a metre-scale subject is a nanometre -- far below any authoring
#: operation and far above float noise from a matrix multiply.
COORD_PLACES = 9

#: On a clean boundary loop every vertex has exactly two boundary edges.
#: A vertex with one is an open chain end; with three or more the loop
#: pinches and two boundaries meet at a point. Both are junctions.
CLEAN_BOUNDARY_DEGREE = 2

#: Edge multiplicity meanings, for the census table.
EDGE_BOUNDARY = 1
EDGE_MANIFOLD = 2

SCHEMA = "af-face-multiset/1"


class RemovalRefusal(ValueError):
    """Raised when the comparison cannot honestly be made at all."""


def _coord(point) -> tuple:
    return tuple(round(float(c), COORD_PLACES) for c in point)


def face_key(corners) -> tuple:
    """A face's identity: its corner coordinates in winding order.

    Canonicalised by ROTATION only. Every rotation of the corner list
    describes the same face with the same winding, so the smallest one
    is chosen as the representative; reversal is NOT considered, because
    a reversed face is a flipped face and must not compare equal.
    """
    points = [_coord(c) for c in corners]
    if len(points) < 3:
        raise RemovalRefusal(
            "a face with %d corners is not a face" % len(points))
    rotations = [tuple(points[i:] + points[:i]) for i in range(len(points))]
    return min(rotations)


def face_census(vertices, polygons) -> Counter:
    """Every face in the mesh, as a multiset of coordinate keys."""
    points = [_coord(v) for v in vertices]
    counts = Counter()
    for polygon in polygons:
        counts[face_key([points[int(i)] for i in polygon])] += 1
    return counts


def selection_keys(vertices, polygons, indices) -> Counter:
    """The frozen selection, resolved to coordinate keys on the BEFORE mesh.

    Refuses an empty selection by value. An empty list is a well-formed
    input that produces a well-formed digest -- ``sha256("[]")`` is a
    valid 64-hex string that has already passed a drift check in this
    campaign while meaning that nothing at all was selected.
    """
    wanted = [int(i) for i in indices]
    if not wanted:
        raise RemovalRefusal(
            "the selection is EMPTY; an empty selection hashes to a "
            "well-formed digest and removes nothing")
    if len(set(wanted)) != len(wanted):
        duplicates = sorted(i for i, n in Counter(wanted).items() if n > 1)
        raise RemovalRefusal(
            "the selection names %d face(s) more than once: %r"
            % (len(wanted) - len(set(wanted)), duplicates[:8]))
    last = len(polygons) - 1
    outside = [i for i in wanted if i < 0 or i > last]
    if outside:
        raise RemovalRefusal(
            "the selection names face indices outside the mesh (0..%d): %r"
            % (last, sorted(outside)[:8]))
    points = [_coord(v) for v in vertices]
    counts = Counter()
    for index in wanted:
        counts[face_key([points[int(i)] for i in polygons[index]])] += 1
    return counts


def edge_census(vertices, polygons) -> dict:
    """EVERY edge and how many faces carry it. Complete, never sampled.

    The predecessor of this census read the first ten faces of each
    component and the first twelve boundary loops, and reported its
    findings as the mesh's. Iterating everything is the whole point, so
    the returned row says how many face corners were examined and that
    the walk was not a sample.
    """
    points = [_coord(v) for v in vertices]
    degrees = Counter()
    examined = 0
    for polygon in polygons:
        corners = [points[int(i)] for i in polygon]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            degrees[(a, b) if a <= b else (b, a)] += 1
            examined += 1
    histogram = Counter(degrees.values())
    return {
        "edges": len(degrees),
        "face_corners_examined": examined,
        "degree_histogram": {str(k): int(v)
                             for k, v in sorted(histogram.items())},
        "boundary_edges": int(histogram.get(EDGE_BOUNDARY, 0)),
        "manifold_edges": int(histogram.get(EDGE_MANIFOLD, 0)),
        "non_manifold_edges": int(sum(
            n for d, n in histogram.items() if d > EDGE_MANIFOLD)),
        "complete": True,
        "sampled": False,
        "_degrees": degrees,
    }


def junctions(vertices, polygons) -> dict:
    """Boundary vertices where the boundary is not a clean loop.

    A vertex on a clean boundary loop has exactly two boundary edges.
    One means an open chain end; three or more means two boundary loops
    meeting at a single point, which is the Right-ear defect.
    """
    census = edge_census(vertices, polygons)
    touching = Counter()
    for (a, b), degree in census["_degrees"].items():
        if degree == EDGE_BOUNDARY:
            touching[a] += 1
            touching[b] += 1
    found = sorted(point for point, n in touching.items()
                   if n != CLEAN_BOUNDARY_DEGREE)
    return {
        "boundary_vertices": len(touching),
        "junction_count": len(found),
        "junctions": [list(p) for p in found],
        "boundary_degree": {json.dumps(list(p)): int(touching[p])
                            for p in found},
        "clean": not found,
    }


def components(vertices, polygons) -> dict:
    """Connected components, over COORDINATE-identified vertices.

    Vertex identity is the coordinate, not the index, for the same
    reason face identity is: indices are renumbered by the very
    operation being checked. Coordinates also merge the UV-split
    duplicates a glTF-derived mesh carries, which is what makes "one
    head" a count of heads rather than a count of texture islands.
    """
    points = [_coord(v) for v in vertices]
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for polygon in polygons:
        corners = [points[int(i)] for i in polygon]
        for corner in corners[1:]:
            union(corners[0], corner)

    sizes = Counter()
    for polygon in polygons:
        sizes[find(points[int(polygon[0])])] += 1
    ordered = sorted(sizes.values(), reverse=True)
    return {
        "count": len(ordered),
        "face_counts": ordered[:16],
        "largest_faces": ordered[0] if ordered else 0,
        "identified_by": "vertex coordinate, not vertex index",
    }


def loose_geometry(vertices, polygons, edges=None) -> dict:
    """Vertices in no face, and edges carried by no face.

    `edges` is the mesh's own edge list. When it is absent the loose
    EDGE count is UNMEASURED and says so; it is never reported as zero,
    because "the dump carried no edges" and "there are no loose edges"
    are different facts and only one of them is evidence.
    """
    points = [_coord(v) for v in vertices]
    used = {int(i) for polygon in polygons for i in polygon}
    loose_vertices = sorted(set(range(len(points))) - used)

    face_edges = set()
    for polygon in polygons:
        corners = [points[int(i)] for i in polygon]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            face_edges.add((a, b) if a <= b else (b, a))

    if edges is None:
        loose_edges, measured = None, False
    else:
        loose_edges = []
        for edge in edges:
            a, b = points[int(edge[0])], points[int(edge[1])]
            if ((a, b) if a <= b else (b, a)) not in face_edges:
                loose_edges.append([list(a), list(b)])
        measured = True

    return {
        "loose_vertices": len(loose_vertices),
        "loose_vertex_coordinates": [list(points[i])
                                     for i in loose_vertices[:32]],
        "loose_edges": (len(loose_edges) if measured
                        else "UNMEASURED_NO_EDGE_LIST_IN_DUMP"),
        "loose_edge_coordinates": (loose_edges[:32] if measured else []),
        "edges_measured": measured,
        "clean": (not loose_vertices) and measured and not loose_edges,
    }


def contains_point(points, wanted, tolerance) -> dict:
    """Is `wanted` among `points`, within `tolerance` metres?"""
    target = tuple(float(c) for c in wanted)
    best, best_distance = None, None
    for point in points:
        distance = sum((float(a) - b) ** 2
                       for a, b in zip(point, target)) ** 0.5
        if best_distance is None or distance < best_distance:
            best, best_distance = list(point), distance
    return {
        "wanted": list(target),
        "nearest": best,
        "distance_m": best_distance,
        "found": best_distance is not None and best_distance <= tolerance,
        "tolerance_m": tolerance,
    }


def digest(counter) -> str:
    """A stable digest of a face multiset, for receipts."""
    payload = sorted((list(map(list, key)), int(n))
                     for key, n in counter.items())
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def compare(*, before_vertices, before_polygons, after_vertices,
            after_polygons, selection, protected=None,
            expected_removed=None, expect_junction=None,
            junction_tolerance_m=1e-6, after_edges=None,
            expect_components=None,
            require_no_loose_geometry=False) -> dict:
    """The whole comparison. Returns a verdict row; decides by refusal.

    `protected` maps a region name to face indices ON THE BEFORE MESH.
    Every protected face must survive with unchanged coordinates and
    unchanged multiplicity.
    """
    if not before_polygons:
        raise RemovalRefusal("the BEFORE mesh has no faces")
    if not after_polygons:
        raise RemovalRefusal(
            "the AFTER mesh has no faces; that is not a removal, it is "
            "an erasure")

    before = face_census(before_vertices, before_polygons)
    after = face_census(after_vertices, after_polygons)
    selected = selection_keys(before_vertices, before_polygons, selection)

    refusals = []

    if expected_removed is not None and len(selection) != int(
            expected_removed):
        refusals.append(
            "the selection carries %d faces and the contract freezes %d"
            % (len(selection), int(expected_removed)))

    missing_from_before = {k: n for k, n in selected.items()
                           if before[k] < n}
    if missing_from_before:
        refusals.append(
            "%d selected face(s) are not present in the BEFORE mesh at the "
            "multiplicity selected; the selection was not resolved against "
            "this mesh" % len(missing_from_before))

    wanted_after = before - selected
    surplus = after - wanted_after
    shortfall = wanted_after - after

    # SURVIVAL IS A CLASSIFICATION OF SURPLUS, NOT A SEPARATE TEST.
    # Asking whether a selected key is merely PRESENT afterwards is
    # wrong wherever the mesh carries that face twice on purpose:
    # removing one authorised copy leaves the other standing, and a
    # presence test would refuse a correct operation. What is surplus is
    # what the operation cannot account for, and the part of it that was
    # selected is the part that survived.
    survived_selection = Counter(
        {k: min(n, selected[k]) for k, n in surplus.items()
         if selected[k] > 0})
    unexplained = surplus - survived_selection

    if survived_selection:
        refusals.append(
            "%d SELECTED face(s) are still present after the removal"
            % sum(survived_selection.values()))
    if unexplained:
        refusals.append(
            "%d face(s) exist AFTER that the operation does not account "
            "for -- either a surviving face MOVED (a moved face reads as "
            "one missing key and one surplus key), or geometry was added"
            % sum(unexplained.values()))
    if shortfall:
        refusals.append(
            "%d unselected face(s) went missing; the operation removed "
            "more than the frozen selection" % sum(shortfall.values()))

    removed_total = sum((before - after).values())
    if expected_removed is not None and removed_total != int(
            expected_removed):
        refusals.append(
            "%d face(s) actually left the mesh and the contract freezes "
            "%d; what the selection NAMES and what the operation REMOVED "
            "are two different measurements"
            % (removed_total, int(expected_removed)))

    protected_rows = {}
    for name, indices in sorted((protected or {}).items()):
        if not list(indices):
            protected_rows[name] = {"faces": 0, "intact": True,
                                    "lost_faces": 0,
                                    "overlaps_selection": 0,
                                    "note": "region is empty"}
            continue
        keys = selection_keys(before_vertices, before_polygons, indices)
        touched = {k: n for k, n in keys.items() if after[k] < n}
        overlap = {k: n for k, n in keys.items() if selected[k] > 0}
        protected_rows[name] = {
            "faces": sum(keys.values()),
            "intact": not touched,
            "lost_faces": sum(touched.values()),
            "overlaps_selection": sum(overlap.values()),
        }
        if touched:
            refusals.append(
                "protected region %r lost %d face(s)"
                % (name, sum(touched.values())))
        if overlap:
            refusals.append(
                "protected region %r shares %d face(s) with the selection"
                % (name, sum(overlap.values())))

    after_components = components(after_vertices, after_polygons)
    if expect_components is not None and \
            after_components["count"] != int(expect_components):
        refusals.append(
            "the AFTER mesh has %d connected component(s) and the gate "
            "requires %d; face counts %r"
            % (after_components["count"], int(expect_components),
               after_components["face_counts"][:8]))

    after_loose = loose_geometry(after_vertices, after_polygons, after_edges)
    if require_no_loose_geometry:
        if after_loose["loose_vertices"]:
            refusals.append(
                "the AFTER mesh carries %d loose vertex/vertices "
                "belonging to no face" % after_loose["loose_vertices"])
        if not after_loose["edges_measured"]:
            refusals.append(
                "loose EDGES are UNMEASURED because the mesh dump carried "
                "no edge list; zero loose geometry cannot be asserted")
        elif after_loose["loose_edges"]:
            refusals.append(
                "the AFTER mesh carries %d loose edge(s) belonging to no "
                "face" % after_loose["loose_edges"])

    after_junctions = junctions(after_vertices, after_polygons)
    junction_row = None
    if expect_junction is not None:
        junction_row = contains_point(
            [tuple(p) for p in after_junctions["junctions"]],
            expect_junction, junction_tolerance_m)
        if not junction_row["found"]:
            refusals.append(
                "the named Right-ear junction %r is not reproduced in the "
                "AFTER mesh; nearest boundary junction is %r at %s m"
                % (list(expect_junction), junction_row["nearest"],
                   junction_row["distance_m"]))

    return {
        "schema": SCHEMA,
        "verdict": "REFUSED" if refusals else "VERIFIED",
        "refusals": refusals,
        "faces_before": sum(before.values()),
        "faces_after": sum(after.values()),
        "faces_selected": sum(selected.values()),
        "faces_removed": removed_total,
        "removed_exactly_the_selection": (
            not surplus and not shortfall and not survived_selection),
        "unselected_faces_removed": sum(shortfall.values()),
        "unselected_faces_moved_or_added": sum(surplus.values()),
        "selected_faces_surviving": sum(survived_selection.values()),
        "faces_unexplained": sum(unexplained.values()),
        "protected": protected_rows,
        "components_after": after_components,
        "loose_after": after_loose,
        "edges_before": {k: v for k, v in edge_census(
            before_vertices, before_polygons).items() if k != "_degrees"},
        "edges_after": {k: v for k, v in edge_census(
            after_vertices, after_polygons).items() if k != "_degrees"},
        "junctions_after": {k: v for k, v in after_junctions.items()},
        "named_junction": junction_row,
        "digests": {"before": digest(before), "after": digest(after),
                    "selection": digest(selected),
                    "expected_after": digest(wanted_after)},
        "approves": ("NOTHING. This is a host-side face census. It runs no "
                     "Blender and it is not Gary's visual approval."),
    }


def newell_normal(points) -> tuple:
    """A polygon's normal, from its corners alone. No Blender."""
    nx = ny = nz = 0.0
    for a, b in zip(points, points[1:] + points[:1]):
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    length = (nx * nx + ny * ny + nz * nz) ** 0.5
    if length == 0.0:
        return (0.0, 0.0, 0.0)
    return (nx / length, ny / length, nz / length)


def opposed_neighbours(vertices, polygons) -> tuple:
    """Edge-sharing faces that face opposite ways: a crumple.

    Measured on ONE mesh, so the same function can measure the input and
    the output and the two numbers are comparable by construction.
    """
    from collections import defaultdict

    points = [_coord(v) for v in vertices]
    normals = [newell_normal([list(points[int(i)]) for i in poly])
               for poly in polygons]
    edges = defaultdict(list)
    for index, poly in enumerate(polygons):
        corners = [points[int(i)] for i in poly]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            edges[(a, b) if a <= b else (b, a)].append(index)
    opposed, interior = [], 0
    for faces in edges.values():
        if len(faces) == 2:
            interior += 1
            if sum(x * y for x, y in zip(normals[faces[0]],
                                         normals[faces[1]])) < 0.0:
                opposed.append(faces)
    return opposed, interior


def reshape(*, before_vertices, before_polygons, after_vertices,
            after_polygons, expect_unmoved=(), max_travel_mm=None,
            require_moved=True) -> dict:
    """The comparison for an operation that MOVES vertices.

    A removal is checked by face multiset, where coordinates are the
    identity. A refit is the opposite operation: every coordinate is
    meant to change and the CONNECTIVITY is what must survive. Using the
    multiset here would report every face missing and every face new,
    which is true and useless.

    So the invariant is exact and different: the polygon list must be
    identical, element for element, in order and in winding; the vertex
    count must be unchanged; and no face may turn inside out.
    """
    if len(before_vertices) != len(after_vertices):
        raise RemovalRefusal(
            "the vertex count changed from %d to %d; a reshape adds and "
            "removes nothing"
            % (len(before_vertices), len(after_vertices)))
    if len(before_polygons) != len(after_polygons):
        raise RemovalRefusal(
            "the polygon count changed from %d to %d"
            % (len(before_polygons), len(after_polygons)))

    refusals = []
    differing = [i for i, (a, b) in
                 enumerate(zip(before_polygons, after_polygons))
                 if [int(v) for v in a] != [int(v) for v in b]]
    if differing:
        refusals.append(
            "%d polygon(s) changed their vertices or their winding, "
            "first at index %d; connectivity is what a reshape keeps"
            % (len(differing), differing[0]))

    travel, moved = [], 0
    for a, b in zip(before_vertices, after_vertices):
        distance = sum((float(x) - float(y)) ** 2
                       for x, y in zip(a, b)) ** 0.5 * 1000.0
        travel.append(distance)
        if distance > 0.0:
            moved += 1
    if require_moved and moved == 0:
        refusals.append(
            "not one vertex moved; an operation that re-authors a surface "
            "and moves nothing has not re-authored anything")

    frozen = sorted({int(i) for i in expect_unmoved})
    disturbed = [i for i in frozen if travel[i] > 0.0]
    if disturbed:
        refusals.append(
            "%d vertex/vertices that had to stay still moved, the worst "
            "by %.6f mm" % (len(disturbed),
                            max(travel[i] for i in disturbed)))

    if max_travel_mm is not None:
        far = [i for i, d in enumerate(travel) if d > float(max_travel_mm)]
        if far:
            refusals.append(
                "%d vertex/vertices travelled further than %.3f mm, the "
                "worst %.3f mm" % (len(far), float(max_travel_mm),
                                   max(travel)))

    folded = []
    for index, polygon in enumerate(before_polygons):
        was = newell_normal([[float(c) for c in before_vertices[int(v)]]
                             for v in polygon])
        now = newell_normal([[float(c) for c in after_vertices[int(v)]]
                             for v in after_polygons[index]])
        if sum(x * y for x, y in zip(was, now)) < 0.0:
            folded.append(index)

    # THE REFUSAL IS ON THE CRUMPLE, NOT ON THE REORIENTATION, and this
    # is a correction. The first version refused whenever a face's normal
    # reversed against the BEFORE mesh -- which is the wrong question for
    # a reshape whose entire purpose is to replace the old shape. A face
    # is allowed to end up pointing somewhere quite different.
    #
    # What is never allowed is two faces that SHARE AN EDGE facing
    # opposite ways, because that is a crumple. And even that is judged
    # relatively: the mesh being reshaped can arrive with crumples of its
    # own, and this one does -- Lord Z's scaffold carries 370 such pairs
    # out of 16,505 interior edges before anything touches it. So the
    # test is whether the operation made it WORSE.
    was_opposed, _interior_before = opposed_neighbours(
        before_vertices, before_polygons)
    now_opposed, interior = opposed_neighbours(after_vertices,
                                               after_polygons)
    if len(now_opposed) > len(was_opposed):
        refusals.append(
            "the reshape ADDED %d pair(s) of edge-sharing faces that face "
            "opposite ways: %d before, %d after, out of %d interior edges"
            % (len(now_opposed) - len(was_opposed), len(was_opposed),
               len(now_opposed), interior))

    ordered = sorted(travel)
    def pct(q):
        if not ordered:
            return 0.0
        return round(ordered[min(len(ordered) - 1,
                                 int(q * (len(ordered) - 1)))], 4)

    return {
        "schema": "af-reshape/1",
        "verdict": "REFUSED" if refusals else "VERIFIED",
        "refusals": refusals,
        "vertices": len(after_vertices),
        "polygons": len(after_polygons),
        "connectivity_identical": not differing,
        "polygons_changed": len(differing),
        "vertices_moved": moved,
        "vertices_unmoved": len(travel) - moved,
        "travel_mm": {"mean": round(sum(travel) / max(1, len(travel)), 4),
                      "p50": pct(0.50), "p90": pct(0.90),
                      "p99": pct(0.99),
                      "max": round(max(travel) if travel else 0.0, 4)},
        "opposed_neighbour_pairs_before": len(was_opposed),
        "opposed_neighbour_pairs_after": len(now_opposed),
        "made_worse_by": len(now_opposed) - len(was_opposed),
        "interior_edges_checked": interior,
        "reversed_against_the_before_mesh": len(folded),
        "reversed_against_the_before_mesh_decides": False,
        "folded_faces": len(folded),
        "folded_sample": folded[:16],
        "frozen_vertices_checked": len(frozen),
        "sampling": "none; every vertex and every polygon is compared",
        "approves": "NOTHING.",
    }


def require(**kwargs) -> dict:
    """`compare`, but a refusal raises."""
    row = compare(**kwargs)
    if row["verdict"] != "VERIFIED":
        raise RemovalRefusal("; ".join(row["refusals"]))
    return row
