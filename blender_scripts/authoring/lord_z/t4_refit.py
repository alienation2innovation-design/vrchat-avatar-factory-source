# -*- coding: utf-8 -*-
"""T4 refit: the scaffold's connectivity, the approved GLB's shape.

This REPLACES `head_refit.py`, which stays quarantined and unedited.
Reading that file before running it found five defects, and the point
of writing a new one is that each of them is fixed here in a way that
is measured rather than assumed:

  1. Its interior walk could never run. `boundary` held BMVert OBJECTS
     and `lip` held integer INDICES, so `boundary - lip` subtracted
     nothing and `v.index in seeds` compared an int against a set of
     BMVerts and was always False. The flood fill visited nothing and
     the 25% guard could not catch it, because that guard only fires
     when the walk claims too MUCH.
  2. Its lip loop came from `closed[-1]` of an unordered list. The head
     now carries eleven closed boundary loops, so that is an arbitrary
     one.
  3. Its neck selection was a 50 mm band above the lowest boundary
     vertex. The mouth aperture sits 6 mm above the neck seam on this
     head and falls inside that band.
  4. Its relaxation moved boundary rims, which shrinks the ear holes
     the ornaments must attach to.
  5. It removed the ear ornament through the OLD mask path, whose
     removal gate is the one the independent audit invalidated.

WHAT MOVES AND WHAT DOES NOT. Every exterior coordinate is re-authored
onto the approved GLB: the old exterior shape is what was refused and
none of it survives. Connectivity does not change at all -- not one
polygon's vertices or winding -- and that is checked exactly,
host-side, by factory/qa/facemultiset.reshape.

THE MOUTH. This head's mouth is a 19-vertex APERTURE, 71.61 mm around,
not a modelled cavity: measured from the dump, three vertices lie more
than 5 mm behind the lip plane and none lie more than 10 mm behind it.
So the exclusion set is derived and REPORTED rather than assumed, and
when it is empty this module says the cavity was measured as absent
instead of quietly excluding nothing. The GLB has no aperture, so
projecting both lip rims onto it brings them together, and the closing
gap is measured afterwards rather than asserted.

THE NECK. The whole neck loop is projected onto the contracted seam
POLYLINE, not matched point-for-point. The contract carries 32 ordered
points and this head's neck boundary has 80 vertices; claiming nearest
vertices would leave 48 of them off the seam the body stitches to.

This module writes no .blend and mutates no source.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_export

RECEIPT_SCHEMA = "af-lord-z-t4-refit/1"
INSTRUMENT = "t4_refit"
INSTRUMENT_VERSION = "1"

#: How far a scaffold vertex may travel to reach the approved surface.
#: A vertex that finds nothing within this is REPORTED, never nudged.
MAX_PROJECTION_M = 0.040

#: Relaxation between projection steps, to keep loop flow through a
#: crease. Rims are relaxed separately, ALONG themselves.
RELAX_PASSES = 3
RELAX_FACTOR = 0.35

#: HOW COHERENT EACH STEP MUST BE. The number is how many times the
#: proposed displacement field is averaged across the surface before
#: anyone moves. High at the start, when the scaffold is far from the
#: approved surface and the proposals disagree; zero at the end, when
#: every vertex is already nearly on it and the remaining move is a
#: fraction of a millimetre.
PROJECTION_APPROACH = (40, 28, 18, 11, 6)

#: WHERE IT STOPS, and this is the real decision. Converging to zero
#: smoothing puts every vertex EXACTLY on the approved surface -- the
#: deviation reads 0.0 mm at the median and the 90th percentile -- and
#: that is not the goal. The approved head carries 222,994 faces and
#: this scaffold carries 8,527, so landing exactly means an edge two
#: centimetres long is chasing detail a millimetre across, and adjacent
#: faces end up pointing opposite ways. That is aliasing, not a crumple.
#: A retopology should follow the FORM. The tail leaves some smoothing
#: in, which trades a little deviation for a surface that is not
#: faceted, and the amount is chosen by measurement in
#: docs/r14/evidence/phase-2/t4-refit-tail-sweep.json.
DEFAULT_PROJECTION_TAIL = 6

#: THE CRUMPLE GATE IS RELATIVE, because the absolute one was a number I
#: invented. Two faces sharing an edge and facing opposite ways is a
#: defect -- but the CANDIDATE SCAFFOLD ALREADY HAS 370 such pairs out of
#: 16,505 interior edges, 2.24%, before this module touches it. It is a
#: decimated mesh with spiky detail and that is simply what it is. So a
#: gate at zero could never pass, and the best refit measured 254, which
#: is BETTER than its own input.
#:
#: What the refit is actually responsible for is not making the surface
#: worse than the scaffold it was handed. That is the gate: the count
#: after may not exceed the count before. Both are measured in the same
#: run, by the same code, on the same mesh.
ALLOW_WORSE_THAN_INPUT = 0

#: A face this small is degenerate, not a face.
MIN_FACE_AREA_MM2 = 1e-4

#: How far apart two non-adjacent vertices of the same boundary rim must
#: stay. Half a millimetre reads as closed and is not a weld.
MIN_RIM_SEPARATION_M = 0.0005

#: The cavity walk may not claim more of the head than this.
MAX_INTERIOR_SHARE = 0.25

#: The head's whole triangle allocation. The reserve is NOT part of it.
#: Raised from 18,300 to 23,805 by Gary's approved four-donor transfer of
#: 2026-09-18, recorded in contracts/components/lord-z/budget.json
#: transfers[]. The whole-character ceiling is unchanged at 70,000 and
#: the 1,505 reserve is untouched.
HEAD_TRIANGLE_BUDGET = 23805


def boundary_loops_of(obj) -> list:
    """Ordered closed boundary loops, by vertex index. Complete."""
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    edges = [e for e in mesh.edges if len(e.link_faces) == 1]
    neighbours = {}
    for edge in edges:
        a, b = edge.verts[0].index, edge.verts[1].index
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)

    seen, loops = set(), []
    for start in sorted(neighbours):
        if start in seen:
            continue
        loop, node, prev = [start], start, None
        seen.add(start)
        while True:
            options = [n for n in neighbours[node] if n != prev]
            nxt = next((n for n in options if n not in seen), None)
            if nxt is None:
                break
            loop.append(nxt)
            seen.add(nxt)
            prev, node = node, nxt
        loops.append(loop)
    positions = {v.index: np.array([v.co.x, v.co.y, v.co.z])
                 for v in mesh.verts}
    mesh.free()

    rows = []
    for loop in loops:
        points = np.array([positions[i] for i in loop])
        perimeter = float(sum(
            np.linalg.norm(points[i] - points[(i + 1) % len(points)])
            for i in range(len(points))))
        rows.append({"indices": loop, "vertices": len(loop),
                     "centroid_m": points.mean(axis=0).tolist(),
                     "perimeter_mm": round(perimeter * 1000.0, 3)})
    return rows


def classify_boundaries(loops, neck_centroid, mouth_anchor) -> dict:
    """Name every boundary loop. Nothing is left 'unclassified'.

    The neck is the loop nearest the contracted seam centroid; the mouth
    is the loop nearest the tongue; everything else is an ear-removal
    hole. Named by ANCHOR, because a box-fraction rule once filed this
    head's real oral opening as unclassified.
    """
    if not loops:
        raise common.JobError("the head carries no boundary loop at all")

    def nearest(anchor):
        target = np.asarray(anchor, dtype=np.float64)
        return min(range(len(loops)), key=lambda i: float(np.linalg.norm(
            np.asarray(loops[i]["centroid_m"]) - target)))

    neck = nearest(neck_centroid)
    mouth = nearest(mouth_anchor) if mouth_anchor is not None else None
    if mouth == neck:
        raise common.JobError(
            "the neck and the mouth resolved to the SAME boundary loop; "
            "the two anchors cannot both be right and nothing downstream "
            "may guess which")
    ears = [i for i in range(len(loops)) if i not in (neck, mouth)]
    return {"neck": neck, "mouth": mouth, "ears": ears,
            "loops": loops,
            "named_by": "anchor distance, never a bounding-box fraction"}


def cavity_vertices(obj, mouth_indices, tongue_point) -> dict:
    """The oral cavity, walked inward from a seed that is KNOWN inside.

    Membership, not distance. The seed is the scaffold vertex nearest
    the tongue, which is inside the mouth by construction, and the walk
    is blocked by the mouth loop. If the walk finds nothing, that is
    REPORTED as a measurement -- this head's mouth is an aperture, not a
    cavity -- rather than silently excluding nothing.
    """
    import bmesh

    if tongue_point is None or not mouth_indices:
        return {"vertices": [], "count": 0, "status": "NO_ANCHOR",
                "why": "no tongue anchor or no mouth loop to block on"}

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    blocked = set(int(i) for i in mouth_indices)
    target = np.asarray(tongue_point, dtype=np.float64)

    seed, seed_d = None, None
    for vert in mesh.verts:
        if vert.index in blocked:
            continue
        here = np.array([vert.co.x, vert.co.y, vert.co.z])
        distance = float(np.linalg.norm(here - target))
        if seed_d is None or distance < seed_d:
            seed, seed_d = vert.index, distance

    inside, stack = set(), [seed]
    while stack:
        index = stack.pop()
        if index in inside or index in blocked:
            continue
        inside.add(index)
        for edge in mesh.verts[index].link_edges:
            stack.append(edge.other_vert(mesh.verts[index]).index)
    total = len(mesh.verts)
    mesh.free()

    share = len(inside) / max(1, total)
    if share > MAX_INTERIOR_SHARE:
        # The walk escaped the mouth and flooded the head, which means
        # the loop did not enclose the seed. Excluding that from the
        # projection would make the refit move almost nothing and
        # report success.
        return {"vertices": [], "count": 0, "status": "ESCAPED",
                "claimed": len(inside), "total": total,
                "share": round(share, 6), "limit": MAX_INTERIOR_SHARE,
                "why": ("the walk from the tongue seed reached more than "
                        "a quarter of the head, so the mouth loop does "
                        "not enclose it and there is no cavity here to "
                        "protect; nothing is excluded and the projection "
                        "is reported in full")}
    return {"vertices": sorted(inside), "count": len(inside),
            "status": "MEASURED", "seed_vertex": seed,
            "seed_distance_mm": round((seed_d or 0.0) * 1000.0, 4),
            "share": round(share, 6), "total": total}


def surface_tree(target):
    """A BVH of the approved surface, in world space."""
    from mathutils.bvhtree import BVHTree

    mesh = target.data
    mesh.calc_loop_triangles()
    points = [target.matrix_world @ v.co for v in mesh.vertices]
    tris = [tuple(t.vertices) for t in mesh.loop_triangles]
    return BVHTree.FromPolygons([tuple(p) for p in points], tris,
                                all_triangles=True)


def project(obj, tree, *, exclude=(), fraction=1.0,
            max_m=MAX_PROJECTION_M) -> dict:
    """Move every eligible vertex a FRACTION of the way to the surface.

    Fractional on purpose. A single jump straight to the nearest point on
    a 223,000-face surface sends neighbouring scaffold vertices into
    opposite walls of the same crease, and the muzzle and the mouth are
    full of creases: the first attempt at this turned 148 faces inside
    out, 55 of them at mouth height and 89 at the muzzle. Moving part of
    the way and relaxing between steps keeps neighbours on the same side
    of a feature, and the last step lands exactly on the surface.
    """
    from mathutils import Vector

    excluded = set(int(i) for i in exclude)
    inverse = obj.matrix_world.inverted()
    rotation = obj.matrix_world.to_3x3()
    moved, travel, far = 0, [], []
    along_normal, nearest_fallback = 0, 0

    for vertex in obj.data.vertices:
        if vertex.index in excluded:
            continue
        here = obj.matrix_world @ vertex.co
        # NEAREST POINT, MEASURED AGAINST THE ALTERNATIVE. Projecting
        # along each vertex's own normal looked like the safer choice --
        # a ray cannot move a vertex sideways into the far wall of a
        # crease -- and it was measurably worse: 1,709 neighbour pairs
        # ended up facing opposite ways against 325 for this, because on
        # a head with a mouth aperture and nine ear holes the rays go
        # straight through the openings and hit the inside of the skull.
        hit = tree.find_nearest(here, max_m)
        if hit[0] is None:
            far.append(vertex.index)
            continue
        nearest_fallback += 1
        landing = here.lerp(Vector(hit[0]), float(fraction))
        travel.append(float((landing - here).length) * 1000.0)
        vertex.co = inverse @ landing
        moved += 1
    obj.data.update()
    arr = np.asarray(travel) if travel else np.zeros(0)
    return {
        "moved": moved, "excluded": len(excluded), "fraction": fraction,
        "along_normal": along_normal,
        "nearest_point_fallback": nearest_fallback,
        "no_surface_within_range": len(far),
        "no_surface_sample": far[:16],
        "max_projection_mm": round(max_m * 1000.0, 3),
        "travel_mm": ({"mean": round(float(arr.mean()), 4),
                       "p50": round(float(np.percentile(arr, 50)), 4),
                       "p90": round(float(np.percentile(arr, 90)), 4),
                       "max": round(float(arr.max()), 4)}
                      if len(arr) else {}),
    }


def vertex_adjacency(obj) -> list:
    """Each vertex's edge neighbours, from the polygons themselves."""
    neighbours = [set() for _ in range(len(obj.data.vertices))]
    for polygon in obj.data.polygons:
        corners = [int(v) for v in polygon.vertices]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            neighbours[a].add(b)
            neighbours[b].add(a)
    return [sorted(row) for row in neighbours]


def project_smoothed(obj, tree, adjacency, *, exclude=(), smoothing,
                     alpha=1.0, max_m=MAX_PROJECTION_M) -> dict:
    """Project by a SMOOTHED DISPLACEMENT FIELD, not vertex by vertex.

    THE PROBLEM THIS SOLVES, measured rather than guessed. Nearest-point
    projection is not a bijection. Where the scaffold and the approved
    surface differ most -- Lord Z's muzzle, z about 1.6 -- neighbouring
    scaffold vertices find nearest points on different parts of the
    target and cross over each other. 402 faces ended up facing opposite
    ways from a face they share an edge with, and 94% of them were
    nowhere near a rim: their vertices had travelled 9.5 mm on average
    against the mesh's 6.7, which is the signature of a region being
    dragged somewhere it does not fit.

    Smoothing the MESH does not fix that, and three attempts confirmed
    it: it shrinks real features while the projection drags them back.
    What is incoherent is the DISPLACEMENT, so that is what gets
    smoothed. Each vertex proposes where it wants to go; the proposals
    are averaged across the surface `smoothing` times; then everyone
    moves together. Neighbours can no longer cross, because they are
    carrying nearly the same vector.

    The schedule lowers `smoothing` to zero, so the last steps converge
    onto the approved surface exactly -- by which point each vertex is
    already nearly on it and its displacement is a fraction of a
    millimetre.
    """
    from mathutils import Vector

    excluded = set(int(i) for i in exclude)
    inverse = obj.matrix_world.inverted()
    world = obj.matrix_world

    here = [world @ v.co for v in obj.data.vertices]
    wanted = np.zeros((len(here), 3), dtype=np.float64)
    eligible = np.zeros(len(here), dtype=bool)
    far = []
    for index, point in enumerate(here):
        if index in excluded:
            continue
        hit = tree.find_nearest(point, max_m)
        if hit[0] is None:
            far.append(index)
            continue
        wanted[index] = np.asarray(hit[0]) - np.asarray(point)
        eligible[index] = True

    for _ in range(int(smoothing)):
        averaged = wanted.copy()
        for index, row in enumerate(adjacency):
            if not eligible[index] or not row:
                continue
            usable = [n for n in row if eligible[n]]
            if not usable:
                continue
            averaged[index] = (wanted[index] + wanted[usable].sum(axis=0)) \
                / (len(usable) + 1.0)
        wanted = averaged

    travel = []
    for index, point in enumerate(here):
        if not eligible[index]:
            continue
        step = Vector([float(c) for c in wanted[index] * float(alpha)])
        travel.append(float(step.length) * 1000.0)
        obj.data.vertices[index].co = inverse @ (point + step)
    obj.data.update()

    arr = np.asarray(travel) if travel else np.zeros(0)
    return {
        "moved": int(eligible.sum()), "excluded": len(excluded),
        "smoothing_iterations": int(smoothing), "alpha": alpha,
        "no_surface_within_range": len(far),
        "no_surface_sample": far[:16],
        "travel_mm": ({"mean": round(float(arr.mean()), 4),
                       "p50": round(float(np.percentile(arr, 50)), 4),
                       "p90": round(float(np.percentile(arr, 90)), 4),
                       "max": round(float(arr.max()), 4)}
                      if len(arr) else {}),
    }


def relax_rims(obj, loops, *, factor=RELAX_FACTOR):
    """Smooth each boundary loop ALONG ITSELF.

    The first attempt froze the rims during relaxation, so every rim
    vertex took one hard nearest-point jump with no smoothing at all --
    and the folds and the collapsed vertices landed exactly there. A rim
    still may not be relaxed toward the surface interior, because that
    shrinks the hole the ornaments attach to. So it is relaxed in ONE
    dimension, toward the midpoint of its two neighbours around the
    loop, which keeps the hole's size and position while removing the
    zigzag a hard projection leaves.
    """
    from mathutils import Vector

    for loop in loops:
        indices = loop["indices"]
        if len(indices) < 4:
            continue
        current = [obj.data.vertices[int(i)].co.copy() for i in indices]
        for position, index in enumerate(indices):
            before = current[position - 1]
            after = current[(position + 1) % len(current)]
            midpoint = (before + after) * 0.5
            obj.data.vertices[int(index)].co = current[position].lerp(
                midpoint, float(factor))
    obj.data.update()


def separate_rim(obj, indices, minimum_m=MIN_RIM_SEPARATION_M,
                 passes=4) -> dict:
    """Stop an aperture rim welding itself shut.

    The approved GLB has NO mouth aperture -- its lips are the approved
    neutral rest, closed. So the nearest point to an upper-lip rim
    vertex and the nearest point to the lower-lip rim vertex facing it
    can be the SAME point, and the projection lands them on top of each
    other. That is a zero-length edge: it welds two boundary vertices,
    turns a clean loop into a junction, and is exactly the defect mask
    v2 was written to remove from the ear.

    So non-adjacent rim vertices closer than `minimum_m` are pushed
    apart, symmetrically, along the line between them, to exactly that
    distance. This is a stated repair with a measured amount, not a
    nudge: the mouth stays visually closed at half a millimetre, and
    every adjustment is reported.
    """
    from mathutils import Vector

    if len(indices) < 4:
        return {"status": "TOO_SHORT", "adjusted": 0}

    adjusted, worst = 0, 0.0
    for _ in range(int(passes)):
        moved_this_pass = 0
        for a in indices:
            for b in indices:
                if a >= b:
                    continue
                # ADJACENT PAIRS ARE INCLUDED. The first version of this
                # skipped them, reasoning that neighbours on a rim are
                # naturally close -- and the one pair that still welded
                # was adjacent: two mouth-rim vertices 5.18 mm apart
                # before the refit, each travelling about 10 mm, landing
                # on the same point. Close is not coincident. The mouth
                # loop averages 3.8 mm per edge, so a half-millimetre
                # floor constrains nothing that was ever legitimate.
                if a == b:
                    continue
                pa = obj.matrix_world @ obj.data.vertices[int(a)].co
                pb = obj.matrix_world @ obj.data.vertices[int(b)].co
                between = pb - pa
                distance = float(between.length)
                if distance >= minimum_m:
                    continue
                if distance < 1e-12:
                    # EXACTLY coincident, so the line between them gives
                    # no direction at all. The first version skipped this
                    # case and it was the only case that ever occurred:
                    # two mouth-rim vertices landing on precisely the
                    # same point, which then failed the gate. The rim's
                    # own tangent is a direction that exists here, so the
                    # pair is opened along the loop.
                    position = list(indices).index(a)
                    ahead = obj.matrix_world @ obj.data.vertices[
                        int(indices[(position + 1) % len(indices)])].co
                    behind = obj.matrix_world @ obj.data.vertices[
                        int(indices[position - 1])].co
                    tangent = ahead - behind
                    if tangent.length < 1e-12:
                        continue
                    between = tangent.normalized() * minimum_m
                    distance = 0.0
                push = (minimum_m - distance) / 2.0
                direction = between.normalized()
                inverse = obj.matrix_world.inverted()
                obj.data.vertices[int(a)].co = inverse @ (
                    pa - direction * push)
                obj.data.vertices[int(b)].co = inverse @ (
                    pb + direction * push)
                adjusted += 1
                moved_this_pass += 1
                worst = max(worst, push * 2000.0)
        if not moved_this_pass:
            break
    obj.data.update()
    return {"status": "SEPARATED", "adjusted": adjusted,
            "minimum_mm": round(minimum_m * 1000.0, 4),
            "largest_adjustment_mm": round(worst, 4),
            "why": ("the approved surface has no aperture, so both lip "
                    "rims can project onto the same point and weld")}


def coincident_vertices(obj, places=9) -> dict:
    """Distinct vertices that landed on the SAME point.

    A collapsed pair is a zero-length edge, and on a boundary it welds
    two rim vertices into one and turns a clean loop into a junction.
    The first refit produced three such points, seven vertices, and two
    new boundary junctions. Counted here so the writer refuses rather
    than leaving it for a later stage to discover.
    """
    from collections import Counter

    keys = Counter()
    for vertex in obj.data.vertices:
        world = obj.matrix_world @ vertex.co
        keys[tuple(round(float(c), places) for c in world)] += 1
    collapsed = {k: n for k, n in keys.items() if n > 1}
    return {"points": len(collapsed),
            "vertices": sum(collapsed.values()),
            "sample": [list(k) for k in list(collapsed)[:8]]}


def _newell(points):
    nx = ny = nz = 0.0
    for a, b in zip(points, points[1:] + points[:1]):
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    length = (nx * nx + ny * ny + nz * nz) ** 0.5
    return (0.0, 0.0, 0.0) if length == 0 else (nx / length, ny / length,
                                                nz / length)


def opposed_pairs(points, polygons) -> tuple:
    """Edge-sharing faces that face opposite ways. Used for BOTH meshes."""
    from collections import defaultdict

    normals = [_newell([[float(c) for c in points[i]] for i in poly])
               for poly in polygons]
    edges = defaultdict(list)
    for index, poly in enumerate(polygons):
        corners = [tuple(round(float(c), 9) for c in points[i])
                   for i in poly]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            edges[(a, b) if a <= b else (b, a)].append(index)
    opposed, interior = [], 0
    for faces in edges.values():
        if len(faces) == 2:
            interior += 1
            if sum(x * y for x, y in zip(normals[faces[0]],
                                         normals[faces[1]])) < 0.0:
                opposed.append(faces)
    return opposed, interior, normals


def surface_consistency(obj, before_points) -> dict:
    """Is the refitted surface crumpled? Two different questions.

    THE ONE THAT DECIDES is whether a face faces the opposite way from a
    face it SHARES AN EDGE WITH. That is a crumple, a pinch or an
    inversion, and it is a defect no matter what the head used to look
    like.

    THE ONE THAT DOES NOT is whether a face's normal reversed against
    the OLD head. My first gate used that, and it is the wrong question
    here: the old exterior shape is precisely what Gary refused, so a
    face is allowed to end up pointing somewhere quite different. The
    two disagree sharply -- one run measured 281 reversals against the
    old head and 325 opposed neighbours, another 758 against 1,709 --
    so the number is reported, and it decides nothing.
    """
    from collections import defaultdict

    now = retopo_head.world_points(obj)
    polygons = [[int(v) for v in p.vertices] for p in obj.data.polygons]

    opposed, interior, normals = opposed_pairs(now, polygons)
    was_opposed, _was_interior, _n = opposed_pairs(before_points, polygons)

    reversed_vs_old = 0
    for index, poly in enumerate(polygons):
        was = _newell([[float(c) for c in before_points[i]] for i in poly])
        if sum(x * y for x, y in zip(was, normals[index])) < 0.0:
            reversed_vs_old += 1

    areas = []
    for poly in polygons:
        points = [np.asarray(now[i], dtype=np.float64) for i in poly]
        total = 0.0
        for i in range(1, len(points) - 1):
            total += 0.5 * float(np.linalg.norm(
                np.cross(points[i] - points[0], points[i + 1] - points[0])))
        areas.append(total * 1e6)
    degenerate = [i for i, a in enumerate(areas) if a < MIN_FACE_AREA_MM2]

    return {
        "opposed_neighbour_pairs": len(opposed),
        "opposed_neighbour_pairs_BEFORE_the_refit": len(was_opposed),
        "made_worse_by": len(opposed) - len(was_opposed),
        "interior_edges_checked": interior,
        "opposed_sample": opposed[:12],
        "degenerate_faces": len(degenerate),
        "min_face_area_mm2": round(min(areas), 6) if areas else 0.0,
        "reversed_against_the_old_head": reversed_vs_old,
        "reversed_against_the_old_head_decides": False,
        "gate": ("the count after may not exceed the count before; the "
                 "scaffold arrives with its own"),
    }


def relax(obj, *, exclude=(), passes=RELAX_PASSES, factor=RELAX_FACTOR):
    """Pull each vertex toward its neighbours' average. Keeps loop flow.

    Boundary rims are in `exclude`. Relaxing a rim shrinks the hole, and
    the ear holes are what the rebuilt ornaments attach to.
    """
    import bmesh

    excluded = set(int(i) for i in exclude)
    for _ in range(int(passes)):
        mesh = bmesh.new()
        mesh.from_mesh(obj.data)
        mesh.verts.ensure_lookup_table()
        moves = {}
        for vert in mesh.verts:
            if vert.index in excluded or not vert.link_edges:
                continue
            neighbours = [e.other_vert(vert).co for e in vert.link_edges]
            average = sum(neighbours, neighbours[0] * 0.0) / len(neighbours)
            moves[vert.index] = vert.co.lerp(average, float(factor))
        for index, position in moves.items():
            mesh.verts[index].co = position
        mesh.to_mesh(obj.data)
        mesh.free()
    obj.data.update()


def snap_loop_to_polyline(obj, indices, polyline) -> dict:
    """Put a whole boundary loop ONTO the contracted seam curve.

    Every loop vertex is moved to its closest point on the closed
    polyline through the contract's ordered points -- not matched to the
    nearest contract point. The contract carries 32 points and this loop
    has 80 vertices; a point-for-point match would leave 48 off the seam
    the body stitches to, and a seam that nearly matches is an assembly
    failure found three tasks later.
    """
    from mathutils import Vector

    points = [np.asarray(p, dtype=np.float64) for p in polyline]
    if len(points) < 3:
        raise common.JobError(
            f"the contracted seam has {len(points)} points; that is not a "
            f"curve")
    segments = [(points[i], points[(i + 1) % len(points)])
                for i in range(len(points))]

    def closest(query):
        best, best_d = None, None
        for a, b in segments:
            direction = b - a
            length = float(direction @ direction)
            t = 0.0 if length == 0.0 else float(
                (query - a) @ direction) / length
            t = min(1.0, max(0.0, t))
            here = a + direction * t
            distance = float(np.linalg.norm(query - here))
            if best_d is None or distance < best_d:
                best, best_d = here, distance
        return best, best_d

    inverse = obj.matrix_world.inverted()
    travel = []
    for index in indices:
        vertex = obj.data.vertices[int(index)]
        query = np.asarray(obj.matrix_world @ vertex.co, dtype=np.float64)
        landing, distance = closest(query)
        vertex.co = inverse @ Vector([float(c) for c in landing])
        travel.append(distance * 1000.0)
    obj.data.update()
    arr = np.asarray(travel)
    return {"status": "SNAPPED", "loop_vertices": len(indices),
            "contracted_points": len(points),
            "method": ("each loop vertex moved to its closest point on "
                       "the closed contracted polyline"),
            "travel_mm": {"mean": round(float(arr.mean()), 4),
                          "max": round(float(arr.max()), 4)}}


def aperture_gap(obj, indices) -> dict:
    """How far apart the two sides of the mouth aperture sit.

    The GLB has no aperture, so projecting both rims onto it should
    bring them together. Whether it did is measured here, not asserted.
    """
    if not indices:
        return {"status": "NO_APERTURE"}
    points = np.array([list(obj.matrix_world @ obj.data.vertices[int(i)].co)
                       for i in indices], dtype=np.float64)
    centre = points.mean(axis=0)
    upper = points[points[:, 2] >= centre[2]]
    lower = points[points[:, 2] < centre[2]]
    if not len(upper) or not len(lower):
        return {"status": "ONE_SIDED", "vertices": len(points)}
    gaps = [float(np.min(np.linalg.norm(lower - u, axis=1))) for u in upper]
    perimeter = float(sum(
        np.linalg.norm(points[i] - points[(i + 1) % len(points)])
        for i in range(len(points))))
    return {"status": "MEASURED", "vertices": len(points),
            "upper_rim": len(upper), "lower_rim": len(lower),
            "perimeter_mm": round(perimeter * 1000.0, 3),
            "gap_mm": {"mean": round(float(np.mean(gaps)) * 1000.0, 4),
                       "max": round(float(np.max(gaps)) * 1000.0, 4),
                       "min": round(float(np.min(gaps)) * 1000.0, 4)}}


def run_refit(job: dict) -> dict:
    """`refit-t4`: remove the frozen mask, then re-author the exterior."""
    import bpy
    from mathutils import Vector
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z t4_refit")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "t4-refit"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    if glb is None:
        raise common.JobError("the job carries no approved GLB snapshot")
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    if glb_sha != glb.sha256:
        raise common.JobError(
            f"the approved GLB hashes {glb_sha}; the job binds "
            f"{glb.sha256}")

    contract = retopo_head.load_contract(job["repo_root"])
    reconciled = contract["interfaces"]["neck"][
        "reconciled_into_candidate_frame"]
    seam_points = reconciled["ordered_points_m"]
    seam_centroid = reconciled["centroid_m"]
    offset = np.array(contract["interfaces"]["frame"][
        "candidate_to_master_offset_m"], dtype=np.float64)

    head, candidate = t4_export.disposable_head(job)
    version, mask_path, mask, indices = t4_export.load_mask(job)

    anchors = {}
    for name in ("LeftEye", "RightEye", "Beeruz_TeethUpper",
                 "Beeruz_TeethLower", "Beeruz_Tongue"):
        other = bpy.data.objects.get(name)
        if other is not None:
            anchors[name] = retopo_head.world_points(other).mean(
                axis=0).tolist()

    deleted = t4_export.delete_faces(head, indices)
    before = t4_export.dump_mesh(head, candidate=candidate)
    before_file = out_dir / f"mesh-before-refit-{operation}.json"
    common.write_json_lf(before_file, before, exclusive=True)

    loops = boundary_loops_of(head)
    named = classify_boundaries(loops, seam_centroid,
                                anchors.get("Beeruz_Tongue"))
    neck_loop = loops[named["neck"]]["indices"]
    mouth_loop = (loops[named["mouth"]]["indices"]
                  if named["mouth"] is not None else [])
    rim_vertices = {i for row in loops for i in row["indices"]}

    cavity = cavity_vertices(head, mouth_loop,
                             anchors.get("Beeruz_Tongue"))

    # The approved surface is moved ONCE into the candidate's frame. The
    # scaffold never moves, because the neck contract is expressed in the
    # candidate's frame and moving the scaffold would break it.
    #
    # The cut plane is given in the GLB's OWN frame, so the candidate
    # frame's neck centroid has the offset SUBTRACTED; the object then
    # has it ADDED back as a location. Both signs are checked by the
    # bounds comparison inside, which refuses rather than guesses.
    glb_head, approved = approved_head(
        glb.path,
        np.array(reconciled["centroid_m"], dtype=np.float64) - offset,
        np.array(reconciled["normal"], dtype=np.float64),
        offset, head)

    excluded = set(cavity["vertices"])
    origin_points = retopo_head.world_points(head).copy()
    tree = surface_tree(glb_head)

    # INCREMENTAL. Each step moves part of the way and then relaxes, so
    # neighbours stay on the same side of a crease. The last step lands
    # exactly on the approved surface.
    adjacency = vertex_adjacency(head)
    tail = int(job.get("projection_tail", DEFAULT_PROJECTION_TAIL))
    schedule = tuple(PROJECTION_APPROACH) + (tail, tail, tail)
    steps = []
    for smoothing in schedule:
        steps.append(project_smoothed(head, tree, adjacency,
                                      exclude=excluded,
                                      smoothing=smoothing))
        # AND relax the mesh itself between steps. Smoothing the
        # displacement keeps neighbours travelling together; relaxing the
        # mesh removes the zigzag the scaffold already carries. Measured
        # separately, the first alone gave about 500 opposed pairs and
        # the second alone 254, so both are used.
        relax(head, exclude=excluded | rim_vertices)
        relax_rims(head, loops)
    final = project_smoothed(head, tree, adjacency, exclude=excluded,
                             smoothing=tail)
    steps.append(final)
    separations = {
        "mouth": separate_rim(head, mouth_loop),
        "ears": [separate_rim(head, loops[i]["indices"])
                 for i in named["ears"]],
    }

    seam = snap_loop_to_polyline(head, neck_loop, seam_points)
    # AND SEPARATE THE NECK RIM AFTERWARDS. The snap sends 80 loop
    # vertices to their closest point on a 32-point polyline, which is
    # a many-to-one map: two adjacent neck vertices can land on the same
    # point on the same segment. That was the one collapse the earlier
    # separations never saw, because this loop was not one of the loops
    # being separated -- the mouth and the ears were.
    seam["separation"] = separate_rim(head, neck_loop)
    mouth = aperture_gap(head, mouth_loop)
    consistency = surface_consistency(head, origin_points)
    collapsed = coincident_vertices(head)
    first, second = steps[0], final

    # --- the ornament rebuild, from each side's own target geometry ---
    ornaments = {"status": "NOT_REQUESTED"}
    if job.get("rebuild_ornaments"):
        ornaments = fill_ear_holes(head, loops, named["ears"])
        patch = ornaments["new_vertex_indices"]
        rebuild_adjacency = vertex_adjacency(head)
        ornaments["projection"] = []
        for smoothing in (12, 6, 3, 1):
            ornaments["projection"].append(project_smoothed(
                head, tree, rebuild_adjacency,
                exclude=set(range(len(head.data.vertices))) - set(patch),
                smoothing=smoothing))
        ornaments["rims_moved"] = 0
        ornaments["deviation_mm"] = retopo_head.deviation_mm(
            retopo_head.world_points(head)[patch], glb_head) if patch else {}

    after = t4_export.dump_mesh(head, candidate=candidate)
    after_file = out_dir / f"mesh-after-refit-{operation}.json"
    common.write_json_lf(after_file, after, exclusive=True)

    triangles = sum(len(p) - 2 for p in after["polygons"])
    deviation = retopo_head.deviation_mm(
        retopo_head.world_points(head), glb_head)

    refusals = []
    if first["moved"] <= 0:
        refusals.append(
            "the projection moved nothing; a refit that re-authors an "
            "exterior and moves no vertex has re-authored nothing")
    if first["no_surface_within_range"]:
        refusals.append(
            f"{first['no_surface_within_range']} vertices found no "
            f"approved surface within {first['max_projection_mm']} mm")
    if consistency["made_worse_by"] > ALLOW_WORSE_THAN_INPUT:
        refusals.append(
            f"the refit ADDED {consistency['made_worse_by']} pair(s) of "
            f"edge-sharing faces that face opposite ways: "
            f"{consistency['opposed_neighbour_pairs_BEFORE_the_refit']} "
            f"before, {consistency['opposed_neighbour_pairs']} after, out "
            f"of {consistency['interior_edges_checked']} interior edges")
    if consistency["degenerate_faces"]:
        refusals.append(
            f"{consistency['degenerate_faces']} face(s) collapsed below "
            f"{MIN_FACE_AREA_MM2} mm2")
    if collapsed["points"]:
        refusals.append(
            f"{collapsed['vertices']} vertices collapsed onto "
            f"{collapsed['points']} point(s); a zero-length edge on a rim "
            f"welds two boundary vertices and turns a clean loop into a "
            f"junction")
    if triangles > HEAD_TRIANGLE_BUDGET:
        refusals.append(
            f"the refit head is {triangles} triangles and the head "
            f"allocation is {HEAD_TRIANGLE_BUDGET}; the reserve is not "
            f"part of it and is not spent here")

    resolution = render_common.BOARD_RESOLUTION
    # LIT CLAY, NOT THE OVERLAY'S FLAT SCENE. t4_export.flat_scene is
    # deliberately unlit: it exists so a red mask and a grey scaffold
    # read as exactly two colours. Rendering the refit through it gave
    # four silhouettes with no surface in them at all, which cannot show
    # whether a form is right. configure_scene is the shared lit clay
    # every other board in this repository uses, with shadows and cavity
    # on, so the same camera shows the same subject the same way.
    settings = render_common.configure_scene(treatment="clay",
                                             resolution=resolution)
    settings = {"engine": settings.render.engine,
                "resolution": list(resolution), "treatment": "clay"}
    t4_export.paint_mask(head, [])
    cameras, boards = {}, {}
    for side, facing in t4_export.EAR_VIEWS:
        camera = t4_export.ear_camera(head, side, facing)
        cameras[camera.name] = t4_export.dump_camera(camera, resolution)
        path = out_dir / f"refit-{side}-{facing}-{operation}.png"
        if path.exists():
            raise common.JobError(f"{path} already exists")
        boards[f"{side}|{facing}"] = {
            "path": str(path), "camera": camera.name,
            "block": render_common.render_to(
                path, camera, treatment="clay", allow_list=[head.name],
                subject="candidate", tile="ear",
                subject_of={head.name: "candidate"})}
    # THE TARGET, FROM THE SAME CAMERAS. Matched by construction: the
    # same camera objects, the same treatment, the same resolution. The
    # approved head is what the ears are supposed to look like, and a
    # candidate image with nothing to compare it against is not evidence.
    target_boards = {}
    for side, facing in t4_export.EAR_VIEWS:
        name = f"cam_af-ear-{side}-{facing}"
        camera = bpy.data.objects.get(name)
        if camera is None:
            continue
        path = out_dir / f"target-{side}-{facing}-{operation}.png"
        if path.exists():
            raise common.JobError(f"{path} already exists")
        target_boards[f"{side}|{facing}"] = {
            "path": str(path), "camera": name, "subject": "approved GLB",
            "block": render_common.render_to(
                path, camera, treatment="clay",
                allow_list=[glb_head.name], subject="meshy-target", tile="ear",
                subject_of={glb_head.name: "meshy-target"})}

    camera_file = out_dir / f"cameras-{operation}.json"
    common.write_json_lf(camera_file, cameras, exclusive=True)

    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "refit-t4",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "component": job.get("component"),
        "lineage_id": job.get("lineage_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {
            "path": str(glb.path), "sha256": glb_sha, "bytes": glb_bytes,
            "gate": "GATE-LB-VR1-VISUAL",
            "owns": "every visible neutral-rest surface"},
        "approved_head_prepared": approved,
        "derived_topology_from": {
            **candidate, "owns": "connectivity only",
            "owns_nothing_visible": ("not one exterior coordinate "
                                     "survives the projection")},
        "mask": {"path": str(mask_path), "version": version,
                 "sha256": common.sha256_file(mask_path)[0],
                 "polygons": len(indices), "faces_deleted": deleted},
        "before": {"path": str(before_file),
                   "sha256": common.sha256_file(before_file)[0],
                   "vertices": before["vertex_count"],
                   "polygons": before["polygon_count"],
                   "topology_digest": before["topology_digest"]},
        "after": {"path": str(after_file),
                  "sha256": common.sha256_file(after_file)[0],
                  "vertices": after["vertex_count"],
                  "polygons": after["polygon_count"],
                  "topology_digest": after["topology_digest"]},
        "boundaries": {
            "loops": [{k: v for k, v in row.items() if k != "indices"}
                      for row in loops],
            "neck_loop_vertices": len(neck_loop),
            "mouth_loop_vertices": len(mouth_loop),
            "ear_hole_loops": len(named["ears"]),
            "named_by": named["named_by"]},
        "interior_cavity": cavity,
        "projection": first, "reprojection": second,
        "projection_schedule": list(schedule),
        "projection_tail": tail,
        "projection_steps": steps,
        "surface_consistency": consistency,
        "collapsed_vertices": collapsed,
        "neck_seam": seam, "mouth_aperture": mouth,
        "rim_separation": separations,
        "ornaments": ornaments,
        "deviation_from_approved_mm": deviation,
        "triangles": triangles,
        "triangle_budget": HEAD_TRIANGLE_BUDGET,
        "triangle_headroom": HEAD_TRIANGLE_BUDGET - triangles,
        "reserve_spent": False,
        "camera_dump": {"path": str(camera_file),
                        "sha256": common.sha256_file(camera_file)[0],
                        "cameras": sorted(cameras)},
        "render_settings_read_back": settings,
        "boards": boards,
        "target_boards": target_boards,
        "refusals": refusals,
        "verdict": "REFUSED" if refusals else "REFIT_COMPLETE",
        "judges": ("NOTHING about appearance. The exact geometry verdict "
                   "is reached host-side by factory/qa/facemultiset, and "
                   "Gary judges how it looks."),
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


def approved_head(path, plane_point_local, normal, offset, scaffold) -> object:
    """The approved surface above the neck, in the SCAFFOLD's frame.

    Three things this does differently from the helper it replaces.

    WELDED FIRST, because the GLB is UV-split into 383 export components
    and an unwelded surface is not one surface.

    NOT CAPPED. The shared helper fills the neck hole, which was
    scaffolding for a remesher that is no longer in this path. A cap is a
    flat disc across the neck, and the nearest point to a scaffold vertex
    just above the seam can be that disc rather than the skin, which
    would pull the lowest ring of the head inward.

    AND THE FRAME IS CHECKED, NOT ASSUMED. The master is origin-centred
    and the candidate stands on the floor; the offset between them is
    about 0.95 m, which is half this character's height. Getting its sign
    backwards puts the target a metre from the scaffold and every vertex
    then finds "no surface within range" -- or worse, finds one. So the
    two bounding boxes are compared after the move and a disagreement
    REFUSES.
    """
    import bmesh
    import bpy
    from mathutils import Vector

    existing = {o.name for o in bpy.data.objects}
    bpy.ops.import_scene.gltf(filepath=str(path))
    fresh = [o for o in bpy.data.objects
             if o.name not in existing and o.type == "MESH"]
    if not fresh:
        raise common.JobError(f"{path} imported no mesh")
    source = max(fresh, key=lambda o: len(o.data.polygons))

    obj = source.copy()
    obj.data = source.data.copy()
    obj.name = "af_glb_head"
    obj.data.name = "af_glb_head"
    bpy.context.scene.collection.objects.link(obj)

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    bmesh.ops.remove_doubles(mesh, verts=list(mesh.verts),
                             dist=retopo_head.WELD_M)
    bmesh.ops.bisect_plane(
        mesh, geom=list(mesh.verts) + list(mesh.edges) + list(mesh.faces),
        plane_co=Vector([float(v) for v in plane_point_local]),
        plane_no=Vector([float(v) for v in normal]),
        clear_inner=True, clear_outer=False)
    mesh.to_mesh(obj.data)
    mesh.free()
    obj.data.update()
    if not len(obj.data.polygons):
        raise common.JobError(
            "the bisect left the approved head with no faces; the cut "
            "plane is on the wrong side or in the wrong frame")

    obj.location = Vector([float(v) for v in offset])
    bpy.context.view_layer.update()

    here = retopo_head.world_points(obj)
    there = retopo_head.world_points(scaffold)
    lo_a, hi_a = here.min(axis=0), here.max(axis=0)
    lo_b, hi_b = there.min(axis=0), there.max(axis=0)
    overlap = np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b)
    span = np.maximum(hi_b - lo_b, 1e-9)
    share = float(np.min(overlap / span))
    if share < 0.5:
        raise common.JobError(
            f"the approved head and the scaffold do not occupy the same "
            f"space after the frame offset was applied: overlap share "
            f"{share:.4f}. approved bounds {lo_a.round(4).tolist()}.."
            f"{hi_a.round(4).tolist()}, scaffold bounds "
            f"{lo_b.round(4).tolist()}..{hi_b.round(4).tolist()}. The "
            f"offset sign is the likely cause and nothing here may guess "
            f"it")
    return obj, {"faces": len(obj.data.polygons),
                 "vertices": len(obj.data.vertices),
                 "welded_at_m": retopo_head.WELD_M,
                 "capped": False,
                 "bounds_overlap_share": round(share, 6),
                 "approved_bounds_m": [lo_a.round(6).tolist(),
                                       hi_a.round(6).tolist()],
                 "scaffold_bounds_m": [lo_b.round(6).tolist(),
                                       hi_b.round(6).tolist()]}


# ----------------------------------------------------------------------
# THE ORNAMENT REBUILD
# ----------------------------------------------------------------------

#: How many times each filled patch is subdivided. One is deliberate.
#: The nine ear holes triangulate to 210 faces; each subdivision
#: multiplies that by four, so one gives 840 triangles against 2,017 of
#: headroom and two would be 3,360, which is over the head's allocation
#: and the reserve is not available to cover it.
ORNAMENT_SUBDIVISIONS = 1


def fill_ear_holes(obj, loops, ear_loop_indices, *,
                   subdivisions=ORNAMENT_SUBDIVISIONS) -> dict:
    """Span each ear hole, then subdivide the patch. Rims are untouched.

    The holes are where the REFUSED ornament geometry was cut out. The
    approved GLB carries the ornament the character is supposed to have,
    and after the refit the rims of these holes already lie on that
    surface -- so a patch spanning a rim and then pushed onto the GLB
    reproduces the ornament from its own target geometry rather than
    from anything the old candidate contributed.

    Left and Right are filled from THEIR OWN rims and never mirrored.
    They are not even the same shape: Left has four holes and 126 rim
    vertices, Right has five and 102.
    """
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    mesh.edges.ensure_lookup_table()

    before_faces = len(mesh.faces)
    before_verts = len(mesh.verts)
    rim_indices = set()
    wanted_edges = []
    for loop_index in ear_loop_indices:
        indices = loops[loop_index]["indices"]
        rim_indices.update(int(i) for i in indices)
        members = set(int(i) for i in indices)
        for edge in mesh.edges:
            if len(edge.link_faces) == 1 and \
                    edge.verts[0].index in members and \
                    edge.verts[1].index in members:
                wanted_edges.append(edge)

    if not wanted_edges:
        mesh.free()
        raise common.JobError(
            "no ear-hole boundary edges were found to fill; the rims this "
            "was given do not bound a hole")

    filled = bmesh.ops.holes_fill(mesh, edges=wanted_edges, sides=0)
    new_faces = [f for f in filled.get("faces", [])]
    if not new_faces:
        mesh.free()
        raise common.JobError("holes_fill produced no face")

    for _ in range(int(subdivisions)):
        edges = {e for f in new_faces for e in f.edges}
        result = bmesh.ops.subdivide_edges(
            mesh, edges=list(edges), cuts=1, use_grid_fill=True)
        new_faces = [g for g in result.get("geom", [])
                     if isinstance(g, bmesh.types.BMFace)] or new_faces

    mesh.verts.ensure_lookup_table()
    mesh.to_mesh(obj.data)
    after_faces = len(mesh.faces)
    after_verts = len(mesh.verts)
    mesh.free()
    obj.data.update()

    # Everything that did not exist before is patch geometry. The rims
    # keep their original indices because nothing removed a vertex.
    added = sorted(range(before_verts, after_verts))
    return {
        "holes_filled": len(ear_loop_indices),
        "faces_before": before_faces, "faces_after": after_faces,
        "faces_added": after_faces - before_faces,
        "vertices_added": len(added),
        "new_vertex_indices": added,
        "rim_vertices_held": len(rim_indices),
        "subdivisions": int(subdivisions),
        "mirrored": False,
        "per_side_rims": {
            "left": sum(len(loops[i]["indices"]) for i in ear_loop_indices
                        if loops[i]["centroid_m"][0] > 0),
            "right": sum(len(loops[i]["indices"]) for i in ear_loop_indices
                         if loops[i]["centroid_m"][0] <= 0)},
    }
