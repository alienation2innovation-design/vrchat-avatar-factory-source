"""Five measured digit chains per hand, on the hands that are actually there.

Lord Z's armature carries twenty-four digit bones that were placed on a
hand this body no longer has. Their heads sit some forty millimetres
outboard of the 0.2.1 wrist seam, they describe four digits rather than
five, and the Right set is the Left set with x negated -- the mirrored
fabrication `CLAUDE.md` records. A hand whose whole surface is weighted
to `Hand` cannot close a finger, so the `hands` human-test feature,
whose criterion is "digits close cleanly with no spikes or webbing",
cannot be answered by the rig as it stands.

This measures BOTH hands on the assembled candidate and rebuilds the
chains from what it finds. Nothing here reshapes a vertex: it moves
bones and writes weights, which is Mission A item 8.

THE HAND IS FOUND BY CONNECTIVITY, NOT BY A PLANE. `produce_side` and
`measure_palm_normal` both select "the hand" as an infinite half-space
beyond the wrist station, and palmnormal.py:41-70 records what that
costs on a body whose arms hang -- the sweep took in the legs. Both are
therefore handed a submesh that is ONLY the hand: flooded through mesh
edges from the seam ring, forward of the cut, so the arm is unreachable
rather than merely distant.

    python -m tools.lb_qa lord_z_digit_rig -- \
        --subject <blend> --left <connector.json> --right <connector.json> \
        --out <dir> [--mesh Beeruz_Body] [--armature Beeruz_Skeleton] \
        [--left-correction <correction.json> \
         --right-correction <correction.json>] \
        [--source <hand4a model.glb> --part <hand4a-retopo.glb> \
         --part-side Right --part-scale-mm 142.758714 \
         --stations 240 --prominence-mm 1.0 --smooth-stations 7 \
         --selection most_prominent \
         --joint-windows docs/r14/evidence/lord-z-digit-measurement/joint-windows.json          --phalanx-template docs/r14/evidence/lord-z-digit-measurement/phalanx-template.json]

MEASURING ON THE SOURCE IS OPT-IN AND IT IS NOT A RESHAPE. `--source`
changes where the PERIMETER CURVE is read and nothing else: the tubes,
their vertices, their tips and every written bone still come from the
assembled candidate, and not one vertex of the visually approved 0.4.3
hand is touched. It exists because the retopology flattened creases the
sculpt carries -- Little's proximal crease is 3.096 mm on the 1.93 M
triangle source and 0.019 mm at 8 k -- and a joint placed on a crease
that is no longer there is a joint placed on nothing.

THE PLACEMENT PROBE MUST BE TOLD WHAT GARY APPROVED. `--source` is
verified by replaying the assembly's affine and requiring every placed
vertex past the seam to have a body vertex on top of it. Two things
edited that surface after the assembly and only one of them was known
here: `assemble_region` re-lofts the 46.0 mm collar, and Gary's
approved wrist correction runs to `parameters.end_mm` = 72.0 mm and
moved 964 vertices by up to 3.1225 mm. Without `--left-correction` /
`--right-correction` the probe measured that approved widening and
refused the run at 3.0808 mm. The band excluded is read from the
correction's own record and is bound to this seam by the connector
digest the correction names.

`--joint-windows` IS THE RULING'S GATE, and it can refuse a digit the
other options would answer. Gary, 2026-09-13: *do not assign PIP/DIP
merely because exactly two minima were accepted.* With it, each digit
must carry its COMPLETE ordered crease signature -- MCP/PIP/DIP on a
finger, MCP/IP on the thumb -- every crease inside a window derived
from the hand4-a source itself, before the two distal creases may
define the interior joints. Anything absent, doubled, out of order or
unexplained raises `JointMinimaError` naming the digit, the stations
detected, their prominences and the missing joint. The table's own
`sha256` is checked against the `--source` GLB actually being swept,
because a window read off one surface says nothing about another.

`--phalanx-template` IS GARY'S RIG-AUTHORITY AMENDMENT of 2026-09-13,
and it changes what the census DECIDES rather than what it measures.
Item 8: *keep the existing strict crease census as evidence, but remove
"complete visible crease signature" as a prerequisite for functional rig
construction.* With both flags given, `--joint-windows` still runs and
its verdict -- CLASSIFIED or REFUSED, with the stations, prominences and
windows that produced it -- is written into each tube's profile as
`crease_census`; it no longer decides whether the digit gets a rig.
Every digit then receives the complete four-joint VRChat chain (item 6),
each joint fitted from THAT DIGIT's own base, creases, cross-sections
and pulp end (items 2 and 5), a crease used wherever one exists (item 3)
and the declared template used only where one does not (item 4). Each
row carries `provenance` MEASURED or DERIVED and each digit a
`crease_supported` / `template_fitted` summary, which is item 7. No
coordinate is copied from another digit or the other hand: a DERIVED row
carries the fraction, the anchor, the span and the pulp end it was
computed from, all of them this digit's own.

WHY THIS IS A TOP-LEVEL STAGE AND NOT A `lord_z/` COMPONENT. It used to
sit in `blender_scripts/authoring/lord_z/`, and that package is the
FULL-REBUILD campaign's: every module in it is dispatched by
`lord_z_component_stage.py`, whose `common.load_job` hard-requires
`lineage_id == "lord-z-full-rebuild-v1"`, and `census._nested_is_writer`
makes registration compulsory for anything in there that drives
`bpy.ops`. This module runs on `lord-z-expedited` and takes no job
contract at all, so it could be neither registered honestly nor made
operator-free -- and while it was unregistered
`census.delegated_dispatch` applied its "a defective registry covers
nothing" rule and reported ALL THIRTEEN nested writers as uncovered,
including the twelve correctly registered ones. At the top level
`tools/lb_qa.run_stage` resolves it directly, holds the capacity-1
`WriterLease` for the whole subprocess, and the full-rebuild registry
and its lineage gate are left exactly as they were.

"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import deque
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

REPO = Path(__file__).resolve().parents[2]
for extra in (REPO, REPO / "blender_scripts" / "authoring" / "connector"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import palmnormal                                    # noqa: E402
import partaxis                                      # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402
from blender_scripts.authoring import stage_report   # noqa: E402

assert_inherited_transaction('lord_z_digit_rig')

from factory.handmap import chirality                # noqa: E402
from factory.handmap import contracts                # noqa: E402
from factory.handmap import landmark_record as lr    # noqa: E402
from factory.handmap import phalanx as ph            # noqa: E402
from factory.handmap import placement as pl          # noqa: E402
from factory.handmap import ringchain as rc          # noqa: E402

#: a vertex this far behind the cut is still on the seam ring itself.
SEAM_BAND_M = 0.004
#: the flood may only step to a vertex at least this far forward of the
#: cut. The body recedes proximally from the seam, so this is what makes
#: the arm unreachable instead of merely distant.
FORWARD_FLOOR_M = 0.0015
#: no vertex of a hand is further than this from its own wrist centre.
REACH_MAX_M = 0.320
#: Unity/VRChat skin four bones to a vertex; a fifth is dropped, so the
#: weights must already be four or the deformation that ships is not the
#: deformation that was proved here.
MAX_INFLUENCES = 4
WEIGHT_FLOOR = 1.0e-4
PART_SCALE_MM = 142.758714
#: the replayed placement must land the retopology on the assembled hand
#: this closely, or the map recovered is not the map that built it.
PLACEMENT_TOLERANCE_M = 1.0e-4
#: clearance past whatever was edited -- the re-lofted collar, and the
#: correction band when one is supplied. Distal of it the part is the
#: part.
PLACEMENT_PROBE_MARGIN_M = 0.002


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def import_welded(path):
    """The GLB, welded and matrix-baked the way the assembler did it.

    A glTF cannot share a vertex between UV islands, so the raw import
    is split along every seam and its "contour" at a cut plane is
    dozens of fragments rather than one ring. The weld distance and the
    order -- weld, then bake the Y-up object matrix into the mesh -- are
    assemble_region.py:940-960 exactly, because a placement replayed
    from a differently prepared mesh is a different placement.
    """
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    objs = [o for o in set(bpy.data.objects) - before if o.type == "MESH"]
    if not objs:
        raise SystemExit("%s carried no mesh" % path)
    for obj in objs:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts),
                                 dist=float(max(obj.dimensions)) * 1e-5)
        bm.to_mesh(obj.data)
        bm.free()
    for obj in objs:
        obj.data.transform(obj.matrix_world)
        obj.matrix_world = Matrix.Identity(4)
    return objs


def mesh_arrays(objs):
    """One (points, triangles, edges, vertex normals) for a part."""
    pts, tris, edges, normals, base = [], [], [], [], 0
    for obj in objs:
        me = obj.data
        me.calc_loop_triangles()
        v = np.empty((len(me.vertices), 3), dtype=np.float64)
        me.vertices.foreach_get("co", v.ravel())
        pts.append(v)
        t = np.empty((len(me.loop_triangles), 3), dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", t.ravel())
        tris.append(t + base)
        e = np.empty((len(me.edges), 2), dtype=np.int64)
        me.edges.foreach_get("vertices", e.ravel())
        edges.append(e + base)
        n = np.empty((len(me.vertices), 3), dtype=np.float64)
        me.vertex_normals.foreach_get("vector", n.ravel())
        normals.append(n)
        base += len(me.vertices)
    return (np.vstack(pts), np.vstack(tris), np.vstack(edges),
            np.vstack(normals))


def mirror_parts(objs):
    """The assembler's reflection, and the plane it used.

    hand4-a is a RIGHT hand, so the left assembly reflected it before
    anything was measured. Returning the x it reflected about lets the
    SOURCE be carried through the same reflection arithmetically, which
    is the only way the two meshes stay in one space.

    A reflection reverses face winding, so the faces are flipped back.
    """
    centre = np.mean(np.vstack([
        np.array([tuple(v.co) for v in o.data.vertices], dtype=np.float64)
        for o in objs]), axis=0)
    flip = Matrix.Identity(4)
    flip[0][0] = -1.0
    shift = Matrix.Translation((float(centre[0]), 0.0, 0.0))
    for obj in objs:
        obj.data.transform(shift @ flip @ shift.inverted())
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.to_mesh(obj.data)
        bm.free()
    return float(centre[0])


def nearest_max_m(query, target, chunk=256):
    """Worst nearest-neighbour distance from `query` onto `target`.

    Chunked because the pair matrix is what makes this hang: the
    campaign has already lost twelve minutes to a probe that built one
    in full and then reported nothing.
    """
    worst = 0.0
    for k in range(0, len(query), chunk):
        block = query[k:k + chunk]
        d = np.linalg.norm(block[:, None, :] - target[None, :, :], axis=2)
        worst = max(worst, float(d.min(axis=1).max()))
    return worst


def recover_placement(part_glb, connector, part_side, scale):
    """The map that carried hand4-a into this body, re-derived.

    `assembly.json` records the uniform scale, the collar depth and the
    roll diagnostics, and NOT ONE of the rotation, the landing or the
    ring centre -- so the transform cannot be read back. It is
    re-derived here from the same inputs by the same code
    (`partaxis.orient_and_find_wrist`, `palmnormal.measure_palm_normal`,
    `palmnormal.alignment_rotation`) and then PROVED against the hand
    that is actually on the body; `verify_placement` does that and
    raises rather than measuring a source that is somewhere else.

    Re-running the assembly instead is not an option: it would rebuild
    the visually approved 0.4.3 / 0.4.7 hands.

    Returns the map for RAW part-space coordinates -- the reflection is
    folded in -- so the 1.93 M-triangle source needs no second import
    and no second weld.
    """
    frame = connector["frame"]
    origin = np.asarray(frame["origin"], dtype=np.float64)
    axis_b = np.asarray(frame["normal"], dtype=np.float64)
    axis_b = axis_b / float(np.linalg.norm(axis_b))
    collar_m = connector["collar"]["overlap_depth_mm"] / 1000.0
    anatomy = frame.get("anatomy") or {}
    palm_rec = anatomy.get("palm_normal")
    if not palm_rec:
        raise SystemExit(
            "the connector carries no frame.anatomy.palm_normal, so the "
            "roll the assembly used cannot be reproduced and there is no "
            "fallback")
    palm_body = np.asarray(palm_rec["direction_world"], dtype=np.float64)

    objs = import_welded(part_glb)
    reflected = pl.reflection_required(part_side, connector["side"])
    mirror_x = mirror_parts(objs) if reflected else 0.0
    ax, hc, lo, hi, wrist_t, evidence = partaxis.orient_and_find_wrist(objs)
    ax = np.asarray(ax, dtype=np.float64)
    hc = np.asarray(hc, dtype=np.float64)
    pts, tris, edges, normals = mesh_arrays(objs)
    level = lo + (hi - lo) * wrist_t
    along = (pts - hc) @ ax
    ring = pts[np.abs(along - level) < (hi - lo) * 0.01]
    if not len(ring):
        raise SystemExit("no part vertex lies on the wrist station")
    ring_centre = ring.mean(axis=0)

    up = np.array([0.0, 0.0, 1.0])
    if abs(float(up @ ax)) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    part_u = lr.unit(up - ax * float(up @ ax))
    part_v = lr.unit(np.cross(ax, part_u))
    palm_part = np.asarray(palmnormal.measure_palm_normal(
        pts, tris, edges, hc, ax, part_u, part_v, station_lo_m=float(level),
        normals=normals, unit_to_m=scale)["direction_world"],
        dtype=np.float64)
    rot = palmnormal.alignment_rotation(ax, palm_part, axis_b, palm_body)
    if abs(float(np.linalg.det(rot)) - 1.0) > 1e-6:
        raise SystemExit("the recovered alignment is not a proper rotation "
                         "(det %.9f)" % float(np.linalg.det(rot)))

    rot = np.asarray(rot, dtype=np.float64)
    landing = origin + axis_b * collar_m
    offset = landing - rot @ (ring_centre * scale)
    linear = rot * scale
    placed = pts @ linear.T + offset
    # The reflection the assembler applied to the object DATA, folded in,
    # so a caller can carry RAW part-space coordinates -- the 1.93 M
    # triangle source among them -- through a single affine, with no
    # second import and no second weld.
    if reflected:
        raw_linear = linear @ np.diag([-1.0, 1.0, 1.0])
        raw_offset = offset + linear @ np.array([2.0 * mirror_x, 0.0, 0.0])
    else:
        raw_linear, raw_offset = linear, offset

    evidence = {
        "part_glb": str(part_glb), "part_sha256": sha256_of(part_glb),
        "part_side": part_side, "connector_side": connector["side"],
        "reflected": bool(reflected), "mirror_plane_x": float(mirror_x),
        "scale_mm": round(scale * 1000.0, 6),
        "collar_overlap_mm": round(collar_m * 1000.0, 4),
        "part_axis": {"axis": ax.tolist(), "wrist_t": float(wrist_t),
                      "lo": float(lo), "hi": float(hi),
                      "ring_vertices": int(len(ring))},
        "ring_centre_part": ring_centre.tolist(),
        "landing_world": landing.tolist(),
        "rotation_det": float(np.linalg.det(rot)),
        "part_vertices": int(pts.shape[0]),
        "derived_how": (
            "assembly.json records the scale, the collar depth and the roll "
            "residual and NOT the rotation, the landing or the ring centre, "
            "so the map is re-derived from the same inputs by the same "
            "functions rather than read back. verify_placement then proves "
            "it against the hand that is on the body, because a map that is "
            "merely plausible would silently measure the wrong finger."),
    }
    for obj in objs:
        bpy.data.objects.remove(obj, do_unlink=True)
    return raw_linear, raw_offset, placed, evidence


def verify_placement(placed_part, hand_points, connector, side, report,
                     correction_end_m=None):
    """Does the re-derived map land the part on the hand that is there?

    The assembled hand IS this part placed, so every placed vertex must
    have a body vertex on top of it. Two regions are excluded and both
    are excluded for a reason that is visible in the candidate, not for
    convenience: the collar band, which `assemble_region` re-lofted
    rather than copied, and the band Gary's approved wrist correction
    edited, which is WIDER than the collar. An earlier version of this
    docstring said the corrections stayed inside the collar;
    `correction.json` records `end_mm` 72.0 against a 46.0 mm collar,
    and 3.0808 mm of that approved widening is what this probe refused
    a correct placement for.

    The tolerance is PLACEMENT_TOLERANCE_M against an assembly whose own
    preservation probe reports 6.5e-05 mm, so a map that is off by a
    finger's width fails by four orders of magnitude rather than by a
    judgement call.
    """
    origin = np.asarray(connector["frame"]["origin"], dtype=np.float64)
    axis = np.asarray(connector["frame"]["normal"], dtype=np.float64)
    axis = axis / float(np.linalg.norm(axis))
    collar_m = connector["collar"]["overlap_depth_mm"] / 1000.0
    excluded_m = pl.excluded_station_m(collar_m, PLACEMENT_PROBE_MARGIN_M,
                                       correction_end_m)
    station = (placed_part - origin) @ axis
    beyond = placed_part[station > excluded_m]
    if len(beyond) < 200:
        raise SystemExit(
            "%s: only %d placed part vertices lie past the collar; there is "
            "nothing left to verify the placement against"
            % (side, len(beyond)))
    worst = nearest_max_m(beyond, hand_points)
    report.setdefault("placement", {}).setdefault(side, {})["verification"] = {
        "probed_vertices": int(len(beyond)),
        "excluded_station_mm": round(excluded_m * 1000.0, 4),
        "collar_mm": round(collar_m * 1000.0, 4),
        "correction_band_mm": (None if correction_end_m is None
                               else round(correction_end_m * 1000.0, 4)),
        "margin_mm": round(PLACEMENT_PROBE_MARGIN_M * 1000.0, 4),
        "worst_nearest_mm": round(worst * 1000.0, 6),
        "tolerance_mm": round(PLACEMENT_TOLERANCE_M * 1000.0, 6),
        "what_it_proves": (
            "every placed part vertex past the collar has a vertex of the "
            "assembled hand on top of it, so the affine that carries the "
            "Meshy SOURCE into this body is the affine the assembly used"),
    }
    if worst > PLACEMENT_TOLERANCE_M:
        raise SystemExit(
            "%s: the re-derived placement puts the part %.6f mm from the "
            "hand on the body (tolerance %.6f mm). The source would be "
            "measured somewhere the hand is not, and a joint station off "
            "the finger is worse than no joint station."
            % (side, worst * 1000.0, PLACEMENT_TOLERANCE_M * 1000.0))
    return worst


def adjacency(mesh):
    adj = {}
    for edge in mesh.edges:
        a, b = edge.vertices
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj


def flood_hand(points, adj, origin, axis, seam_radius_m):
    """The hand reached THROUGH THE SURFACE from its own seam ring.

    Returns (seam, hand) as sorted index lists. `seam` is the ring the
    cut left: on the plane, inside the seam radius. `hand` is every
    vertex reachable from it without stepping back behind the cut --
    which is the hand and nothing else, because the seam is the only
    place the part touches the body.
    """
    delta = points - origin[None, :]
    station = delta @ axis
    radius = np.linalg.norm(delta - station[:, None] * axis[None, :], axis=1)
    seam = [i for i in range(len(points))
            if abs(station[i]) <= SEAM_BAND_M and radius[i] <= seam_radius_m]
    if len(seam) < lr.MIN_JUNCTION_RING:
        raise SystemExit("only %d vertex/vertices sit on the cut plane within "
                         "%.0f mm of it and %.1f mm of the axis: the seam ring "
                         "was not found, so nothing downstream is measuring a "
                         "hand" % (len(seam), SEAM_BAND_M * 1000.0,
                                   seam_radius_m * 1000.0))
    hand, queue = set(seam), deque(seam)
    while queue:
        i = queue.popleft()
        for j in adj.get(i, ()):
            if j in hand or station[j] < FORWARD_FLOOR_M:
                continue
            if float(np.linalg.norm(points[j] - origin)) > REACH_MAX_M:
                continue
            hand.add(j)
            queue.append(j)
    return sorted(seam), sorted(hand), station, radius


def submesh(mesh, keep):
    """Triangles of the kept vertices only, reindexed into `keep` order.

    A face is kept when EVERY corner is kept; a face straddling the
    boundary belongs to the body and carries an index the submesh does
    not have.
    """
    order = {v: k for k, v in enumerate(keep)}
    tris = []
    for poly in mesh.polygons:
        vs = list(poly.vertices)
        if not all(v in order for v in vs):
            continue
        fan = [order[v] for v in vs]
        for k in range(1, len(fan) - 1):
            tris.append((fan[0], fan[k], fan[k + 1]))
    if not tris:
        raise SystemExit("the flooded region has no complete face")
    return np.asarray(tris, dtype=np.int64)


def measure_side(mesh, adj, points, connector, side, digest, report,
                 options=None):
    """One hand's landmark block, measured on the hand that is there.

    `options` are the caller-supplied measurement options threaded
    straight into `lr.produce_side`. Omitted, every one of them is the
    shared instrument's default and this measures exactly what it
    measured before. Supplied, they are the three Lord Z changes: the
    profile swept on the Meshy SOURCE rather than on the retopology
    that flattened its creases, an absolute prominence floor derived
    from the measured gap between that source's noise and its real
    creases, and a running median that rejects the fingernail spike.
    """
    frame = connector["frame"]
    origin = np.asarray(frame["origin"], dtype=np.float64)
    axis = np.asarray(frame["normal"], dtype=np.float64)
    axis = axis / float(np.linalg.norm(axis))
    u = np.asarray(frame["tangent_u"], dtype=np.float64)
    v = np.asarray(frame["tangent_v"], dtype=np.float64)

    seam, hand, station, radius = flood_hand(points, adj, origin, axis, 0.075)
    tris = submesh(mesh, hand)
    local = points[hand]
    order = {v_: k for k, v_ in enumerate(hand)}
    seam_local = np.asarray([order[i] for i in seam], dtype=np.int64)
    edges = lr.edges_from_triangles(tris)

    hand_station = (local - origin[None, :]) @ axis
    leaked = int(np.count_nonzero(
        (station >= FORWARD_FLOOR_M)
        & ~np.isin(np.arange(len(points)), np.asarray(hand))))
    report.setdefault("regions", {})[side] = {
        "seam_vertices": len(seam),
        "hand_vertices": len(hand),
        "hand_faces": int(len(tris)),
        "station_range_mm": [round(float(hand_station.min()) * 1000.0, 4),
                             round(float(hand_station.max()) * 1000.0, 4)],
        "seam_radius_mm": round(float(radius[seam].max()) * 1000.0, 4),
        "forward_of_the_cut_but_unreachable": leaked,
        "why_that_number_is_not_zero": (
            "the cut plane is infinite and the far arm, the legs and the "
            "tail all sit forward of it; they are excluded by CONNECTIVITY, "
            "which is the point of flooding rather than slicing"),
    }

    palm = palmnormal.measure_palm_normal(
        local, tris, edges, origin, axis, u, v, unit_to_m=1.0)
    normal = np.asarray(palm["direction_world"], dtype=np.float64)
    report.setdefault("palm_normal", {})[side] = {
        "direction_world": palm["direction_world"],
        "station_from_mm": round(palm["station_from_m"] * 1000.0, 4),
        "station_range_mm": [round(x, 4) for x in palm["station_range_mm"]],
        "band_deg": palm["band_deg"],
        "claw_curl_mm": palm["sign"]["claw_curl_mm"],
        "tip_lobes": palm["sign"]["tip_lobes"],
        "lobe_source": palm["sign"]["lobe_source"],
        "measured_on": "the assembled hand, not the pre-cut body hand",
    }

    block = lr.produce_side(
        local, tris, edges,
        lr.PalmFrame(origin=tuple(origin), axis=tuple(axis),
                     normal=tuple(normal)),
        seam_local, side=side, mesh_sha256=digest,
        wrist_source_kind="ANATOMY", unit_to_m=1.0, **(options or {}))
    report.setdefault("measurement_options", {})[side] =         block["extraction"]["measurement_options"]
    return block, hand, order


def write_bones(armature_obj, bones_by_side, report):
    """Reposition the stale chains, create the missing ones, nothing else.

    Every bone outside the thirty is left exactly where it was: the
    edit-bone pass touches only names it was given, and the before/after
    head of every other bone is compared afterwards so "nothing else"
    is a measurement rather than a claim.
    """
    armature = armature_obj.data
    before = {b.name: (tuple(b.head_local), tuple(b.tail_local))
              for b in armature.bones}

    hand_matrix = {}
    for side in ("Left", "Right"):
        bone = armature.bones.get("%sHand" % side)
        if bone is None:
            raise SystemExit("the armature has no %sHand to carry a roll from"
                             % side)
        hand_matrix[side] = np.asarray(bone.matrix_local)

    rolls = {}
    for side, bones in bones_by_side.items():
        rolls.update(rc.align_roll_z_ref(bones, hand_matrix[side]))

    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.mode_set(mode="EDIT")
    created, moved = [], []
    try:
        edit = armature.edit_bones
        for side, bones in bones_by_side.items():
            for bone in bones:
                eb = edit.get(bone.name)
                if eb is None:
                    eb = edit.new(bone.name)
                    created.append(bone.name)
                else:
                    moved.append(bone.name)
                eb.head = Vector(bone.head)
                eb.tail = Vector(bone.tail)
                eb.roll = float(rolls[bone.name]["roll"])
                eb.use_connect = False
        # parents are set in a second pass: a parent may be a bone the
        # first pass had not created yet.
        for side, bones in bones_by_side.items():
            for bone in bones:
                eb = edit[bone.name]
                parent = edit.get(bone.parent)
                if parent is None:
                    raise SystemExit("%s wants parent %s, which does not exist"
                                     % (bone.name, bone.parent))
                eb.parent = parent
                eb.use_connect = bool(bone.connect)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    written = {b.name for side in bones_by_side for b in bones_by_side[side]}
    disturbed = []
    for bone in armature.bones:
        if bone.name in written or bone.name not in before:
            continue
        head, tail = before[bone.name]
        drift = max(max(abs(a - b) for a, b in zip(head, bone.head_local)),
                    max(abs(a - b) for a, b in zip(tail, bone.tail_local)))
        if drift > 1.0e-9:
            disturbed.append({"bone": bone.name, "drift_mm": drift * 1000.0})
    report["bones"] = {
        "before": len(before), "after": len(armature.bones),
        "created": sorted(created), "repositioned": sorted(moved),
        "untouched_bones_that_moved": disturbed,
        "rolls_carried_from": "{side}Hand.matrix_local local +Z",
    }
    if disturbed:
        report.setdefault("refusals", []).append(
            "%d bone(s) outside the thirty moved" % len(disturbed))
    return rolls


def flood_cuff(points, adj, seam, origin, axis, back_m=0.030, radius_m=0.075):
    """A collar of forearm behind the cut, reached the same way.

    The heat solve needs the field to be continuous ACROSS the seam. If
    only the hand is solved, the hand's weights meet the forearm's
    existing weights at a step, and a step in a weight field is a crease
    the moment the wrist bends. So a short cuff of real forearm is
    solved with the hand and written back with it.
    """
    delta = points - origin[None, :]
    station = delta @ axis
    radius = np.linalg.norm(delta - station[:, None] * axis[None, :], axis=1)
    cuff, queue = set(), deque(seam)
    while queue:
        i = queue.popleft()
        for j in adj.get(i, ()):
            if j in cuff or station[j] >= 0.0 or station[j] < -back_m:
                continue
            if radius[j] > radius_m:
                continue
            cuff.add(j)
            queue.append(j)
    return sorted(cuff)


def proxy_solve(body, source, keep, bone_names, name):
    """Bone heat on a hand-shaped island, not on the whole character.

    `ARMATURE_AUTO` is the baseline the head got (`CLAUDE.md`: a generic
    baseline is allowed, and the region-specific override comes after).
    Running it on the body would re-solve every vertex Lord Z has; run
    on a copy of the island, with a copy of the bones that reach it, it
    cannot touch anything it was not given. Returns {vertex -> {bone: w}}
    in the ORIGINAL mesh's indices.
    """
    order = {v: k for k, v in enumerate(keep)}
    src = body.data
    verts = [tuple(src.vertices[v].co) for v in keep]
    faces = [tuple(order[v] for v in poly.vertices) for poly in src.polygons
             if all(v in order for v in poly.vertices)]
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    island = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(island)

    arm_data = bpy.data.armatures.new(name + "_arm")
    proxy = bpy.data.objects.new(name + "_rig", arm_data)
    bpy.context.collection.objects.link(proxy)
    bpy.context.view_layer.objects.active = proxy
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for bone_name in bone_names:
            ref = source.bones[bone_name]
            eb = arm_data.edit_bones.new(bone_name)
            eb.head = ref.head_local
            eb.tail = ref.tail_local
            eb.roll = 0.0
        for bone_name in bone_names:
            ref = source.bones[bone_name]
            if ref.parent is not None and ref.parent.name in bone_names:
                arm_data.edit_bones[bone_name].parent = \
                    arm_data.edit_bones[ref.parent.name]
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    island.select_set(True)
    proxy.select_set(True)
    bpy.context.view_layer.objects.active = proxy
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    out = {}
    groups = {g.index: g.name for g in island.vertex_groups}
    for k, vertex in enumerate(mesh.vertices):
        row = {groups[g.group]: float(g.weight) for g in vertex.groups
               if g.weight > WEIGHT_FLOOR}
        out[keep[k]] = row
    for obj in (island, proxy):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh, do_unlink=True)
    bpy.data.armatures.remove(arm_data, do_unlink=True)
    return out


def apply_weights(body, solved, bone_names, report):
    """Write the solved island back, four influences, sum one.

    Only the solved vertices are touched, and on those only the groups
    the island solved. A vertex keeps every weight it holds in a group
    outside that set -- there are none inside a hand, and the check
    below says so rather than assuming it.
    """
    mesh = body.data
    groups = {}
    for name in bone_names:
        groups[name] = (body.vertex_groups.get(name)
                        or body.vertex_groups.new(name=name))
    created = [n for n in bone_names if n not in
               {g.name for g in body.vertex_groups}]

    foreign, unweighted, influence_hist = {}, [], {}
    kept = {g.index for g in body.vertex_groups if g.name in bone_names}
    for index, row in solved.items():
        vertex = mesh.vertices[index]
        for element in vertex.groups:
            if element.group in kept or element.weight <= WEIGHT_FLOOR:
                continue
            name = body.vertex_groups[element.group].name
            foreign[name] = foreign.get(name, 0) + 1
        for name in bone_names:
            groups[name].remove([index])
        ranked = sorted(row.items(), key=lambda kv: -kv[1])[:MAX_INFLUENCES]
        total = sum(w for _, w in ranked)
        if total <= WEIGHT_FLOOR:
            unweighted.append(index)
            continue
        for name, weight in ranked:
            groups[name].add([index], weight / total, "REPLACE")
        influence_hist[len(ranked)] = influence_hist.get(len(ranked), 0) + 1

    report["weights"] = {
        "vertices_written": len(solved) - len(unweighted),
        "groups_created": sorted(created),
        "max_influences": MAX_INFLUENCES,
        "influences_histogram": {str(k): v for k, v in
                                 sorted(influence_hist.items())},
        "unweighted_after": len(unweighted),
        "foreign_group_weight_displaced": foreign,
        "renormalised": "each written vertex sums to exactly 1 over its "
                        "kept influences",
    }
    if unweighted:
        report.setdefault("refusals", []).append(
            "%d vertex/vertices in the solved region came back with no "
            "weight; bone heat did not find a solution there and an "
            "unweighted vertex does not deform" % len(unweighted))
    if foreign:
        report.setdefault("refusals", []).append(
            "the solved region carried weight in %d group(s) outside the "
            "hand chain (%s): replacing it would move geometry this pass "
            "does not own" % (len(foreign), ", ".join(sorted(foreign))))


def verify_untouched(body, before_positions, solved, report):
    """Not one vertex moved. Rigging is not sculpting."""
    mesh = body.data
    moved, region_moved = 0, 0
    worst = 0.0
    for index, vertex in enumerate(mesh.vertices):
        drift = max(abs(a - b) for a, b in zip(before_positions[index],
                                               vertex.co))
        if drift > 1.0e-9:
            moved += 1
            worst = max(worst, drift)
            if index in solved:
                region_moved += 1
    report["preservation"] = {
        "vertices": len(mesh.vertices),
        "vertices_moved": moved,
        "vertices_moved_in_the_solved_region": region_moved,
        "max_drift_mm": round(worst * 1000.0, 9),
    }
    if moved:
        report.setdefault("refusals", []).append(
            "%d vertex/vertices moved; this pass writes bones and weights "
            "and may not move a vertex" % moved)


def load_joint_windows(args):
    """The ruling's per-digit window table, bound to the swept source.

    The file is evidence, not configuration: it is derived from the
    committed width-7 measurement of the hand4-a source and it carries
    that source's digest. That digest is compared with the GLB this run
    is actually sweeping, so a table derived from the 1.93 M triangle
    sculpt can never be applied to the 8 k flattening that lost the
    creases -- which is the substitution the whole campaign turns on.
    """
    path = Path(args["joint-windows"])
    table = json.loads(path.read_text(encoding="utf-8"))
    subject = table.get("subject") or {}
    source = {"path": subject.get("source"),
              "sha256": subject.get("sha256")}
    if not isinstance(args.get("source"), str):
        raise SystemExit("--joint-windows needs --source: the windows are "
                         "station fractions of the SOURCE's own profile, "
                         "and applying them to the retopology measures "
                         "a surface they were not derived from")
    swept = sha256_of(args["source"])
    if source["sha256"] != swept:
        raise SystemExit(
            "--joint-windows %s was derived from %s (%s) and this run "
            "sweeps %s (%s); a window read off one surface is not a "
            "window on another"
            % (path, source["path"], source["sha256"], args["source"], swept))
    windows = {}
    for digit in lr.DIGITS:
        expected, _base = lr.crease_model(digit)
        table_d = table["windows_t"][digit]
        if set(table_d) != set(expected):
            raise SystemExit(
                "--joint-windows %s gives %s the windows %s; that "
                "digit's crease signature is %s"
                % (path, digit, sorted(table_d), list(expected)))
        # ORDERED BY THE CREASE MODEL, NOT BY THE FILE. The evidence
        # is written with sorted keys so that it is byte-stable, and
        # sorting puts the thumb's IP before its MCP. Key order in a
        # JSON object is a serialisation artefact and is not what the
        # ruling means by "correctly ordered": `validate_joint_windows`
        # still requires the WINDOWS THEMSELVES to be ordered and
        # disjoint along the digit, and a table whose bands are in the
        # wrong places fails there rather than here.
        windows[digit] = {j: tuple(table_d[j]) for j in expected}
    return windows, source


def load_phalanx_template(args):
    """The declared anatomical template, bound to the surface it was fitted on.

    The file is evidence and not configuration, for the same reason the
    window table is: its ONE free parameter -- the pulp fraction -- was
    fitted by least squares on the hand4-a source's own cross-section
    series, so applying it to a different surface would be applying a
    calibration to something it never saw. `load_template` separately
    refuses a file whose numbers have drifted from `factory.handmap.
    phalanx`, because a rig fitted by numbers that are not the ones on
    record is not evidence of anything.

    The template's own `subject` (the blend its fit_evidence was produced
    on) is recorded rather than required: the fit_evidence is an OUTPUT,
    every joint is recomputed here from this run's own measurement, and
    a later assembled candidate is exactly the surface this is meant to
    be run on next.
    """
    path = Path(args["phalanx-template"])
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(args.get("source"), str):
        raise SystemExit("--phalanx-template needs --source: the pulp "
                         "fraction it carries was fitted on the SOURCE's own "
                         "radius series, and a calibration applied to a "
                         "surface it was not derived from measures nothing")
    declared = (doc.get("source_windows") or {}).get("sha256")
    swept = sha256_of(args["source"])
    if declared != swept:
        raise SystemExit(
            "--phalanx-template %s was fitted on %s (%s) and this run "
            "sweeps %s (%s); the pulp fraction is a calibration of one "
            "surface's claw allowance and does not transfer"
            % (path, (doc.get("source_windows") or {}).get("path"), declared,
               args["source"], swept))
    return ph.load_template(doc), {
        "path": str(path), "template_id": doc.get("template_id"),
        "declared": doc.get("declared"),
        "fitted_on": doc.get("source_windows"),
        "fit_evidence_subject": doc.get("subject"),
        "fit_evidence_is": "an OUTPUT of the declared rules on that subject; "
                           "every joint written by this run is recomputed "
                           "from this run's own measurement"}


def measurement_options(args, report=None):
    """The caller-supplied measurement options, or none of them.

    Every option is absent unless the caller named it, so a run without
    them is the run this stage made before the options existed -- which
    is the condition the approval attached to the shared instrument.
    The floor is given in MILLIMETRES on the command line because
    millimetres are the unit the gap it comes from was measured in: the
    source's own noise tops out at 0.04 mm under a seven-station median
    and its smallest real waist is the Ring MCP at 2.107 mm.

    `--joint-windows` is the ruling's gate and is loaded from evidence
    rather than typed on the command line, because a window table is a
    measurement of one named surface and has to travel with its digest.
    """
    options = {}
    for flag, key, cast in (("stations", "profile_stations", int),
                            ("smooth-stations", "smooth_stations", int),
                            ("selection", "selection", str)):
        value = args.get(flag)
        if isinstance(value, str):
            options[key] = cast(value)
    floor = args.get("prominence-mm")
    if isinstance(floor, str):
        options["absolute_prominence"] = float(floor) / 1000.0
    if isinstance(args.get("joint-windows"), str):
        windows, source = load_joint_windows(args)
        options["joint_windows"] = windows
        options["joint_windows_source"] = source
    if isinstance(args.get("phalanx-template"), str):
        template, declaration = load_phalanx_template(args)
        options["phalanx_template"] = template
        # the declaration goes to the REPORT, never into produce_side:
        # the shared instrument takes measurement options and this is
        # provenance about where one of them came from.
        if report is not None:
            report["phalanx_template"] = declaration
    return options


def load_correction_band(args, connector, side):
    """How far past the seam Gary's approved wrist correction reached.

    Optional, and its absence only makes the probe STRICTER: without
    it the correction band is measured as placement error and the run
    refuses. It is bound to this seam by the connector the correction
    itself names -- a band read off the other wrist would hide a real
    placement error on this one.
    """
    key = "%s-correction" % side.lower()
    path = args.get(key)
    if not isinstance(path, str):
        return None
    correction = json.loads(Path(path).read_text(encoding="utf-8"))
    named = correction.get("connector")
    if not isinstance(named, str):
        raise SystemExit(
            "--%s %s names no connector, so the band it edited cannot "
            "be bound to the seam this run measures" % (key, path))
    theirs = json.loads(Path(named).read_text(encoding="utf-8"))
    try:
        band_m = pl.correction_band_m(correction, connector, theirs)
    except ValueError as exc:
        raise SystemExit("--%s %s: %s" % (key, path, exc))
    return band_m, {
        "record": path,
        "schema": correction.get("schema"),
        "connector_named": named,
        "connector_content_digest": theirs.get("content_digest"),
        "parameters": correction.get("parameters"),
        "max_displacement_mm": (correction.get("flare") or {}).get(
            "max_displacement_mm"),
        "band_mm": round(band_m * 1000.0, 4),
        "why": ("the surface distal of the collar that Gary's approved "
                "widening moved. It is excluded from the placement "
                "probe because it is an approved edit to the body, not "
                "a disagreement about where the part landed."),
    }


def place_source(args, connector, side, points, adj, report):
    """The Meshy source, carried into this body's space and proved there.

    The affine is re-derived from the RETOPOLOGISED part the assembly
    placed -- `assembly.json` records the scale and the collar depth and
    not the rotation, so it cannot be read back -- and then verified
    against the hand that is on the body to a tenth of a millimetre.
    Only after that is the dense source carried through the same affine.
    Both GLBs live in one part space, so the map derived from one is the
    map for the other, and the 1.93 M triangle mesh needs no second
    orientation pass of its own.
    """
    origin = np.asarray(connector["frame"]["origin"], dtype=np.float64)
    axis = np.asarray(connector["frame"]["normal"], dtype=np.float64)
    axis = axis / float(np.linalg.norm(axis))
    scale = float(args.get("part-scale-mm") or PART_SCALE_MM) / 1000.0
    part_side = args.get("part-side")
    if not isinstance(part_side, str):
        raise SystemExit("--part-side is required beside --part: a part-space "
                         "connector cannot check its own chirality, and a "
                         "reflection guessed wrong measures a mirror image")

    band = load_correction_band(args, connector, side)
    linear, offset, placed, evidence = recover_placement(
        Path(args["part"]), connector, part_side, scale)
    _seam, hand, _st, _r = flood_hand(points, adj, origin, axis, 0.075)
    verify_placement(placed, points[hand], connector, side, report,
                     correction_end_m=None if band is None else band[0])
    report["placement"][side]["derivation"] = evidence
    report["placement"][side]["correction"] = (
        None if band is None else band[1])

    objs = import_welded(Path(args["source"]))
    src_pts, src_tris, _e, _n = mesh_arrays(objs)
    for obj in objs:
        bpy.data.objects.remove(obj, do_unlink=True)
    report["placement"][side]["source"] = {
        "glb": args["source"], "sha256": sha256_of(args["source"]),
        "vertices": int(src_pts.shape[0]),
        "triangles": int(src_tris.shape[0]),
        "used_for": ("the PERIMETER CURVE only. The tubes, their vertices, "
                     "their tips and every bone written come from the "
                     "assembled candidate; no vertex of it is moved."),
    }
    return (src_pts @ linear.T + offset, src_tris)


#: A REGISTERED map (Replay R1, 2026-09-26) cannot be verified to the
#: assembler's 0.1 mm: the P-8k hands were decimated and assembled onto a donor
#: body before they reached this one, so the source lands on them to within a
#: few millimetres, not exactly. These limits were set AFTER the first
#: registration was measured (p95 2.32 / 1.89 mm, max 4.53 / 3.67 mm) and say
#: so in the report; they are well under a digit's joint windows (a finger is
#: ~100 mm, and each window spans ~30 mm of it).
AFFINE_P95_M, AFFINE_MAX_M = 0.0030, 0.0060


def place_source_affine(args, connector, side, points, adj, report):
    """The source carried by a MEASURED source->body map, proved on the hand.

    `hand_source_registration.py` fits the map on this very subject. It is
    re-proved here against the hand that is on the body -- every hand vertex
    distal of the Hand head must lie on the mapped source surface within the
    limits above -- before a single perimeter is read from it.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    path = Path(args["source-affine-%s" % side.lower()])
    reg = json.loads(path.read_text(encoding="utf-8"))
    if reg.get("side") != side:
        raise SystemExit("%s is the registration for %s, not %s" % (path, reg.get("side"), side))
    if reg["source"]["sha256"] != sha256_of(args["source"]):
        raise SystemExit("%s was fitted on another source than %s" % (path, args["source"]))
    linear = np.asarray(reg["linear"], dtype=np.float64)
    offset = np.asarray(reg["offset"], dtype=np.float64)
    objs = import_welded(Path(args["source"]))
    src_pts, src_tris, _e, _n = mesh_arrays(objs)
    for obj in objs:
        bpy.data.objects.remove(obj, do_unlink=True)
    mapped = src_pts @ linear.T + offset
    origin = np.asarray(connector["frame"]["origin"], dtype=np.float64)
    axis = np.asarray(connector["frame"]["normal"], dtype=np.float64)
    axis = axis / float(np.linalg.norm(axis))
    _seam, hand, _st, _r = flood_hand(points, adj, origin, axis, 0.075)
    head_station = abs(float(connector["frame"]["bone_relative"]["station_m"]))
    if float(axis @ (points[hand].mean(axis=0) - origin)) < 0:
        axis = -axis
    distal = [i for i in hand if float((points[i] - origin) @ axis) > head_station]
    tree = BVHTree.FromPolygons([tuple(p) for p in mapped], [tuple(int(i) for i in f) for f in src_tris])
    dist = np.array([tree.find_nearest(Vector(points[i]))[3] for i in distal])
    p95, worst = float(np.percentile(dist, 95)), float(dist.max())
    report.setdefault("placement", {}).setdefault(side, {})["registered"] = {
        "registration": {"path": str(path), "sha256": sha256_of(str(path))},
        "reflected": bool(reg.get("reflected")),
        "verified_on_hand_vertices": len(distal),
        "p95_mm": round(p95 * 1000, 4), "max_mm": round(worst * 1000, 4),
        "limits_mm": {"p95": AFFINE_P95_M * 1000, "max": AFFINE_MAX_M * 1000},
        "limits_set": "after the first registration was measured; see AFFINE_P95_M",
    }
    if p95 > AFFINE_P95_M or worst > AFFINE_MAX_M:
        raise SystemExit("the registered map lands the %s source %.3f mm p95 / %.3f mm max "
                         "from the hand on the body, past %.1f / %.1f mm"
                         % (side, p95 * 1000, worst * 1000, AFFINE_P95_M * 1000, AFFINE_MAX_M * 1000))
    report["placement"][side]["source"] = {
        "glb": args["source"], "sha256": sha256_of(args["source"]),
        "vertices": int(src_pts.shape[0]), "triangles": int(src_tris.shape[0]),
        "used_for": "the PERIMETER CURVE only; tubes, tips and bones come from the candidate"}
    return (mapped, src_tris)


def write_refusal(out_dir, side, exc):
    """Put the gate's payload on disk, because a traceback is not evidence.

    `JointMinimaError` already carries the digit, every station
    actually detected, their prominences and the expected joint that
    is missing -- that is the ruling's requirement -- but a stage that
    only re-raises leaves that payload in a console buffer. The refusal
    is the RESULT of this run when the source does not carry the
    signature, so it is written with the same care as a pass would be.

    Nothing here softens the refusal: the exception is re-raised by the
    caller immediately afterwards and no bone is written.
    """
    payload = dict(exc.measurement or {})
    profile = payload.pop("profile", None)
    record = {
        "schema": "af-digit-rig-refusal/1",
        "side": side,
        "message": str(exc),
        "refused_by": "factory.handmap.landmark_record.joint_signature",
        "payload": payload,
        "profile": profile,
        "means": ("the source does not carry the crease this digit's "
                  "signature requires, at this floor, in this window. It "
                  "is NOT a placement failure and NOT a threshold to be "
                  "lowered until something appears."),
        "forbidden": ("borrowing the joint from the other hand, from "
                      "another digit, or from a fraction of the length"),
    }
    path = Path(out_dir) / ("refusal-%s.json" % side.lower())
    path.write_text(
        json.dumps(record, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8", newline="\n")
    print("REFUSAL written to %s" % path)
    return path


def parse_args(argv):
    args, key = {}, None
    for token in argv:
        if token.startswith("--"):
            key = token[2:]
            args[key] = True
        elif key is not None:
            args[key] = token
            key = None
    return args


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parse_args(argv)
    for required in ("subject", "left", "right", "out"):
        if not isinstance(args.get(required), str):
            raise SystemExit("--%s is required" % required)
    out_dir = Path(args["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = sha256_of(args["subject"])

    bpy.ops.wm.open_mainfile(filepath=args["subject"], load_ui=False)
    body = bpy.data.objects[args.get("mesh") or "Beeruz_Body"]
    arm_obj = bpy.data.objects[args.get("armature") or "Beeruz_Armature"]
    if body.matrix_world != Matrix.Identity(4):
        raise SystemExit("the mesh carries a non-identity object matrix; every "
                         "measurement below is in mesh space and would be "
                         "written into the armature as if it were world space")

    mesh = body.data
    points = np.empty((len(mesh.vertices), 3), dtype=np.float64)
    mesh.vertices.foreach_get("co", points.ravel())
    before_positions = [tuple(v.co) for v in mesh.vertices]
    adj = adjacency(mesh)

    report = {"schema": "af-digit-rig/1", "subject": args["subject"],
              "subject_sha256": digest, "refusals": []}
    options = measurement_options(args, report)
    affine = isinstance(args.get("source-affine-left"), str)
    if args.get("source") and not affine and not isinstance(args.get("part"), str):
        raise SystemExit("--source needs --part: the placement that carries "
                         "the source into this body is re-derived from the "
                         "retopologised part the assembly actually placed, "
                         "and proved against the hand that is on the body")

    blocks, regions = {}, {}
    for side, key in (("Left", "left"), ("Right", "right")):
        connector = json.loads(Path(args[key]).read_text(encoding="utf-8"))
        side_options = dict(options)
        if isinstance(args.get("source"), str) and affine:
            side_options["profile_mesh"] = place_source_affine(
                args, connector, side, points, adj, report)
        elif isinstance(args.get("source"), str):
            side_options["profile_mesh"] = place_source(
                args, connector, side, points, adj, report)
        try:
            block, hand, _ = measure_side(mesh, adj, points, connector,
                                          side, digest, report,
                                          side_options)
        except lr.JointMinimaError as exc:
            write_refusal(out_dir, side, exc)
            raise
        blocks[side] = block
        regions[side] = (hand, connector)

    record = lr.produce_record(blocks, mesh_sha256=digest)
    contract = contracts.load_contract(contracts.contract_path(REPO))
    contracts.require_valid_record(record, contract)
    chirality.require_bilateral_chirality(record)
    report["record"] = {
        "contract": contract.contract_id,
        "mirrored": record["mirrored"],
        "symmetry_max_residual_mm": round(
            record["symmetry_report"]["max_residual_m"] * 1000.0, 4),
        "symmetry_is": "REPORTED, never applied; the two hands were measured "
                       "separately and neither was mirrored onto the other",
    }

    bones_by_side = {side: rc.digit_bones_from_record(record, side,
                                                      contract=contract)
                     for side in ("Left", "Right")}
    rolls = write_bones(arm_obj, bones_by_side, report)

    solved, chains = {}, {}
    for side in ("Left", "Right"):
        hand, connector = regions[side]
        origin = np.asarray(connector["frame"]["origin"], dtype=np.float64)
        axis = np.asarray(connector["frame"]["normal"], dtype=np.float64)
        axis = axis / float(np.linalg.norm(axis))
        seam = [i for i in hand
                if abs(float((points[i] - origin) @ axis)) <= SEAM_BAND_M]
        cuff = flood_cuff(points, adj, seam, origin, axis)
        names = ["%sLowerArm" % side, "%sHand" % side] + \
                [b.name for b in bones_by_side[side]]
        chains[side] = {"cuff_vertices": len(cuff), "bones": names}
        solved.update(proxy_solve(body, arm_obj.data, sorted(set(hand) | set(cuff)),
                                  names, "af_digit_%s" % side.lower()))
    report["chains"] = chains

    all_names = sorted({n for side in chains for n in chains[side]["bones"]})
    apply_weights(body, solved, all_names, report)
    verify_untouched(body, before_positions, solved, report)

    report["budgets"] = {
        "bones": len(arm_obj.data.bones),
        "triangles": sum(len(p.vertices) - 2 for p in mesh.polygons),
        "shape_keys": len(mesh.shape_keys.key_blocks) if mesh.shape_keys else 0,
        "materials": sorted({m.name for o in bpy.data.objects
                             if o.type == "MESH" and o.data.materials
                             for m in o.data.materials if m}),
    }
    report["approves"] = ("NOTHING. Bones and weights are measured and "
                          "written; whether the hands LOOK right is Gary's.")

    (out_dir / "record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8", newline="\n")
    (out_dir / "digit_rig.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8", newline="\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "rigged.blend"))
    report["stage_report"] = str(stage_report.write_stage_report(
        out_dir / "rigged.blend", stage="lord_z_digit_rig",
        extra={"refusals": report["refusals"]}))
    (out_dir / "digit_rig.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2, sort_keys=True, default=float))
    if report["refusals"]:
        raise SystemExit("REFUSED: %s" % "; ".join(report["refusals"]))
    print("<<<DIGIT_RIG_OK>>>")


if __name__ == "__main__":
    main()
