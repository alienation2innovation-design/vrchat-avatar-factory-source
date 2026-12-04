"""Derive the canonical connector FROM the current body.

Gary's factory direction, 2026-09-09: the current body creates the
canonical interface, and every replacement region must terminate in an
exact derived copy of it.

So this is the authoritative half of the puzzle. It opens the exact
body candidate, cuts it at an anatomically declared BONE-RELATIVE
station, and records the resulting ring completely enough that the
replacement side can be built to match it without ever consulting the
generated part: ordered vertices, a reproducible vertex zero, the local
frame, normals, tangents, UVs, per-vertex weights, shape-key
participation and the collar depth.

It writes two things:

    connector.json   the artifact, gated by factory.connector.canonical
    socket.blend     the body with the old region removed, whose open
                     ring IS that connector

WHAT IT MAY NOT DO. It may not consult, measure or accommodate the
replacement part in any way. The moment a cut station is chosen because
it suits the generated hand, the interface stops being canonical and
becomes another negotiated fit -- which is the failure this whole
system replaces.

ANCHOR. Vertex zero is the loop vertex whose angle about +normal is
closest to +tangent_u, measured in the connector frame. It is stated as
a rule and recomputed rather than remembered, because an anchor that is
"whichever vertex the iterator reached first" rotates every subsequent
correspondence by a constant that nothing downstream can detect.

ROLL REFERENCE (iteration 3, lane L1). The body's roll reference is the
PALM NORMAL of the body's own hand, measured on the body BEFORE the cut
by `palmnormal.measure_palm_normal` -- the same instrument the
assembler applies to the part -- and recorded as `frame.anatomy.
palm_normal` with its sign evidence, its alternative-instrument band
and the body hand's own thumb-split direction (kept for the chirality
check). `anatomy.thumb` (Hand -> ThumbProximal) is still recorded, but
it is no longer what the part is rolled to: on this body it is a shared
metacarpal-row offset, not a thumb direction (ROLL-MEASUREMENT.json).
A hand whose palm normal cannot be measured REFUSES here; nothing
downstream is handed a default.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.connector import canonical as C   # noqa: E402

from blender_scripts.authoring.connector import palmnormal as PN   # noqa: E402
from blender_scripts.authoring import stage_report                # noqa: E402


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                          encoding="utf-8", newline="\n")


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise SystemExit("cannot normalise a zero vector")
    return v / n


def order_boundary_loop(bm):
    """The single open ring, in traversal order.

    Refuses on anything but exactly one ring. Two rings means the cut
    plane caught something else as well -- a cuff, a strap, the other
    arm -- and a connector derived from an ambiguous cut would send the
    replacement to the wrong opening.
    """
    border = [e for e in bm.edges if len(e.link_faces) == 1]
    if not border:
        raise SystemExit("the cut left no open boundary at all")

    # KEYED ON THE ELEMENTS, NOT ON `.index`.
    #
    # bmesh does not refresh `.index` after a topology change unless
    # `index_update()` is called, so after a weld several edges can
    # share a stale index. A visited-set keyed on those indices then
    # marks edges seen that were never walked, the traversal stops
    # early, and the leftovers come back as extra rings: this returned
    # "3 rings of sizes [61, 1, 1]" for a boundary that was in fact one
    # clean 61-edge cycle with every vertex at degree 2.
    adjacency = {}
    for edge in border:
        for vert in edge.verts:
            adjacency.setdefault(vert, []).append(edge)

    rings, seen = [], set()
    for start in border:
        if start in seen:
            continue
        vert = start.verts[0]
        ring, edge, cursor = [vert], start, vert
        seen.add(start)
        while True:
            cursor = edge.other_vert(cursor)
            nxt = [e for e in adjacency.get(cursor, []) if e not in seen]
            if not nxt:
                break
            ring.append(cursor)
            edge = nxt[0]
            seen.add(edge)
        rings.append(ring)

    rings.sort(key=len, reverse=True)
    if len(rings) != 1:
        raise SystemExit(
            "the cut station opened %d rings of sizes %s. A canonical "
            "cut station is ONE closed loop; bridging an ambiguous cut "
            "joins the wrong surfaces together."
            % (len(rings), [len(r) for r in rings]))
    bm.verts.index_update()
    return [v.index for v in rings[0]]


def main() -> int:
    import bmesh
    import bpy
    from mathutils import Vector

    args = _args()
    subject = Path(args["subject"])
    out_dir = Path(args["out"])
    side = args.get("side", "left")
    region = args.get("region", "wrist")
    tag = side.capitalize()
    child_bone = args.get("child_bone", tag + "Hand")
    parent_bone = args.get("parent_bone", tag + "LowerArm")
    station_m = float(args.get("station", -0.046))
    collar_mm = float(args.get("collar", 46.0))
    collar_rings = int(args.get("rings", 6))
    avatar_id = args.get("avatar", "lord-beeruz")
    lineage = args.get("lineage", "A2 5.0.0-pc-chainrepair")
    mesh_name = args.get("mesh", "Beeruz_Body")
    isolate = args.get("isolate", "halfspace")
    cut_reach_m = float(args.get("cut_reach", 0.12))
    cut_window_m = float(args.get("cut_window", 0.06))
    lobes_from = args.get("lobes", "connectivity")
    removed_component_vertices = None
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(mesh_name)
    if body is None:
        raise SystemExit("the subject carries no %s mesh" % mesh_name)
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise SystemExit("the subject carries no armature")

    shape_keys_before = (len(body.data.shape_keys.key_blocks)
                         if body.data.shape_keys else 0)

    head = arm.matrix_world @ arm.data.bones[child_bone].head_local
    parent_head = arm.matrix_world @ arm.data.bones[parent_bone].head_local
    axis = _unit(np.asarray(head - parent_head))      # +distal
    origin = np.asarray(head) + axis * station_m

    # THE FRAME. tangent_u is world +Z projected onto the cut plane --
    # a stable, side-independent choice, so the anchor rule means the
    # same thing on both hands. tangent_v completes a RIGHT-handed
    # basis; getting that cross product backwards is how this campaign
    # once moved the right hand 137.6 mm with one flipped basis vector.
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(up, axis))) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    tangent_u = _unit(up - axis * float(np.dot(up, axis)))
    tangent_v = _unit(np.cross(axis, tangent_u))

    # THE BODY'S OWN ANATOMY, recorded so the replacement's ROLL is
    # canonical too.
    #
    # Aligning the limb axis alone leaves the part free to rotate about
    # it, which means the palm can end up facing anywhere and nothing
    # measures it. The rig already knows where the thumb belongs, so the
    # body answers this question the same way it answers every other one
    # here. Recorded in connector-local (u, v), perpendicular to the
    # cut, so it is a direction the part can be matched to.
    anatomy = {}
    for role, candidates in (("thumb", (tag + "ThumbProximal",
                                        tag + "Thumb1", tag + "Thumb")),
                             ("middle", (tag + "MiddleProximal",
                                         tag + "Middle1"))):
        bone = next((n for n in candidates if n in arm.data.bones), None)
        if bone is None:
            continue
        point = np.asarray(arm.matrix_world @ arm.data.bones[bone].head_local)
        direction = point - np.asarray(head)
        direction = direction - axis * float(np.dot(direction, axis))
        length = float(np.linalg.norm(direction))
        if length > 1e-9:
            direction = direction / length
            anatomy[role] = {
                "bone": bone,
                "direction_world": [float(c) for c in direction],
                "direction_local_uv": [
                    float(np.dot(direction, tangent_u)),
                    float(np.dot(direction, tangent_v))],
            }
    anatomy["why"] = (
        "the limb axis alone does not fix the ROLL, so without this the "
        "replacement's palm may face any direction and nothing measures "
        "it. The roll reference is the body hand's own PALM NORMAL "
        "(`palm_normal`, measured on the mesh before the cut); the bone "
        "directions above are kept as a record and the mesh thumb split "
        "inside `palm_normal` is the chirality check.")

    # --- cut the body, discard the old region -----------------------
    if body.matrix_world != body.matrix_world.Identity(4):
        body.data.transform(body.matrix_world)
        body.matrix_world = body.matrix_world.Identity(4)

    # THE BODY HAND'S OWN PALM NORMAL, measured before the cut removes
    # it. Everything distal of the child bone's head (station > 46 mm
    # past the seam) is the hand; nothing else of the body lies past
    # its own wrist plane along the forearm axis. The same call, with
    # the same station rule, is what the assembler applies to the part.
    me = body.data
    me.calc_loop_triangles()
    _pts = np.empty((len(me.vertices), 3), dtype=np.float64)
    me.vertices.foreach_get("co", _pts.ravel())
    _tris = np.empty((len(me.loop_triangles), 3), dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", _tris.ravel())
    _edges = np.empty((len(me.edges), 2), dtype=np.int64)
    me.edges.foreach_get("vertices", _edges.ravel())
    _normals = np.empty((len(me.vertices), 3), dtype=np.float64)
    me.vertex_normals.foreach_get("vector", _normals.ravel())
    # DIGIT LOBES FROM THE BODY'S OWN FINGER WEIGHTS.
    #
    # The connectivity route finds lobes by walking the mesh, which
    # works on the generated master and fails on the retopologised
    # character: the coarse web never separates, so four digits read as
    # one 1,544-vertex lobe and the instrument refuses. The refusal is
    # right -- connectivity genuinely cannot see the digits at that
    # density -- but this body is RIGGED, and its finger weights already
    # say which vertex belongs to which digit. That is the body
    # answering the question about itself, which is the same standard
    # every other field here is held to.
    #
    # THE HAND IS NAMED, NOT ASSUMED. `measure_palm_normal` otherwise
    # takes the hand to be an infinite half-space beyond the wrist
    # plane, which on a hanging arm contains the legs. The hand is the
    # piece of the distal side that the child bone's tail sits in --
    # the same rule `--isolate component` uses to decide what to
    # delete, so the region measured and the region replaced are the
    # same region by construction.
    hand_vertices = None
    if isolate == "component":
        _tail = np.asarray(arm.matrix_world
                           @ arm.data.bones[child_bone].tail_local)
        _st = (_pts - origin) @ axis
        _distal = np.nonzero(_st > 1e-9)[0]
        if len(_distal) == 0:
            raise SystemExit("no geometry lies distal of the cut plane")
        _in = set(int(i) for i in _distal)
        _adj = {}
        for a, b in _edges:
            a, b = int(a), int(b)
            if a in _in and b in _in:
                _adj.setdefault(a, []).append(b)
                _adj.setdefault(b, []).append(a)
        _seed = int(_distal[int(np.argmin(
            np.linalg.norm(_pts[_distal] - _tail, axis=1)))])
        _seen, _stack = {_seed}, [_seed]
        while _stack:
            _n = _stack.pop()
            for _m in _adj.get(_n, ()):
                if _m not in _seen:
                    _seen.add(_m)
                    _stack.append(_m)
        hand_vertices = np.asarray(sorted(_seen), dtype=np.int64)
        # Reindex the component into a standalone hand mesh. The palm
        # instrument sweeps CONTOURS over every triangle it is given, so
        # handing it the body would put the torso, the far arm and both
        # legs into the count that is supposed to be reading digits.
        _remap = {int(v): i for i, v in enumerate(hand_vertices)}
        _keep = np.asarray([all(int(c) in _remap for c in t) for t in _tris],
                           dtype=bool)
        _sub_tris = np.asarray([[_remap[int(c)] for c in t]
                                for t in _tris[_keep]], dtype=np.int64)
        _ekeep = np.asarray([all(int(c) in _remap for c in e)
                             for e in _edges], dtype=bool)
        _sub_edges = np.asarray([[_remap[int(c)] for c in e]
                                 for e in _edges[_ekeep]], dtype=np.int64)
        _sub_pts = _pts[hand_vertices]
        _sub_normals = _normals[hand_vertices]

    lobe_groups = None
    lobe_note = None
    if lobes_from == "weights":
        digits = ("Thumb", "Index", "Middle", "Ring", "Little")
        joints = ("Proximal", "Intermediate", "Distal")
        by_digit = {}
        for digit in digits:
            idxs = [body.vertex_groups[tag + digit + j].index
                    for j in joints
                    if (tag + digit + j) in body.vertex_groups]
            if idxs:
                by_digit[digit] = set(idxs)
        if len(by_digit) < 2:
            raise SystemExit("--lobes weights needs finger vertex groups on "
                             "%s; found %d" % (mesh_name, len(by_digit)))
        buckets = {d: [] for d in by_digit}
        for vert in body.data.vertices:
            totals = {d: 0.0 for d in by_digit}
            for g in vert.groups:
                for d, idxs in by_digit.items():
                    if g.group in idxs:
                        totals[d] += float(g.weight)
            best = max(totals, key=lambda d: totals[d])
            if totals[best] > 0.5:
                buckets[best].append(vert.index)
        lobe_groups = [np.asarray(v, dtype=np.int64)
                       for v in buckets.values() if v]
        if hand_vertices is not None:
            lobe_groups = [np.asarray([_remap[i] for i in g
                                       if int(i) in _remap],
                                      dtype=np.int64)
                           for g in lobe_groups]
            lobe_groups = [g for g in lobe_groups if len(g)]
        lobe_note = {d: len(v) for d, v in buckets.items()}
        if len(lobe_groups) < 2:
            raise SystemExit("--lobes weights produced %d digit lobes on "
                             "%s: %r" % (len(lobe_groups), mesh_name,
                                         lobe_note))

    if hand_vertices is not None:
        _pn_pts, _pn_tris = _sub_pts, _sub_tris
        _pn_edges, _pn_normals = _sub_edges, _sub_normals
    else:
        _pn_pts, _pn_tris = _pts, _tris
        _pn_edges, _pn_normals = _edges, _normals
    try:
        palm_record = PN.measure_palm_normal(
            _pn_pts, _pn_tris, _pn_edges, origin, axis, tangent_u,
            tangent_v, station_lo_m=-station_m, normals=_pn_normals,
            lobe_groups=lobe_groups)
    except PN.PalmNormalRaise as exc:
        raise SystemExit("the body hand's palm normal cannot be measured, "
                         "so no roll reference exists for this connector: "
                         "%s" % exc)
    anatomy["palm_normal"] = PN.connector_field(palm_record)
    _write_json(out_dir / "palm-normal.json",
                {"schema": "af-body-palm-normal/1", "side": side,
                 "child_bone": child_bone, "record": palm_record})

    # ONE tolerance for the cut and for classifying what the cut made.
    # bisect_plane snaps at `dist`; anything nearer the plane than this
    # is ON it and belongs to both sides.
    #
    # AND IT IS THE CONNECTOR GATE'S OWN POSITION TOLERANCE (0.01 mm). The
    # cut used to snap at 1e-7 m and classify at 1e-6 m -- two constants the
    # comment above said must be one -- and both were finer than the gate
    # that judges the cut. Replay R1 (2026-09-26): a plane passing 0.002 mm
    # from an existing vertex left that vertex unsnapped and cut both of its
    # edges, so two seam vertices landed micrometres apart and the gate
    # refused the loop as degenerate. Snapping at the gate's tolerance makes
    # that vertex a ring vertex itself; it moves by at most 0.01 mm.
    CUT_TOL_M = 1e-5

    bm = bmesh.new()
    bm.from_mesh(body.data)
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    if isolate == "halfspace":
        # `clear_outer` removes the POSITIVE side of the plane normal,
        # which here is everything distal: the old hand. An earlier
        # writer had this inverted and deleted the entire arm instead,
        # reporting a cheerful vertex count for the hand it had meant to
        # remove.
        #
        # IT IS ONLY SAFE WHEN NOTHING ELSE LIES OUTWARD. The plane is
        # INFINITE, so "the positive side" is a half-space, not a
        # region. On the A2 chain-repair body the forearm axis was
        # horizontal (normal z = 0.0 exactly) and nothing but the hand
        # lay beyond the wrist plane, so this was sound. On a body whose
        # arms HANG, the same half-space contains the feet: measured on
        # 0.4.0-pc-face, axis (0.634, -0.178, -0.752), a foot sits
        # +436 mm outward of the wrist plane. This mode would delete it
        # and still report a clean 61-vertex ring, because the ring it
        # checks is the wrist's.
        bmesh.ops.bisect_plane(bm, geom=geom, dist=CUT_TOL_M,
                               plane_co=Vector(origin),
                               plane_no=Vector(axis),
                               clear_outer=True, clear_inner=False)
    elif isolate == "component":
        # THE HAND IS A COMPONENT, NOT A HALF-SPACE. Cut without
        # clearing, then delete exactly the piece of the distal side
        # that the child bone's tail sits in. Pose-independent: it
        # cannot reach the feet, because reaching them would mean
        # crossing the cut plane, which the walk refuses to do.
        #
        # AND THE CUT ITSELF IS LOCAL. The plane is infinite, and bisecting
        # the WHOLE body sliced edge loops through every surface the plane
        # crosses: on a hanging arm, both thighs and the tail (found
        # 2026-09-28 by scope_preservation: 317 new vertices below 0.55 m in
        # the accepted e98e90a6 and 292 in the assembly dev run, at
        # positions that move with the cut station). Only faces with a
        # vertex within `cut_reach_m` of the limb axis and `cut_window_m` of
        # the plane are cut; nothing else of the body gains a vertex.
        _o = np.asarray(origin, dtype=np.float64)
        _ax = np.asarray(axis, dtype=np.float64)

        def _near(vco):
            rel = np.asarray(vco, dtype=np.float64) - _o
            along = float(rel @ _ax)
            radial = float(np.linalg.norm(rel - _ax * along))
            return abs(along) <= cut_window_m and radial <= cut_reach_m

        near_v = {v for v in bm.verts if _near(v.co)}
        cut_faces = [f for f in bm.faces if any(v in near_v for v in f.verts)]
        cut_edges = {e for f in cut_faces for e in f.edges}
        cut_verts = {v for f in cut_faces for v in f.verts}
        geom = list(cut_verts) + list(cut_edges) + cut_faces
        bmesh.ops.bisect_plane(bm, geom=geom, dist=CUT_TOL_M,
                               plane_co=Vector(origin),
                               plane_no=Vector(axis),
                               clear_outer=False, clear_inner=False)
        bm.verts.ensure_lookup_table()
        # WELD CUT POINTS THE GATE WOULD CALL ONE POINT. A plane crossing a
        # very short edge of the body puts two cut vertices micrometres
        # apart (0.002 mm, Replay R1 Left at -56 mm); the connector gate
        # refuses such a loop as degenerate, correctly. They are welded here
        # at the same tolerance, so the seam never carries a duplicate.
        plane_verts = [v for v in bm.verts
                       if abs(float(np.dot(np.asarray(v.co, dtype=np.float64) - origin, axis)))
                       <= CUT_TOL_M]
        if plane_verts:
            bmesh.ops.remove_doubles(bm, verts=plane_verts, dist=CUT_TOL_M)
            bm.verts.ensure_lookup_table()
        tail = np.asarray(arm.matrix_world
                          @ arm.data.bones[child_bone].tail_local)

        def _signed(vert):
            return float(np.dot(np.asarray(vert.co, dtype=np.float64)
                                - origin, axis))

        distal = {v for v in bm.verts if _signed(v) > CUT_TOL_M}
        if not distal:
            raise SystemExit("no geometry lies distal of the cut plane, so "
                             "there is no region to replace")
        seed = min(distal, key=lambda v: float(np.linalg.norm(
            np.asarray(v.co, dtype=np.float64) - tail)))
        seen, stack = {seed}, [seed]
        while stack:
            vert = stack.pop()
            for edge in vert.link_edges:
                other = edge.other_vert(vert)
                if other in distal and other not in seen:
                    seen.add(other)
                    stack.append(other)
        # THE CUT VERTICES ARE THE RING, AND THEY BELONG TO BOTH SIDES.
        # bisect_plane inserts new vertices ON the plane and snaps to it
        # within `dist`, so "on the plane" means within that SAME
        # tolerance -- not within float epsilon of zero. Classifying the
        # ring with 1e-9 against a cut made at 1e-7 leaves `on_plane`
        # EMPTY, which silently collapses the test below back to
        # `all(v in seen)`: the hand keeps its last face row, and the
        # opening becomes that skirt's jagged far edge instead of the
        # plane cut. Measured: a 71-vertex boundary spanning 14.68 mm
        # along the normal, 401.33 mm around, against an analytic
        # section of 288.13 mm at the same station. The two thresholds
        # must be one constant, because a gap between them is a class of
        # vertex that is neither distal nor on the plane.
        on_plane = {v for v in bm.verts if abs(_signed(v)) <= CUT_TOL_M}
        doomed_faces = [f for f in bm.faces
                        if any(v in seen for v in f.verts)
                        and all(v in seen or v in on_plane for v in f.verts)]
        bmesh.ops.delete(bm, geom=doomed_faces, context="FACES")
        bm.verts.ensure_lookup_table()
        leftovers = [v for v in bm.verts if not v.link_faces]
        if leftovers:
            bmesh.ops.delete(bm, geom=leftovers, context="VERTS")
        removed_component_vertices = len(seen)
    else:
        raise SystemExit("--isolate must be 'halfspace' or 'component', "
                         "not %r" % (isolate,))
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    ring = order_boundary_loop(bm)

    coords = {i: np.asarray(bm.verts[i].co, dtype=np.float64) for i in ring}
    normals = {i: np.asarray(bm.verts[i].normal, dtype=np.float64)
               for i in ring}

    def local_of(index):
        d = coords[index] - origin
        return np.array([float(np.dot(d, tangent_u)),
                         float(np.dot(d, tangent_v)),
                         float(np.dot(d, axis))])

    # WINDING. Order the ring counter-clockwise about +normal first, so
    # the stored order is a stated convention rather than whatever the
    # traversal happened to produce.
    signed = 0.0
    for i, index in enumerate(ring):
        a, b = local_of(index), local_of(ring[(i + 1) % len(ring)])
        signed += a[0] * b[1] - a[1] * b[0]
    if signed < 0.0:
        ring = [ring[0]] + ring[:0:-1]
        signed = -signed

    # ANCHOR: the vertex whose local angle is closest to +tangent_u.
    angles = [math.atan2(local_of(i)[1], local_of(i)[0]) for i in ring]
    zero = min(range(len(ring)), key=lambda k: abs(angles[k]))
    ring = ring[zero:] + ring[:zero]

    # OUTWARD ORIENTATION. Each boundary edge has exactly one face; if
    # that face's own winding runs with the stored order, the outward
    # surface follows it. This is the field the part must COMPLEMENT.
    follows = None
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        edge = next((e for e in bm.verts[a].link_edges
                     if e.other_vert(bm.verts[a]).index == b
                     and len(e.link_faces) == 1), None)
        if edge is None:
            continue
        face = edge.link_faces[0]
        loop_verts = [v.index for v in face.verts]
        pos = loop_verts.index(a)
        follows = loop_verts[(pos + 1) % len(loop_verts)] == b
        break
    if follows is None:
        raise SystemExit("no boundary edge of the ring carries a face")

    uv_layer = bm.loops.layers.uv.active
    uvs = []
    if uv_layer is not None:
        for index in ring:
            found = None
            for loop in bm.verts[index].link_loops:
                found = loop[uv_layer].uv
                break
            uvs.append([float(found[0]), float(found[1])] if found
                       else [0.0, 0.0])

    bm.to_mesh(body.data)
    bm.free()
    body.data.update()

    # WEIGHTS, read from the object after the cut so they are the
    # interpolated values the seam actually carries.
    groups = {g.index: g.name for g in body.vertex_groups}
    weights = []
    for index in ring:
        row = {}
        for element in body.data.vertices[index].groups:
            name = groups.get(element.group)
            if name and element.weight > 0.0:
                row[name] = round(float(element.weight), 9)
        total = sum(row.values())
        if total > 0.0:
            row = {k: round(v / total, 9) for k, v in row.items()}
        weights.append(row)

    shape_participation = {}
    keys = body.data.shape_keys
    if keys:
        basis = keys.key_blocks[0]
        for block in keys.key_blocks[1:]:
            worst = 0.0
            for index in ring:
                worst = max(worst, float(
                    (block.data[index].co - basis.data[index].co).length))
            if worst > 1e-9:
                shape_participation[block.name] = round(worst * 1000.0, 6)

    world = [[float(c) for c in coords[i]] for i in ring]
    local = [[float(c) for c in local_of(i)] for i in ring]
    tangents = []
    for i in range(len(ring)):
        nxt = coords[ring[(i + 1) % len(ring)]]
        tangents.append([float(c) for c in _unit(nxt - coords[ring[i]])])

    principal = [
        float(max(p[0] for p in local) - min(p[0] for p in local)) * 1000.0,
        float(max(p[1] for p in local) - min(p[1] for p in local)) * 1000.0,
    ]

    connector = {
        "schema_version": C.SCHEMA_VERSION,
        "connector_id": "%s-%s-%s-r1" % (avatar_id, region, side),
        "notes": ("derived FROM the body. The replacement terminates in "
                  "an exact copy of this ring; it was never consulted "
                  "about where the ring should be."),
        "avatar": {"id": avatar_id, "lineage": lineage},
        "source_body": {"path": args.get("subject_rel", subject.as_posix()),
                        "sha256": C.sha256_file(subject),
                        "mesh_name": mesh_name},
        "region": region,
        "side": side,
        "bones": {"parent": parent_bone, "child": child_bone},
        "frame": {
            "origin": [float(c) for c in origin],
            "normal": [float(c) for c in axis],
            "tangent_u": [float(c) for c in tangent_u],
            "tangent_v": [float(c) for c in tangent_v],
            "anatomy": anatomy,
            "bone_relative": {
                "bone": child_bone,
                "station_m": station_m,
                "axis": [float(c) for c in axis],
                "why_this_station": (
                    "%.1f mm proximal of the %s head. The forearm narrows "
                    "going proximal, so the adapter widens LESS over MORE "
                    "length; and the station sits inside the costume span, "
                    "so the seam is beneath the cuff. Concealment is not "
                    "the connection -- it is a bonus on top of one."
                    % (abs(station_m) * 1000.0, child_bone)),
            },
        },
        "seam_loop": {
            "vertex_count": len(ring),
            "winding": {"outward_follows_stored_order": bool(follows),
                        "signed_area_mm2": round(signed * 0.5 * 1e6, 6)},
            "anchor": {
                "rule": ("the loop vertex whose angle about +normal is "
                         "closest to +tangent_u, where tangent_u is world "
                         "+Z projected onto the cut plane"),
                "local": local[0],
                "source_vertex_index": int(ring[0]),
            },
            "local_coordinates": local,
            "world_coordinates": world,
            "normals": [[float(c) for c in _unit(normals[i])] for i in ring],
            "tangents": tangents,
            "uvs": uvs or None,
            "weights": weights,
            "shape_key_participation": shape_participation,
        },
        "dimensions": {
            "circumference_mm": C.polyline_length_mm(world),
            "area_mm2": round(abs(signed) * 0.5 * 1e6, 6),
            "principal_mm": principal,
        },
        "collar": {
            "overlap_depth_mm": collar_mm,
            "rings": collar_rings,
            "ring_spacing_mm": collar_mm / collar_rings,
            "concealed_by": "the wrist cuff",
            "structurally_valid_without_concealment": True,
        },
        "transition_mask": {"from_station_m": station_m,
                            "to_station_m": station_m + collar_mm / 1000.0},
        "protected": {
            "body_side": "everything proximal of the canonical seam",
            "part_side": ("everything distal of the transition mask: the "
                          "palm, thumb, all five digits, every claw and "
                          "the hand's length"),
        },
        "materials": {
            "slots": [s.material.name for s in body.material_slots
                      if s.material],
            "seam_material": args.get("seam_material", "skin"),
        },
        "uv": {"texel_density_target_px_per_m": None,
               "seam_is_a_uv_seam": bool(uv_layer is None)},
        "tolerances": {"position_mm": 0.01, "normal_deg": 5.0,
                       "uv": 0.001, "weight": 1e-3},
    }
    if connector["seam_loop"]["uvs"] is None:
        del connector["seam_loop"]["uvs"]
    connector["content_digest"] = C.content_digest(connector)

    problems = C.refusals(connector)
    report = {
        "schema": "af-connector-extraction/1",
        "connector_id": connector["connector_id"],
        "blender": bpy.app.version_string,
        "seam_vertices": len(ring),
        "digit_lobes": {"source": lobes_from,
                        "vertices_per_digit": lobe_note},
        "hand_region": {
            "source": ("component" if hand_vertices is not None
                       else "half_space"),
            "vertices": (int(len(hand_vertices))
                         if hand_vertices is not None else None)},
        "isolation": {
            "mode": isolate,
            "cut_reach_m": cut_reach_m, "cut_window_m": cut_window_m,
            "removed_component_vertices": removed_component_vertices,
            "why": ("'component' deletes the connected piece the child "
                    "bone's tail sits in; 'halfspace' deletes everything "
                    "outward of an INFINITE plane and is only sound when "
                    "nothing else lies beyond the cut."),
        },
        "circumference_mm": connector["dimensions"]["circumference_mm"],
        "principal_mm": principal,
        "outward_follows_stored_order": bool(follows),
        "shape_keys": {"before": shape_keys_before,
                       "after": (len(body.data.shape_keys.key_blocks)
                                 if body.data.shape_keys else 0),
                       "participating_at_seam": len(shape_participation)},
        "palm_normal": {
            "uv_angle_deg": palm_record["uv_angle_deg"],
            "band_deg": palm_record["band_deg"],
            "claw_curl_mm": palm_record["sign"]["claw_curl_mm"],
            "checks": {k: v["verdict"] for k, v in
                       palm_record["sign"]["checks"].items()},
            "thumb_split_uv_angle_deg":
                palm_record["thumb_split"]["uv_angle_deg"],
            "bone_thumb_uv_angle_deg": (
                math.degrees(math.atan2(
                    anatomy["thumb"]["direction_local_uv"][1],
                    anatomy["thumb"]["direction_local_uv"][0]))
                if "thumb" in anatomy else None),
        },
        "refusals": problems,
    }
    _write_json(out_dir / "connector.json", connector)
    _write_json(out_dir / "extraction.json", report)

    if problems:
        print(json.dumps(report, indent=2))
        raise SystemExit("the extracted connector is refused by its own "
                         "gate: %s" % problems[0])

    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "socket.blend"))
    report["stage_report"] = str(stage_report.write_stage_report(
        out_dir / "socket.blend", stage="connector extract_connector",
        extra={"connector": str(out_dir / "connector.json")}))
    _write_json(out_dir / "extraction.json", report)
    print(json.dumps(report, indent=2))
    print("<<<CONNECTOR_EXTRACTED_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
