"""Adapt a generated part to a canonical connector, then assemble.

The second half of Gary's model, and the only Blender WRITER in the
flow:

    ADAPT REPLACEMENT TO CONNECTOR -> VERIFY EXACT MATCH -> ASSEMBLE

WHAT MAKES THIS DIFFERENT FROM BRIDGING TWO CUTS. The part's proximal
seam is never sampled from the part. It is the connector's own ordered
loop, copied. The part is retopologized INTO that loop inside the
transition mask, so by the time anything is joined the two rings are
the same N points in the same order, and assembly is a weld of vertex i
to vertex i with nothing to search for and nothing to approximate.

    body socket ring  (N, canonical)
      |  weld i <-> i
    collar / adapter loft   (N wide, every ring)
      |  weld i <-> i
    part contour collapsed to N, on the part's own surface
      |
    the approved hand, untouched

THE PART'S FROZEN SURFACE. Everything distal of the transition mask is
not edited: not scaled non-uniformly, not smoothed, not nudged to fit.
The only uniform scale applied is the one the connector's own fit
declares, and the preservation measurement at the end is taken against
the part as it arrived.

REFUSALS BEFORE WRITING. `pair_refusals` runs on the two connectors
BEFORE the assembly weld, and `assembly_refusals` runs on the measured
result before the candidate is saved. A candidate that cannot pass its
own gate is not written to disk with a note explaining itself.

ROLL (iteration 3, lane L1). The part is rolled so that ITS palm normal
-- `palmnormal.measure_palm_normal` on the part, distal of its own
wrist cut -- coincides with the body hand's palm normal the connector
records in `frame.anatomy.palm_normal`. One instrument on both sides.
The thumb direction is no longer the reference: it is a CHIRALITY
check (both thumbs on the same side of the palm plane, by more than
the band), and it RAISES rather than corrects. The placed part is
re-measured in the body frame and the residual is recorded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring.connector import partaxis            # noqa: E402
from blender_scripts.authoring.connector.extract_connector import (   # noqa: E402
    order_boundary_loop)
from factory.connector import canonical as C          # noqa: E402
from factory.connector import profile as CP           # noqa: E402
from factory.connector.mesh import Mesh               # noqa: E402
from factory.connector.nearest import NearestPoints   # noqa: E402

from blender_scripts.authoring.connector import palmnormal as PN   # noqa: E402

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
    return v / float(np.linalg.norm(v))


def _smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


#: How far past the collar's distal ring the part's own surface slope
#: is fitted, in metres. 4 mm is roughly one collar ring's spacing and
#: holds several hundred vertices per column on this hand -- long
#: enough that the fit describes the surface's direction rather than
#: its local noise, short enough that it is still the WRIST and not the
#: palm broadening behind it.
PART_SLOPE_WINDOW_M = 0.004


def derive_ring(mesh_data, origin, axis, u_axis, v_axis):
    """Re-derive an ordered, wound, anchored ring by the connector rule.

    The connector stores its anchor's SOURCE INDEX, and it would be
    quicker to trust it. It is not re-derived out of caution but out of
    necessity: the rule is what the part must reproduce, so proving the
    rule reproduces the body's own ring is the only evidence that the
    two sides mean the same thing by "vertex zero".
    """
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh_data)
    bm.verts.ensure_lookup_table()
    ring = order_boundary_loop(bm)
    coords = {i: np.asarray(bm.verts[i].co, dtype=np.float64) for i in ring}
    bm.free()

    def local(i):
        d = coords[i] - origin
        return np.array([float(np.dot(d, u_axis)), float(np.dot(d, v_axis)),
                         float(np.dot(d, axis))])

    signed = 0.0
    for k, i in enumerate(ring):
        a, b = local(i), local(ring[(k + 1) % len(ring)])
        signed += a[0] * b[1] - a[1] * b[0]
    if signed < 0.0:
        ring = [ring[0]] + ring[:0:-1]
    angles = [np.arctan2(local(i)[1], local(i)[0]) for i in ring]
    zero = min(range(len(ring)), key=lambda k: abs(angles[k]))
    ring = ring[zero:] + ring[:zero]
    return ring, {i: coords[i] for i in ring}


def match_survivors(contour_angles, wanted):
    """Indices into the contour, strictly increasing, one per wanted angle,
    minimising the WORST angular error and then the total.

    A GREEDY forward pass -- take the nearest angle that still leaves room
    for the rest -- is optimal only when the contour has plenty of spare
    vertices. With 72 contour vertices for 58 targets (the reduced P-8k
    rest form, Replay R1 2026-09-26) it ran out of room and paired survivors
    up to 53.9 deg from their targets: a twisted collar. A monotone DP over
    (target, contour vertex) finds the assignment whose worst error is
    smallest, which is the quantity the twist gate reads.
    """
    n, m = len(contour_angles), len(wanted)
    if n < m:
        raise SystemExit("the contour has %d vertices for %d targets" % (n, m))
    inf = (float("inf"), float("inf"))
    cost = [[None] * n for _ in range(m)]
    back = [[-1] * n for _ in range(m)]
    for k in range(m):
        lo, hi = k, n - (m - k)
        best_prev, best_prev_j = inf, -1
        for j in range(lo, hi + 1):
            if k > 0 and j - 1 >= k - 1:
                c = cost[k - 1][j - 1]
                if c is not None and c < best_prev:
                    best_prev, best_prev_j = c, j - 1
            e = abs(contour_angles[j] - wanted[k])
            if k == 0:
                cost[k][j] = (e, e)
            elif best_prev_j >= 0:
                cost[k][j] = (max(best_prev[0], e), best_prev[1] + e)
                back[k][j] = best_prev_j
    last = min((j for j in range(n) if cost[m - 1][j] is not None),
               key=lambda j: cost[m - 1][j])
    out = [last]
    for k in range(m - 1, 0, -1):
        out.append(back[k][out[-1]])
    return out[::-1]


def collapse_contour(bm, ring, coords, count, origin, axis, u_axis, v_axis,
                     target_angles):
    """Retopologize a dense contour down to exactly `count` vertices.

    The survivors are CHOSEN FROM the contour, never invented, so every
    one of them lies on the part's own surface. Everything else merges
    into its nearest survivor ALONG THE CONTOUR -- arc distance, not
    straight-line distance, because the wrist section is a flattened
    oval and two points on opposite walls can be closer through the air
    than along the surface that joins them.
    """
    import bmesh

    order = list(ring)

    def local_angle(i):
        d = coords[i] - origin
        return float(np.arctan2(float(np.dot(d, v_axis)),
                                float(np.dot(d, u_axis))))

    # Wind the contour the same way the connector is wound, so that
    # walking both rings forward walks them the same way round.
    signed = 0.0
    for k, i in enumerate(order):
        d0, d1 = coords[i] - origin, coords[order[(k + 1) % len(order)]] - origin
        a = (float(np.dot(d0, u_axis)), float(np.dot(d0, v_axis)))
        b = (float(np.dot(d1, u_axis)), float(np.dot(d1, v_axis)))
        signed += a[0] * b[1] - a[1] * b[0]
    if signed < 0.0:
        order = [order[0]] + order[:0:-1]

    anchor_angle = target_angles[0]
    start = min(range(len(order)),
                key=lambda k: abs(((local_angle(order[k]) - anchor_angle)
                                   + np.pi) % (2 * np.pi) - np.pi))
    order = order[start:] + order[:start]

    # MATCH BY ANGLE, NOT BY EQUAL ARC LENGTH.
    #
    # The canonical ring's vertices sit wherever the body mesh has them,
    # which is irregular. Choosing the part's survivors at EQUAL arc
    # length therefore pairs vertex i with a survivor at a drifting
    # angular position: the drift accumulates around the ring and the
    # collar comes out visibly twisted, pinched to a point on one side
    # and passing through itself -- while every count, every boundary
    # and every manifold check still reads clean, because a twisted
    # tube is a perfectly good tube.
    #
    # Matching angles makes the loft's longitudinal edges run radially.
    # Both rings are wound the same way, so unwrapped angles increase
    # along both and one forward pass pairs them in order.
    def _unwrap(values):
        out, offset = [values[0]], 0.0
        for prev, cur in zip(values, values[1:]):
            step = cur - prev
            while step <= -np.pi:
                step += 2 * np.pi
            while step > np.pi:
                step -= 2 * np.pi
            out.append(out[-1] + step)
        return out

    contour_angles = _unwrap([local_angle(i) for i in order])
    wanted = _unwrap(list(target_angles))
    wanted = [a - wanted[0] + contour_angles[0] for a in wanted]

    survivors = match_survivors(contour_angles, wanted)
    if len(set(survivors)) != count:
        raise SystemExit(
            "angle matching produced %d distinct survivors for a "
            "canonical ring of %d: the contour is too coarse to carry "
            "the connector" % (len(set(survivors)), count))

    # CAPTURE THE SURVIVOR POSITIONS BEFORE THE WELD. `weld_verts`
    # renumbers, so an index taken before it means a different vertex
    # after it. The survivors themselves do not MOVE -- everything else
    # merges into them -- so their coordinates are exact either side of
    # the operation, and coordinates are what the caller actually needs.
    bm.verts.ensure_lookup_table()
    survivor_coords = [np.array(tuple(bm.verts[order[s]].co),
                                dtype=np.float64) for s in survivors]

    # DISSOLVE THE NON-SURVIVORS; DO NOT WELD THEM.
    #
    # Welding each spare contour vertex onto its nearest survivor looks
    # equivalent and is not. A weld drags two corners of a face onto one
    # point, and where the third corner is interior the face becomes a
    # spur hanging off the contour by a single edge -- not degenerate,
    # so nothing cleans it up, and the ring comes back as 64 vertices
    # instead of the canonical 61 once the spurs are cut away.
    #
    # `dissolve_verts` asks the right question: remove this vertex and
    # keep the surface. The two boundary edges either side of it join,
    # its incident faces merge into one n-gon, and the contour loses
    # exactly one vertex per dissolve with no spur to repair.
    spare = [bm.verts[order[j]] for j in range(len(order))
             if j not in set(survivors)]
    if spare:
        bmesh.ops.dissolve_verts(bm, verts=spare)
    for element in (bm.verts, bm.edges, bm.faces):
        element.ensure_lookup_table()

    # The merged faces are large n-gons along the contour. Triangulating
    # them keeps every later stage -- the weld, the topology proof, the
    # export -- working on faces it can reason about.
    fat = [f for f in bm.faces if len(f.verts) > 4]
    if fat:
        bmesh.ops.triangulate(bm, faces=fat)
    for element in (bm.verts, bm.edges, bm.faces):
        element.ensure_lookup_table()
        element.index_update()

    # DUPLICATE FACES, which is what an edge carrying FOUR faces means.
    #
    # Merging faces around a dissolved vertex can leave two faces on the
    # same three corners, one on top of the other. Nothing about that is
    # visible and nothing about it is degenerate, so it survives every
    # other clean-up -- and it turns up later as a single true
    # non-manifold edge 0.2 mm distal of the collar, which is precisely
    # where the dissolve happened.
    suspect = set()
    for edge in bm.edges:
        if len(edge.link_faces) >= 3:
            suspect.update(edge.link_faces)
    seen, duplicates = {}, []
    for face in suspect:
        key = tuple(sorted(v.index for v in face.verts))
        if key in seen:
            duplicates.append(face)
        else:
            seen[key] = face
    if duplicates:
        bmesh.ops.delete(bm, geom=duplicates, context="FACES")
    for element in (bm.verts, bm.edges, bm.faces):
        element.ensure_lookup_table()
        element.index_update()

    bmesh.ops.dissolve_degenerate(bm, dist=1e-9, edges=list(bm.edges))

    # THEN REPAIR WHAT IS LEFT, AND SAY WHAT WAS REMOVED.
    #
    # A collapse can leave a face hanging off the contour by a single
    # edge -- a spur, whose far vertex has boundary degree 1. It is not
    # a degenerate face, so `dissolve_degenerate` keeps it, and it comes
    # back later as an extra open ring in the assembled candidate.
    #
    # The repair is bounded and reported rather than silent: a spur is
    # deleted, the boundary is re-measured, and if a pass removes
    # nothing while the boundary is still not a single degree-2 cycle,
    # this REFUSES with the actual degrees instead of proceeding.
    repair = {"passes": [], "faces_removed": 0,
              "duplicate_faces_removed": len(duplicates)}
    for _pass in range(4):
        for element in (bm.verts, bm.edges, bm.faces):
            element.ensure_lookup_table()
        border = [e for e in bm.edges if len(e.link_faces) == 1]
        degree = {}
        for edge in border:
            for vert in edge.verts:
                degree[vert] = degree.get(vert, 0) + 1
        spurs = [v for v, d in degree.items() if d != 2]
        repair["passes"].append({"boundary_edges": len(border),
                                 "vertices_off_degree_2": len(spurs)})
        if not spurs:
            break
        doomed = set()
        for vert in spurs:
            for edge in vert.link_edges:
                if len(edge.link_faces) == 1:
                    doomed.update(edge.link_faces)
        if not doomed:
            raise SystemExit(
                "the collapsed contour has %d vertices off boundary "
                "degree 2 and no face to remove for any of them: %s"
                % (len(spurs), sorted(degree.values())[:20]))
        bmesh.ops.delete(bm, geom=list(doomed), context="FACES")
        repair["faces_removed"] += len(doomed)

    loose_edges = [e for e in bm.edges if not e.link_faces]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")
    loose_verts = [v for v in bm.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")
    for element in (bm.verts, bm.edges, bm.faces):
        element.ensure_lookup_table()
        element.index_update()
    return survivor_coords, repair


def main() -> int:
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    args = _args()
    socket_path = Path(args["socket"])
    glb = Path(args["glb"])
    out_dir = Path(args["out"])
    connector_path = Path(args["connector"])
    scale = float(args.get("scale", 145.493)) / 1000.0
    ratio = float(args.get("decimate", 1.0))
    mesh_name = args.get("mesh", "Beeruz_Body")
    part_side = args.get("part_side")
    if part_side not in ("left", "right"):
        raise SystemExit(
            "--part-side must say which hand the GLB actually IS. "
            "hand4-a was generated from a RIGHT-hand conditioning pack, "
            "and placing it unmirrored on a left wrist attaches the "
            "wrong hand while passing every seam check, because the "
            "part-side connector is a COPY of the body's and therefore "
            "cannot disagree with it about chirality.")
    out_dir.mkdir(parents=True, exist_ok=True)

    body_connector = json.loads(connector_path.read_text(encoding="utf-8"))
    problems = C.refusals(body_connector, repo_root=REPO)
    if problems:
        raise SystemExit("the canonical connector is refused by its own "
                         "gate: %s" % problems)

    frame = body_connector["frame"]
    origin = np.asarray(frame["origin"], dtype=np.float64)
    axis = np.asarray(frame["normal"], dtype=np.float64)
    u_axis = np.asarray(frame["tangent_u"], dtype=np.float64)
    v_axis = np.asarray(frame["tangent_v"], dtype=np.float64)
    count = body_connector["seam_loop"]["vertex_count"]
    collar_m = body_connector["collar"]["overlap_depth_mm"] / 1000.0
    collar_rings = body_connector["collar"]["rings"]
    side = body_connector["side"]
    tag = side.capitalize()

    report = {
        "schema": "af-region-assembly/1",
        "assembler": ("blender_scripts/authoring/connector/assemble_region.py "
                      "(palm-normal roll reference)"),
        "connector_id": body_connector["connector_id"],
        "side": side,
        "socket": socket_path.as_posix(),
        "glb_sha256": C.sha256_file(glb),
        # RECORDED BECAUSE IT WAS NOT. The two live assemblies were
        # launched by hand and no run record survives them, so
        # `assembly.json` was the only account of what produced the
        # candidate -- and it did not name the uniform scale, which is
        # the one input that silently resizes the approved hand.
        "part_scale_mm": round(scale * 1000.0, 6),
    }

    bpy.ops.wm.open_mainfile(filepath=str(socket_path), load_ui=False)
    body = bpy.data.objects.get(mesh_name)
    if body is None:
        raise SystemExit("the socket carries no %s mesh" % mesh_name)
    report["blender"] = bpy.app.version_string

    # --- 1. the socket's own ring, re-derived by the stated rule ----
    body_ring, body_coords = derive_ring(body.data, origin, axis,
                                         u_axis, v_axis)
    if len(body_ring) != count:
        raise SystemExit(
            "the socket's open ring has %d vertices but its connector "
            "declares %d" % (len(body_ring), count))
    canonical = np.asarray(body_connector["seam_loop"]["world_coordinates"],
                           dtype=np.float64)
    rederived = np.asarray([body_coords[i] for i in body_ring])
    drift = float(np.linalg.norm(rederived - canonical, axis=1).max()) * 1000.0
    report["socket_ring_rederivation_mm"] = round(drift, 9)
    if drift > body_connector["tolerances"]["position_mm"]:
        raise SystemExit(
            "re-deriving the socket ring by the connector's own anchor "
            "and winding rule lands %.6f mm from the stored loop: the "
            "rule is not reproducible, so the part cannot be built to "
            "match it" % drift)

    # --- 2. the part: import, weld islands, decimate, place ---------
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    parts = [o for o in set(bpy.data.objects) - before if o.type == "MESH"]
    if not parts:
        raise SystemExit("the GLB carried no mesh")

    # A glTF CANNOT share a vertex between UV islands, so the raw import
    # is split along every seam. Unwelded, its "contour" at a cut plane
    # is dozens of fragments rather than one ring.
    for obj in parts:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts),
                                 dist=float(max(obj.dimensions)) * 1e-5)
        bm.to_mesh(obj.data)
        bm.free()

    # BAKE THE OBJECT MATRIX INTO THE MESH FIRST.
    #
    # glTF import leaves a Y-up -> Z-up rotation on the OBJECT, so
    # `obj.data.vertices` and `obj.matrix_world @ co` are two different
    # spaces. Measuring a point cloud in world space and then bisecting
    # `obj.data` with a world-space plane cuts at the wrong angle
    # entirely -- which is what made an earlier sweep of this same mesh
    # report four contours in the middle of the palm. From here on there
    # is one space.
    for obj in parts:
        obj.data.transform(obj.matrix_world)
        obj.matrix_world = Matrix.Identity(4)

    # MIRROR BEFORE ANYTHING IS MEASURED.
    #
    # Reflecting first and deriving the axis, the wrist and the thumb
    # from the reflected mesh keeps every later stage working on one
    # consistent object. Reflecting later would mean carrying a
    # handedness flag through the alignment and hoping every consumer
    # remembered it.
    #
    # A reflection reverses face winding, so the faces are flipped back:
    # without that the whole hand renders inside out and the normals
    # stored in the part connector point into the mesh.
    mirrored = part_side != side
    if mirrored:
        centre = np.mean(np.vstack([
            np.array([tuple(v.co) for v in o.data.vertices],
                     dtype=np.float64) for o in parts]), axis=0)
        flip = Matrix.Identity(4)
        flip[0][0] = -1.0
        shift = Matrix.Translation((float(centre[0]), 0.0, 0.0))
        for obj in parts:
            obj.data.transform(shift @ flip @ shift.inverted())
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
            bm.to_mesh(obj.data)
            bm.free()
    report["mirrored"] = {
        "part_is": part_side,
        "connector_side": side,
        "reflected": bool(mirrored),
        "why": ("hand4-a is a RIGHT hand. Attaching it unmirrored to a "
                "left wrist passes every seam check, because the "
                "part-side connector is a copy of the body's and cannot "
                "disagree with it about chirality."),
    }

    original = [np.array([tuple(v.co) for v in o.data.vertices],
                         dtype=np.float64) for o in parts]
    if ratio < 1.0:
        for obj in parts:
            bpy.context.view_layer.objects.active = obj
            mod = obj.modifiers.new("adapt_decimate", "DECIMATE")
            mod.ratio = ratio
            bpy.ops.object.modifier_apply(modifier=mod.name)
    report["decimate"] = {
        "ratio": ratio,
        "verts_before": int(sum(len(o) for o in original)),
        "verts_after": int(sum(len(o.data.vertices) for o in parts)),
        "measured_cost": ("builds/_lead/h4-decimation/cost.json -- 0.15 "
                          "costs 1.247 mm max / 0.834 p99; 0.03 costs "
                          "5.392 mm and is refused on that ground alone"),
    }

    # THE ORIENTATION AND THE WRIST ARE DERIVED, NOT ASSUMED.
    #
    # What stood here was a width heuristic plus `WRIST_T = 0.85`, and
    # the two disagreed: sweeping hand4-a shows four separate contours
    # from t=0.60 to t=0.825 -- four fingers -- and one contour from
    # t=0.025 to t=0.375. So 0.85 was inside the finger group, the cut
    # there opened three rings, and the writer that preceded this one
    # joined the forearm to the middle of the fingers while reporting a
    # single summed boundary count that hid it.
    ax, hc, lo, hi, wrist_t, evidence = partaxis.orient_and_find_wrist(parts)
    report["part_axis"] = evidence
    level = lo + (hi - lo) * wrist_t
    proj = None
    ring_points = []
    for obj in parts:
        m = np.asarray(obj.matrix_world)
        v = np.array([tuple(x.co) for x in obj.data.vertices],
                     dtype=np.float64)
        world = v @ m[:3, :3].T + m[:3, 3]
        t = (world - hc) @ ax
        ring_points.append(world[np.abs(t - level) < (hi - lo) * 0.01])
    ring_centre = np.vstack([r for r in ring_points if len(r)]).mean(axis=0)

    # ROLL IS CANONICAL TOO, not left to chance.
    #
    # Matching the limb axis alone determines the rotation only up to a
    # spin about that axis, so the palm could face any direction and
    # nothing in the proof would notice: the seam would still be exact,
    # the topology still one shell. The body declares where ITS OWN
    # HAND'S PALM faces (`frame.anatomy.palm_normal`, the whole-hand
    # PCA minor axis signed palmar), the same instrument is applied to
    # the part distal of its wrist cut, and the two normals are matched.
    # Two vector pairs fully determine the rotation.
    #
    # WHY NOT THE THUMB. The previous reference, Hand head ->
    # ThumbProximal head, is on this body a shared offset of the Hand
    # head below the whole metacarpal row (MiddleProximal projects to
    # within 0.7 deg of it), and the body hand carries no thumb along
    # that bone; matching hand4-a's real thumb to it rolled the palm
    # +63.04 deg (right) / -54.45 deg (left) away from the body's own
    # hand (builds/_lead/p1-roll/ROLL-MEASUREMENT.json). The thumb is
    # kept as a CHIRALITY check below, never as a fallback.
    anatomy = frame.get("anatomy") or {}
    palm_body_rec = anatomy.get("palm_normal")
    if not palm_body_rec:
        raise SystemExit(
            "roll cannot be determined: the connector carries no "
            "frame.anatomy.palm_normal. Re-extract it with the palm-normal "
            "extractor; the thumb bone is not a roll reference on this "
            "body and there is no fallback.")
    thumb_body_bone = anatomy.get("thumb", {}).get("direction_world")
    thumb_body_mesh = palm_body_rec["thumb_split"]["direction_world"]
    thumb_part = (evidence.get("thumb") or {}).get("direction")
    if not thumb_part:
        raise SystemExit("the part offers no thumb split, so its "
                         "chirality cannot be checked")

    # the part's own palm normal, in the part's own space, distal of
    # the wrist station the sweep found (the plane the part is cut at)
    _ppts, _ptris, _pedges, _pnormals = [], [], [], []
    _base = 0
    for obj in parts:
        me = obj.data
        me.calc_loop_triangles()
        m = np.asarray(obj.matrix_world)
        v = np.empty((len(me.vertices), 3), dtype=np.float64)
        me.vertices.foreach_get("co", v.ravel())
        _ppts.append(v @ m[:3, :3].T + m[:3, 3])
        t = np.empty((len(me.loop_triangles), 3), dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", t.ravel())
        _ptris.append(t + _base)
        e = np.empty((len(me.edges), 2), dtype=np.int64)
        me.edges.foreach_get("vertices", e.ravel())
        _pedges.append(e + _base)
        n = np.empty((len(me.vertices), 3), dtype=np.float64)
        me.vertex_normals.foreach_get("vector", n.ravel())
        _pnormals.append(n)
        _base += len(me.vertices)
    part_pts = np.vstack(_ppts)
    part_tris = np.vstack(_ptris)
    part_edges = np.vstack(_pedges)
    part_normals = np.vstack(_pnormals)
    _up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(_up, ax))) > 0.95:
        _up = np.array([0.0, 1.0, 0.0])
    part_u = _unit(_up - np.asarray(ax) * float(np.dot(_up, ax)))
    part_v = _unit(np.cross(ax, part_u))
    try:
        palm_part_rec = PN.measure_palm_normal(
            part_pts, part_tris, part_edges, hc, ax, part_u, part_v,
            station_lo_m=float(level), normals=part_normals,
            unit_to_m=scale)
    except PN.PalmNormalRaise as exc:
        raise SystemExit("the part's palm normal cannot be measured, so "
                         "its roll cannot be set: %s" % exc)
    palm_part = np.asarray(palm_part_rec["direction_world"])
    palm_body = np.asarray(palm_body_rec["direction_world"])
    try:
        rot = PN.alignment_rotation(ax, palm_part, axis, palm_body)
    except PN.PalmNormalRaise as exc:
        raise SystemExit(str(exc))

    # CHIRALITY: the thumb, placed, against the body hand's own thumb.
    band = float(palm_body_rec["band_deg"]) + float(palm_part_rec["band_deg"])
    thumb_part_placed = rot @ _unit(thumb_part)
    try:
        chirality = PN.chirality_check(thumb_body_mesh, thumb_part_placed,
                                       palm_body, axis, band)
    except PN.PalmNormalRaise as exc:
        _write_json(out_dir / "assembly.json", report)
        raise SystemExit(str(exc))
    report["roll"] = {
        "reference": "palm_normal (frame.anatomy.palm_normal of the body "
                     "connector) matched by the same instrument on the part",
        "palm_body_world": [float(c) for c in palm_body],
        "palm_body_uv_angle_deg": palm_body_rec["uv_angle_deg"],
        "palm_body_band_deg": palm_body_rec["band_deg"],
        "palm_part_world_before_placement": [float(c) for c in palm_part],
        "palm_part_band_deg": palm_part_rec["band_deg"],
        "palm_part_record": palm_part_rec,
        "combined_band_deg": band,
        "analytic_residual_deg": PN.roll_residual_deg(
            rot @ palm_part, palm_body, axis, u_axis, v_axis),
        "chirality": chirality,
        "thumb_part_world": [float(c) for c in thumb_part],
        "thumb_part_after_placement_world": [float(c) for c in thumb_part_placed],
        "thumb_body_mesh_world": [float(c) for c in thumb_body_mesh],
        "thumb_body_bone_world": thumb_body_bone,
        "thumb_bone_vs_placed_part_thumb_deg": (
            PN.acos_deg(_unit(thumb_body_bone) @ thumb_part_placed)
            if thumb_body_bone else None),
        "thumb_bone_note": ("informational: the bone direction is not the "
                            "reference; on this body it differs from the "
                            "mesh thumb by ~60-75 deg"),
        "thumb_evidence": {k: v for k, v in (evidence.get("thumb") or {}).items()},
        "residual_axis_error_deg": round(float(np.degrees(np.arccos(
            max(-1.0, min(1.0, float(np.dot(rot @ np.asarray(ax),
                                            np.asarray(axis)))))))), 9),
        "determinant": round(float(np.linalg.det(rot)), 12),
    }
    if abs(float(np.linalg.det(rot)) - 1.0) > 1e-6:
        raise SystemExit(
            "the alignment is not a proper rotation (det %.9f): it "
            "carries a reflection, which would mirror the hand"
            % float(np.linalg.det(rot)))

    # THE PART'S WRIST LANDS AT THE MASK'S DISTAL END -- the Hand bone
    # head -- not at the body cut. The collar spans the gap between.
    landing = origin + axis * collar_m
    matrix = Matrix.Identity(4)
    for r in range(3):
        for col in range(3):
            matrix[r][col] = float(rot[r][col] * scale)
    offset = landing - rot @ (ring_centre * scale)
    for r in range(3):
        matrix[r][3] = float(offset[r])
    for obj in parts:
        obj.matrix_world = matrix @ obj.matrix_world
        obj.data.transform(obj.matrix_world)
        obj.matrix_world = Matrix.Identity(4)

    # THE PLACED PART, RE-MEASURED in the body frame by the same
    # instrument at the same station the body hand was measured at.
    # This is the number iteration 2 measured on the finished candidate
    # (v4 residual -0.00004 deg); it is taken here on the placed part
    # before the cut, over the same vertices (station > collar).
    placed = part_pts @ (rot * scale).T + (landing - rot @ (ring_centre * scale))
    try:
        placed_rec = PN.measure_palm_normal(
            placed, part_tris, part_edges, origin, axis, u_axis, v_axis,
            station_lo_m=collar_m, normals=part_normals @ rot.T)
        report["roll"]["placed_part_palm_uv_angle_deg"] = placed_rec["uv_angle_deg"]
        report["roll"]["placed_part_band_deg"] = placed_rec["band_deg"]
        report["roll"]["placed_part_thumb_split_uv_angle_deg"] = (
            placed_rec["thumb_split"]["uv_angle_deg"])
        report["roll"]["measured_residual_deg"] = PN.wrap_deg(
            placed_rec["uv_angle_deg"] - palm_body_rec["uv_angle_deg"])
        report["roll"]["placed_part_alternatives_uv_angle_deg"] = (
            placed_rec["alternatives_uv_angle_deg"])
    except PN.PalmNormalRaise as exc:
        _write_json(out_dir / "assembly.json", report)
        raise SystemExit("the placed part's palm normal cannot be "
                         "re-measured: %s" % exc)
    del placed

    # --- 3. cut the part at the mask's distal plane -----------------
    for obj in parts:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7,
                               plane_co=Vector(landing),
                               plane_no=Vector(axis),
                               clear_outer=False, clear_inner=True)
        bm.to_mesh(obj.data)
        bm.free()
    parts = [o for o in parts if len(o.data.vertices)]
    if len(parts) != 1:
        raise SystemExit("expected one part mesh after the cut, got %d"
                         % len(parts))
    part = parts[0]

    # --- 4. collapse its contour to the canonical count -------------
    # The canonical ring's own angles, in order. These are the targets
    # the part's contour is matched against, one per canonical vertex.
    target_angles = [float(np.arctan2(p[1], p[0]))
                     for p in body_connector["seam_loop"]["local_coordinates"]]

    bm = bmesh.new()
    bm.from_mesh(part.data)
    bm.verts.ensure_lookup_table()
    dense = order_boundary_loop(bm)
    report["part_contour_before_collapse"] = len(dense)
    dense_coords = {i: np.asarray(bm.verts[i].co, dtype=np.float64)
                    for i in dense}
    survivor_coords, repair = collapse_contour(
        bm, dense, dense_coords, count, landing, axis, u_axis, v_axis,
        target_angles)
    report["collapse_repair"] = repair
    after_collapse = len(order_boundary_loop(bm))
    bm.to_mesh(part.data)
    bm.free()
    report["part_contour_after_collapse"] = after_collapse
    if after_collapse != count:
        _write_json(out_dir / "assembly.json", report)
        raise SystemExit(
            "collapsing the part contour left %d boundary vertices, not "
            "the canonical %d: the retopology did not land on the "
            "connector" % (after_collapse, count))

    # --- 5. the collar: an N-wide loft, canonical ring to survivors --
    #
    # THE PATH IS THE STRAIGHT LOFT'S; ONLY THE RADIUS IS RESHAPED.
    # Ring k stays at station `smoothstep(k/rings) * collar`, and each
    # vertex column keeps the angular path the straight lerp gave it,
    # so seam correspondence and ring spacing are arithmetically
    # unchanged and any difference in the render is the profile.
    #
    # `factory.connector.profile` holds why the straight version was
    # rejected -- it meets both frozen surfaces at C0, and on this body
    # that is a ~1.4 mm/mm slope reversal across one edge loop -- and
    # why the replacement suppresses the body's OUTWARD flare instead
    # of matching it. One implementation, unit-tested without Blender.
    ts = [_smoothstep(k / collar_rings) for k in range(collar_rings + 1)]
    survivor = np.asarray([survivor_coords[i] for i in range(count)],
                          dtype=np.float64)

    canonical_d = canonical - origin
    canonical_radial = canonical_d - np.outer(canonical_d @ axis, axis)
    canonical_r = np.linalg.norm(canonical_radial, axis=1)
    canonical_units = canonical_radial / canonical_r[:, None]

    survivor_d = survivor - origin
    survivor_radial = survivor_d - np.outer(survivor_d @ axis, axis)
    survivor_r = np.linalg.norm(survivor_radial, axis=1)
    ring_angles = np.arctan2(survivor_radial @ v_axis,
                             survivor_radial @ u_axis)

    body_slope, body_axial = CP.limb_surface_slope(
        body_connector["seam_loop"]["tangents"],
        body_connector["seam_loop"]["normals"], axis, canonical_units)
    # A seam vertex whose surface runs across the limb rather than
    # along it has no meaningful slope. NaN reaches `collar_radii` as
    # "not measured" and becomes a flat end, never a large number.
    body_slope = np.where(np.abs(body_axial) < 0.10, np.nan, body_slope)

    part_points = np.asarray([tuple(v.co) for v in part.data.vertices],
                             dtype=np.float64)
    part_slope, part_counts = CP.surface_slope_from_cloud(
        part_points, origin, axis, u_axis, v_axis, ring_angles,
        collar_m + 1e-9, collar_m + PART_SLOPE_WINDOW_M)

    verts = [tuple(float(c) for c in p) for p in canonical]
    columns, radii_by_column = [], []
    for i in range(count):
        radii, detail = CP.collar_radii(canonical_r[i], survivor_r[i],
                                        body_slope[i], part_slope[i],
                                        collar_m, ts)
        detail["part_samples"] = int(part_counts[i])
        columns.append(detail)
        radii_by_column.append(radii)
    for level_index in range(1, collar_rings + 1):
        t = ts[level_index]
        for i in range(count):
            if level_index == collar_rings:
                # VERBATIM, not recomputed. The assembler welds this row
                # by exact coordinate lookup at round(c, 7); a float
                # error here is "no vertex at ..." and not a seam.
                verts.append(tuple(float(c) for c in survivor[i]))
                continue
            straight = canonical[i] * (1.0 - t) + survivor[i] * t
            # NAMES DELIBERATELY LOCAL TO THIS LOOP. `offset` and
            # `station` are both live further down -- `offset` is the
            # part's placement translation and is read again by the
            # preservation probe 200 lines below. Shadowing it here
            # sent that probe an empty source set, and it reported
            # 0.000000 mm of drift and passed its gate.
            from_axis = straight - origin
            along = float(from_axis @ axis)
            radial = from_axis - along * axis
            length = float(np.linalg.norm(radial))
            placed = (origin + along * axis
                      + radial / length * radii_by_column[i][level_index])
            verts.append(tuple(float(c) for c in placed))
    faces = []
    for level_index in range(collar_rings):
        base, nxt = level_index * count, (level_index + 1) * count
        for i in range(count):
            j = (i + 1) % count
            faces.append((base + i, base + j, nxt + j, nxt + i))
    collar_mesh = bpy.data.meshes.new("collar_" + side)
    collar_mesh.from_pydata(verts, [], faces)
    # SHADE IT LIKE THE SURFACES IT JOINS.
    #
    # `from_pydata` makes flat-shaded polygons, and the body and the
    # hand are both smooth. The seam was geometrically exact and the
    # collar still read as a band of facets between two smooth
    # surfaces -- a visible discontinuity that no topology count
    # measures and that the attachment contract calls
    # `normals_reconciled`.
    smooth = any(p.use_smooth for p in body.data.polygons)
    for polygon in collar_mesh.polygons:
        polygon.use_smooth = smooth
    collar_mesh.update()
    collar = bpy.data.objects.new("collar_" + side, collar_mesh)
    bpy.context.collection.objects.link(collar)
    stacked = np.asarray(radii_by_column)
    ceiling = np.maximum(canonical_r, survivor_r)[:, None]
    floor = np.minimum(canonical_r, survivor_r)[:, None]
    report["collar_built"] = {"rings": collar_rings, "width": count,
                              "faces": len(faces),
                              "shaded_smooth": bool(smooth)}
    report["collar_profile"] = {
        "shape": "monotone cubic Hermite in radius, per vertex column",
        "station_distribution": "unchanged: smoothstep(k/rings) * collar",
        "angular_path": "unchanged: the straight loft's",
        "ring_stations_mm": [round(t * collar_m * 1000.0, 6) for t in ts],
        "part_slope_window_mm": round(PART_SLOPE_WINDOW_M * 1000.0, 6),
        "body_slope_suppressed_columns": int(sum(
            1 for c in columns if c["body_slope_suppressed"])),
        "body_slope_unmeasured_columns": int(sum(
            1 for c in columns if c["body_slope"] is None)),
        "part_slope_unmeasured_columns": int(sum(
            1 for c in columns if c["part_slope"] is None)),
        "limiter_engaged_columns": int(sum(1 for c in columns if c["limiter"])),
        # THE RIDGE, MEASURED RATHER THAN ASSUMED. The profile is
        # monotone by construction, so this must be zero; it is
        # reported because "by construction" is what the straight loft
        # was also said to be.
        "max_overshoot_beyond_endpoints_mm": round(float(max(
            (stacked - ceiling).max(), (floor - stacked).max(), 0.0))
            * 1000.0, 9),
        "columns": columns,
    }

    # --- 6. the PART-SIDE connector: a copy, not a measurement ------
    part_connector = json.loads(json.dumps(body_connector))
    loop = part_connector["seam_loop"]
    loop["winding"]["outward_follows_stored_order"] = not (
        body_connector["seam_loop"]["winding"]["outward_follows_stored_order"])
    part_connector["notes"] = (
        "the replacement side. Its seam is the body connector's ordered "
        "loop COPIED, not sampled: that is what makes vertex i connect "
        "to vertex i.")
    part_connector["content_digest"] = C.content_digest(part_connector)

    pair = C.pair_refusals(body_connector, part_connector)
    report["pair_refusals"] = pair
    if pair:
        _write_json(out_dir / "assembly.json", report)
        raise SystemExit("the two connectors do not correspond: %s" % pair)

    # --- 7. join and weld, vertex i to vertex i ---------------------
    #
    # WHO EACH VERTEX BELONGED TO, CARRIED THROUGH THE JOIN. After the
    # join there is one mesh, and the preservation probe below has to
    # ask a question about the PART's surface -- which means it has to
    # know which vertices are the part's. What stood there asked a
    # half-space instead ("everything distal of the collar along the
    # limb axis") and that is not a region on a hanging limb: this
    # body's arm axis is (0.634, -0.178, -0.752), down and outward, so
    # the distal half-space swept up the legs and the far foot, and the
    # probe reported 1215.99 mm of "hand drift" measured from a toe.
    #
    # Same defect class as the connector ring that was picked by RANK
    # instead of LOCATION. A tag survives the join; a half-space is a
    # guess about the pose.
    PART_TAG = "af_part_origin"
    for obj in (body, collar, part):
        if PART_TAG in obj.data.attributes:
            obj.data.attributes.remove(obj.data.attributes[PART_TAG])
        obj.data.attributes.new(PART_TAG, "FLOAT", "POINT")
    for obj in (collar, part):
        attr = obj.data.attributes[PART_TAG]
        attr.data.foreach_set("value", [1.0] * len(obj.data.vertices))
    # The socket exactly as it arrived, for the second half of the
    # proof: the body is frozen too, and nothing here has ever checked
    # it against anything.
    body_before = np.array([tuple(v.co) for v in body.data.vertices],
                           dtype=np.float64)

    bpy.ops.object.select_all(action="DESELECT")
    for obj in (collar, part):
        obj.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()

    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.verts.ensure_lookup_table()
    lookup = {}
    for vert in bm.verts:
        lookup.setdefault(tuple(round(c, 7) for c in vert.co), []).append(vert)

    def at(point):
        key = tuple(round(float(c), 7) for c in point)
        found = lookup.get(key)
        if not found:
            raise SystemExit("no vertex at %s after the join" % (key,))
        return found

    # THE WELD IS POSITIONAL CORRESPONDENCE, NOT PROXIMITY. `remove_
    # doubles` merges whatever happens to be close, which is how a weld
    # meant for a seam also moved 19 vertices nowhere near it.
    targetmap, welded_pairs = {}, 0
    for i in range(count):
        group = at(canonical[i])
        keep = group[0]
        for other in group[1:]:
            targetmap[other] = keep
            welded_pairs += 1
    for i, coord in enumerate(survivor_coords):
        group = at(coord)
        keep = group[0]
        for other in group[1:]:
            targetmap[other] = keep
            welded_pairs += 1
    if targetmap:
        bmesh.ops.weld_verts(bm, targetmap=targetmap)
    bm.normal_update()
    bm.to_mesh(body.data)
    bm.free()
    report["welded_pairs"] = welded_pairs

    # --- 8. weights across the collar -------------------------------
    hand_group = body.vertex_groups.get(tag + "Hand")
    arm_group = body.vertex_groups.get(tag + "LowerArm")
    weighted = 0
    if hand_group and arm_group:
        coords_all = np.array([tuple(v.co) for v in body.data.vertices],
                              dtype=np.float64)
        station = (coords_all - origin) @ axis
        inside = np.where((station >= 0.0) & (station <= collar_m))[0]
        for index in inside:
            t = _smoothstep(float(station[index] / collar_m))
            hand_group.add([int(index)], t, "REPLACE")
            arm_group.add([int(index)], 1.0 - t, "REPLACE")
            weighted += 1
        # EVERYTHING DISTAL OF THE COLLAR IS THE HAND'S. The imported
        # part arrives with no vertex groups at all, and an unweighted
        # vertex collapses to the armature origin the moment the arm
        # moves -- a hand that vanishes rather than one that deforms
        # badly.
        distal = np.where(station > collar_m)[0]
        for index in distal:
            hand_group.add([int(index)], 1.0, "REPLACE")
        weighted += len(distal)
    report["weighted_vertices"] = weighted

    # --- 9. the measured proof, by the same code as the control -----
    proof_mesh = Mesh(
        [tuple(v.co) for v in body.data.vertices],
        [tuple(p.vertices) for p in body.data.polygons])
    seam = []
    key_to_index = {}
    for i, v in enumerate(proof_mesh.verts):
        key_to_index.setdefault(tuple(round(c, 7) for c in v), i)
    for point in canonical:
        key = tuple(round(float(c), 7) for c in point)
        if key in key_to_index:
            seam.append(key_to_index[key])
    measured = proof_mesh.measure(seam=seam)

    counts = proof_mesh.edge_multiplicity()
    ring_set = set(seam)
    measured["boundary_edges_at_attachment"] = sum(
        1 for (a, b), n in counts.items()
        if n == 1 and a in ring_set and b in ring_set)
    # WHERE the defects are, not just how many. A count of 1 is a
    # different problem depending on whether it sits on the canonical
    # seam, in the collar, or a hundred millimetres away in a claw --
    # and only the first two would be this writer's doing.
    trouble = [e for e, n in counts.items() if n >= 3]
    located = []
    for a, b in trouble[:12]:
        pa = np.asarray(proof_mesh.verts[a])
        pb = np.asarray(proof_mesh.verts[b])
        mid = (pa + pb) * 0.5
        located.append({
            "station_mm": round(float((mid - origin) @ axis) * 1000.0, 4),
            "on_canonical_seam": bool(a in ring_set and b in ring_set),
            "length_mm": round(float(np.linalg.norm(pb - pa)) * 1000.0, 6),
            "faces": int(counts[(a, b)]),
        })
    measured["non_manifold_locations"] = located
    measured["station_reference"] = (
        "millimetres along the limb axis from the canonical seam. The "
        "collar occupies 0 to %.1f; anything beyond that is the "
        "approved hand." % (collar_m * 1000.0))
    # THE TWIST, MEASURED. Canonical vertex i and the part survivor it
    # is lofted to must sit at the same angle about the limb axis. When
    # they do not, the collar winds up -- and nothing else in this
    # report can tell, because a twisted tube is still one manifold
    # shell with no boundary and no non-manifold edge.
    worst_angle = 0.0
    for i in range(count):
        ca = canonical[i] - origin
        sa = survivor_coords[i] - origin
        delta = (np.arctan2(float(np.dot(sa, v_axis)),
                            float(np.dot(sa, u_axis)))
                 - np.arctan2(float(np.dot(ca, v_axis)),
                              float(np.dot(ca, u_axis))))
        delta = (delta + np.pi) % (2 * np.pi) - np.pi
        worst_angle = max(worst_angle, abs(float(np.degrees(delta))))
    measured["seam_correspondence_max_angle_deg"] = round(worst_angle, 6)

    # MEASURED, NOT ASSERTED (the gate refuses a bare 0 since 2026-09-16).
    # The probe covers the region the assembly edits -- the collar, the
    # hand and a band around both -- because the body outside it is proved
    # unchanged vertex for vertex by `body_preservation_probe` below.
    reach = 0.40
    near = {i for i, v in enumerate(proof_mesh.verts)
            if float(np.linalg.norm(np.asarray(v) - origin)) <= reach}
    local_faces = [f for f in proof_mesh.faces if all(i in near for i in f)]
    probe = Mesh(proof_mesh.verts, local_faces).self_intersections()
    probe["region"] = ("faces with every vertex within %.2f m of the seam origin: "
                       "the collar, the attached part and the adjoining body"
                       % reach)
    probe["faces_in_region"] = len(local_faces)
    measured["self_intersections"] = probe["count"]
    measured["self_intersection_probe"] = probe
    measured["correspondence_exact"] = True
    measured["seam_welded"] = welded_pairs > 0
    measured["seam_vertices_found"] = len(seam)

    # preservation: the approved hand, distal of the mask, against the
    # part exactly as it arrived.
    after = np.array([tuple(v.co) for v in body.data.vertices],
                     dtype=np.float64)
    # WHICH VERTICES ARE THE PART'S, read back from the tag written
    # before the join -- not inferred from a half-space. If the tag did
    # not survive, every value is 0.0, `distal` is empty and the
    # refusal below fires: an unmeasured proof, loudly, rather than a
    # quiet one taken over the wrong set.
    flags = np.zeros(len(body.data.vertices), dtype=np.float64)
    if PART_TAG in body.data.attributes:
        body.data.attributes[PART_TAG].data.foreach_get("value", flags)
    is_part = flags > 0.5
    station = (after - origin) @ axis
    distal = after[is_part & (station > collar_m + 1e-6)]
    source = np.vstack(original) @ (rot * scale).T + offset
    src_station = (source - origin) @ axis
    source = source[src_station > collar_m + 1e-6]
    # EXACT, AND OVER EVERY VERTEX. What stood here sampled the probes
    # AND compared them against every seventh source point, and the
    # subsampled target set alone reported 1.267 mm of drift for a
    # surface that had not been decimated, moved or edited at all.
    # AN EMPTY COMPARISON SET IS NOT A ZERO. Guarding this with
    # `if len(...)` and leaving `worst` at its initialiser is how a
    # preservation probe that compared the hand against NOTHING
    # reported 0.000000 mm and cleared a 0.05 mm tolerance -- a better
    # number than the run that actually measured it.
    if not len(distal) or not len(source):
        _write_json(out_dir / "assembly.json", report)
        raise SystemExit(
            "the preservation probe has %d distal vertices and %d source "
            "vertices: with either side empty there is nothing to compare "
            "and no drift can be reported. This is an unmeasured proof, "
            "not a passed one." % (len(distal), len(source)))
    index = NearestPoints(source)
    worst, where = index.max_distance(distal)
    measured["preservation_probe"] = {
        "distal_vertices": int(len(distal)),
        "source_vertices": int(len(source)),
        "sampled": False,
        "selected_by": ("the part-origin tag carried through the join, "
                        "then the collar station -- NOT a half-space"),
        "worst_at": list(where) if where else None,
        "worst_mm": round(worst * 1000.0, 6),
    }

    # THE BODY IS FROZEN TOO, and until now nothing said so. The
    # refusal text has always claimed "the approved hand AND the live
    # body are frozen out there" while measuring only one of them.
    kept = after[~is_part]
    if not len(kept) or not len(body_before):
        _write_json(out_dir / "assembly.json", report)
        raise SystemExit(
            "the body-preservation probe has %d kept and %d original "
            "vertices: with either side empty there is nothing to "
            "compare." % (len(kept), len(body_before)))
    body_worst, body_at = NearestPoints(body_before).max_distance(kept)
    measured["body_preservation_probe"] = {
        "kept_vertices": int(len(kept)),
        "original_vertices": int(len(body_before)),
        "sampled": False,
        "worst_at": list(body_at) if body_at else None,
        "worst_mm": round(body_worst * 1000.0, 6),
        "note": ("every body vertex the assembly kept, against the "
                 "socket exactly as it arrived. The weld moves nothing "
                 "-- it merges a part vertex onto the body's own seam "
                 "position -- so anything but 0.0 here is the assembly "
                 "having edited approved surface."),
    }

    measured["max_deviation_outside_mask_mm"] = round(
        max(worst, body_worst) * 1000.0, 6)
    measured["preservation_note"] = (
        "the worse of two probes. HAND: every part-origin vertex distal "
        "of the collar, against the part as it arrived, placed by the "
        "same uniform scale. BODY: every kept body vertex against the "
        "socket as it arrived. Not sampled on either side of either "
        "probe: a subsampled target set inflates every distance by "
        "however far the nearest real target was excluded. And the "
        "hand's side is chosen by the part-origin TAG, because the "
        "half-space that stood here contained the feet.")

    report["measured"] = measured
    report["assembly_refusals"] = C.assembly_refusals(measured)

    _write_json(out_dir / "assembly.json", report)
    _write_json(out_dir / "part-connector.json", part_connector)
    print(json.dumps({k: measured[k] for k in
                      ("shells", "boundary_edges", "true_non_manifold_edges",
                       "boundary_edges_at_attachment", "internal_cap_faces",
                       "verts", "faces", "seam_vertices_found",
                       "max_deviation_outside_mask_mm",
                       "preservation_probe",
                       "body_preservation_probe")}, indent=2))
    print("refusals:", json.dumps(report["assembly_refusals"]))

    if report["assembly_refusals"]:
        raise SystemExit("the assembled candidate is refused by its own "
                         "gate: %s" % report["assembly_refusals"][0])

    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "attached.blend"))
    print("<<<REGION_ASSEMBLED_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
