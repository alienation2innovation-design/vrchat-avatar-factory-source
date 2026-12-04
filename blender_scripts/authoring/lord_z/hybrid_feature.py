# -*- coding: utf-8 -*-
"""HYBRID_FEATURE_LAYER -- one bounded whole-character attempt (Gary,
2026-09-20, after Stage B attempt 2 was rejected and voxel per-region
assembly became REJECTED_METHOD).

WHAT IT BUILDS. One assembled Lord Z from four kinds of part:

  BODY        the Stage A rollback baseline, REPRODUCED from its recorded
              recipe (voxel 4.5 mm, adaptivity 0.66) because Stage A saved
              no bytes, and refused unless the count comes back 63,980.
              Its broad low-curvature surface is the only place triangles
              are reclaimed from.
  HEAD/HANDS  high-density identity parts, remeshed from the master and
              CUT AT THE CONTRACT RINGS (neck, wrist-left, wrist-right),
              evaluated on their own before anything is attached, then
              bridged to the body across the identical planar loop. The
              loop pairs are NAMED; nothing is paired by centroid.
  FEATURES    collar+chains, medallion, upper-arm bands, wrist cuffs, boot
              rings and the belt, each a SEPARATE component: master faces
              inside an explicit volume whose geometric relief over a
              low-frequency substrate exceeds a per-component threshold
              (no colour is read anywhere), reduced to a ledger budget,
              closed with a hidden backing skirt, seated over a locally
              inset body substrate with measured clearance.
  FUNCTIONAL  eyes, teeth and tongue from the working avatar, moved into
              the master frame through their real parent chain.

The masks are rendered over the target BEFORE extraction. The ledger is
written BEFORE any cut. Every gate is collected and refused together.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import fast_preview
from blender_scripts.authoring.lord_z import hybrid_retopo as hr
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_donor

RECEIPT_SCHEMA = "af-lord-z-hybrid-feature/1"
INSTRUMENT = "hybrid_feature"
INSTRUMENT_VERSION = "1"

CEILING = 70000
RESERVE = 1505
STAGE_A_VOXEL_M = 0.0045
STAGE_A_ADAPTIVITY = 0.66
STAGE_A_TRIANGLES = 63980
STAGE_A_OPERATION = "lord-z-stagea4-20260919T043035Z"

#: relief substrate: coarse voxel + smoothing, measured 2026-09-20 on the
#: master -- 12 mm / 12 iterations separates bands, cuffs, rings, medallion,
#: collar and belt as connected patches; 7 mm follows the ornaments and
#: loses them.
SUBSTRATE_VOXEL_M = 0.012
SUBSTRATE_SMOOTH_ITERATIONS = 12

#: Explicit allow-list per component, in the MASTER frame (origin-centred).
#: Three mask kinds, all geometric -- no colour is read anywhere:
#:   slab    every master face between two stations along a BONE axis
#:           (within r_max of it); the stations are measured from the
#:           component's own relief ridges inside `ridge_box`, +- margin.
#:           Bands, cuffs and boot rings wrap the whole limb, so the slab
#:           IS the garment, ridges and flat faces alike (relief alone
#:           selected only the ridges -- fifth launch).
#:   crease  relief seeds inside `box` grown across faces until an edge
#:           whose dihedral exceeds `theta_deg`: the pectoral collar and
#:           the medallion are broad plates whose relief is small but
#:           whose BORDER is a crease.
#:   box     every master face inside the box (the belt: a full band).
#: `mirror` makes the Right twin by negating x and swapping the bone side.
COMPONENTS = {
    "collar-and-chains": {"kind": "crease", "box": [[-0.20, -0.27, 0.395], [0.20, 0.09, 0.536]],
                          "seed_relief_mm": 5.0, "theta_deg": 32.0, "budget": 2600, "min_patch": 150},
    "medallion": {"kind": "crease", "box": [[-0.11, -0.30, 0.26], [0.11, -0.15, 0.395]],
                  "seed_relief_mm": 4.5, "theta_deg": 32.0, "budget": 1200, "min_patch": 150},
    "upper-arm-band-left": {"kind": "slab", "bone": "LeftUpperArm",
                            "ridge_box": [[0.204, -0.16, 0.21], [0.354, 0.0, 0.35]], "ridge_relief_mm": 7.0,
                            "margin_m": 0.005, "r_max": 0.09, "budget": 700, "min_patch": 100,
                            "mirror": "upper-arm-band-right"},
    "forearm-cuff-left": {"kind": "slab", "bone": "LeftLowerArm",
                          "ridge_box": [[0.42, -0.20, 0.0], [0.56, -0.02, 0.17]], "ridge_relief_mm": 5.5,
                          "margin_m": 0.006, "r_max": 0.08, "budget": 900, "min_patch": 100,
                          "mirror": "forearm-cuff-right"},
    "boot-rings-left": {"kind": "slab", "bone": "LeftLowerLeg",
                        "ridge_box": [[0.10, -0.16, -0.83], [0.22, -0.02, -0.73]], "ridge_relief_mm": 5.0,
                        "margin_m": 0.005, "r_max": 0.10, "budget": 900, "min_patch": 100,
                        "mirror": "boot-rings-right"},
    "belt": {"kind": "box", "box": [[-0.175, -0.27, 0.005], [0.175, 0.10, 0.135]], "budget": 1400,
             "min_patch": 100},
}
MASK_HOLE_MAX_FACES = 400

#: RETIRED 2026-09-20 (Gary, F1 REJECTED_VISUAL): the crease-growth and
#: relief-ridge detectors above selected muscle relief, swallowed tens of
#: thousands of faces and produced slab components. They are kept only so
#: the F1 receipts stay readable; nothing calls them for this character.
#:
#: AUTHORED MASKS. Every entry is a fixed, bounded region in the MASTER
#: frame, authored from orthographic renders at a known scale
#: (scratch f2-measure: 0.4-0.5 mm/px) and the radius-vs-station
#: profiles along the rig's bones. Each carries the caps Gary asked for,
#: written here BEFORE extraction: `max_faces` (master faces) and
#: `max_area_m2`. Kinds:
#:   disc      faces whose (x, z) lie within `radius` of `centre_xz` and
#:             whose y is in front of `front_y_max` (the medallion, the
#:             belt buckle);
#:   band-z    faces with z in `z` and horizontal distance from `axis_xy`
#:             at most `r_max` (the choker; the boot rings, with the axis
#:             taken from the LowerLeg tail);
#:   polygon   faces whose (x, z) fall inside an authored polygon, in
#:             front of `front_y_max`, minus listed exclusions (the collar
#:             plate);
#:   polyline  faces within `radius` of an authored (x, z) polyline that
#:             is dropped onto the front-most master surface by a ray
#:             from the front (the vest piping cord);
#:   slab      faces between two stations along a bone axis within
#:             `r_max` of it (the cuff rims).
#: "Zero anatomy inclusion" is judged on the overlay boards; no detector
#: is asked to prove it.
#: CAP HISTORY. The first cap set (run 034234Z) under-estimated every
#: band's area -- 0.004 m2 for a 17 mm ring on a 60 mm-radius forearm,
#: which is 2*pi*0.06*0.017 = 0.0064 -- so twelve masks tripped their
#: area cap while every face cap held and the overlays were clean. The
#: caps below are circumference arithmetic; the face caps are unchanged.
#: The plate's top edge was lowered (0.478 -> 0.462 at the centre) to
#: leave the neck skin between choker and bead rows out, and the
#: medallion radius trimmed 0.0465 -> 0.0445.
AUTHORED_MASKS = {
    "medallion": {"kind": "disc", "centre_xz": [0.0, 0.3875], "radius": 0.0445, "front_y_max": -0.10,
                  "budget": 900, "max_faces": 30000, "max_area_m2": 0.010,
                  "measured_from": "ortho-chest: disc centre px (500,445), outer rim r 85 px at 0.5 mm/px"},
    "collar-choker": {"kind": "band-z", "z": [0.512, 0.551], "axis_xy": [0.0, -0.095], "r_max": 0.09,
                      "budget": 900, "max_faces": 20000, "max_area_m2": 0.026,
                      "measured_from": "ortho-collar-side: choker front at y -0.17, z 0.518-0.554; neck ring 0.5426 lies inside it"},
    "collar-plate": {"kind": "polygon", "front_y_max": -0.03, "z_max": 0.510,
                     "polygon_xz": [[-0.104, 0.505], [-0.07, 0.495], [-0.035, 0.472], [0.0, 0.462],
                                    [0.035, 0.472], [0.07, 0.495], [0.104, 0.505], [0.104, 0.44],
                                    [0.095, 0.395], [0.08, 0.365], [0.06, 0.354], [0.03, 0.350],
                                    [0.0, 0.348], [-0.03, 0.350], [-0.06, 0.354], [-0.08, 0.365],
                                    [-0.095, 0.395], [-0.104, 0.44]],
                     "exclude_discs": [{"centre_xz": [0.0, 0.3875], "radius": 0.0450}],
                     "budget": 1500, "max_faces": 60000, "max_area_m2": 0.040,
                     "measured_from": "ortho-chest: bead rows py 190-330, plate sides px 280/720, lower edge py 520-560"},
    "vest-piping-left": {"kind": "polyline", "radius": 0.006,
                         "points_xz": [[0.114, 0.500], [0.114, 0.47], [0.116, 0.42], [0.117, 0.36], [0.117, 0.30],
                                       [0.116, 0.24], [0.116, 0.18], [0.116, 0.148], [0.13, 0.145], [0.148, 0.145]],
                         "budget": 600, "max_faces": 20000, "max_area_m2": 0.007,
                         "measured_from": "ortho-chest/waist: inner panel edge px 725-735 (x 0.112-0.117), hem py 340 (z 0.144)",
                         "mirror": "vest-piping-right"},
    "cuff-rim-proximal-left": {"kind": "slab", "bone": "LeftLowerArm", "t": [0.060, 0.077], "r_max": 0.075,
                               "budget": 220, "max_faces": 9000, "max_area_m2": 0.0075,
                               "measured_from": "ortho-arm-left-front rim px (550,425) -> t 0.057; profile r_max bump t 0.064-0.072",
                               "mirror": "cuff-rim-proximal-right"},
    "cuff-rim-middle-left": {"kind": "slab", "bone": "LeftLowerArm", "t": [0.114, 0.128], "r_max": 0.075,
                             "budget": 200, "max_faces": 8000, "max_area_m2": 0.006,
                             "measured_from": "ortho-arm-left-front ridge px (640,535) -> t 0.115; profile bump t 0.120-0.124",
                             "mirror": "cuff-rim-middle-right"},
    "cuff-rim-distal-left": {"kind": "slab", "bone": "LeftLowerArm", "t": [0.164, 0.184], "r_max": 0.075,
                             "budget": 220, "max_faces": 9000, "max_area_m2": 0.0075,
                             "measured_from": "ortho-arm-left-front rim px (720,650) -> t 0.171; wrist ring at t 0.190",
                             "mirror": "cuff-rim-distal-right"},
    "boot-ring-upper-left": {"kind": "band-z", "z": [-0.767, -0.749], "axis_bone_tail": "LeftLowerLeg", "r_max": 0.105,
                             "budget": 250, "max_faces": 10000, "max_area_m2": 0.008,
                             "measured_from": "ortho-boots: thin ring py 405-425 at 0.5 mm/px",
                             "mirror": "boot-ring-upper-right"},
    "boot-ring-anklets-left": {"kind": "band-z", "z": [-0.822, -0.786], "axis_bone_tail": "LeftLowerLeg", "r_max": 0.105,
                               "budget": 350, "max_faces": 15000, "max_area_m2": 0.018,
                               "measured_from": "ortho-boots: two bead rings py 480-550",
                               "mirror": "boot-ring-anklets-right"},
    # MASK RULING 2026-09-20 additions (independently authored, rendered at step 3)
    "upper-arm-band-left": {"kind": "slab", "bone": "LeftUpperArm", "t": [0.088, 0.128], "r_max": 0.105,
                            "budget": 450, "max_faces": 20000, "max_area_m2": 0.016,
                            "measured_from": "ortho-collar-side: band z 0.29-0.36 on the arm; profile r_max plateau t 0.096-0.120 (band ridges at both ends)",
                            "mirror": "upper-arm-band-right"},
    "chain-and-pendant": {"kind": "polyline+polygon", "radius": 0.008, "front_y_max": -0.10,
                          "points_xz": [[-0.062, 0.340], [-0.059, 0.322], [-0.050, 0.304], [-0.034, 0.292], [-0.014, 0.286],
                                        [0.0, 0.285], [0.014, 0.286], [0.034, 0.292], [0.050, 0.304], [0.059, 0.322], [0.062, 0.340]],
                          "polygon_xz": [[-0.016, 0.3425], [0.016, 0.3425], [0.018, 0.325], [0.012, 0.305], [0.0, 0.283],
                                         [-0.012, 0.305], [-0.018, 0.325]],
                          "budget": 500, "max_faces": 20000, "max_area_m2": 0.007,
                          "measured_from": "ortho-chest: lower bead loop from the plate wings px 375/625 py 520 to py 640; pendant px 470-530 py 540-640; the loop's lowest point meets the pendant tip, so they are one feature"},
    "belt-buckle": {"kind": "disc", "centre_xz": [0.0, 0.054], "radius": 0.030, "front_y_max": -0.10,
                    "budget": 500, "max_faces": 15000, "max_area_m2": 0.004,
                    "measured_from": "ortho-waist: buckle disc centre px (500,565), r 65 px at 0.4 mm/px; filigree and belt band -> bake"},
}
#: features Gary's priority list leaves to the bake: upper-arm bands,
#: chain loop and pendant, belt band and filigree, trouser cuffs.
BAKE_ONLY = ["belt-band-and-filigree", "trouser-cuff-bands"]   # mask ruling: bands and chain/pendant are GEOMETRY
BACKING_DEPTH_M = 0.0025
BACKING_SHARE = 0.6   # of a component's budget goes to the visible surface; the rest to skirt + cap
INSET_FIXED_M = 0.0035
CLEARANCE_M = 0.0015
DUPLICATE_M = 0.0005
CUT_RADIUS = {"neck": 0.11, "wrist-left": 0.075, "wrist-right": 0.075}
INTERFACE_PROTECT_M = 0.025
PART_SKIRT_M = 0.015
MIN_BODY_RATIO = 0.40
BOARD_VIEWS = ("front", "three-quarter-front-left", "back", "face", "hand-left",
               "hand-right", "jewellery", "cuff-wrist", "boot-rings", "garment")
MASK_VIEWS = {"front": ((0.0, -1.0, 0.0), None), "back": ((0.0, 1.0, 0.0), None),
              "three-quarter": ((0.71, -0.71, 0.0), None),
              "chest": ((0.0, -1.0, 0.0), ((0.0, -0.12, 0.36), 0.46)),
              "arm-left": ((0.0, -1.0, 0.0), ((0.40, -0.10, 0.18), 0.50)),
              "belt": ((0.0, -1.0, 0.0), ((0.0, -0.15, 0.10), 0.40)),
              "boots": ((0.0, -1.0, 0.0), ((0.0, -0.05, -0.80), 0.50))}


# ---------------------------------------------------------------------
# small geometry helpers
# ---------------------------------------------------------------------
def _bm(obj):
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
    return bm


def _write(bm, obj):
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    obj.data.calc_loop_triangles()


def _tree(obj):
    """A BVH of the object's mesh in WORLD space, built from the mesh
    data itself: the evaluated-object path raised "Cannot get a mesh from
    object" for the assembled body after the functional-object import
    (fourth launch), and nothing here has a modifier stack to evaluate."""
    import bmesh
    from mathutils.bvhtree import BVHTree

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


def mesh_checks(obj):
    """The body's topology, read from the mesh data (no depsgraph)."""
    bm = _bm(obj)
    loops = boundary_loops(bm)
    comps = components_of(bm)
    nonman = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    boundary_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    bm.free()
    return {"disconnected_shards": {"components": len(comps), "largest": len(comps[0]) if comps else 0,
                                    "largest_eight": [len(c) for c in comps[:8]]},
            "open_borders": {"boundary_edges": boundary_edges, "loops": len(loops),
                             "loop_edges": sorted((len(l) for l in loops), reverse=True)[:8]},
            "non_manifold": {"edges": nonman}}


def overlap_pairs(obj):
    """Self-intersecting face pairs (index pairs), shared-vertex pairs excluded."""
    bm = _bm(obj)
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromBMesh(bm)
    pairs = set()
    for a, b in tree.overlap(tree):
        if a == b:
            continue
        fa, fb = bm.faces[a], bm.faces[b]
        if set(fa.verts) & set(fb.verts):
            continue
        pairs.add((min(a, b), max(a, b)))
    centres = {i: tuple(bm.faces[i].calc_center_median()) for p in pairs for i in p}
    bm.free()
    return sorted(pairs), centres


def boundary_loops(bm):
    edges = [e for e in bm.edges if len(e.link_faces) == 1]
    unused = set(edges)
    loops = []
    while unused:
        start = unused.pop()
        loop, front = [start], start.verts[1]
        guard = 0
        while guard < 500000:
            guard += 1
            nxt = next((e for e in front.link_edges if e in unused), None)
            if nxt is None:
                break
            unused.discard(nxt)
            loop.append(nxt)
            front = nxt.other_vert(front)
            if front in start.verts:
                break
        loops.append(loop)
    return loops


def loop_centroid(loop):
    from mathutils import Vector

    verts = {v for e in loop for v in e.verts}
    return sum((v.co for v in verts), Vector()) / max(len(verts), 1)


def components_of(bm):
    seen = set()
    comps = []
    for f in bm.faces:
        if f.index in seen:
            continue
        stack, member = [f], []
        seen.add(f.index)
        while stack:
            g = stack.pop()
            member.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h.index not in seen:
                        seen.add(h.index)
                        stack.append(h)
        comps.append(member)
    comps.sort(key=len, reverse=True)
    return comps


def plane_of(ring):
    c = np.array(ring["loop"]["centroid_m"], dtype=np.float64)
    n = np.array(ring["loop"]["normal"], dtype=np.float64)
    n = n / np.linalg.norm(n)
    return c, n


def signed(points, c, n):
    return (np.asarray(points, dtype=np.float64) - c) @ n


def face_centres(obj):
    """World vertices, TRIANGLE vertex indices and triangle centres.

    Read from `loop_triangles`, not `polygons`: the Stage A body is a
    voxel remesh and therefore quads, and a 3-per-polygon read of it
    raised "internal error setting the array" (second launch). On the
    all-triangle master the two orders coincide, which `submesh_from_faces`
    (polygon-indexed) relies on and the stage asserts.
    """
    me = obj.data
    me.calc_loop_triangles()
    n = len(me.vertices)
    co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    world = np.array(obj.matrix_world)
    co = co @ world[:3, :3].T + world[:3, 3]
    idx = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", idx)
    idx = idx.reshape(-1, 3)
    return co, idx, co[idx].mean(axis=1)


def submesh_from_faces(source, face_indices, name, keep_uv=True):
    """A new object holding copies of `face_indices` of `source`, with
    the source's UVs and material, in the source's world frame."""
    import bpy

    me = source.data
    face_indices = np.asarray(sorted(set(int(i) for i in face_indices)), dtype=np.int64)
    idx = np.empty(len(me.polygons) * 3, dtype=np.int64)
    me.polygons.foreach_get("vertices", idx)
    idx = idx.reshape(-1, 3)[face_indices]
    used, inverse = np.unique(idx.ravel(), return_inverse=True)
    n = len(me.vertices)
    co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    world = np.array(source.matrix_world)
    pts = co[used] @ world[:3, :3].T + world[:3, 3]
    faces = inverse.reshape(-1, 3)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(p) for p in pts], [], [tuple(int(i) for i in f) for f in faces])
    mesh.update()
    if keep_uv and me.uv_layers:
        src_uv = me.uv_layers.active
        uv = np.empty(len(me.loops) * 2); src_uv.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
        loop_start = np.empty(len(me.polygons), dtype=np.int64)
        me.polygons.foreach_get("loop_start", loop_start)
        rows = loop_start[face_indices]
        take = np.stack([rows, rows + 1, rows + 2], axis=1).ravel()
        layer = mesh.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", uv[take].ravel())
    for m in me.materials:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    mesh.calc_loop_triangles()
    return obj


def sever(obj, c, n, radius, keep_negative, what):
    """Bisect `obj` by the plane (c, n) within `radius` of c and delete
    the flood-connected part on the discarded side. Returns the report,
    including the resulting single boundary loop's edge count."""
    import bmesh
    from mathutils import Vector

    bm = _bm(obj)
    cv, nv = Vector(c), Vector(n)
    local = [v for v in bm.verts if (v.co - cv).length <= radius]
    local_faces = {f for v in local for f in v.link_faces}
    local_edges = {e for f in local_faces for e in f.edges}
    geom = list(local) + list(local_edges) + list(local_faces)
    bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-6, plane_co=cv, plane_no=nv,
                           clear_outer=False, clear_inner=False)
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
    # seeds: faces within radius on the discarded side
    def side(f):
        return (f.calc_center_median() - cv).dot(nv)
    discard = (lambda s: s > 1e-7) if keep_negative else (lambda s: s < -1e-7)
    seeds = [f for f in bm.faces if discard(side(f)) and (f.calc_center_median() - cv).length <= radius]
    # face OBJECTS, not indices: bisect_plane leaves the lookup table
    # outdated and an index read after it raises (first run, 2026-09-20)
    seen = set(seeds)
    stack = list(seeds)
    while stack:
        g = stack.pop()
        for e in g.edges:
            # the cut edge lies on the plane; do not cross it
            if all(abs((v.co - cv).dot(nv)) < 1e-6 for v in e.verts):
                continue
            for h in e.link_faces:
                if h not in seen:
                    seen.add(h)
                    stack.append(h)
    total = len(bm.faces)
    if len(seen) > 0.6 * total:
        bm.free()
        raise common.JobError(f"{what}: the cut did not sever -- the flood from the discarded "
                              f"side reached {len(seen)} of {total} faces")
    bmesh.ops.delete(bm, geom=list(seen), context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
    ngons = [f for f in bm.faces if len(f.verts) > 3]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    loops = [l for l in boundary_loops(bm) if (loop_centroid(l) - cv).length <= radius]
    report = {"what": what, "removed_faces": len(seen), "loops_at_cut": len(loops),
              "loop_edges": sorted((len(l) for l in loops), reverse=True)}
    _write(bm, obj)
    return report


def extract_part(master, cen, c, n, radius, reach, name):
    """The master surface on the positive side of the plane, cut EXACTLY
    at the plane and capped with a planar fill.

    Selecting faces by centroid side and filling THAT boundary was tried
    first: the jagged, self-touching loop defeated `holes_fill`, the
    part stayed open, and the voxel remesh of an open shell returned
    FEWER triangles at smaller voxels (6,608 -> 4,248 -> 3,370) before
    collapsing into 30 fragments. A planar bisect gives a simple loop.
    """
    import bmesh
    from mathutils import Vector

    s = signed(cen, c, n)
    sel = s > -0.02
    if reach is not None:
        sel &= np.linalg.norm(cen - c, axis=1) <= reach
    part = submesh_from_faces(master, np.nonzero(sel)[0], name, keep_uv=False)
    bm = _bm(part)
    cv, nv = Vector(c), Vector(n)
    local = [v for v in bm.verts if (v.co - cv).length <= radius]
    local_faces = {f for v in local for f in v.link_faces}
    local_edges = {e for f in local_faces for e in f.edges}
    bmesh.ops.bisect_plane(bm, geom=list(local) + list(local_edges) + list(local_faces), dist=1e-6,
                           plane_co=cv, plane_no=nv, clear_outer=False, clear_inner=False)
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    seeds = [f for f in bm.faces if (f.calc_center_median() - cv).dot(nv) > 1e-7
             and (f.calc_center_median() - cv).length <= radius]
    keep = set(seeds)
    stack = list(seeds)
    while stack:
        g = stack.pop()
        for e in g.edges:
            if all(abs((v.co - cv).dot(nv)) < 1e-6 for v in e.verts):
                continue
            for h in e.link_faces:
                if h not in keep:
                    keep.add(h)
                    stack.append(h)
    doomed = [f for f in bm.faces if f not in keep]
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    loops = boundary_loops(bm)
    filled = 0
    for loop in loops:
        res = bmesh.ops.holes_fill(bm, edges=loop, sides=0)
        filled += len(res.get("faces", []))
    bm.faces.ensure_lookup_table()
    ngons = [f for f in bm.faces if len(f.verts) > 3]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    open_after = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    report = {"selected_with_skirt": int(sel.sum()), "kept_faces": len(keep), "dropped_skirt_faces": len(doomed),
              "loops_at_plane": len(loops), "loop_edges": sorted((len(l) for l in loops), reverse=True)[:4],
              "cap_faces": filled, "open_edges_after_cap": open_after}
    _write(bm, part)
    if open_after:
        raise common.JobError(f"{name}: {open_after} open edges after the planar cap; the part is not closed")
    return part, report


def cap_open_loops(obj):
    import bmesh

    bm = _bm(obj)
    loops = boundary_loops(bm)
    for loop in loops:
        bmesh.ops.holes_fill(bm, edges=loop, sides=0)
    bm.faces.index_update()
    ngons = [f for f in bm.faces if len(f.verts) > 3]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    n = len(loops)
    _write(bm, obj)
    return n


def delete_faces_on_side(obj, c, n, positive, radius=None):
    """Drop faces whose centroid lies on the given side of the plane,
    within `radius` of the ring centroid when given -- the cap lives
    inside the ring; the chin's underside, which also dips below the
    neck plane 0.18 m away, does not (debug run, 2026-09-20: a global
    side test nibbled 17- and 3-edge holes under the jaw)."""
    import bmesh
    from mathutils import Vector

    bm = _bm(obj)
    cv, nv = Vector(c), Vector(n)
    doomed = [f for f in bm.faces if ((f.calc_center_median() - cv).dot(nv) > 0) == positive
              and (radius is None or (f.calc_center_median() - cv).length <= radius)]
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    k = len(doomed)
    _write(bm, obj)
    return k


def part_checks(obj, baseline_pairs):
    """Topology of one part on its own."""
    bm = _bm(obj)
    loops = boundary_loops(bm)
    comps = components_of(bm)
    nonman = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    bm.free()
    pairs, _ = overlap_pairs(obj)
    return {"triangles": len(obj.data.loop_triangles), "components": len(comps),
            "component_sizes": [len(c) for c in comps[:6]],
            "boundary_loops": len(loops), "loop_edges": sorted((len(l) for l in loops), reverse=True)[:6],
            "non_manifold_edges": nonman, "self_intersecting_pairs": len(pairs),
            "source_pairs_in_this_volume": int(baseline_pairs)}


# ---------------------------------------------------------------------
# relief masks
# ---------------------------------------------------------------------
def relax_and_project(region, master, iterations=2, project_limit=0.008):
    """hybrid_retopo.relax_and_wrap with the wrap done by PROJECTION along
    the vertex normal, both directions, limited to `project_limit`.
    NEAREST_SURFACEPOINT snapped ear-tuft and eyelid vertices across thin
    gaps and left 54 self-intersecting pairs on the head; a limited
    projection cannot jump to the far side of a thin feature."""
    import bmesh
    import bpy

    bm = _bm(region)
    boundary = {v.index for e in bm.edges if len(e.link_faces) == 1 for v in e.verts}
    bm.free()
    if region.vertex_groups.get("af_free") is None:
        region.vertex_groups.new(name="af_free")
    free = [i for i in range(len(region.data.vertices)) if i not in boundary]
    if free:
        region.vertex_groups["af_free"].add(free, 1.0, "REPLACE")
    if boundary:
        region.vertex_groups["af_free"].add(list(boundary), 0.0, "REPLACE")
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = region
    region.select_set(True)
    for _ in range(int(iterations)):
        smooth = region.modifiers.new(name="af_relax", type="SMOOTH")
        smooth.factor = hr.RELAX_SMOOTH_FACTOR
        smooth.iterations = hr.RELAX_SMOOTH_REPEAT
        smooth.vertex_group = "af_free"
        bpy.ops.object.modifier_apply(modifier=smooth.name)
        wrap = region.modifiers.new(name="af_wrap", type="SHRINKWRAP")
        wrap.target = master
        wrap.wrap_method = "PROJECT"
        wrap.use_negative_direction = True
        wrap.use_positive_direction = True
        wrap.project_limit = float(project_limit)
        wrap.cull_face = "OFF"
        wrap.vertex_group = "af_free"
        bpy.ops.object.modifier_apply(modifier=wrap.name)
    region.data.calc_loop_triangles()
    return {"iterations": int(iterations), "pinned_boundary_vertices": len(boundary),
            "smooth_factor": hr.RELAX_SMOOTH_FACTOR, "smooth_repeat": hr.RELAX_SMOOTH_REPEAT,
            "wrap": "PROJECT along the normal, both directions, limit %.4f m" % project_limit}


def relief_substrate(master):
    import bpy

    sub = master.copy()
    sub.data = master.data.copy()
    sub.name = "af_relief_substrate"
    bpy.context.scene.collection.objects.link(sub)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = sub
    sub.select_set(True)
    m = sub.modifiers.new("af_r", "REMESH"); m.mode = "VOXEL"; m.voxel_size = SUBSTRATE_VOXEL_M; m.adaptivity = 0.0
    bpy.ops.object.modifier_apply(modifier=m.name)
    s = sub.modifiers.new("af_s", "SMOOTH"); s.factor = 1.0; s.iterations = SUBSTRATE_SMOOTH_ITERATIONS
    bpy.ops.object.modifier_apply(modifier=s.name)
    sub.data.calc_loop_triangles()
    return sub


def vertex_relief(master, substrate):
    from mathutils import Vector

    tree = _tree(substrate)
    me = master.data
    n = len(me.vertices)
    co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    out = np.zeros(n)
    for i in range(n):
        p = Vector(co[i])
        loc, nor, _i, _d = tree.find_nearest(p)
        if loc is not None:
            out[i] = (p - loc).dot(nor)
    return out


def connected_patches(idx_faces, sel):
    """Connected components among selected faces (union-find over shared edges)."""
    tri = idx_faces
    n = tri.max() + 1
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges.sort(axis=1)
    key = edges[:, 0] * (n + 1) + edges[:, 1]
    face_of_edge = np.tile(np.arange(len(tri)), 3)
    order = np.argsort(key, kind="stable")
    key_s, f_s = key[order], face_of_edge[order]
    same = key_s[1:] == key_s[:-1]
    a, b = f_s[:-1][same], f_s[1:][same]
    keep = sel[a] & sel[b]
    a, b = a[keep], b[keep]
    idx = np.nonzero(sel)[0]
    remap = -np.ones(len(tri), dtype=np.int64); remap[idx] = np.arange(len(idx))
    parent = np.arange(len(idx))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root
    for u, v in zip(remap[a].tolist(), remap[b].tolist()):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    roots = np.array([find(i) for i in range(len(idx))]) if len(idx) else np.array([], dtype=np.int64)
    _u, label = np.unique(roots, return_inverse=True)
    return idx, label


def _mirror_spec(spec):
    out = dict(spec)
    for key in ("box", "ridge_box"):
        if key in spec:
            lo, hi = spec[key]
            out[key] = [[-hi[0], lo[1], lo[2]], [-lo[0], hi[1], hi[2]]]
    if "bone" in spec:
        out["bone"] = spec["bone"].replace("Left", "Right")
    out["mirror"] = None
    return out


def _in_box(centres, box):
    lo, hi = np.array(box[0]), np.array(box[1])
    return np.all((centres >= lo) & (centres <= hi), axis=1)


def _face_adjacency(idx_faces):
    tri = idx_faces
    n = int(tri.max()) + 1
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges.sort(axis=1)
    key = edges[:, 0] * (n + 1) + edges[:, 1]
    face_of_edge = np.tile(np.arange(len(tri)), 3)
    order = np.argsort(key, kind="stable")
    key_s, f_s = key[order], face_of_edge[order]
    same = key_s[1:] == key_s[:-1]
    return f_s[:-1][same], f_s[1:][same]


def _components(sel, adj_a, adj_b, n_faces):
    keep = sel[adj_a] & sel[adj_b]
    a, b = adj_a[keep], adj_b[keep]
    idx = np.nonzero(sel)[0]
    remap = -np.ones(n_faces, dtype=np.int64); remap[idx] = np.arange(len(idx))
    parent = np.arange(len(idx))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root
    for u, v in zip(remap[a].tolist(), remap[b].tolist()):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    roots = np.array([find(i) for i in range(len(idx))]) if len(idx) else np.array([], dtype=np.int64)
    _u, label = np.unique(roots, return_inverse=True)
    return idx, label


def _grow(seeds, allowed, adj_a, adj_b, barrier):
    """BFS from seed faces across non-barrier edges inside `allowed`."""
    n = len(allowed)
    nbr = [[] for _ in range(n)]
    ok = allowed[adj_a] & allowed[adj_b] & ~barrier
    for u, v in zip(adj_a[ok].tolist(), adj_b[ok].tolist()):
        nbr[u].append(v); nbr[v].append(u)
    out = np.zeros(n, dtype=bool)
    stack = list(np.nonzero(seeds & allowed)[0])
    out[stack] = True
    while stack:
        u = stack.pop()
        for v in nbr[u]:
            if not out[v]:
                out[v] = True
                stack.append(v)
    return out


def clean_mask(sel, box_mask, adj_a, adj_b, n_faces, min_patch):
    """Keep patches >= min_patch and fill enclosed holes (small unselected
    components inside the box) -- a ragged, holed mask produced 1,890
    boundary vertices on one boot ring and a backing three times the
    budget (fifth launch)."""
    idx, label = _components(sel, adj_a, adj_b, n_faces)
    sizes = np.bincount(label) if len(label) else np.array([], dtype=np.int64)
    out = np.zeros(n_faces, dtype=bool)
    for pid in np.nonzero(sizes >= min_patch)[0]:
        out[idx[label == pid]] = True
    holes = box_mask & ~out
    hidx, hlabel = _components(holes, adj_a, adj_b, n_faces)
    hsizes = np.bincount(hlabel) if len(hlabel) else np.array([], dtype=np.int64)
    filled = 0
    for pid in np.nonzero(hsizes < MASK_HOLE_MAX_FACES)[0]:
        faces = hidx[hlabel == pid]
        out[faces] = True
        filled += len(faces)
    return out, {"patches_kept": int((sizes >= min_patch).sum()) if len(sizes) else 0,
                 "hole_faces_filled": int(filled)}


def component_masks(master, frelief, centres, idx_faces, segments, normals):
    """Face-index sets per component from the explicit allow-lists."""
    specs = {}
    for name, spec in COMPONENTS.items():
        specs[name] = dict(spec)
        if spec.get("mirror"):
            specs[spec["mirror"]] = _mirror_spec(spec)
    n_faces = len(idx_faces)
    adj_a, adj_b = _face_adjacency(idx_faces)
    cosang = np.einsum("ij,ij->i", normals[adj_a], normals[adj_b])
    dihedral = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    bones = {n: (h, t) for n, _r, h, t in segments}
    masks, report = {}, {}
    taken = np.zeros(n_faces, dtype=bool)
    for name, spec in specs.items():
        kind = spec["kind"]
        info = {"kind": kind, "budget": spec["budget"]}
        if kind == "box":
            box_mask = _in_box(centres, spec["box"])
            sel = box_mask.copy()
            info["box_m"] = spec["box"]
        elif kind == "crease":
            box_mask = _in_box(centres, spec["box"])
            seeds = box_mask & (frelief > spec["seed_relief_mm"] / 1000.0)
            barrier = dihedral > spec["theta_deg"]
            sel = _grow(seeds, box_mask, adj_a, adj_b, barrier)
            info.update({"box_m": spec["box"], "seed_faces": int(seeds.sum()),
                         "theta_deg": spec["theta_deg"], "grown_faces": int(sel.sum())})
        elif kind == "slab":
            head, tail = bones[spec["bone"]]
            axis = tail - head
            axis = axis / np.linalg.norm(axis)
            rel = centres - head
            t = rel @ axis
            radial = np.linalg.norm(rel - np.outer(t, axis), axis=1)
            ridge = _in_box(centres, spec["ridge_box"]) & (frelief > spec["ridge_relief_mm"] / 1000.0)
            if not ridge.any():
                masks[name] = np.zeros(0, dtype=np.int64)
                report[name] = {**info, "skipped": "no relief ridges inside ridge_box"}
                continue
            t_lo = float(t[ridge].min()) - spec["margin_m"]
            t_hi = float(t[ridge].max()) + spec["margin_m"]
            box_mask = (t >= t_lo) & (t <= t_hi) & (radial <= spec["r_max"])
            sel = box_mask.copy()
            info.update({"bone": spec["bone"], "ridge_faces": int(ridge.sum()),
                         "station_range_m_along_bone": [round(t_lo, 4), round(t_hi, 4)],
                         "r_max": spec["r_max"]})
        else:
            raise common.JobError(f"unknown mask kind {kind!r}")
        sel &= ~taken
        cleaned, clean_info = clean_mask(sel, box_mask, adj_a, adj_b, n_faces, spec["min_patch"])
        cleaned &= ~taken
        taken |= cleaned
        faces = np.nonzero(cleaned)[0]
        masks[name] = faces
        info.update(clean_info)
        info["source_faces"] = int(len(faces))
        report[name] = info
    return masks, report, specs


def _mirror_authored(spec):
    out = dict(spec)
    out["mirror"] = None
    for key in ("centre_xz",):
        if key in spec:
            out[key] = [-spec[key][0], spec[key][1]]
    if "points_xz" in spec:
        out["points_xz"] = [[-x, z] for x, z in spec["points_xz"]]
    if "polygon_xz" in spec:
        out["polygon_xz"] = [[-x, z] for x, z in spec["polygon_xz"]]
    for key in ("bone", "axis_bone_tail"):
        if key in spec:
            out[key] = spec[key].replace("Left", "Right")
    return out


def _point_in_polygon(px, pz, poly):
    """Even-odd test, vectorised over points."""
    inside = np.zeros(len(px), dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % n]
        cond = (z1 > pz) != (z2 > pz)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (x2 - x1) * (pz - z1) / (z2 - z1) + x1
        inside ^= cond & (px < xint)
    return inside


def authored_masks(master, cen, idx_faces, segments, face_area):
    """Face-index sets from AUTHORED_MASKS, with caps and exclusivity."""
    from mathutils import Vector

    specs = {}
    for name, spec in AUTHORED_MASKS.items():
        specs[name] = dict(spec)
        if spec.get("mirror"):
            specs[spec["mirror"]] = _mirror_authored(spec)
    bones = {n: (h, t) for n, _r, h, t in segments}
    tree = None
    masks, report, raw = {}, {}, {}
    for name, spec in specs.items():
        kind = spec["kind"]
        if kind == "disc":
            cx, cz = spec["centre_xz"]
            sel = (np.hypot(cen[:, 0] - cx, cen[:, 2] - cz) <= spec["radius"]) & (cen[:, 1] < spec["front_y_max"])
        elif kind == "band-z":
            if "axis_bone_tail" in spec:
                ax, ay = bones[spec["axis_bone_tail"]][1][:2]
            else:
                ax, ay = spec["axis_xy"]
            sel = ((cen[:, 2] >= spec["z"][0]) & (cen[:, 2] <= spec["z"][1])
                   & (np.hypot(cen[:, 0] - ax, cen[:, 1] - ay) <= spec["r_max"]))
        elif kind == "polygon":
            sel = _point_in_polygon(cen[:, 0], cen[:, 2], spec["polygon_xz"]) & (cen[:, 1] < spec["front_y_max"])
            if "z_max" in spec:
                sel &= cen[:, 2] <= spec["z_max"]
            for d in spec.get("exclude_discs", []):
                sel &= np.hypot(cen[:, 0] - d["centre_xz"][0], cen[:, 2] - d["centre_xz"][1]) > d["radius"]
        elif kind == "polyline":
            if tree is None:
                tree = _tree(master)
            pts = []
            for x, z in spec["points_xz"]:
                hit = tree.ray_cast(Vector((float(x), -0.8, float(z))), Vector((0.0, 1.0, 0.0)), 1.6)
                if hit[0] is not None:
                    pts.append(np.array(hit[0]))
            if len(pts) < 2:
                masks[name] = np.zeros(0, dtype=np.int64)
                report[name] = {"kind": kind, "skipped": "polyline did not land on the master"}
                continue
            # densify the polyline and take faces within radius of any sample
            samples = []
            for a, b in zip(pts[:-1], pts[1:]):
                k = max(2, int(np.linalg.norm(b - a) / 0.002))
                samples.extend(a + (b - a) * (i / float(k)) for i in range(k + 1))
            samples = np.array(samples)
            near = np.zeros(len(cen), dtype=bool)
            lo, hi = samples.min(axis=0) - 0.02, samples.max(axis=0) + 0.02
            cand = np.nonzero(np.all((cen >= lo) & (cen <= hi), axis=1))[0]
            for chunk in np.array_split(cand, max(1, len(cand) // 20000)):
                d = np.sqrt(((cen[chunk][:, None, :] - samples[None, :, :]) ** 2).sum(-1)).min(axis=1)
                near[chunk] = d <= spec["radius"]
            sel = near
            spec["_points_3d"] = [[round(float(v), 4) for v in p] for p in pts]
        elif kind == "slab":
            head, tail = bones[spec["bone"]]
            axis = tail - head
            axis = axis / np.linalg.norm(axis)
            rel = cen - head
            t = rel @ axis
            radial = np.linalg.norm(rel - np.outer(t, axis), axis=1)
            sel = (t >= spec["t"][0]) & (t <= spec["t"][1]) & (radial <= spec["r_max"])
        elif kind == "polyline+polygon":
            if tree is None:
                tree = _tree(master)
            pts = []
            for x, z in spec["points_xz"]:
                hit = tree.ray_cast(Vector((float(x), -0.8, float(z))), Vector((0.0, 1.0, 0.0)), 1.6)
                if hit[0] is not None:
                    pts.append(np.array(hit[0]))
            samples = []
            for a, b in zip(pts[:-1], pts[1:]):
                k = max(2, int(np.linalg.norm(b - a) / 0.002))
                samples.extend(a + (b - a) * (i / float(k)) for i in range(k + 1))
            samples = np.array(samples)
            near = np.zeros(len(cen), dtype=bool)
            lo, hi = samples.min(axis=0) - 0.02, samples.max(axis=0) + 0.02
            cand = np.nonzero(np.all((cen >= lo) & (cen <= hi), axis=1))[0]
            for chunk in np.array_split(cand, max(1, len(cand) // 20000)):
                d = np.sqrt(((cen[chunk][:, None, :] - samples[None, :, :]) ** 2).sum(-1)).min(axis=1)
                near[chunk] = d <= spec["radius"]
            poly = _point_in_polygon(cen[:, 0], cen[:, 2], spec["polygon_xz"]) & (cen[:, 1] < spec["front_y_max"])
            sel = near | poly
            spec["_points_3d"] = [[round(float(v), 4) for v in p] for p in pts]
        else:
            raise common.JobError(f"unknown authored mask kind {kind!r}")
        raw[name] = sel
    # exclusivity: every pair must be disjoint BEFORE any exclusion
    names = list(raw)
    overlaps = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            k = int((raw[a] & raw[b]).sum())
            if k:
                overlaps[a + "|" + b] = k
    problems = []
    for name in names:
        spec = specs[name]
        faces = np.nonzero(raw[name])[0]
        area = float(face_area[faces].sum()) if len(faces) else 0.0
        info = {"kind": spec["kind"], "budget": spec["budget"], "max_faces": spec["max_faces"],
                "max_area_m2": spec["max_area_m2"], "source_faces": int(len(faces)),
                "area_m2": round(area, 5), "measured_from": spec.get("measured_from"),
                "definition": {k: v for k, v in spec.items()
                               if k not in ("budget", "max_faces", "max_area_m2", "measured_from", "mirror")}}
        if len(faces) > spec["max_faces"]:
            problems.append("%s: %d faces over its cap of %d" % (name, len(faces), spec["max_faces"]))
        if area > spec["max_area_m2"]:
            problems.append("%s: %.4f m2 over its cap of %.4f" % (name, area, spec["max_area_m2"]))
        if len(faces) == 0:
            problems.append("%s: selects no faces" % name)
        masks[name] = faces
        report[name] = info
    for k, v in overlaps.items():
        problems.append("masks overlap: %s share %d faces" % (k, v))
    return masks, report, specs, overlaps, problems


# ---------------------------------------------------------------------
# component construction
# ---------------------------------------------------------------------
def reduce_component(obj, budget):
    """Collapse-decimate to the budget; boundary vertices weighted out."""
    import bmesh
    import bpy

    bm = _bm(obj)
    boundary = {v.index for e in bm.edges if len(e.link_faces) == 1 for v in e.verts}
    bm.free()
    group = obj.vertex_groups.new(name="af_interior")
    interior = [i for i in range(len(obj.data.vertices)) if i not in boundary]
    if interior:
        group.add(interior, 1.0, "REPLACE")
    if boundary:
        # the border lies on the master surface under the skirt; it may
        # simplify too, only more slowly
        group.add(list(boundary), 0.35, "REPLACE")
    before = len(obj.data.loop_triangles)
    ratio = min(1.0, (BACKING_SHARE * budget) / float(max(before, 1)))
    if ratio < 1.0:
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        d = obj.modifiers.new("af_dec", "DECIMATE")
        d.decimate_type = "COLLAPSE"
        d.ratio = ratio
        d.vertex_group = "af_interior"
        d.vertex_group_factor = 1.0
        d.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=d.name)
    obj.data.calc_loop_triangles()
    return {"source_triangles": before, "ratio": round(ratio, 4),
            "reduced_triangles": len(obj.data.loop_triangles),
            "boundary_vertices_protected": len(boundary)}


def add_backing(obj, depth=BACKING_DEPTH_M):
    """Close every open loop with a hidden skirt + cap pushed inward.
    The skirt is an EDGE EXTRUSION of the loop (robust for any loop
    shape); bridging a loop to a copied loop failed on complex borders
    and left 826 open edges on one cuff (fifth launch)."""
    import bmesh
    from mathutils import Vector

    bm = _bm(obj)
    bm.normal_update()
    loops = boundary_loops(bm)
    skirts, caps = 0, 0
    for loop in loops:
        res = bmesh.ops.extrude_edge_only(bm, edges=list(loop))
        new_verts = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
        new_edges = [g for g in res["geom"] if isinstance(g, bmesh.types.BMEdge)
                     if all(v in new_verts for v in g.verts)]
        skirts += len([g for g in res["geom"] if isinstance(g, bmesh.types.BMFace)])
        for v in new_verts:
            n = v.normal if v.normal.length > 0 else (loop_centroid(loop) - v.co)
            v.co = v.co - n.normalized() * depth
        rim = [e for e in new_edges if len(e.link_faces) == 1]
        if rim:
            try:
                filled = bmesh.ops.holes_fill(bm, edges=rim, sides=0)
                caps += len(filled.get("faces", []))
            except Exception:
                pass
    bm.faces.ensure_lookup_table()
    ngons = [f for f in bm.faces if len(f.verts) > 3]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    open_after = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    nonman = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    _write(bm, obj)
    return {"loops_closed": len(loops), "skirt_faces": skirts, "cap_faces": caps,
            "boundary_edges_after": open_after, "non_manifold_after": nonman,
            "triangles": len(obj.data.loop_triangles)}


def inset_substrate(body, comp, clearance=CLEARANCE_M, protect=None, passes=8):
    """Sink the body under a component. Every body vertex UNDER the
    component (its normal ray meets the component within 20 mm, or it
    is within 2 mm of it) is pushed inward by at least INSET_FIXED_M --
    the backing cap sits BACKING_DEPTH below the master, so a push
    triggered only by vertices already inside the clearance left 0.004 mm
    of clearance and thousands of crossings (fifth launch). Refinement
    passes then push any vertex still inside the clearance."""
    from mathutils import Vector

    tree = _tree(comp)
    me = body.data
    protect = protect or set()
    footprint, moved, max_push = 0, 0, 0.0
    for v in me.vertices:
        if v.index in protect:
            continue
        loc, nor, _i, d = tree.find_nearest(v.co, 0.012)
        if loc is None:
            continue
        hit = tree.ray_cast(v.co + v.normal * 0.0002, v.normal, 0.02)
        under = hit[0] is not None or d < 0.002
        if not under:
            continue
        footprint += 1
        step = INSET_FIXED_M
        v.co = v.co - v.normal * step
        moved += 1
        max_push = max(max_push, step)
    me.update()
    for _ in range(passes):
        pushed = 0
        for v in me.vertices:
            if v.index in protect:
                continue
            loc, nor, _i, d = tree.find_nearest(v.co, clearance * 3)
            if loc is None or d >= clearance:
                continue
            step = (clearance - d) + 0.0003
            v.co = v.co - v.normal * step
            pushed += 1
            max_push = max(max_push, step)
        moved += pushed
        me.update()
        if pushed == 0:
            break
    me.calc_loop_triangles()
    residual = []
    for v in me.vertices:
        loc, nor, _i, d = tree.find_nearest(v.co, clearance * 3)
        if loc is not None:
            residual.append(d)
    return {"footprint_vertices": footprint, "vertex_moves": moved, "max_push_mm": round(max_push * 1000, 3),
            "min_clearance_mm_after": round(min(residual) * 1000, 3) if residual else None}


def coverage_under(body, comp, footprint_m=0.008):
    """Body faces under the component: how many the component covers."""
    from mathutils import Vector

    tree = _tree(comp)
    me = body.data
    under, covered, coincident = 0, 0, 0
    for p in me.polygons:
        c = p.center
        loc, nor, _i, d = tree.find_nearest(c, footprint_m)
        if loc is None:
            continue
        if d < DUPLICATE_M:
            coincident += 1
        if (loc - c).dot(p.normal) <= 0:
            continue
        under += 1
        hit = tree.ray_cast(c + p.normal * 0.0003, p.normal, 0.05)
        if hit[0] is not None:
            covered += 1
    return {"faces_under": under, "faces_covered": covered, "faces_uncovered": under - covered,
            "faces_coincident": coincident}


# ---------------------------------------------------------------------
# functional objects, in the master frame through the real parent chain
# ---------------------------------------------------------------------
def functional_objects_master_frame(path, offset):
    import bpy
    from mathutils import Matrix, Vector

    existing = {o.name for o in bpy.data.objects}
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.objects = list(src.objects)
    loaded = [o for o in dst.objects if o is not None and o.name not in existing]
    for o in loaded:
        bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()
    shift = Matrix.Translation(Vector((-offset[0], -offset[1], -offset[2])))
    found, frames = {}, {}
    for o in loaded:
        if o.type != "MESH":
            continue
        low = o.name.lower()
        if not any(h in low for h in hr.FUNCTIONAL_HINTS):
            continue
        world = o.matrix_world.copy()
        mesh = o.data.copy()
        mesh.transform(shift @ world)
        new = bpy.data.objects.new("af_functional_" + o.name.split(".")[0], mesh)
        bpy.context.scene.collection.objects.link(new)
        mesh.calc_loop_triangles()
        found[new.name] = new
        frames[new.name] = {"parent": o.parent.name if o.parent else None,
                            "world_translation_candidate_frame": [round(x, 5) for x in world.translation],
                            "centre_master_frame": [round(x, 5) for x in
                                                    (sum((Vector(b) for b in new.bound_box), Vector()) / 8.0)]}
    for o in loaded:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.view_layer.update()
    return found, frames


# ---------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------
def run_feature_assemble(job: dict) -> dict:
    import bmesh
    import bpy
    from mathutils import Vector
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z hybrid_feature assemble")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-f1"
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline = []

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    if glb is None:
        raise common.JobError("no approved master in the snapshots")
    glb_sha, _ = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    allocation = dict(contract["interfaces"]["triangle-targets"]["regions"])
    rings = {"neck": contract["interfaces"]["neck"], "wrist-left": contract["interfaces"]["wrist-left"],
             "wrist-right": contract["interfaces"]["wrist-right"]}
    planes = {k: plane_of(v) for k, v in rings.items()}

    master, master_triangles = fast_preview.import_master(glb.path)
    rig = fast_preview.candidate_armature(job["candidate"]["path"])
    segments = [(n, r, h - offset, t - offset) for n, r, h, t in t4_donor.bone_segments(rig)]
    # each ring normal must point INTO the part it separates; the contract
    # records a normal, not a direction, so the rig decides the sign
    bone_head = {n: h for n, _r, h, _t in segments}
    orientation = {}
    for ring, bone in (("neck", "Head"), ("wrist-left", "LeftHand"), ("wrist-right", "RightHand")):
        c, n = planes[ring]
        s_ = float((bone_head[bone] - c) @ n)
        if s_ < 0:
            planes[ring] = (c, -n)
        orientation[ring] = {"bone": bone, "signed_distance_m": round(s_, 4), "flipped": s_ < 0}
    mark("master + rig loaded")

    # the master's own self-intersections, located, so each part can be
    # held to the baseline INSIDE ITS OWN VOLUME
    src_pairs, src_centres = overlap_pairs(master)
    src_pts = np.array([src_centres[a] for a, _b in src_pairs]) if src_pairs else np.zeros((0, 3))

    def baseline_in(pred):
        return int(sum(1 for p in src_pts if pred(p)))
    mark("master self-intersections located: %d" % len(src_pairs))

    # ---- 1. Stage A reproduction --------------------------------------
    body = master.copy(); body.data = master.data.copy(); body.name = "af_body"
    bpy.context.scene.collection.objects.link(body)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = body; body.select_set(True)
    rm = body.modifiers.new("af_remesh", "REMESH"); rm.mode = "VOXEL"
    rm.voxel_size = STAGE_A_VOXEL_M; rm.adaptivity = STAGE_A_ADAPTIVITY
    if hasattr(rm, "use_smooth_shade"):
        rm.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=rm.name)
    body.data.calc_loop_triangles()
    stage_a_before_debris = len(body.data.loop_triangles)
    stage_a_debris = hr.remove_debris(body)
    body.data.calc_loop_triangles()
    stage_a_triangles = len(body.data.loop_triangles)
    stage_a = {"operation_reproduced": STAGE_A_OPERATION, "voxel_m": STAGE_A_VOXEL_M,
               "adaptivity": STAGE_A_ADAPTIVITY, "triangles_before_debris": stage_a_before_debris,
               "triangles": stage_a_triangles, "expected": STAGE_A_TRIANGLES,
               "reproduced_exactly": stage_a_triangles == STAGE_A_TRIANGLES, "debris": stage_a_debris}
    mark("stage A reproduced: %d" % stage_a_triangles)
    problems = []
    if not stage_a["reproduced_exactly"]:
        problems.append("rollback baseline not reproduced: %d triangles, expected %d"
                        % (stage_a_triangles, STAGE_A_TRIANGLES))

    # ---- 2. head and hands at identity density, cut at the rings ---------
    co_m, idx_m, cen_m = face_centres(master)
    if len(master.data.polygons) != len(master.data.loop_triangles):
        raise common.JobError("the master is not all triangles; polygon and triangle indices differ")
    parts, part_reports = {}, {}
    part_defs = {
        "head": ("neck", True, None, allocation["head-face-ears"] - 1800),
        "hand-left": ("wrist-left", True, 0.30, allocation["hands-digits"] // 2),
        "hand-right": ("wrist-right", True, 0.30, allocation["hands-digits"] // 2),
    }
    for pname, (ring, positive, reach, target) in part_defs.items():
        c, n = planes[ring]
        # extract with a 15 mm SKIRT below the ring plane, so the remesh's
        # cap and its rounded corner sit well below the true plane; the
        # sever at the true plane then cuts clean skin (a cut through the
        # wobbly cap gave 20 loops in the debug run)
        part, extraction = extract_part(master, cen_m, c - n * PART_SKIRT_M, n, CUT_RADIUS[ring] + PART_SKIRT_M,
                                        reach, "af_part_" + pname)
        caps = extraction["cap_faces"]
        adaptivity = hr.ADAPTIVITY_IDENTITY
        # two passes: the skirt and cap take a share of the remesh budget
        # and leave with the cut, so the second pass aims the remesh at
        # target / (kept share measured in the first)
        aim, rounds = int(target), []
        for attempt in range(2):
            region, remesh = hr.remesh_to_budget(part, aim, adaptivity)
            if remesh["achieved"] < 0.7 * aim:
                problems.append("%s: the remesh reached %d of a %d budget (an open or inverted part)"
                                % (pname, remesh["achieved"], aim))
            # projection limit scaled to the part's own voxel: 8 mm on the
            # hands' 2.5 mm voxel pushed fingertips through each other (27
            # pairs), 4 mm on the head's 5 mm voxel folded an ear (3 pairs)
            voxel = remesh["trials"][-1]["voxel_m"] if remesh["trials"] else 0.005
            relax = relax_and_project(region, master, project_limit=1.5 * voxel)
            debris = hr.remove_debris(region)
            cut = sever(region, c, n, CUT_RADIUS[ring], keep_negative=not positive, what=pname + " at " + ring)
            kept = len(region.data.loop_triangles)
            rounds.append({"aim": aim, "achieved": remesh["achieved"], "after_cut": kept,
                           "project_limit_m": round(1.5 * voxel, 5)})
            if abs(kept - target) <= 0.08 * target or attempt == 1:
                break
            share = kept / float(max(remesh["achieved"], 1))
            aim = int(round(target / max(share, 0.3)))
            bpy.data.objects.remove(region, do_unlink=True)
        bpy.data.objects.remove(part, do_unlink=True)
        remesh["rounds"] = rounds
        dropped = cut["removed_faces"]
        region.name = "af_" + pname
        vol_baseline = baseline_in(lambda p, c=c, n=n, positive=positive, reach=reach:
                                   ((float((p - c) @ n) > 0) == positive) and
                                   (reach is None or float(np.linalg.norm(p - c)) <= reach))
        checks = part_checks(region, vol_baseline)
        parts[pname] = region
        part_reports[pname] = {"ring": ring, "extraction": extraction, "caps_filled": caps,
                               "remesh": remesh, "cap_faces_dropped": dropped, "relax": relax,
                               "debris": debris, "cut": cut, "checks": checks}
        if checks["components"] != 1:
            problems.append("%s: %d components" % (pname, checks["components"]))
        if checks["boundary_loops"] != 1 or cut["loops_at_cut"] != 1:
            problems.append("%s: %d boundary loops (one ring expected)" % (pname, checks["boundary_loops"]))
        if checks["non_manifold_edges"]:
            problems.append("%s: %d non-manifold edges" % (pname, checks["non_manifold_edges"]))
        if checks["self_intersecting_pairs"] > vol_baseline:
            problems.append("%s: %d self-intersecting pairs vs %d in the master's own volume"
                            % (pname, checks["self_intersecting_pairs"], vol_baseline))
        mark("%s built: %d tris" % (pname, checks["triangles"]))

    # ---- 3. relief masks + ledger, BEFORE any cut of the body ------------
    substrate = relief_substrate(master)
    vrelief = vertex_relief(master, substrate)
    frelief = vrelief[idx_m].mean(axis=1)
    me_m = master.data
    fn = np.empty(len(me_m.polygons) * 3); me_m.polygons.foreach_get("normal", fn); fn = fn.reshape(-1, 3)
    masks, mask_report, specs = component_masks(master, frelief, cen_m, idx_m, segments, fn)
    bpy.data.objects.remove(substrate, do_unlink=True)
    mark("relief masks: " + ", ".join("%s=%d" % (k, len(v)) for k, v in masks.items()))

    # Stage A faces that the head/hands replace
    _cb, _ib, cen_b = face_centres(body)
    head_side = signed(cen_b, *planes["neck"]) > 0
    wl_side = (signed(cen_b, *planes["wrist-left"]) > 0) & (np.linalg.norm(cen_b - planes["wrist-left"][0], axis=1) <= 0.30)
    wr_side = (signed(cen_b, *planes["wrist-right"]) > 0) & (np.linalg.norm(cen_b - planes["wrist-right"][0], axis=1) <= 0.30)
    replaced = int(head_side.sum() + wl_side.sum() + wr_side.sum())
    body_remainder = stage_a_triangles - replaced
    functional_est = 1800
    comps_budget = sum(specs[k]["budget"] for k in masks if len(masks[k]))
    parts_total = sum(part_reports[p]["checks"]["triangles"] for p in parts)
    bridges_est = 400
    body_target = CEILING - RESERVE - parts_total - comps_budget - functional_est - bridges_est
    ratio = body_target / float(max(body_remainder, 1))
    ledger = {
        "ceiling": CEILING, "reserve": RESERVE,
        "stage_a_total": stage_a_triangles,
        "stage_a_replaced_by_identity_parts": {"head_side_of_neck_ring": int(head_side.sum()),
                                               "beyond_wrist_left": int(wl_side.sum()),
                                               "beyond_wrist_right": int(wr_side.sum()), "total": replaced},
        "body_remainder_before_reclaim": body_remainder,
        "identity_parts": {p: part_reports[p]["checks"]["triangles"] for p in parts},
        "components": {k: {"source_faces": int(len(masks[k])), "budget": specs[k]["budget"]} for k in masks},
        "components_budget": comps_budget,
        "functional_objects": functional_est, "bridges_estimate": bridges_est,
        "body_target_after_reclaim": body_target,
        "reclaim_needed": max(0, body_remainder - body_target),
        "reclaim_ratio": round(ratio, 4),
        "planned_total": min(body_remainder, body_target) + parts_total + comps_budget + functional_est + bridges_est,
        "reclaim_from": "broad low-curvature Stage A surfaces only: curvature-weighted collapse, "
                        "interfaces and component footprints protected",
    }
    common.write_json_lf(out_dir / f"ledger-{operation}.json", ledger, exclusive=True)
    if ratio < MIN_BODY_RATIO:
        problems.append("ledger: the body would have to give up %.0f%% of its triangles; refusing "
                        "to hollow the garments" % ((1 - ratio) * 100))
    if ledger["planned_total"] > CEILING - RESERVE:
        problems.append("ledger: planned total %d exceeds %d" % (ledger["planned_total"], CEILING - RESERVE))
    mark("ledger written")

    # ---- 4. mask overlays over the TARGET, before extraction -------------
    overlay = master.copy(); overlay.data = master.data.copy(); overlay.name = "af_mask_overlay"
    bpy.context.scene.collection.objects.link(overlay)
    palette = {"collar-and-chains": (0.95, 0.25, 0.95), "medallion": (1.0, 0.85, 0.1),
               "upper-arm-band-left": (0.2, 0.9, 0.3), "upper-arm-band-right": (0.2, 0.9, 0.3),
               "forearm-cuff-left": (0.2, 0.95, 0.95), "forearm-cuff-right": (0.2, 0.95, 0.95),
               "boot-rings-left": (1.0, 0.55, 0.1), "boot-rings-right": (1.0, 0.55, 0.1),
               "belt": (0.95, 0.2, 0.2)}
    attr = overlay.data.color_attributes.new("af_mask", "FLOAT_COLOR", "CORNER")
    cols = np.empty((len(overlay.data.loops), 4)); cols[:] = (0.62, 0.62, 0.66, 1.0)
    loop_start = np.empty(len(overlay.data.polygons), dtype=np.int64)
    overlay.data.polygons.foreach_get("loop_start", loop_start)
    for k, faces in masks.items():
        c = palette.get(k, (1, 1, 1))
        rows = loop_start[faces]
        for off in range(3):
            cols[rows + off] = (c[0], c[1], c[2], 1.0)
    attr.data.foreach_set("color", cols.ravel())
    overlay.data.color_attributes.active_color = attr
    boards = {}
    render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
    bpy.context.scene.display.shading.color_type = "VERTEX"
    lo = np.array(master.bound_box).min(axis=0); hi = np.array(master.bound_box).max(axis=0)
    centre = (lo + hi) / 2; span = float((hi - lo).max())
    for vname, (direction, focus) in MASK_VIEWS.items():
        target_pt, size = (focus if focus else (tuple(centre), span * 1.05))
        cam = _place_camera(vname, target_pt, direction, size, focal=(50.0 if focus is None else 85.0))
        image = out_dir / f"mask-{vname}-{operation}.png"
        boards[f"mask|{vname}"] = {"path": str(image), "subject": "meshy-target", "treatment": "mask-overlay",
                                   "block": render_common.render_to(image, cam, treatment="clay",
                                                                    allow_list=[overlay.name], subject="meshy-target",
                                                                    tile="whole-character", subject_of={overlay.name: "meshy-target"})}
    bpy.context.scene.display.shading.color_type = "SINGLE"
    bpy.data.objects.remove(overlay, do_unlink=True)
    mark("mask overlays rendered")

    # ---- 5. components ---------------------------------------------------
    comps, comp_reports = {}, {}
    for k, faces in masks.items():
        if not len(faces):
            comp_reports[k] = {"skipped": "mask selected no faces"}
            continue
        comp = submesh_from_faces(master, faces, "af_comp_" + k, keep_uv=True)
        red = reduce_component(comp, specs[k]["budget"])
        back = add_backing(comp)
        if back["triangles"] > 1.35 * specs[k]["budget"]:
            problems.append("%s: %d triangles against a %d budget" % (k, back["triangles"], specs[k]["budget"]))
        pairs, _c = overlap_pairs(comp)
        comps[k] = comp
        comp_reports[k] = {"mask": mask_report[k], "reduce": red, "backing": back,
                           "self_intersecting_pairs": len(pairs)}
        if back["boundary_edges_after"]:
            problems.append("%s: %d open edges after backing" % (k, back["boundary_edges_after"]))
        if back["non_manifold_after"]:
            problems.append("%s: %d non-manifold edges" % (k, back["non_manifold_after"]))
        if len(pairs):
            problems.append("%s: %d self-intersecting pairs" % (k, len(pairs)))
    mark("components built: %d" % len(comps))

    # ---- 6. body: reclaim, then cut at the rings -- iterated on fresh
    # Stage A copies, because a vertex-group decimate does not deliver
    # its nominal ratio (0.479 asked, 46,998 of 63,980 delivered)
    stage_a_mesh = body.data.copy()
    reclaim = {"applied": False, "rounds": []}
    cuts = {}
    r = ratio if 0 < ratio < 1.0 else 1.0
    for round_no in range(5):
        fresh = stage_a_mesh.copy()
        body.data = fresh
        body.data.calc_loop_triangles()
        if r < 1.0:
            bm = _bm(body)
            bm.normal_update()
            weight = np.ones(len(bm.verts))
            for v in bm.verts:
                k = 0.0
                for e in v.link_edges:
                    if len(e.link_faces) == 2:
                        k = max(k, e.calc_face_angle(0.0))
                weight[v.index] = float(np.clip(1.0 - k / 0.8, 0.0, 1.0))
                for ring, (c, n) in planes.items():
                    if abs(float((np.array(v.co) - c) @ n)) < INTERFACE_PROTECT_M and \
                            float(np.linalg.norm(np.array(v.co) - c)) < CUT_RADIUS[ring] + 0.03:
                        weight[v.index] = 0.0
            bm.free()
            if body.vertex_groups.get("af_reclaim") is None:
                body.vertex_groups.new(name="af_reclaim")
            g = body.vertex_groups["af_reclaim"]
            for i, w in enumerate(weight):
                g.add([i], float(w), "REPLACE")
            bpy.ops.object.select_all(action="DESELECT")
            bpy.context.view_layer.objects.active = body; body.select_set(True)
            d = body.modifiers.new("af_dec", "DECIMATE"); d.decimate_type = "COLLAPSE"
            d.ratio = float(r); d.vertex_group = "af_reclaim"; d.vertex_group_factor = 2.0
            d.use_collapse_triangulate = True
            bpy.ops.object.modifier_apply(modifier=d.name)
            body.data.calc_loop_triangles()
        after_decimate = len(body.data.loop_triangles)
        cuts = {}
        for ring, part in (("neck", "head"), ("wrist-left", "hand-left"), ("wrist-right", "hand-right")):
            c, n = planes[ring]
            cuts[ring] = sever(body, c, n, CUT_RADIUS[ring], keep_negative=True, what="body at " + ring)
        remainder = len(body.data.loop_triangles)
        reclaim["rounds"].append({"ratio": round(r, 4), "after_decimate": after_decimate,
                                  "after_cuts": remainder, "target": body_target})
        if r >= 1.0 or abs(remainder - body_target) <= 0.03 * body_target or remainder < body_target:
            break
        r = max(0.05, r * body_target / float(max(remainder, 1)))
    reclaim.update({"applied": r < 1.0, "ratio": round(r, 4), "triangles_after_cuts": len(body.data.loop_triangles),
                    "curvature_knee_rad": 0.8})
    bpy.data.meshes.remove(stage_a_mesh)
    for ring in cuts:
        if cuts[ring]["loops_at_cut"] != 1:
            problems.append("body at %s: %d loops at the cut" % (ring, cuts[ring]["loops_at_cut"]))
    mark("reclaim: %s" % json.dumps(reclaim["rounds"][-1]))
    mark("body cut at three rings")

    # ---- 8. bridge head and hands to the body across the named rings ---------
    bm = _bm(body)
    layer = bm.faces.layers.int.new("af_owner")
    for f in bm.faces:
        f[layer] = 0
    owner_index = {"body": 0, "head": 1, "hand-left": 2, "hand-right": 3}
    bridge_report = {}
    for ring, pname in (("neck", "head"), ("wrist-left", "hand-left"), ("wrist-right", "hand-right")):
        c, n = planes[ring]
        cv = Vector(c)
        part = parts[pname]
        # body loop at this ring, BEFORE the part is merged in
        body_loops = [l for l in boundary_loops(bm) if (loop_centroid(l) - cv).length <= CUT_RADIUS[ring]]
        if len(body_loops) != 1:
            problems.append("bridge %s: body has %d loops at the ring" % (ring, len(body_loops)))
            continue
        # merge the part
        pm = _bm(part)
        vmap = {}
        for v in pm.verts:
            vmap[v.index] = bm.verts.new(v.co)
        new_faces = []
        for f in pm.faces:
            try:
                nf = bm.faces.new([vmap[v.index] for v in f.verts])
                nf[layer] = owner_index[pname]
                new_faces.append(nf)
            except ValueError:
                pass
        pm.free()
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
        body_loops = [l for l in boundary_loops(bm) if (loop_centroid(l) - cv).length <= CUT_RADIUS[ring]]
        if len(body_loops) != 2:
            problems.append("bridge %s: expected 2 loops at the ring, found %d" % (ring, len(body_loops)))
            continue
        a, b = body_loops
        pa = np.array([tuple(v.co) for e in a for v in e.verts])
        pb = np.array([tuple(v.co) for e in b for v in e.verts])
        gap_ab = float(np.sqrt(((pa[:, None, :] - pb[None, :, :]) ** 2).sum(-1)).min(axis=1).max())
        gap_ba = float(np.sqrt(((pb[:, None, :] - pa[None, :, :]) ** 2).sum(-1)).min(axis=1).max())
        try:
            res = bmesh.ops.bridge_loops(bm, edges=list(a) + list(b))
            faces = res.get("faces", [])
            for f in faces:
                f[layer] = owner_index[pname]
            ngons = [f for f in faces if len(f.verts) > 3]
            if ngons:
                bmesh.ops.triangulate(bm, faces=ngons)
            bridge_report[ring] = {"loop_edges": [len(a), len(b)], "bridge_faces": len(faces),
                                   "gap_between_loop_centroids_mm": round((loop_centroid(a) - loop_centroid(b)).length * 1000, 3),
                                   "loop_to_loop_max_mm": round(max(gap_ab, gap_ba) * 1000, 3)}
        except Exception as problem:
            problems.append("bridge %s failed: %s" % (ring, str(problem)[:120]))
        bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
        bpy.data.objects.remove(part, do_unlink=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _write(bm, body)
    body.name = "af_lord_z_body"
    mark("bridged")

    # ---- 8b. substrate inset under every component, on the ASSEMBLED body
    # (after bridging, so a cuff that straddles the wrist ring sinks the
    # ring and the bridge like any other vertex)
    inset_reports = {}
    for k, comp in comps.items():
        inset_reports[k] = inset_substrate(body, comp)
    mark("substrate inset")

    # ---- 9. functional objects ------------------------------------------------
    working, frames = functional_objects_master_frame(job["candidate"]["path"], offset)
    head_lo = np.array(contract["interfaces"]["eye-recess"]["head_bounds_min_m"])
    head_hi = np.array(contract["interfaces"]["eye-recess"]["head_bounds_max_m"])
    functional_checks = {}
    for name, o in working.items():
        centre = np.array(frames[name]["centre_master_frame"])
        inside = bool(np.all(centre >= head_lo - 0.01) and np.all(centre <= head_hi + 0.01))
        functional_checks[name] = {"triangles": len(o.data.loop_triangles), "centre_m": frames[name]["centre_master_frame"],
                                   "inside_head_bounds": inside, "parent": frames[name]["parent"]}
        if not inside:
            problems.append("functional object %s sits outside the head bounds at %s" % (name, centre.round(3).tolist()))
    if len(working) != 5:
        problems.append("%d functional objects found, 5 expected" % len(working))
    functional = sum(len(o.data.loop_triangles) for o in working.values())
    mark("functional objects placed")

    # ---- 10. final gates --------------------------------------------------------
    bpy.context.view_layer.update()
    body_checks = mesh_checks(body)
    body_pairs, body_pair_centres = overlap_pairs(body)
    comp_vs_body, comp_vs_comp, coverage = {}, {}, {}
    body_tree = _tree(body)
    comp_trees = {k: _tree(c) for k, c in comps.items()}
    for k, t in comp_trees.items():
        comp_vs_body[k] = len(t.overlap(body_tree))
        coverage[k] = coverage_under(body, comps[k])
        for k2, t2 in comp_trees.items():
            if k2 > k:
                comp_vs_comp[k + "|" + k2] = len(t.overlap(t2))
    body_triangles = len(body.data.loop_triangles)
    comp_triangles = sum(len(c.data.loop_triangles) for c in comps.values())
    whole = body_triangles + comp_triangles + functional
    added = len(body_pairs) - len(src_pairs)
    if added > 0:
        problems.append("%d self-intersections added beyond the master's %d" % (added, len(src_pairs)))
    if body_checks["open_borders"]["boundary_edges"]:
        problems.append("open seam: %d boundary edges on the body" % body_checks["open_borders"]["boundary_edges"])
    if body_checks["non_manifold"]["edges"]:
        problems.append("%d non-manifold edges on the body" % body_checks["non_manifold"]["edges"])
    if body_checks["disconnected_shards"]["components"] != 1:
        problems.append("body is %d components" % body_checks["disconnected_shards"]["components"])
    for k, n in comp_vs_body.items():
        if n:
            problems.append("%s intersects the body in %d face pairs" % (k, n))
    for k, n in comp_vs_comp.items():
        if n:
            problems.append("%s intersect in %d face pairs" % (k, n))
    for k, cv in coverage.items():
        if cv["faces_coincident"]:
            problems.append("%s: %d body faces coincide with it (duplicate surface)" % (k, cv["faces_coincident"]))
    if whole > CEILING:
        problems.append("%d triangles is over %d" % (whole, CEILING))
    mark("gates evaluated")

    # ---- 11. boards --------------------------------------------------------------
    display = hr.assembled_copy("af_feature_display", [body] + list(comps.values()) + list(working.values()))
    cameras = fast_preview.frame_cameras(display, segments, np.zeros(3))
    cameras = {k: v for k, v in cameras.items() if k in BOARD_VIEWS}
    for treatment in ("textured", "clay", "wireframe"):
        engine_treatment = "textured" if treatment == "textured" else "clay"
        render_common.configure_scene(treatment=engine_treatment, resolution=render_common.BOARD_RESOLUTION)
        extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
        for name in cameras:
            subjects = (("candidate", display, "candidate"), ("meshy-target", master, "target"))
            if treatment == "textured":
                subjects = (("meshy-target", master, "target"),)
            for subject, obj, tag in subjects:
                image = out_dir / f"{tag}-{name}-{treatment}-{operation}.png"
                if image.exists():
                    raise common.JobError(f"{image} already exists")
                boards[f"{tag}|{name}|{treatment}"] = {
                    "path": str(image), "subject": subject, "treatment": treatment,
                    "block": render_common.render_to(image, cameras[name], treatment=engine_treatment,
                                                     allow_list=[obj.name], subject=subject,
                                                     tile="whole-character", subject_of={obj.name: subject})}
        for obj, mod in extra:
            obj.modifiers.remove(mod)
    bpy.data.objects.remove(display, do_unlink=True)
    mark("boards rendered")

    # ---- 12. save ---------------------------------------------------------------------
    for o in list(bpy.data.objects):
        if o.name.endswith("_try") or o.name.startswith("af_part_") or o.name.startswith("af_mask_cam"):
            bpy.data.objects.remove(o, do_unlink=True)
    blend = Path(job["staging"]) / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(
        blend, "lord_z hybrid_feature assemble",
        extra={"operation_id": operation, "verdict": "REFUSED" if problems else "BUILT"})
    blend_sha, blend_bytes = common.sha256_file(blend)

    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "feature-assemble", "route": "HYBRID_FEATURE_LAYER",
        "stage": "F1 -- feature-layer whole-character assembly, attempt 1 of 1",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha, "gate": "GATE-LB-VR1-VISUAL",
                                 "triangles": master_triangles},
        "rig_authority": {"path": str(job["candidate"]["path"]), "sha256": job["candidate"]["sha256"]},
        "interfaces": {k: {"centroid_m": rings[k]["loop"]["centroid_m"], "normal": rings[k]["loop"]["normal"],
                           "digest": rings[k]["loop"]["digest"], "orientation": orientation[k]} for k in rings},
        "stage_a": stage_a,
        "identity_parts": part_reports,
        "ledger": ledger,
        "masks": mask_report,
        "mask_method": {"substrate": "voxel %.3f m + %d smooth iterations of the master; relief = signed "
                                     "distance of each master vertex along the substrate normal; no colour read"
                        % (SUBSTRATE_VOXEL_M, SUBSTRATE_SMOOTH_ITERATIONS),
                        "not_extracted": "vest-border piping: the vest panels themselves read as relief "
                                         "(they hang off the body), so the piping cannot be bounded "
                                         "without a garment separation this attempt does not have"},
        "components": comp_reports,
        "reclaim": reclaim, "cuts": cuts, "inset": inset_reports, "bridges": bridge_report,
        "functional_objects": functional_checks,
        "triangles": {"body": body_triangles, "components": comp_triangles, "functional": functional,
                      "whole": whole, "ceiling": CEILING},
        "self_intersections": {"master": len(src_pairs), "body": len(body_pairs), "ADDED": added,
                               "body_pair_centres": [list(np.round(body_pair_centres[a], 4)) for a, _b in body_pairs[:40]]},
        "component_vs_body_overlaps": comp_vs_body, "component_vs_component_overlaps": comp_vs_comp,
        "coverage_under_components": coverage,
        "body_checks": body_checks,
        "boards": boards,
        "candidate_textured_boards": "NOT AT THIS STAGE for the body/head/hands (no UVs until the bake); "
                                     "the components carry the master's UVs and material",
        "candidate_blend": {"path": str(blend), "sha256": blend_sha, "bytes": blend_bytes,
                            "stage_report": str(report_path)},
        "timeline": timeline,
        "problems": problems,
        "verdict": "REFUSED" if problems else "FEATURE_LAYER_BUILT",
        "approves": "NOTHING. Gary judges the visible form from the boards.",
        "seconds": round(time.time() - started, 3),
        "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


MASK_BOARD_VIEWS = {
    "front": ((0.0, -1.0, 0.0), None), "back": ((0.0, 1.0, 0.0), None), "three-quarter": ((0.71, -0.71, 0.0), None),
    "chest": ((0.0, -1.0, 0.0), ((0.0, -0.12, 0.40), 0.40)), "collar-side": ((1.0, 0.0, 0.0), ((0.0, -0.10, 0.47), 0.36)),
    "waist": ((0.0, -1.0, 0.0), ((0.0, -0.15, 0.09), 0.34)),
    "arm-left": ((0.0, -1.0, 0.0), ((0.47, -0.12, 0.12), 0.34)), "arm-right": ((0.0, -1.0, 0.0), ((-0.47, -0.12, 0.12), 0.34)),
    "boots": ((0.0, -1.0, 0.0), ((0.0, -0.08, -0.79), 0.44)),
}
MASK_PALETTE = {
    "medallion": (1.0, 0.85, 0.1), "collar-choker": (0.95, 0.25, 0.95), "collar-plate": (0.75, 0.35, 1.0),
    "vest-piping-left": (0.95, 0.2, 0.2), "vest-piping-right": (0.95, 0.2, 0.2),
    "cuff-rim-proximal-left": (0.2, 0.95, 0.95), "cuff-rim-proximal-right": (0.2, 0.95, 0.95),
    "cuff-rim-middle-left": (0.2, 0.6, 1.0), "cuff-rim-middle-right": (0.2, 0.6, 1.0),
    "cuff-rim-distal-left": (0.1, 0.95, 0.6), "cuff-rim-distal-right": (0.1, 0.95, 0.6),
    "boot-ring-upper-left": (1.0, 0.55, 0.1), "boot-ring-upper-right": (1.0, 0.55, 0.1),
    "boot-ring-anklets-left": (0.2, 0.9, 0.3), "boot-ring-anklets-right": (0.2, 0.9, 0.3),
    "belt-buckle": (1.0, 0.4, 0.7),
    "upper-arm-band-left": (0.55, 0.95, 0.25), "upper-arm-band-right": (0.55, 0.95, 0.25),
    "chain-and-pendant": (1.0, 0.65, 0.2),
}


def render_mask_boards(master, masks, out_dir, operation, views=MASK_BOARD_VIEWS):
    """Bright overlay of every mask on the TARGET plus the matched
    textured target under BRIGHT_VIVID_REVIEW, same cameras."""
    import bpy

    overlay = master.copy(); overlay.data = master.data.copy(); overlay.name = "af_mask_overlay"
    bpy.context.scene.collection.objects.link(overlay)
    attr = overlay.data.color_attributes.new("af_mask", "FLOAT_COLOR", "CORNER")
    cols = np.empty((len(overlay.data.loops), 4)); cols[:] = (0.80, 0.80, 0.82, 1.0)
    loop_start = np.empty(len(overlay.data.polygons), dtype=np.int64)
    overlay.data.polygons.foreach_get("loop_start", loop_start)
    for k, faces in masks.items():
        if not len(faces):
            continue
        c = MASK_PALETTE.get(k, (1.0, 1.0, 1.0))
        rows = loop_start[faces]
        for off in range(3):
            cols[rows + off] = (c[0], c[1], c[2], 1.0)
    attr.data.foreach_set("color", cols.ravel())
    overlay.data.color_attributes.active_color = attr
    lo = np.array(master.bound_box).min(axis=0); hi = np.array(master.bound_box).max(axis=0)
    centre = (lo + hi) / 2; span = float((hi - lo).max())
    boards = {}
    cameras = {}
    for vname, (direction, focus) in views.items():
        target_pt, size = (focus if focus else (tuple(centre), span * 1.05))
        cameras[vname] = _place_camera(vname, target_pt, direction, size, focal=(50.0 if focus is None else 85.0))
    render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
    shading = bpy.context.scene.display.shading
    shading.color_type = "VERTEX"
    shading.single_color = (0.80, 0.80, 0.82)
    for vname, cam in cameras.items():
        image = out_dir / f"mask-{vname}-{operation}.png"
        boards[f"mask|{vname}"] = {"path": str(image), "subject": "meshy-target", "treatment": "mask-overlay",
                                   "block": render_common.render_to(image, cam, treatment="clay", allow_list=[overlay.name],
                                                                    subject="meshy-target", tile="whole-character",
                                                                    subject_of={overlay.name: "meshy-target"})}
    shading.color_type = "SINGLE"
    bpy.data.objects.remove(overlay, do_unlink=True)
    render_common.configure_scene(treatment="textured", resolution=render_common.BOARD_RESOLUTION)
    for vname, cam in cameras.items():
        image = out_dir / f"target-{vname}-textured-{operation}.png"
        boards[f"target|{vname}|textured"] = {"path": str(image), "subject": "meshy-target", "treatment": "textured",
                                              "block": render_common.render_to(image, cam, treatment="textured",
                                                                               allow_list=[master.name], subject="meshy-target",
                                                                               tile="whole-character", subject_of={master.name: "meshy-target"})}
    return boards


DENSITY_VIEWS = {
    "front": ((0.0, -1.0, 0.0), None), "back": ((0.0, 1.0, 0.0), None),
    "three-quarter": ((0.71, -0.71, 0.0), None),
    "torso": ((0.0, -1.0, 0.0), ((0.0, -0.12, 0.25), 0.62)),
    "trousers": ((0.45, -0.89, 0.0), ((0.0, -0.10, -0.35), 0.62)),
    "arm-left": ((0.0, -1.0, 0.0), ((0.40, -0.10, 0.18), 0.50)),
    "arm-right": ((0.0, -1.0, 0.0), ((-0.40, -0.10, 0.18), 0.50)),
}


def reclaim_body(body, planes, ratio, weighted):
    """One decimation of `body` in place. weighted=True is candidate A
    (curvature knee 0.8 rad, factor 2.0, interfaces protected); False is
    candidate B (uniform quadric collapse, interfaces protected only)."""
    import bpy

    bm = _bm(body)
    bm.normal_update()
    weight = np.ones(len(bm.verts))
    for v in bm.verts:
        if weighted:
            k = 0.0
            for e in v.link_edges:
                if len(e.link_faces) == 2:
                    k = max(k, e.calc_face_angle(0.0))
            weight[v.index] = float(np.clip(1.0 - k / 0.8, 0.0, 1.0))
        for ring, (c, n) in planes.items():
            if abs(float((np.array(v.co) - c) @ n)) < INTERFACE_PROTECT_M and \
                    float(np.linalg.norm(np.array(v.co) - c)) < CUT_RADIUS[ring] + 0.03:
                weight[v.index] = 0.0
    bm.free()
    if body.vertex_groups.get("af_reclaim") is None:
        body.vertex_groups.new(name="af_reclaim")
    g = body.vertex_groups["af_reclaim"]
    for i, w in enumerate(weight):
        g.add([i], float(w), "REPLACE")
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = body; body.select_set(True)
    d = body.modifiers.new("af_dec", "DECIMATE"); d.decimate_type = "COLLAPSE"
    d.ratio = float(ratio); d.vertex_group = "af_reclaim"; d.vertex_group_factor = 2.0 if weighted else 1.0
    d.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=d.name)
    body.data.calc_loop_triangles()
    return int((weight == 0).sum())


def body_to_count(stage_a_mesh, planes, target, weighted, name):
    """Iterate the reclaim ratio on fresh Stage A copies until the body
    after the three ring cuts is within 1% of `target`."""
    import bpy

    body = bpy.data.objects.new(name, stage_a_mesh.copy())
    bpy.context.scene.collection.objects.link(body)
    r = target / float(len(stage_a_mesh.loop_triangles))
    rounds = []
    for _ in range(6):
        body.data = stage_a_mesh.copy()
        body.data.calc_loop_triangles()
        protected = reclaim_body(body, planes, r, weighted)
        after_dec = len(body.data.loop_triangles)
        for ring in ("neck", "wrist-left", "wrist-right"):
            c, n = planes[ring]
            sever(body, c, n, CUT_RADIUS[ring], keep_negative=True, what=name + " at " + ring)
        got = len(body.data.loop_triangles)
        rounds.append({"ratio": round(r, 4), "after_decimate": after_dec, "after_cuts": got, "protected": protected})
        if abs(got - target) <= 0.01 * target:
            break
        r = max(0.05, r * target / float(max(got, 1)))
    return body, rounds


def _silhouette_xor(path_a, path_b, out_path):
    """Red where exactly one silhouette covers the pixel. Returns counts."""
    import bpy

    ia = bpy.data.images.load(str(path_a)); ib = bpy.data.images.load(str(path_b))
    w, h = ia.size
    pa = np.array(ia.pixels[:]).reshape(h, w, 4); pb = np.array(ib.pixels[:]).reshape(h, w, 4)
    ma = pa[:, :, :3].mean(axis=2) > 0.5; mb = pb[:, :, :3].mean(axis=2) > 0.5
    xor = ma ^ mb
    out = np.zeros((h, w, 4)); out[:, :, 3] = 1.0
    out[ma & mb, :3] = (0.35, 0.35, 0.38)
    out[ma & ~mb, :3] = (1.0, 0.2, 0.2)    # only A
    out[~ma & mb, :3] = (0.2, 0.6, 1.0)    # only B
    img = bpy.data.images.new("af_xor", w, h, alpha=True)
    img.pixels = out.ravel().tolist()
    img.filepath_raw = str(out_path); img.file_format = "PNG"; img.save()
    bpy.data.images.remove(ia); bpy.data.images.remove(ib); bpy.data.images.remove(img)
    return {"pixels_only_A": int((ma & ~mb).sum()), "pixels_only_B": int((~ma & mb).sum()),
            "pixels_both": int((ma & mb).sum()), "xor_share_of_union": round(float(xor.sum()) / float(max((ma | mb).sum(), 1)), 5)}


def run_body_density_compare(job: dict) -> dict:
    """`body-density-compare`: READ-ONLY. Two reclaims of the same Stage A
    body to the same count, no head/hands/features, matched clay,
    wireframe and silhouette boards. Writes boards and a receipt; no
    candidate is saved and nothing is chosen here (Gary rules visually)."""
    import bpy
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z hybrid_feature density-compare")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-density"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = int(job.get("body_target") or 27138)
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    if glb is None:
        raise common.JobError("no approved master in the snapshots")
    glb_sha, _ = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    rings = {"neck": contract["interfaces"]["neck"], "wrist-left": contract["interfaces"]["wrist-left"],
             "wrist-right": contract["interfaces"]["wrist-right"]}
    planes = {k: plane_of(v) for k, v in rings.items()}
    master, master_triangles = fast_preview.import_master(glb.path)
    rig = fast_preview.candidate_armature(job["candidate"]["path"])
    segments = [(n, r, h - offset, t - offset) for n, r, h, t in t4_donor.bone_segments(rig)]
    bone_head = {n: h for n, _r, h, _t in segments}
    for ring, bone in (("neck", "Head"), ("wrist-left", "LeftHand"), ("wrist-right", "RightHand")):
        c, n = planes[ring]
        if float((bone_head[bone] - c) @ n) < 0:
            planes[ring] = (c, -n)

    # Stage A reproduction (the one source for both candidates)
    base = master.copy(); base.data = master.data.copy(); base.name = "af_stage_a"
    bpy.context.scene.collection.objects.link(base)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = base; base.select_set(True)
    rm = base.modifiers.new("af_remesh", "REMESH"); rm.mode = "VOXEL"
    rm.voxel_size = STAGE_A_VOXEL_M; rm.adaptivity = STAGE_A_ADAPTIVITY
    if hasattr(rm, "use_smooth_shade"):
        rm.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=rm.name)
    base.data.calc_loop_triangles()
    hr.remove_debris(base)
    base.data.calc_loop_triangles()
    stage_a_triangles = len(base.data.loop_triangles)
    if stage_a_triangles != STAGE_A_TRIANGLES:
        raise common.JobError("Stage A did not reproduce: %d" % stage_a_triangles)
    stage_a_mesh = base.data.copy()
    # the un-reclaimed body remainder, for reference boards
    ref = bpy.data.objects.new("af_body_stage_a_cut", stage_a_mesh.copy())
    bpy.context.scene.collection.objects.link(ref)
    for ring in ("neck", "wrist-left", "wrist-right"):
        c, n = planes[ring]
        sever(ref, c, n, CUT_RADIUS[ring], keep_negative=True, what="reference at " + ring)
    remainder = len(ref.data.loop_triangles)

    cand_a, rounds_a = body_to_count(stage_a_mesh, planes, target, True, "af_body_A_weighted")
    cand_b, rounds_b = body_to_count(stage_a_mesh, planes, target, False, "af_body_B_uniform")
    bpy.data.objects.remove(base, do_unlink=True)

    # deviation from the master, sampled at every candidate vertex
    mtree = _tree(master)

    def deviation(obj):
        ds = []
        for v in obj.data.vertices:
            loc, nor, _i, d = mtree.find_nearest(v.co, 0.05)
            if loc is not None:
                ds.append(d)
        ds = np.array(ds) * 1000.0
        return {"vertices": int(len(ds)), "mean_mm": round(float(ds.mean()), 4), "p95_mm": round(float(np.percentile(ds, 95)), 4),
                "max_mm": round(float(ds.max()), 4)}
    dev = {"stage_a_cut": deviation(ref), "A_weighted": deviation(cand_a), "B_uniform": deviation(cand_b)}

    # boards: same cameras for all three subjects
    lo = np.array(ref.bound_box).min(axis=0); hi = np.array(ref.bound_box).max(axis=0)
    centre = (lo + hi) / 2; span = float((hi - lo).max())
    cameras = {}
    for vname, (direction, focus) in DENSITY_VIEWS.items():
        target_pt, size = (focus if focus else (tuple(centre), span * 1.05))
        cameras[vname] = _place_camera("density-" + vname, target_pt, direction, size, focal=(50.0 if focus is None else 85.0))
    subjects = (("stage-a-cut", ref), ("A-weighted", cand_a), ("B-uniform", cand_b))
    boards = {}
    for treatment in ("clay", "wireframe"):
        render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
        extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
        for vname, cam in cameras.items():
            for tag, obj in subjects:
                image = out_dir / f"{tag}-{vname}-{treatment}-{operation}.png"
                boards[f"{tag}|{vname}|{treatment}"] = {
                    "path": str(image), "subject": "candidate", "treatment": treatment,
                    "block": render_common.render_to(image, cam, treatment="clay", allow_list=[obj.name],
                                                     subject="candidate", tile="body", subject_of={obj.name: "candidate"})}
        for obj, mod in extra:
            obj.modifiers.remove(mod)
    # silhouettes: flat white on black, then XOR
    render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
    shading = bpy.context.scene.display.shading
    shading.light = "FLAT"; shading.single_color = (1.0, 1.0, 1.0); shading.show_cavity = False; shading.show_shadows = False
    bpy.context.scene.world.color = (0.0, 0.0, 0.0)
    silhouette = {}
    for vname, cam in cameras.items():
        paths = {}
        for tag, obj in subjects:
            image = out_dir / f"{tag}-{vname}-silhouette-{operation}.png"
            render_common.render_to(image, cam, treatment="clay", allow_list=[obj.name], subject="candidate",
                                    tile="body", subject_of={obj.name: "candidate"})
            paths[tag] = image
        silhouette[vname] = {
            "A_vs_B": _silhouette_xor(paths["A-weighted"], paths["B-uniform"], out_dir / f"xor-A-vs-B-{vname}-{operation}.png"),
            "A_vs_stageA": _silhouette_xor(paths["A-weighted"], paths["stage-a-cut"], out_dir / f"xor-A-vs-stageA-{vname}-{operation}.png"),
            "B_vs_stageA": _silhouette_xor(paths["B-uniform"], paths["stage-a-cut"], out_dir / f"xor-B-vs-stageA-{vname}-{operation}.png")}
        for tag in paths:
            boards[f"{tag}|{vname}|silhouette"] = {"path": str(paths[tag])}
        for k in ("A-vs-B", "A-vs-stageA", "B-vs-stageA"):
            boards[f"xor-{k}|{vname}"] = {"path": str(out_dir / f"xor-{k}-{vname}-{operation}.png")}

    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "body-density-compare", "route": "HYBRID_FEATURE_LAYER",
        "stage": "READ-ONLY body-density comparison (mask ruling 2026-09-20)",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha, "triangles": master_triangles},
        "rig_authority": {"path": str(job["candidate"]["path"]), "sha256": job["candidate"]["sha256"]},
        "source": {"stage_a_triangles": stage_a_triangles, "body_remainder_after_ring_cuts": remainder},
        "target_body_triangles": target,
        "candidate_A_weighted": {"method": "collapse, vertex-group weight = clip(1 - max dihedral/0.8 rad), factor 2.0, interfaces protected",
                                 "rounds": rounds_a, "triangles": len(cand_a.data.loop_triangles)},
        "candidate_B_uniform": {"method": "collapse, uniform quadric, interfaces protected only",
                                "rounds": rounds_b, "triangles": len(cand_b.data.loop_triangles)},
        "deviation_from_master_mm": dev,
        "silhouette": silhouette,
        "boards": boards,
        "chooses": "NOTHING. Gary rules visually; the scalar figures are context, not the verdict.",
        "seconds": round(time.time() - started, 3), "wrote_blend": False, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


# ---------------------------------------------------------------------
# feature-prepare: steps 1-5 of the body-density ruling (2026-09-20)
# ---------------------------------------------------------------------
BODY_TARGET = 27138            # arithmetic target; B delivered 27,160 and Gary selected that
INTERFACE_NEIGHBOURHOOD_M = 0.020
INTERFACE_PROJECT_LIMIT_M = 0.006
#: LOCAL_BODY_CLEANUP patches: the inherited Stage A defects Gary named,
#: visible on the un-reclaimed body too (sash/waist, trouser/thigh
#: folds). Authored boxes in the master frame; nothing outside moves.
CLEANUP_PATCHES = {
    "sash-waist": {"box": [[-0.10, -0.33, -0.50], [0.10, -0.12, 0.03]]},
    "trouser-thigh-folds-left": {"box": [[0.02, -0.33, -0.52], [0.27, 0.09, -0.05]], "exclude": "sash-waist"},
    "trouser-thigh-folds-right": {"box": [[-0.27, -0.33, -0.52], [-0.02, 0.09, -0.05]], "exclude": "sash-waist"},
}
CLEANUP_VIEWS = {
    "sash-waist": ((0.0, -1.0, 0.0), ((0.0, -0.20, -0.22), 0.44)),
    "trouser-thigh-folds-left": ((0.55, -0.83, 0.0), ((0.14, -0.15, -0.30), 0.44)),
    "trouser-thigh-folds-right": ((-0.55, -0.83, 0.0), ((-0.14, -0.15, -0.30), 0.44)),
}
PROJECTION_VARIANTS = ("project-1.5x", "project-1.0x", "project-0.7x", "smooth-only")


def _weight_group(obj, name, weights):
    if obj.vertex_groups.get(name) is None:
        obj.vertex_groups.new(name=name)
    g = obj.vertex_groups[name]
    for i, w in enumerate(weights):
        g.add([i], float(w), "REPLACE")
    return name


def _apply_relax_project(obj, master, group, smooth_factor, smooth_iterations, project_limit, smooth_only=False):
    import bpy

    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    if smooth_iterations:
        sm = obj.modifiers.new("af_relax", "SMOOTH")
        sm.factor = float(smooth_factor); sm.iterations = int(smooth_iterations); sm.vertex_group = group
        bpy.ops.object.modifier_apply(modifier=sm.name)
    if not smooth_only:
        wrap = obj.modifiers.new("af_wrap", "SHRINKWRAP")
        wrap.target = master; wrap.wrap_method = "PROJECT"
        wrap.use_negative_direction = True; wrap.use_positive_direction = True
        wrap.project_limit = float(project_limit); wrap.cull_face = "OFF"; wrap.vertex_group = group
        bpy.ops.object.modifier_apply(modifier=wrap.name)
    obj.data.calc_loop_triangles()


def reproject_interfaces(body, master, planes):
    """Step 3: within INTERFACE_NEIGHBOURHOOD_M of each ring plane (and
    the ring's radius), project the body onto the master along its
    normals, limited; weight feathers to 0 at the neighbourhood edge so
    nothing outside moves. Returns displacement evidence."""
    me = body.data
    n = len(me.vertices)
    co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    weight = np.zeros(n)
    for ring, (c, nrm) in planes.items():
        d = np.abs((co - c) @ nrm)
        near = (d < INTERFACE_NEIGHBOURHOOD_M) & (np.linalg.norm(co - c, axis=1) < CUT_RADIUS[ring] + 0.03)
        w = np.clip(1.0 - (d - 0.012) / (INTERFACE_NEIGHBOURHOOD_M - 0.012), 0.0, 1.0)
        weight = np.maximum(weight, np.where(near, w, 0.0))
    before = co.copy()
    group = _weight_group(body, "af_interface", weight)
    _apply_relax_project(body, master, group, 0.0, 0, INTERFACE_PROJECT_LIMIT_M)
    flat = np.empty(n * 3); me.vertices.foreach_get("co", flat); after = flat.reshape(-1, 3)
    moved = np.linalg.norm(after - before, axis=1)
    outside = moved[weight == 0]
    return {"neighbourhood_m": INTERFACE_NEIGHBOURHOOD_M, "project_limit_m": INTERFACE_PROJECT_LIMIT_M,
            "vertices_in_neighbourhoods": int((weight > 0).sum()), "moved_vertices": int((moved > 1e-7).sum()),
            "max_move_mm": round(float(moved.max()) * 1000, 3),
            "max_move_outside_neighbourhoods_mm": round(float(outside.max()) * 1000, 6) if len(outside) else 0.0}


def local_body_cleanup(body, master, planes, masks_faces_by_name, cen_master):
    """Step 2: constrained relax + limited reprojection inside the named
    patches only. Protected: the patch border ring (weight 0), the
    interface neighbourhoods, every feature-mask footprint. Refuses any
    new boundary, non-manifold edge or self-intersection, and any
    border movement."""
    import bmesh
    from mathutils.kdtree import KDTree

    me = body.data
    n = len(me.vertices)
    co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    # feature footprints on the body: any body vertex within 8 mm of a mask face centre
    protected = np.zeros(n, dtype=bool)
    if masks_faces_by_name:
        pts = np.concatenate([cen_master[f] for f in masks_faces_by_name.values() if len(f)])
        tree = KDTree(len(pts))
        for i, ptc in enumerate(pts):
            tree.insert(ptc, i)
        tree.balance()
        for i in range(n):
            if tree.find_range(co[i], 0.008):
                protected[i] = True
    for ring, (c, nrm) in planes.items():
        protected |= (np.abs((co - c) @ nrm) < INTERFACE_NEIGHBOURHOOD_M + 0.01) & \
                     (np.linalg.norm(co - c, axis=1) < CUT_RADIUS[ring] + 0.04)
    bm = _bm(body)
    before_pairs = len(overlap_pairs(body)[0])
    before_boundary = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    before_nonman = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    reports = {}
    for pname, spec in CLEANUP_PATCHES.items():
        lo, hi = np.array(spec["box"][0]), np.array(spec["box"][1])
        inside = np.all((co >= lo) & (co <= hi), axis=1)
        if spec.get("exclude"):
            elo, ehi = np.array(CLEANUP_PATCHES[spec["exclude"]]["box"][0]), np.array(CLEANUP_PATCHES[spec["exclude"]]["box"][1])
            inside &= ~np.all((co >= elo) & (co <= ehi), axis=1)
        inside &= ~protected
        # border ring: inside vertices with a neighbour outside -> weight 0; their inside neighbours 0.5
        weight = np.where(inside, 1.0, 0.0)
        border = np.zeros(n, dtype=bool)
        for e in bm.edges:
            a, b = e.verts[0].index, e.verts[1].index
            if inside[a] != inside[b]:
                border[a if inside[a] else b] = True
        weight[border] = 0.0
        feather = np.zeros(n, dtype=bool)
        for e in bm.edges:
            a, b = e.verts[0].index, e.verts[1].index
            if border[a] and inside[b] and not border[b]:
                feather[b] = True
            if border[b] and inside[a] and not border[a]:
                feather[a] = True
        weight[feather] = 0.5
        reports[pname] = {"vertices": int(inside.sum()), "border_vertices_pinned": int(border.sum()),
                          "feather_vertices": int(feather.sum())}
        group = _weight_group(body, "af_cleanup_" + pname, weight)
        snapshot = co.copy()
        _apply_relax_project(body, master, group, 0.5, 2, 0.004)
        flat = np.empty(n * 3); me.vertices.foreach_get("co", flat); co = flat.reshape(-1, 3)
        moved = np.linalg.norm(co - snapshot, axis=1)
        reports[pname].update({"moved_vertices": int((moved > 1e-7).sum()), "max_move_mm": round(float(moved.max()) * 1000, 3),
                               "border_max_move_mm": round(float(moved[border].max()) * 1000, 6) if border.any() else 0.0,
                               "outside_max_move_mm": round(float(moved[~inside].max()) * 1000, 6)})
    bm.free()
    bm = _bm(body)
    after_boundary = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    after_nonman = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    bm.free()
    after_pairs = len(overlap_pairs(body)[0])
    gates = {"boundary_edges": [before_boundary, after_boundary], "non_manifold_edges": [before_nonman, after_nonman],
             "self_intersecting_pairs": [before_pairs, after_pairs]}
    problems = []
    if after_boundary != before_boundary:
        problems.append("cleanup changed boundary edges %d -> %d" % (before_boundary, after_boundary))
    if after_nonman != before_nonman:
        problems.append("cleanup changed non-manifold edges %d -> %d" % (before_nonman, after_nonman))
    if after_pairs > before_pairs:
        problems.append("cleanup added self-intersections %d -> %d" % (before_pairs, after_pairs))
    for pname, r in reports.items():
        if r["border_max_move_mm"] > 1e-3 or r["outside_max_move_mm"] > 1e-3:
            problems.append("cleanup %s moved a protected vertex (border %.4f mm, outside %.4f mm)"
                            % (pname, r["border_max_move_mm"], r["outside_max_move_mm"]))
    return {"patches": reports, "gates": gates, "method": "SMOOTH 0.5 x2 + SHRINKWRAP PROJECT limit 4 mm, per patch, feathered"}, problems


def _point_segment_distances(points, segs_a, segs_b):
    """Min distance from each point to any segment (a_i, b_i)."""
    ab = segs_b - segs_a
    ab2 = np.maximum((ab * ab).sum(-1), 1e-18)
    out = np.empty(len(points))
    for i, p in enumerate(points):
        t = np.clip(((p - segs_a) * ab).sum(-1) / ab2, 0.0, 1.0)
        q = segs_a + ab * t[:, None]
        out[i] = np.sqrt(((q - p) ** 2).sum(-1)).min()
    return out


def loop_gap(loop_a, loop_b):
    """Bidirectional point-to-SEGMENT gap between two edge loops. A
    vertex-to-vertex figure overstated the wrist gap as 11 mm on a
    37-vertex loop (first F3a run); the segment figure was 6 mm."""
    sa = np.array([[tuple(e.verts[0].co), tuple(e.verts[1].co)] for e in loop_a])
    sb = np.array([[tuple(e.verts[0].co), tuple(e.verts[1].co)] for e in loop_b])
    pa = np.array([tuple(v.co) for e in loop_a for v in e.verts]); pb = np.array([tuple(v.co) for e in loop_b for v in e.verts])
    da = _point_segment_distances(pa, sb[:, 0], sb[:, 1]); db = _point_segment_distances(pb, sa[:, 0], sa[:, 1])
    ia = int(da.argmax()); ib = int(db.argmax())
    return {"loop_to_loop_max_mm": round(float(max(da.max(), db.max())) * 1000, 3),
            "a_to_b_max_mm": round(float(da.max()) * 1000, 3), "b_to_a_max_mm": round(float(db.max()) * 1000, 3),
            "worst_point_m": [round(float(x), 4) for x in (pa[ia] if da.max() >= db.max() else pb[ib])]}


def build_part_remesh(master, cen_m, c, n, ring, reach, target, aim):
    part, extraction = extract_part(master, cen_m, c - n * PART_SKIRT_M, n, CUT_RADIUS[ring] + PART_SKIRT_M,
                                    reach, "af_part_tmp")
    region, remesh = hr.remesh_to_budget(part, int(aim), hr.ADAPTIVITY_IDENTITY)
    import bpy
    bpy.data.objects.remove(part, do_unlink=True)
    return region, remesh, extraction


def projection_cap_comparison(master, cen_m, planes, pname, ring, reach, target, aim, baseline_pairs):
    """Step 4: the fixed variant set on ONE remesh of the part. Retains
    the least restrictive variant with zero added self-intersections,
    one ring loop and no non-manifold edge; records deviation from the
    master for each so the 'visibly matches' question has numbers beside
    the boards."""
    import bpy

    c, n = planes[ring]
    positive = True
    region, remesh, extraction = build_part_remesh(master, cen_m, c, n, ring, reach, target, aim)
    voxel = remesh["trials"][-1]["voxel_m"] if remesh["trials"] else 0.005
    mtree = _tree(master)
    results, objects = {}, {}
    for variant in PROJECTION_VARIANTS:
        copy = region.copy(); copy.data = region.data.copy(); copy.name = f"af_{pname}_{variant}"
        bpy.context.scene.collection.objects.link(copy)
        if variant == "smooth-only":
            _weight_group(copy, "af_free", np.ones(len(copy.data.vertices)))
            _apply_relax_project(copy, master, "af_free", hr.RELAX_SMOOTH_FACTOR, hr.RELAX_SMOOTH_REPEAT, 0.0, smooth_only=True)
            limit = None
        else:
            factor = {"project-1.5x": 1.5, "project-1.0x": 1.0, "project-0.7x": 0.7}[variant]
            limit = factor * voxel
            relax_and_project(copy, master, project_limit=limit)
        hr.remove_debris(copy)
        cut = sever(copy, c, n, CUT_RADIUS[ring], keep_negative=False, what=f"{pname} {variant} at {ring}")
        checks = part_checks(copy, baseline_pairs)
        ds = []
        for v in copy.data.vertices:
            loc, nor, _i, d = mtree.find_nearest(v.co, 0.05)
            if loc is not None:
                ds.append(d)
        ds = np.array(ds) * 1000.0
        passes = (checks["self_intersecting_pairs"] <= baseline_pairs and checks["components"] == 1
                  and checks["boundary_loops"] == 1 and checks["non_manifold_edges"] == 0)
        results[variant] = {"project_limit_m": None if limit is None else round(limit, 5), "checks": checks,
                            "deviation_mm": {"mean": round(float(ds.mean()), 4), "p95": round(float(np.percentile(ds, 95)), 4),
                                             "max": round(float(ds.max()), 4)},
                            "passes_gates": bool(passes)}
        objects[variant] = copy
    bpy.data.objects.remove(region, do_unlink=True)
    chosen = next((v for v in PROJECTION_VARIANTS if results[v]["passes_gates"]), None)
    return {"ring": ring, "aim": aim, "target": target, "voxel_m": round(voxel, 5), "extraction": extraction,
            "remesh": remesh, "variants": results, "chosen": chosen}, objects


def run_feature_prepare(job: dict) -> dict:
    """`feature-prepare`: steps 1-5 of the body-density ruling. Saves
    prepared.blend (B body, cleaned, reprojected, cut; chosen head and
    hands) for the assembly stage. No components, no assembly here."""
    import bpy
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z hybrid_feature prepare")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-f3-prepare"
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline = []

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    if glb is None:
        raise common.JobError("no approved master in the snapshots")
    glb_sha, _ = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    allocation = dict(contract["interfaces"]["triangle-targets"]["regions"])
    rings = {"neck": contract["interfaces"]["neck"], "wrist-left": contract["interfaces"]["wrist-left"],
             "wrist-right": contract["interfaces"]["wrist-right"]}
    planes = {k: plane_of(v) for k, v in rings.items()}
    master, master_triangles = fast_preview.import_master(glb.path)
    rig = fast_preview.candidate_armature(job["candidate"]["path"])
    segments = [(n, r, h - offset, t - offset) for n, r, h, t in t4_donor.bone_segments(rig)]
    bone_head = {n: h for n, _r, h, _t in segments}
    for ring, bone in (("neck", "Head"), ("wrist-left", "LeftHand"), ("wrist-right", "RightHand")):
        c, n = planes[ring]
        if float((bone_head[bone] - c) @ n) < 0:
            planes[ring] = (c, -n)
    co_m, idx_m, cen_m = face_centres(master)
    area = np.empty(len(master.data.polygons)); master.data.polygons.foreach_get("area", area)
    src_pairs, src_centres = overlap_pairs(master)
    src_pts = np.array([src_centres[a] for a, _b in src_pairs]) if src_pairs else np.zeros((0, 3))
    mark("master loaded; %d source self-intersections" % len(src_pairs))
    problems = []

    # masks first: their footprints are protected by the cleanup
    masks, mask_report, specs, overlaps, mask_problems = authored_masks(master, cen_m, idx_m, segments, area)
    problems += mask_problems
    mark("masks authored: %d" % len(masks))

    # ---- 1. B uniform body -------------------------------------------------
    base = master.copy(); base.data = master.data.copy(); base.name = "af_stage_a"
    bpy.context.scene.collection.objects.link(base)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = base; base.select_set(True)
    rm = base.modifiers.new("af_remesh", "REMESH"); rm.mode = "VOXEL"
    rm.voxel_size = STAGE_A_VOXEL_M; rm.adaptivity = STAGE_A_ADAPTIVITY
    if hasattr(rm, "use_smooth_shade"):
        rm.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=rm.name)
    base.data.calc_loop_triangles()
    hr.remove_debris(base)
    base.data.calc_loop_triangles()
    if len(base.data.loop_triangles) != STAGE_A_TRIANGLES:
        raise common.JobError("Stage A did not reproduce: %d" % len(base.data.loop_triangles))
    stage_a_mesh = base.data.copy()
    bpy.data.objects.remove(base, do_unlink=True)
    # the same iteration as the comparison, uniform, but with the 20 mm
    # reprojection applied BEFORE each cut so the cut loop lies on the master
    body = bpy.data.objects.new("af_body_B", stage_a_mesh.copy())
    bpy.context.scene.collection.objects.link(body)
    r = BODY_TARGET / float(STAGE_A_TRIANGLES)
    rounds = []
    reproj = None
    for _ in range(6):
        body.data = stage_a_mesh.copy(); body.data.calc_loop_triangles()
        protected = reclaim_body(body, planes, r, weighted=False)
        after_dec = len(body.data.loop_triangles)
        reproj = reproject_interfaces(body, master, planes)
        for ring in ("neck", "wrist-left", "wrist-right"):
            c, n = planes[ring]
            sever(body, c, n, CUT_RADIUS[ring], keep_negative=True, what="body at " + ring)
        got = len(body.data.loop_triangles)
        rounds.append({"ratio": round(r, 4), "after_decimate": after_dec, "after_cuts": got, "protected": protected})
        if abs(got - BODY_TARGET) <= 0.01 * BODY_TARGET:
            break
        r = max(0.05, r * BODY_TARGET / float(max(got, 1)))
    body_triangles = len(body.data.loop_triangles)
    bpy.data.meshes.remove(stage_a_mesh)
    mark("B body: %d after cuts" % body_triangles)

    # ---- 2. LOCAL_BODY_CLEANUP with before/after close-ups ----------------
    cams = {k: _place_camera("cleanup-" + k, v[1][0], v[0], v[1][1], focal=85.0) for k, v in CLEANUP_VIEWS.items()}
    boards = {}

    def shoot(tag, obj, cameras, treatments=("clay", "wireframe")):
        for treatment in treatments:
            render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
            extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
            for vname, cam in cameras.items():
                image = out_dir / f"{tag}-{vname}-{treatment}-{operation}.png"
                boards[f"{tag}|{vname}|{treatment}"] = {
                    "path": str(image), "subject": "candidate", "treatment": treatment,
                    "block": render_common.render_to(image, cam, treatment="clay", allow_list=[obj.name],
                                                     subject="candidate", tile="body", subject_of={obj.name: "candidate"})}
            for o, mod in extra:
                o.modifiers.remove(mod)
    shoot("cleanup-before", body, cams)
    cleanup, cleanup_problems = local_body_cleanup(body, master, planes, masks, cen_m)
    problems += cleanup_problems
    shoot("cleanup-after", body, cams)
    mark("cleanup done")

    # ---- 4. head / hands projection-cap comparison ------------------------------
    parts_report, chosen_parts = {}, {}
    part_defs = {"head": ("neck", None, allocation["head-face-ears"] - 1800, 26793),
                 "hand-left": ("wrist-left", 0.30, allocation["hands-digits"] // 2, 5500),
                 "hand-right": ("wrist-right", 0.30, allocation["hands-digits"] // 2, 5500)}
    part_cams = {}
    for pname, (ring, reach, target, aim) in part_defs.items():
        c, n = planes[ring]
        baseline = int(sum(1 for p in src_pts if float((p - c) @ n) > 0 and (reach is None or float(np.linalg.norm(p - c)) <= reach)))
        report, objects = projection_cap_comparison(master, cen_m, planes, pname, ring, reach, target, aim, baseline)
        parts_report[pname] = report
        if report["chosen"] is None:
            problems.append("%s: no projection variant passes the gates" % pname)
        # boards: one close-up per variant, clay + wireframe
        focus = {"head": ((0.0, -1.0, 0.12), (0.0, -0.15, 0.72), 0.42),
                 "hand-left": ((0.35, -0.92, 0.15), tuple(bone_head["LeftHand"] + np.array([0.06, -0.02, -0.06])), 0.30),
                 "hand-right": ((-0.35, -0.92, 0.15), tuple(bone_head["RightHand"] + np.array([-0.06, -0.02, -0.06])), 0.30)}[pname]
        cam = _place_camera("variant-" + pname, focus[1], focus[0], focus[2], focal=85.0)
        for variant, obj in objects.items():
            shoot(f"{pname}-{variant}", obj, {"closeup": cam})
        for variant, obj in objects.items():
            if variant == report["chosen"]:
                obj.name = "af_" + pname
                chosen_parts[pname] = obj
            else:
                bpy.data.objects.remove(obj, do_unlink=True)
        mark("%s: chosen %s" % (pname, report["chosen"]))

    # interface agreement now, before any bridge: body loop vs part loop
    interface_gaps = {}
    bm_body = _bm(body)
    body_loops = boundary_loops(bm_body)
    for pname, (ring, reach, target, aim) in part_defs.items():
        if pname not in chosen_parts:
            continue
        c, n = planes[ring]
        from mathutils import Vector
        cv = Vector(c)
        bl = [l for l in body_loops if (loop_centroid(l) - cv).length <= CUT_RADIUS[ring]]
        pm = _bm(chosen_parts[pname])
        pl = [l for l in boundary_loops(pm) if (loop_centroid(l) - cv).length <= CUT_RADIUS[ring]]
        if len(bl) == 1 and len(pl) == 1:
            g = loop_gap(bl[0], pl[0])
            interface_gaps[ring] = {"body_loop_edges": len(bl[0]), "part_loop_edges": len(pl[0]), **g}
        else:
            interface_gaps[ring] = {"body_loops": len(bl), "part_loops": len(pl)}
            problems.append("%s: body has %d loops and the part %d at the ring" % (ring, len(bl), len(pl)))
        pm.free()
    bm_body.free()
    mark("interface gaps measured")

    # ---- 5. corrected mask boards ---------------------------------------------------
    boards.update(render_mask_boards(master, masks, out_dir, operation))
    mark("mask boards rendered")

    # save the prepared state for the assembly stage
    for o in list(bpy.data.objects):
        if o.name.endswith("_try") or o.name.startswith("af_part_"):
            bpy.data.objects.remove(o, do_unlink=True)
    blend = Path(job["staging"]) / "prepared.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(blend, "lord_z hybrid_feature prepare",
                                                  extra={"operation_id": operation, "verdict": "REFUSED" if problems else "PREPARED"})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "feature-prepare", "route": "HYBRID_FEATURE_LAYER",
        "stage": "F3a -- B body, local cleanup, interface reprojection, projection-cap comparison, corrected masks",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha, "triangles": master_triangles},
        "rig_authority": {"path": str(job["candidate"]["path"]), "sha256": job["candidate"]["sha256"]},
        "body": {"method": "B uniform quadric (Gary 2026-09-20)", "target": BODY_TARGET, "rounds": rounds,
                 "triangles_after_cuts": body_triangles, "interface_reprojection": reproj},
        "cleanup": cleanup,
        "parts": parts_report, "interface_gaps_before_bridge": interface_gaps,
        "masks": mask_report, "mask_overlaps_before_exclusion": overlaps,
        "components_budget_total": sum(specs[k]["budget"] for k in masks),
        "boards": boards,
        "prepared_blend": {"path": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path),
                           "objects": ["af_body_B"] + ["af_" + p for p in chosen_parts]},
        "timeline": timeline, "problems": problems,
        "verdict": "REFUSED" if problems else "PREPARED_AWAITING_GARY",
        "approves": "NOTHING. Gary reviews the cleanup, comparison and mask boards.",
        "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


# ---------------------------------------------------------------------
# feature-assemble-2: steps 6-7 of the body-density ruling (2026-09-20)
# ---------------------------------------------------------------------
COMPONENT_MAX_TOTAL = 9600
CHOKER_CLEARANCE_M = 0.0015
CHOKER_MAX_THICKNESS_M = 0.006
SHELL_CLEARANCE_M = 0.0015
SHELL_MAX_THICKNESS_M = 0.0025
SHELL_MIN_THICKNESS_M = 0.0006
SHELL_SURFACE_SHARE = 0.45
#: masks constructed as ONE shell: the medallion sits on the plate and the
#: pendant hangs from the medallion, so separate closures cross each other
#: under the joins (first F3b run: plate|medallion 567 crossings)
SHELL_UNIONS = {"pectoral": ["collar-plate", "medallion", "chain-and-pendant"]}
ASSEMBLY_VIEWS = ("front", "three-quarter-front-left", "back", "face", "hand-left", "hand-right",
                  "jewellery", "garment", "cuff-wrist", "boot-rings")


def build_component(master, faces, name, budget, max_rounds=3):
    """Extract -> planar dissolve -> collapse -> backing, iterated so the
    CLOSED shell lands within the budget. Returns (obj, report)."""
    import bpy

    ratio = 0.6
    report = {"rounds": []}
    obj = None
    for _ in range(max_rounds):
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        obj = submesh_from_faces(master, faces, name, keep_uv=True)
        source = len(obj.data.loop_triangles)
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = obj; obj.select_set(True)
        d1 = obj.modifiers.new("af_planar", "DECIMATE"); d1.decimate_type = "DISSOLVE"
        d1.angle_limit = math.radians(4.0); d1.use_dissolve_boundaries = False
        bpy.ops.object.modifier_apply(modifier=d1.name)
        obj.data.calc_loop_triangles()
        after_planar = len(obj.data.loop_triangles)
        want_surface = max(60, int(budget * ratio))
        if after_planar > want_surface:
            d2 = obj.modifiers.new("af_collapse", "DECIMATE"); d2.decimate_type = "COLLAPSE"
            d2.ratio = want_surface / float(after_planar); d2.use_collapse_triangulate = True
            bpy.ops.object.modifier_apply(modifier=d2.name)
        else:
            # ngons from the planar pass still need triangulating
            import bmesh
            bm = _bm(obj); bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3]); _write(bm, obj)
        obj.data.calc_loop_triangles()
        surface = len(obj.data.loop_triangles)
        back = add_backing(obj)
        total = back["triangles"]
        report["rounds"].append({"source": source, "after_planar": after_planar, "surface_ratio": round(ratio, 3),
                                 "surface": surface, "closed_total": total, "backing": back})
        if total <= budget or ratio <= 0.15:
            break
        ratio = max(0.15, ratio * budget / float(total) * 0.95)
    pairs, _c = overlap_pairs(obj)
    report.update({"triangles": len(obj.data.loop_triangles), "budget": budget,
                   "self_intersecting_pairs": len(pairs),
                   "boundary_edges": report["rounds"][-1]["backing"]["boundary_edges_after"],
                   "non_manifold_edges": report["rounds"][-1]["backing"]["non_manifold_after"]})
    return obj, report


def build_shell(master, faces, name, budget, body):
    """One thin CLOSED shell from a mask: outer = the source faces reduced
    (collapse; the probe showed 0 self-intersections on every reduced
    surface); the body is sunk under it; inner = the outer wall carried
    inward along its normals by a thickness bounded by the nearest body
    distance minus the clearance; rims = one quad per boundary edge. No
    caps: a ring's cap was a disc across the limb (first F3b run)."""
    import bmesh
    import bpy
    from mathutils import Vector

    outer = submesh_from_faces(master, faces, name, keep_uv=True)
    source = len(outer.data.loop_triangles)
    want = max(60, int(budget * SHELL_SURFACE_SHARE))
    if source > want:
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = outer; outer.select_set(True)
        d = outer.modifiers.new("af_collapse", "DECIMATE"); d.decimate_type = "COLLAPSE"
        d.ratio = want / float(source); d.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=d.name)
    bm = _bm(outer); bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3]); _write(bm, outer)
    surface_pairs = len(overlap_pairs(outer)[0])
    inset_outer = inset_substrate(body, outer)
    btree = _tree(body)
    bm = _bm(outer)
    bm.normal_update()
    outer_verts = list(bm.verts)
    n_outer = len(outer_verts)
    inner_of, depths = {}, []
    for v in outer_verts:
        nrm = v.normal.normalized() if v.normal.length > 0 else Vector((0, 0, 1))
        loc, _n, _i, dn = btree.find_nearest(v.co, 0.05)
        room = (dn - SHELL_CLEARANCE_M) if loc is not None else SHELL_MAX_THICKNESS_M
        thick = float(np.clip(room, SHELL_MIN_THICKNESS_M, SHELL_MAX_THICKNESS_M))
        depths.append(thick)
        inner_of[v] = bm.verts.new(v.co - nrm * thick)
    for f in list(bm.faces):
        try:
            bm.faces.new([inner_of[v] for v in reversed(f.verts)])
        except ValueError:
            pass
    rims = 0
    for e in [e for e in bm.edges if len(e.link_faces) == 1 and all(v in inner_of for v in e.verts)]:
        a, b = e.verts
        try:
            bm.faces.new([a, b, inner_of[b], inner_of[a]]); rims += 1
        except ValueError:
            pass
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    boundary = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    nonman = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    _write(bm, outer)
    # refine the body against the WHOLE shell, then measure
    inset_shell = inset_substrate(body, outer)
    ctree = _tree(body)
    inner_d = []
    for i, v in enumerate(outer.data.vertices):
        if i >= n_outer:
            loc, _n, _i, dn = ctree.find_nearest(v.co, 0.05)
            if loc is not None:
                inner_d.append(dn)
    pairs = len(overlap_pairs(outer)[0])
    crossings = len(_tree(outer).overlap(ctree))
    report = {"source_triangles": source, "surface_target": want, "surface_self_intersections": surface_pairs,
              "triangles": len(outer.data.loop_triangles), "budget": budget,
              "thickness_mm": {"min": round(min(depths) * 1000, 3), "max": round(max(depths) * 1000, 3)},
              "rim_quads": rims, "boundary_edges": boundary, "non_manifold_edges": nonman,
              "self_intersecting_pairs": pairs,
              "inner_wall_clearance_mm": {"min": round(min(inner_d) * 1000, 3) if inner_d else None, "vertices": len(inner_d)},
              "body_crossings": crossings, "body_inset": {"under_outer": inset_outer, "against_shell": inset_shell}}
    return outer, report


def build_choker_shell(master, faces, body, budget, out_dir, operation):
    """The choker as one CLOSED garment shell around the ASSEMBLED neck:
    outer wall = the source footprint reduced; inner wall = the outer wall
    carried inward along its normals to CHOKER_CLEARANCE_M from the body
    (capped at CHOKER_MAX_THICKNESS_M); the two rims join the walls. The
    body under the outer wall is sunk first so the outer wall is never
    inside the neck. Not an open patch with a skirt."""
    import bmesh
    import bpy
    from mathutils import Vector

    outer = submesh_from_faces(master, faces, "af_choker_outer", keep_uv=True)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = outer; outer.select_set(True)
    d1 = outer.modifiers.new("af_planar", "DECIMATE"); d1.decimate_type = "DISSOLVE"; d1.angle_limit = math.radians(4.0)
    bpy.ops.object.modifier_apply(modifier=d1.name)
    outer.data.calc_loop_triangles()
    want = max(80, int(budget * 0.42))
    if len(outer.data.loop_triangles) > want:
        d2 = outer.modifiers.new("af_collapse", "DECIMATE"); d2.decimate_type = "COLLAPSE"
        d2.ratio = want / float(len(outer.data.loop_triangles)); d2.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=d2.name)
    bm = _bm(outer); bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3]); _write(bm, outer)
    # sink the neck under the outer wall first
    inset = inset_substrate(body, outer)
    # inner wall at clearance from the body
    btree = _tree(body)
    bm = _bm(outer)
    bm.normal_update()
    inner_of = {}
    depths = []
    for v in list(bm.verts):      # snapshot: new inner verts are appended while iterating
        n = v.normal.normalized() if v.normal.length > 0 else Vector((0, -1, 0))
        hit = btree.ray_cast(v.co - n * 0.0002, -n, 0.05)
        d = hit[3] if hit[0] is not None else None
        if d is None:
            thick = CHOKER_MAX_THICKNESS_M
        else:
            thick = min(CHOKER_MAX_THICKNESS_M, max(0.0008, d - CHOKER_CLEARANCE_M))
        depths.append(thick)
        inner_of[v] = bm.verts.new(v.co - n * thick)
    outer_faces = list(bm.faces)
    for f in outer_faces:
        try:
            nf = bm.faces.new([inner_of[v] for v in reversed(f.verts)])
        except ValueError:
            pass
    # rims: every boundary edge of the outer wall gets a quad to its inner twin
    rims = 0
    for e in [e for e in bm.edges if len(e.link_faces) == 1 and all(v in inner_of for v in e.verts)]:
        a, b = e.verts
        try:
            bm.faces.new([a, b, inner_of[b], inner_of[a]])
            rims += 1
        except ValueError:
            pass
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    boundary = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    nonman = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    _write(bm, outer)
    outer.name = "af_comp_collar-choker"
    pairs, _c = overlap_pairs(outer)
    # clearance: every inner-wall vertex to the body
    ctree = _tree(body)
    inner_d = []
    me = outer.data
    n_outer = len(depths)
    for i, v in enumerate(me.vertices):
        if i >= n_outer:      # inner wall vertices were appended after the outer ones
            loc, nor, _i, d = ctree.find_nearest(v.co, 0.05)
            if loc is not None:
                inner_d.append(d)
    crossings = len(_tree(outer).overlap(ctree))
    # side-section clearance board: orthographic camera at x=0 looking +x, near clip at the plane
    section = out_dir / f"choker-section-{operation}.png"
    cam_data = bpy.data.cameras.new("af_choker_section"); cam_data.type = "ORTHO"; cam_data.ortho_scale = 0.26
    cam_data.clip_start = 0.0005; cam_data.clip_end = 1.0
    cam = bpy.data.objects.new("af_choker_section", cam_data); bpy.context.scene.collection.objects.link(cam)
    cam.location = Vector((0.0, -0.10, 0.53))
    cam.rotation_euler = Vector((1.0, 0.0, 0.0)).to_track_quat("Z", "Y").to_euler()   # camera -Z looks toward +x
    render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
    block = render_common.render_to(section, cam, treatment="clay", allow_list=[body.name, outer.name], subject="candidate",
                                    tile="body", subject_of={body.name: "candidate", outer.name: "candidate"})
    report = {"outer_triangles_target": want, "triangles": len(outer.data.loop_triangles), "budget": budget,
              "thickness_mm": {"min": round(min(depths) * 1000, 3), "max": round(max(depths) * 1000, 3)},
              "rim_quads": rims, "boundary_edges": boundary, "non_manifold_edges": nonman,
              "self_intersecting_pairs": len(pairs), "body_inset_under_choker": inset,
              "inner_wall_clearance_mm": {"min": round(min(inner_d) * 1000, 3) if inner_d else None,
                                          "vertices": len(inner_d)},
              "choker_body_crossings": crossings,
              "section_board": {"path": str(section), "block": block,
                                "how": "orthographic camera on the x=0 plane looking +x, near clip 0.5 mm: the far half of "
                                       "neck and choker as a section"}}
    return outer, report


def run_feature_assemble_2(job: dict) -> dict:
    """`feature-assemble-2`: steps 6-7. Loads prepared.blend from the
    feature-prepare operation named in the job (`prepared_from`)."""
    import bmesh
    import bpy
    from mathutils import Vector
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z hybrid_feature assemble-2")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-f3-assembly"
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline = []

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    prepared = Path(job["prepared_blend"])
    if not prepared.is_file():
        raise common.JobError(f"no prepared.blend at {prepared}")
    prepared_sha, _ = common.sha256_file(prepared)
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    glb_sha, _ = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    rings = {"neck": contract["interfaces"]["neck"], "wrist-left": contract["interfaces"]["wrist-left"],
             "wrist-right": contract["interfaces"]["wrist-right"]}
    planes = {k: plane_of(v) for k, v in rings.items()}
    with bpy.data.libraries.load(str(prepared), link=False) as (src, dst):
        dst.objects = [n for n in src.objects if n in ("af_master", "af_body_B", "af_head", "af_hand-left", "af_hand-right")]
    loaded = {o.name: o for o in dst.objects if o is not None}
    for o in loaded.values():
        bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()
    master = loaded["af_master"]; body = loaded["af_body_B"]
    parts = {"head": loaded["af_head"], "hand-left": loaded["af_hand-left"], "hand-right": loaded["af_hand-right"]}
    rig = fast_preview.candidate_armature(job["candidate"]["path"])
    segments = [(n, r, h - offset, t - offset) for n, r, h, t in t4_donor.bone_segments(rig)]
    bone_head = {n: h for n, _r, h, _t in segments}
    for ring, bone in (("neck", "Head"), ("wrist-left", "LeftHand"), ("wrist-right", "RightHand")):
        c, n = planes[ring]
        if float((bone_head[bone] - c) @ n) < 0:
            planes[ring] = (c, -n)
    co_m, idx_m, cen_m = face_centres(master)
    area = np.empty(len(master.data.polygons)); master.data.polygons.foreach_get("area", area)
    src_pairs, _sc = overlap_pairs(master)
    masks, mask_report, specs, overlaps, problems = authored_masks(master, cen_m, idx_m, segments, area)
    mark("prepared state loaded; %d masks" % len(masks))

    # ---- bridges across the named rings (the body is assembled FIRST; every
    # component, the choker included, is built around the assembled body) ----
    bm = _bm(body)
    layer = bm.faces.layers.int.new("af_owner")
    for f in bm.faces:
        f[layer] = 0
    owner_index = {"body": 0, "head": 1, "hand-left": 2, "hand-right": 3}
    bridge_report = {}
    for ring, pname in (("neck", "head"), ("wrist-left", "hand-left"), ("wrist-right", "hand-right")):
        c, n = planes[ring]
        cv = Vector(c)
        pm = _bm(parts[pname])
        vmap = {v.index: bm.verts.new(v.co) for v in pm.verts}
        for f in pm.faces:
            try:
                nf = bm.faces.new([vmap[v.index] for v in f.verts]); nf[layer] = owner_index[pname]
            except ValueError:
                pass
        pm.free()
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
        loops = [l for l in boundary_loops(bm) if (loop_centroid(l) - cv).length <= CUT_RADIUS[ring]]
        if len(loops) != 2:
            problems.append("bridge %s: expected 2 loops at the ring, found %d" % (ring, len(loops)))
            continue
        a, b = loops
        gap = loop_gap(a, b)
        try:
            res = bmesh.ops.bridge_loops(bm, edges=list(a) + list(b))
            faces = res.get("faces", [])
            for f in faces:
                f[layer] = owner_index[pname]
            ngons = [f for f in faces if len(f.verts) > 3]
            if ngons:
                bmesh.ops.triangulate(bm, faces=ngons)
            bridge_report[ring] = {"loop_edges": [len(a), len(b)], "bridge_faces": len(faces), **gap}
        except Exception as problem:
            problems.append("bridge %s failed: %s" % (ring, str(problem)[:120]))
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
        bpy.data.objects.remove(parts[pname], do_unlink=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _write(bm, body)
    body.name = "af_lord_z_body"
    body_checks_pre = mesh_checks(body)
    body_pairs_pre = len(overlap_pairs(body)[0])
    mark("bridged: %s; self-intersections %d" % (json.dumps(body_checks_pre), body_pairs_pre))

    # ---- 6. components as closed shells around the assembled body ----
    unioned = {m for members in SHELL_UNIONS.values() for m in members}
    shell_masks = {}
    for uname, members in SHELL_UNIONS.items():
        shell_masks[uname] = (np.concatenate([masks[m] for m in members if len(masks.get(m, []))]),
                              sum(specs[m]["budget"] for m in members), members)
    for k, faces in masks.items():
        if k in unioned or k == "collar-choker" or not len(faces):
            continue
        shell_masks[k] = (faces, specs[k]["budget"], [k])
    # the choker last, around the assembled neck (mask ruling)
    if len(masks.get("collar-choker", [])):
        shell_masks["collar-choker"] = (masks["collar-choker"], specs["collar-choker"]["budget"], ["collar-choker"])
    comps, comp_reports, inset_reports = {}, {}, {}
    pairs_trace = [{"after": "bridge", "body_pairs": body_pairs_pre}]
    for k, (faces, budget, members) in shell_masks.items():
        obj, rep_ = build_shell(master, faces, "af_comp_" + k, budget, body)
        rep_["members"] = members
        comps[k] = obj; comp_reports[k] = rep_
        inset_reports[k] = rep_["body_inset"]
        pairs_trace.append({"after": k, "body_pairs": len(overlap_pairs(body)[0])})
        if rep_["boundary_edges"]:
            problems.append("%s: %d open edges" % (k, rep_["boundary_edges"]))
        if rep_["non_manifold_edges"]:
            problems.append("%s: %d non-manifold edges" % (k, rep_["non_manifold_edges"]))
        if rep_["self_intersecting_pairs"]:
            problems.append("%s: %d self-intersecting pairs" % (k, rep_["self_intersecting_pairs"]))
        mc = rep_["inner_wall_clearance_mm"]["min"]
        if mc is None or mc < 0.5:
            problems.append("%s: inner wall clearance %.3f mm is not positive enough" % (k, mc or 0.0))
    mark("shells built: %d" % len(comps))
    choker_report = comp_reports.get("collar-choker")
    if choker_report is not None:
        # side-section clearance board: orthographic camera on x=0 looking +x
        section = out_dir / f"choker-section-{operation}.png"
        cam_data = bpy.data.cameras.new("af_choker_section"); cam_data.type = "ORTHO"; cam_data.ortho_scale = 0.26
        cam_data.clip_start = 0.0005; cam_data.clip_end = 1.0
        cam = bpy.data.objects.new("af_choker_section", cam_data); bpy.context.scene.collection.objects.link(cam)
        cam.location = Vector((0.0, -0.10, 0.53))
        cam.rotation_euler = Vector((1.0, 0.0, 0.0)).to_track_quat("Z", "Y").to_euler()
        render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
        choker_report["section_board"] = {"path": str(section), "block": render_common.render_to(
            section, cam, treatment="clay", allow_list=[body.name, comps["collar-choker"].name], subject="candidate",
            tile="body", subject_of={body.name: "candidate", comps["collar-choker"].name: "candidate"})}
    mark("choker section rendered")

    # ---- functional objects ----
    working, frames = functional_objects_master_frame(job["candidate"]["path"], offset)
    head_lo = np.array(contract["interfaces"]["eye-recess"]["head_bounds_min_m"])
    head_hi = np.array(contract["interfaces"]["eye-recess"]["head_bounds_max_m"])
    functional_checks = {}
    for name, o in working.items():
        centre = np.array(frames[name]["centre_master_frame"])
        inside = bool(np.all(centre >= head_lo - 0.01) and np.all(centre <= head_hi + 0.01))
        functional_checks[name] = {"triangles": len(o.data.loop_triangles), "centre_m": frames[name]["centre_master_frame"],
                                   "inside_head_bounds": inside}
        if not inside:
            problems.append("functional object %s outside the head bounds" % name)
    if len(working) != 5:
        problems.append("%d functional objects, 5 expected" % len(working))
    functional = sum(len(o.data.loop_triangles) for o in working.values())

    # ---- gates ----
    bpy.context.view_layer.update()
    body_checks = mesh_checks(body)
    body_pairs, body_pair_centres = overlap_pairs(body)
    body_tree = _tree(body)
    comp_trees = {k: _tree(c) for k, c in comps.items()}
    comp_vs_body, comp_vs_comp, coverage = {}, {}, {}
    for k, t in comp_trees.items():
        comp_vs_body[k] = len(t.overlap(body_tree))
        coverage[k] = coverage_under(body, comps[k])
        for k2, t2 in comp_trees.items():
            if k2 > k:
                comp_vs_comp[k + "|" + k2] = len(t.overlap(t2))
    body_triangles = len(body.data.loop_triangles)
    comp_triangles = sum(len(c.data.loop_triangles) for c in comps.values())
    whole = body_triangles + comp_triangles + functional
    added = len(body_pairs) - len(src_pairs)
    if added > 0:
        problems.append("%d self-intersections added beyond the master's %d" % (added, len(src_pairs)))
    if body_checks["open_borders"]["boundary_edges"]:
        problems.append("open seam: %d boundary edges" % body_checks["open_borders"]["boundary_edges"])
    if body_checks["non_manifold"]["edges"]:
        problems.append("%d non-manifold edges" % body_checks["non_manifold"]["edges"])
    if body_checks["disconnected_shards"]["components"] != 1:
        problems.append("body is %d components" % body_checks["disconnected_shards"]["components"])
    for k, nn in comp_vs_body.items():
        if nn:
            problems.append("%s intersects the body in %d face pairs" % (k, nn))
    for k, nn in comp_vs_comp.items():
        if nn:
            problems.append("%s intersect in %d face pairs" % (k, nn))
    for k, cv in coverage.items():
        if cv["faces_coincident"]:
            problems.append("%s: %d body faces coincide with it" % (k, cv["faces_coincident"]))
    if comp_triangles > COMPONENT_MAX_TOTAL:
        problems.append("components %d exceed the %d maximum" % (comp_triangles, COMPONENT_MAX_TOTAL))
    if whole > CEILING:
        problems.append("%d triangles is over %d" % (whole, CEILING))
    mark("gates evaluated")

    # ---- boards ----
    boards = {}
    display = hr.assembled_copy("af_feature_display", [body] + list(comps.values()) + list(working.values()))
    cameras = fast_preview.frame_cameras(display, segments, np.zeros(3))
    cameras = {k: v for k, v in cameras.items() if k in ASSEMBLY_VIEWS}
    for treatment in ("textured", "clay", "wireframe"):
        engine_treatment = "textured" if treatment == "textured" else "clay"
        render_common.configure_scene(treatment=engine_treatment, resolution=render_common.BOARD_RESOLUTION)
        extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
        for name in cameras:
            subjects = (("candidate", display, "candidate"), ("meshy-target", master, "target"))
            if treatment == "textured":
                subjects = (("meshy-target", master, "target"),)
            for subject, obj, tag in subjects:
                image = out_dir / f"{tag}-{name}-{treatment}-{operation}.png"
                boards[f"{tag}|{name}|{treatment}"] = {
                    "path": str(image), "subject": subject, "treatment": treatment,
                    "block": render_common.render_to(image, cameras[name], treatment=engine_treatment,
                                                     allow_list=[obj.name], subject=subject,
                                                     tile="whole-character", subject_of={obj.name: subject})}
        for obj, mod in extra:
            obj.modifiers.remove(mod)
    bpy.data.objects.remove(display, do_unlink=True)
    mark("boards rendered")

    for o in list(bpy.data.objects):
        if o.name.endswith("_try") or o.name.startswith("af_part_"):
            bpy.data.objects.remove(o, do_unlink=True)
    blend = Path(job["staging"]) / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(blend, "lord_z hybrid_feature assemble-2",
                                                  extra={"operation_id": operation, "verdict": "REFUSED" if problems else "BUILT"})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "feature-assemble-2", "route": "HYBRID_FEATURE_LAYER",
        "stage": "F3b -- components, named bridges, inset, choker shell, functional objects, gates, boards",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "prepared_from": {"operation": job.get("prepared_operation"), "blend": str(prepared), "sha256": prepared_sha},
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "rig_authority": {"path": str(job["candidate"]["path"]), "sha256": job["candidate"]["sha256"]},
        "masks": mask_report, "mask_overlaps_before_exclusion": overlaps,
        "components": comp_reports, "choker": choker_report,
        "bridges": bridge_report, "body_checks_after_bridge": body_checks_pre,
        "inset": inset_reports, "body_self_intersections_trace": pairs_trace, "functional_objects": functional_checks,
        "triangles": {"body": body_triangles, "components": comp_triangles, "functional": functional, "whole": whole,
                      "ceiling": CEILING, "component_maximum": COMPONENT_MAX_TOTAL},
        "self_intersections": {"master": len(src_pairs), "body": len(body_pairs), "ADDED": added,
                               "body_pair_centres": [list(np.round(body_pair_centres[a], 4)) for a, _b in body_pairs[:40]]},
        "component_vs_body_overlaps": comp_vs_body, "component_vs_component_overlaps": comp_vs_comp,
        "coverage_under_components": coverage, "body_checks": body_checks,
        "boards": boards,
        "candidate_blend": {"path": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path)},
        "timeline": timeline, "problems": problems,
        "verdict": "REFUSED" if problems else "FEATURE_LAYER_BUILT",
        "approves": "NOTHING. Gary judges the visible form from the boards.",
        "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


def run_feature_masks(job: dict) -> dict:
    """`feature-masks`: author, cap, check and RENDER the feature masks
    over the target. No geometry is produced; the stage stops here so
    Gary can review the boards (ruling 6, 2026-09-20)."""
    import bpy
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z hybrid_feature masks")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-f2-masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    if glb is None:
        raise common.JobError("no approved master in the snapshots")
    glb_sha, _ = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    master, master_triangles = fast_preview.import_master(glb.path)
    rig = fast_preview.candidate_armature(job["candidate"]["path"])
    segments = [(n, r, h - offset, t - offset) for n, r, h, t in t4_donor.bone_segments(rig)]
    co_m, idx_m, cen_m = face_centres(master)
    if len(master.data.polygons) != len(master.data.loop_triangles):
        raise common.JobError("the master is not all triangles")
    area = np.empty(len(master.data.polygons)); master.data.polygons.foreach_get("area", area)
    masks, report, specs, overlaps, problems = authored_masks(master, cen_m, idx_m, segments, area)
    boards = render_mask_boards(master, masks, out_dir, operation)
    total_budget = sum(specs[k]["budget"] for k in masks)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "feature-masks", "route": "HYBRID_FEATURE_LAYER",
        "stage": "F2 -- authored feature masks, rendered before any feature geometry (STOP for Gary)",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha, "gate": "GATE-LB-VR1-VISUAL",
                                 "triangles": master_triangles},
        "rig_authority": {"path": str(job["candidate"]["path"]), "sha256": job["candidate"]["sha256"]},
        "retired_detectors": ["crease-growth", "relief-ridge"],
        "masks": report, "mask_overlaps_before_exclusion": overlaps,
        "components_budget_total": total_budget, "bake_only": BAKE_ONLY,
        "boards": boards, "problems": problems,
        "verdict": "MASKS_REFUSED" if problems else "MASKS_RENDERED_AWAITING_GARY",
        "approves": "NOTHING. Gary reviews the mask boards before any feature geometry is produced.",
        "seconds": round(time.time() - started, 3), "wrote_blend": False, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


def _place_camera(name, target, direction, size, focal=50.0):
    """A perspective camera through render_common, framing `size` metres."""
    eye = np.array(direction, dtype=np.float64)
    eye = eye / float(np.linalg.norm(eye))
    distance = float(size) * focal / 36.0
    return render_common.place_camera(
        f"af_mask_cam_{name}",
        {"position_m": (np.array(target, dtype=np.float64) + eye * distance).tolist(),
         "look_at_m": list(map(float, target)), "focal_mm": focal})
