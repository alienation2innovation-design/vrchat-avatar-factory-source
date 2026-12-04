"""T4: the scaffold's connectivity, the approved GLB's shape.

THE ROUTE, after QuadriFlow was measured out of the path. The candidate
head is a good deformation scaffold -- one component, 90.6% quads, 90.98%
valence-4, both eye sockets confirmed as recesses, the oral opening
present -- and it is NOT visual authority for anything. So its CONNECTIVITY
is kept and every exterior coordinate is re-authored onto the approved
GLB.

WHAT MOVES AND WHAT DOES NOT:

  the scaffold's vertices MOVE, onto the GLB surface, by projection with
  regularisation. That is the whole point: the old exterior shape is
  what Gary refused, and none of it survives.

  the scaffold's EDGES AND FACES do not change. No face is added,
  removed or re-wound outside the frozen ear mask. Connectivity is what
  was kept.

  the five functional objects do not move at all, and are carried
  byte-for-byte.

  the neck ring lands on the contracted seam, because the body will
  stitch to that loop and a seam that nearly matches is an assembly
  failure found three tasks late.

THE MOUTH STAYS SHUT. The GLB has no aperture; its lips are the approved
neutral rest. Projection onto that surface therefore closes the exterior
by construction, and the internal cavity behind it is scaffold topology
that projection must not drag outward -- so interior vertices are
excluded from the projection by an explicit set, not by a distance.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import ear_mask
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import scaffold_audit
from factory.qa import measuredfacts

RECEIPT_SCHEMA = "af-lord-z-head-refit/1"
INSTRUMENT = "head_refit"
INSTRUMENT_VERSION = "1"

#: How far a scaffold vertex may travel to find the approved surface.
#: Beyond this it is not the same feature and the projection is refused
#: rather than allowed to drag geometry across the head.
MAX_PROJECTION_M = 0.040

#: Relaxation after projection. Projection alone lands neighbours on
#: opposite sides of a crease and folds the surface; this pulls each
#: vertex toward the average of its neighbours, then re-projects, so the
#: loop flow survives the move.
RELAX_PASSES = 3
RELAX_FACTOR = 0.35

#: A face whose normal reverses between before and after has folded.
#: Zero is the requirement, not a target.
MAX_FOLDED_FACES = 0

#: The oral cavity is INTERIOR. Its vertices are excluded from
#: projection by membership, never by a distance, because a distance
#: rule would also exclude a deep crease that is genuinely exterior.
INTERIOR_MARGIN_M = 0.004

#: THE INTERIOR IS A SMALL PART OF A HEAD. If the walk claims more than
#: this share, it did not find the lip loop and flooded the whole mesh --
#: which would exclude every vertex from projection and make the refit
#: report success having moved nothing. Caught before the first run, on
#: a reading of the code rather than on a receipt, because the failure
#: mode is exactly the one this session keeps meeting: a silent no-op
#: that measures as clean.
MAX_INTERIOR_SHARE = 0.25


def glb_head(glb_path, point, normal):
    """The approved surface above the neck plane, welded. Read-only."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    source = next(o.name for o in bpy.data.objects if o.type == "MESH")
    return retopo_head.isolate_head(source, point, normal,
                                    name="af_glb_head")


def oral_loop_points(obj) -> list:
    """The mouth's own boundary loop, found by the tongue's position.

    The cavity is bounded by exactly one loop and the scaffold audit
    located it 20.4 mm from the tongue; this re-derives it here so the
    refit does not depend on a number typed in from a report.
    """
    mesh = scaffold_audit._bm(obj)
    loops = scaffold_audit.boundary_loops(mesh)
    mesh.free()
    if not loops:
        return []
    # The smallest closed loop that is not the neck cut: the neck is the
    # largest boundary on a head cut at the seam.
    closed = [row for row in loops if row["closed"]]
    if len(closed) < 2:
        return []
    return closed[-1]["ordered_points_m"] if "ordered_points_m" in closed[-1]         else []


def interior_vertices(obj, oral_loop_points) -> set:
    """The cavity's own vertices, by walking inward from the lip loop.

    Membership, not distance. A distance rule would also catch a deep
    exterior crease, and the muzzle is full of those.
    """
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    lip = set()
    for point in oral_loop_points:
        target = np.array(point, dtype=np.float64)
        best, best_d = None, 1e9
        for vert in mesh.verts:
            here = np.array([vert.co.x, vert.co.y, vert.co.z])
            distance = float(np.linalg.norm(here - target))
            if distance < best_d:
                best, best_d = vert.index, distance
        if best is not None:
            lip.add(best)

    # Everything reachable from the lip loop WITHOUT crossing it, on the
    # side that goes inward. The cavity is the smaller of the two.
    boundary = {v for v in mesh.verts
                if any(len(e.link_faces) < 2 for e in v.link_edges)}
    seeds = boundary - lip
    inside, stack = set(), [v for v in mesh.verts if v.index in seeds]
    while stack:
        vert = stack.pop()
        if vert.index in inside or vert.index in lip:
            continue
        inside.add(vert.index)
        for edge in vert.link_edges:
            stack.append(edge.other_vert(vert))
    mesh.free()
    total = len(obj.data.vertices)
    found = inside | lip
    if not oral_loop_points or len(found) > total * MAX_INTERIOR_SHARE:
        raise common.JobError(
            f"the interior walk claimed {len(found)} of {total} vertices "
            f"({len(found) / max(1, total):.2f}), above "
            f"{MAX_INTERIOR_SHARE}, or was given no lip loop at all. It "
            f"did not find the cavity and flooded the mesh; excluding that "
            f"from projection would make the refit move nothing and report "
            f"success")
    return found


def project(obj, target, *, exclude=(), max_m=MAX_PROJECTION_M) -> dict:
    """Move every eligible vertex onto the target surface. Records all."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    mesh = target.data
    mesh.calc_loop_triangles()
    verts = [target.matrix_world @ v.co for v in mesh.vertices]
    tris = [tuple(t.vertices) for t in mesh.loop_triangles]
    tree = BVHTree.FromPolygons([tuple(v) for v in verts], tris,
                                all_triangles=True)

    excluded = set(exclude)
    moved, distances, far = 0, [], []
    for vertex in obj.data.vertices:
        if vertex.index in excluded:
            continue
        here = obj.matrix_world @ vertex.co
        hit = tree.find_nearest(here, max_m)
        if hit[0] is None:
            far.append(vertex.index)
            continue
        travel = float((Vector(hit[0]) - here).length)
        vertex.co = obj.matrix_world.inverted() @ Vector(hit[0])
        distances.append(travel * 1000.0)
        moved += 1
    obj.data.update()
    arr = np.asarray(distances) if distances else np.zeros(0)
    return {
        "moved": moved,
        "excluded": len(excluded),
        "no_surface_within_range": len(far),
        "max_projection_mm": round(max_m * 1000.0, 3),
        "travel_mm": ({
            "mean": round(float(arr.mean()), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "max": round(float(arr.max()), 4)} if len(arr) else {}),
    }


def relax(obj, *, exclude=(), passes=RELAX_PASSES, factor=RELAX_FACTOR):
    """Pull each vertex toward its neighbours' average. Keeps loop flow."""
    import bmesh

    excluded = set(exclude)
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


def folded_faces(obj, before_normals) -> dict:
    """Faces whose normal reversed. A fold is not a small error."""
    obj.data.calc_loop_triangles()
    flipped = []
    for polygon in obj.data.polygons:
        was = before_normals.get(polygon.index)
        if was is None:
            continue
        now = np.array([polygon.normal.x, polygon.normal.y, polygon.normal.z])
        if float(np.dot(was, now)) < 0:
            flipped.append(polygon.index)
    return {"folded": len(flipped), "sample": flipped[:16],
            "limit": MAX_FOLDED_FACES}


def face_normals(obj) -> dict:
    return {p.index: np.array([p.normal.x, p.normal.y, p.normal.z])
            for p in obj.data.polygons}


def snap_to_seam(obj, ordered_points, *, tolerance_m=0.020) -> dict:
    """Land the neck boundary exactly on the contracted loop.

    Each contracted point claims the nearest un-claimed boundary vertex,
    so the seam the body stitches to is the seam this head carries. A
    vertex further than `tolerance_m` is left alone and REPORTED, because
    dragging it that far would be inventing a correspondence.
    """
    import bmesh
    from mathutils import Vector

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    boundary = [v for v in mesh.verts
                if any(len(e.link_faces) < 2 for e in v.link_edges)]
    if not boundary:
        mesh.free()
        return {"status": "NO_BOUNDARY", "snapped": 0}

    lowest = min(v.co.z for v in boundary)
    neck = [v for v in boundary if v.co.z < lowest + 0.05]
    claimed, snapped, skipped = set(), [], []
    for point in ordered_points:
        target = Vector([float(c) for c in point])
        best, best_d = None, 1e9
        for vert in neck:
            if vert.index in claimed:
                continue
            distance = (vert.co - target).length
            if distance < best_d:
                best, best_d = vert, distance
        if best is None:
            continue
        if best_d > tolerance_m:
            skipped.append({"point": list(point),
                            "nearest_mm": round(best_d * 1000, 3)})
            continue
        claimed.add(best.index)
        snapped.append(round(best_d * 1000, 4))
        best.co = target
    mesh.to_mesh(obj.data)
    mesh.free()
    obj.data.update()
    return {"status": "SNAPPED", "snapped": len(snapped),
            "contracted_points": len(ordered_points),
            "neck_boundary_vertices": len(neck),
            "skipped_beyond_tolerance": skipped,
            "travel_mm": {"max": max(snapped)} if snapped else {}}


# --- the stage -----------------------------------------------------------

def run(job: dict) -> dict:
    """`refit-head`: the scaffold, re-authored onto the approved surface."""
    import bmesh
    import bpy
    from mathutils import Vector
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z head_refit")
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if s.role == "approved_glb"), None)
    if glb is None:
        raise common.JobError("job lacks an approved_glb snapshot")
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    if glb_sha != glb.sha256:
        raise common.JobError(
            f"the approved GLB hashes {glb_sha}; the job binds {glb.sha256}")

    contract = retopo_head.load_contract(job["repo_root"])
    neck = contract["interfaces"]["neck"]
    reconciled = neck["reconciled_into_candidate_frame"]
    point = np.array(reconciled["centroid_m"], dtype=np.float64)
    normal = np.array(reconciled["normal"], dtype=np.float64)
    seam_points = reconciled["ordered_points_m"]

    started = time.time()
    out_dir = Path(job["staging"]) / "refit"

    # --- the scaffold, cut and stripped of the refused ornament --------
    head, _c, candidate = ear_mask._open_scaffold_head(job)
    frozen, mask_path = ear_mask.load_mask(job["repo_root"])
    drift = ear_mask.mask_refusals(frozen, head, candidate["sha256"])
    if drift:
        raise common.JobError(
            f"the frozen ear mask does not describe this mesh: {drift}")
    removal = ear_mask.apply_mask(head, frozen)
    removal_refusals = ear_mask.removal_refusals(removal, frozen)
    if removal_refusals:
        raise common.JobError(
            f"the removal gate refuses: {removal_refusals}")
    before = scaffold_audit._bm(head)
    before_census = {
        "faces": len(before.faces), "vertices": len(before.verts),
        "shells": scaffold_audit._shells(before)}
    before.free()
    before_normals = face_normals(head)

    # --- the approved surface, in its own scene, then appended ---------
    glb_head_obj = glb_head(glb.path, point + np.array([0.0, 0.0, 0.0]),
                            normal)
    # The GLB lives in the MASTER frame and the scaffold in the
    # candidate's; the contract carries the offset and it is applied
    # ONCE, to the target, so the scaffold never moves for a frame.
    offset = np.array(
        contract["interfaces"]["frame"]["candidate_to_master_offset_m"],
        dtype=np.float64)
    glb_head_obj.location = Vector([float(v) for v in offset])
    bpy.context.view_layer.update()

    lip = oral_loop_points(head)
    interior = interior_vertices(head, lip)
    projection = project(head, glb_head_obj, exclude=interior)
    relax(head, exclude=interior)
    reprojection = project(head, glb_head_obj, exclude=interior)
    folds = folded_faces(head, before_normals)
    seam = snap_to_seam(head, seam_points)

    after = scaffold_audit._bm(head)
    after_census = {
        "faces": len(after.faces), "vertices": len(after.verts),
        "shells": scaffold_audit._shells(after)}
    after.free()
    deviation = retopo_head.deviation_mm(
        retopo_head.world_points(head), glb_head_obj)

    refusals = []
    if folds["folded"] > MAX_FOLDED_FACES:
        refusals.append(
            f"{folds['folded']} faces folded during the refit; a fold is "
            f"not a small error")
    if after_census["faces"] != before_census["faces"]:
        refusals.append(
            f"the refit changed the face count from "
            f"{before_census['faces']} to {after_census['faces']}; "
            f"connectivity is what was kept")
    if after_census["shells"] != 1:
        refusals.append(
            f"the refit left {after_census['shells']} shells")
    if projection["moved"] <= 0:
        refusals.append(
            "the projection moved nothing; a refit that moves no vertex "
            "has not re-authored an exterior")
    if projection["no_surface_within_range"]:
        refusals.append(
            f"{projection['no_surface_within_range']} vertices found no "
            f"approved surface within "
            f"{projection['max_projection_mm']} mm")

    receipt = {
        "schema": RECEIPT_SCHEMA, "avatar_id": job["avatar_id"],
        "lineage_id": job["lineage_id"], "action": job["action"],
        "component": job["component"], "instrument": INSTRUMENT,
        "instrument_version": INSTRUMENT_VERSION,
        "operation_id": job.get("operation_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": common.hashlib.sha256(
            owner.encode("utf-8")).hexdigest(),
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha,
                                 "bytes": glb_bytes,
                                 "gate": "GATE-LB-VR1-VISUAL",
                                 "owns": "every visible neutral-rest surface"},
        "derived_topology_from": {
            **candidate,
            "owns": "connectivity only",
            "owns_nothing_visible": ("not one exterior coordinate survives "
                                     "the projection")},
        "ear_mask": {"path": str(mask_path),
                     "polygons": frozen["total_polygons"]},
        "removal": removal,
        "before": before_census, "after": after_census,
        "interior": {"vertices": len(interior),
                     "share": round(len(interior)
                                    / max(1, len(head.data.vertices)), 6),
                     "lip_loop_points": len(lip),
                     "limit": MAX_INTERIOR_SHARE},
        "projection": projection, "reprojection": reprojection,
        "folds": folds, "neck_seam": seam,
        "deviation_mm": deviation,
        "refusals": refusals,
        "verdict": "REFUSED" if refusals else "REFIT_COMPLETE",
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
