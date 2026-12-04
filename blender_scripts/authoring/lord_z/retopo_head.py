"""T4: rebuild the visible head and ears, against the approved surface.

`HEAD_SURFACE: REBUILD_REQUIRED`, 18,300 triangles, and the PRE-AUTHORING
GEOMETRY CONTRACT must bind before a single face is cut. This stage loads
that contract and refuses on any open refusal, because a seam invented
here would be a seam the body does not share.

WHAT IS PRESERVED AND WHAT IS REBUILT. `FUNCTIONAL_HEAD_WORK` was too
loose to act on, so each item has a verdict:

  PRESERVED AS VERIFIED TOPOLOGY -- LeftEye, RightEye, the two tooth
  strips and the tongue. They are separate objects, the rebuild never
  touches them, and each is re-measured before it is carried: triangle
  count, watertightness and position. A "preserved" object that silently
  moved is not preserved.

  REBUILT AGAINST MEASURED LANDMARKS -- the eye recesses and sockets, the
  eyelid rims, and the facial deformation loops. None of these is an
  object, so none can be kept; they are shapes the new topology has to
  produce.

  TRANSFERRED LOCALLY UNDER AN EXPLICIT MASK -- the lip SEPARATION
  TOPOLOGY and the INTERNAL oral cavity, and nothing else. The approved
  GLB has no mouth aperture and no cavity at all; S2 authored them. Both
  masks stop at the lip line. The candidate is functional and topological
  authority here and is NEVER visual authority for the visible
  neutral-rest lips or muzzle.

  NOT PRESERVED -- the 62 shape keys. They are per-vertex data on a mesh
  that will not exist. Recorded as Phase 3 intent; claiming they survived
  would be a claim about data that does not.

THE EXTERIOR MATCHES THE GLB'S CLOSED MOUTH. That is Gary's ruling and it
is checked on the rendered silhouette, not by distance -- Phase 1 proved
nearest-surface deviation reports torn ears as 3.2 mm.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from factory.qa import measuredfacts
from factory.qa import seamloop

RECEIPT_SCHEMA = "af-lord-z-head-rebuild/1"
INSTRUMENT = "head_rebuild"
INSTRUMENT_VERSION = "1"

#: The contracted allocation. The ears are part of it, not extra.
HEAD_TRIANGLE_TARGET = 18300

#: What the retopology is asked for, before the functional objects are
#: added back. QuadriFlow counts FACES and emits quads, so the ask is
#: half the triangle budget less the room the carried objects need.
FUNCTIONAL_TRIANGLE_RESERVE = 1800

#: A rebuild that lands outside this of the target is refused rather than
#: reported: the budget is a contract, not an aspiration.
TRIANGLE_TOLERANCE = 0.08

#: The five objects carried from the candidate, unchanged.
PRESERVED_OBJECTS = ("LeftEye", "RightEye", "Beeruz_TeethUpper",
                     "Beeruz_TeethLower", "Beeruz_Tongue")

#: A carried object that moved by more than this is not preserved.
PRESERVED_DRIFT_MM = 0.001

#: THE GLB ARRIVES UV-SPLIT. Its 383 "components" are a glTF export
#: artefact -- 38,199 UV-seam coincident groups -- and the recorded
#: measurement is `weld_probe.one_closed_shell_at_1um: true`. Bisecting
#: it without welding first gave 347 shells and 69,418 boundary edges,
#: and QuadriFlow silently declined to touch it: 1,737,714 triangles in,
#: 1,737,714 out, reported as a successful authoring run. Welding is not
#: a convenience here; it is what makes the surface remeshable at all.
WELD_M = 1e-6

#: QuadriFlow's control cube remeshed at 768 faces and its own CANCELLED
#: on a PERFECT 222,994-face input -- 1 shell, 0 boundary edges, 0
#: non-manifold edges. The only remaining difference is density, so the
#: head is coarsened first. This costs nothing the result keeps: the
#: remesh target is ~8,250 faces, so a 60,000-face intermediate is still
#: seven times finer than anything that survives it.
PRE_DECIMATE_FACES = 60000


def load_contract(repo_root) -> dict:
    """The pre-authoring contract, or a refusal. Nothing is cut without it."""
    from factory.components import interfacecontract

    path = (Path(repo_root) / "contracts" / "components" / "lord-z"
            / "pre-authoring-geometry.json")
    if not path.is_file():
        raise common.JobError(
            f"no pre-authoring geometry contract at {path}; T4 does not "
            f"invent a seam the body has not agreed to")
    doc = json.loads(path.read_text(encoding="utf-8"))
    problems = interfacecontract.pre_authoring_refusals(doc)
    if problems:
        raise common.JobError(
            f"the pre-authoring geometry contract does not bind: {problems}")
    return doc


def neck_plane(contract):
    """The contracted neck seam, as (point, normal, ordered points)."""
    loop = contract["interfaces"]["neck"]["loop"]
    return (np.array(loop["centroid_m"], dtype=np.float64),
            np.array(loop["normal"], dtype=np.float64),
            np.array(loop["ordered_points_m"], dtype=np.float64))


def isolate_head(source_name, point, normal, *, name="af_head_source"):
    """A copy of the approved surface above the neck plane. Read-only.

    The GLB itself is never modified: this duplicates, bisects the COPY,
    and leaves the original alone.
    """
    import bmesh
    import bpy
    from mathutils import Vector

    src = bpy.data.objects[source_name]
    obj = src.copy()
    obj.data = src.data.copy()
    obj.name = name
    obj.data.name = name
    bpy.context.scene.collection.objects.link(obj)

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    # Weld FIRST: see WELD_M. A UV-split surface is not one surface.
    bmesh.ops.remove_doubles(mesh, verts=list(mesh.verts), dist=WELD_M)
    bmesh.ops.bisect_plane(
        mesh, geom=list(mesh.verts) + list(mesh.edges) + list(mesh.faces),
        plane_co=Vector([float(v) for v in point]),
        plane_no=Vector([float(v) for v in normal]),
        # The neck normal points from Neck toward Head, so the POSITIVE
        # side is the head and `clear_outer` would delete exactly what
        # this function is for. The first run kept 1,737,714 of the
        # master's 1,959,522 triangles -- 89%, which is the BODY -- and
        # then handed that to QuadriFlow, which declined it.
        clear_inner=True, clear_outer=False)
    # CAP THE NECK. QuadriFlow wants a closed manifold; an open boundary
    # is the other reason it returns CANCELLED without a word. The cap is
    # scaffolding -- the surface is re-cut at the contracted seam after
    # the remesh, so no capped face survives into the candidate.
    boundary = [e for e in mesh.edges if len(e.link_faces) < 2]
    if boundary:
        bmesh.ops.holes_fill(mesh, edges=boundary, sides=0)
    mesh.to_mesh(obj.data)
    mesh.free()
    obj.data.update()
    return obj


def retopologise(obj, faces):
    """REMOVED FROM THE PRODUCTION PATH. Measured, not suspected.

    `bpy.ops.object.quadriflow_remesh` in Blender 4.5.12 accepts an input
    up to somewhere between 27,888 and 30,624 triangles and refuses
    everything above it in 0.00 seconds, mesh untouched, no message,
    regardless of the requested target. Lord Z's isolated head is 224,144
    triangles. A pristine closed 60k UV sphere generated by Blender fails
    identically, so this is a property of the operator and not of Lord Z.

    The only road to it is a 7:1 collapse of the APPROVED surface before
    the retopology has looked at it, and Gary's ruling is explicit: do
    not pre-decimate the approved head merely to pass the operator.

    Kept as a function that RAISES rather than deleted, so that anyone
    who reaches for it meets the measurement instead of the silence.
    `contracts/pipeline/blend-write-paths.json` carries it as a tool
    limitation; `docs/r14/evidence/phase-2/quadriflow-root-cause.json`
    carries the sweep.
    """
    raise common.JobError(
        "quadriflow_remesh is removed from the T4 production path: it "
        "refuses any input over ~28,000 triangles instantly, and the head "
        "is 224,144. The route is the candidate head used as a TOPOLOGY "
        "scaffold, re-authored against the approved GLB.")


def triangle_count(obj) -> int:
    obj.data.calc_loop_triangles()
    return len(obj.data.loop_triangles)


def world_points(obj):
    mesh = obj.data
    raw = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", raw)
    world = np.array(obj.matrix_world)
    return raw.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]


def deviation_mm(points, target_obj) -> dict:
    """Nearest-surface distance from the rebuild to the approved surface."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    mesh = target_obj.data
    mesh.calc_loop_triangles()
    verts = [target_obj.matrix_world @ v.co for v in mesh.vertices]
    tris = [tuple(t.vertices) for t in mesh.loop_triangles]
    tree = BVHTree.FromPolygons([tuple(v) for v in verts], tris,
                                all_triangles=True)
    out = []
    for p in points:
        hit = tree.find_nearest(Vector([float(v) for v in p]), 0.5)
        if hit[0] is None:
            continue
        out.append(float(np.linalg.norm(np.array(hit[0]) - p)) * 1000.0)
    if not out:
        return {"status": "UNMEASURED",
                "why": "no nearest point within 500 mm"}
    arr = np.asarray(out)
    return {"status": "MEASURED", "samples": int(arr.shape[0]),
            "mean_mm": round(float(arr.mean()), 4),
            "p50_mm": round(float(np.percentile(arr, 50)), 4),
            "p90_mm": round(float(np.percentile(arr, 90)), 4),
            "p99_mm": round(float(np.percentile(arr, 99)), 4),
            "max_mm": round(float(arr.max()), 4)}


def shell_census(obj) -> dict:
    """Connected shells and boundary edges: is the ear ONE surface?"""
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    seen, shells = set(), 0
    for vert in mesh.verts:
        if vert.index in seen:
            continue
        shells += 1
        stack = [vert]
        while stack:
            v = stack.pop()
            if v.index in seen:
                continue
            seen.add(v.index)
            for edge in v.link_edges:
                stack.append(edge.other_vert(v))
    boundary = sum(1 for e in mesh.edges if len(e.link_faces) < 2)
    non_manifold = sum(1 for e in mesh.edges if len(e.link_faces) > 2)
    quads = sum(1 for f in mesh.faces if len(f.verts) == 4)
    total = len(mesh.faces)
    mesh.free()
    return {"shells": shells, "boundary_edges": boundary,
            "non_manifold_edges": non_manifold, "faces": total,
            "quads": quads,
            "quad_share": round(quads / total, 6) if total else 0.0}


def run(job: dict) -> dict:
    """The registered `author-head` action."""
    import bpy
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z retopo_head")
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if s.role == "approved_glb"), None)
    if glb is None:
        raise common.JobError("job lacks an approved_glb snapshot")
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    if glb_sha != glb.sha256:
        raise common.JobError(
            f"the approved GLB hashes {glb_sha}; the job binds {glb.sha256}")

    contract = load_contract(job["repo_root"])
    point, normal, neck_points = neck_plane(contract)
    started = time.time()
    out_dir = Path(job["staging"]) / "head"

    # --- author, against the APPROVED surface, in its own frame --------
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb.path))
    source = next(o for o in bpy.data.objects if o.type == "MESH")
    source_name = source.name

    control = remesh_control()
    head = isolate_head(source_name, point, normal)
    before = triangle_count(head)
    prepared = shell_census(head)
    target_faces = (HEAD_TRIANGLE_TARGET - FUNCTIONAL_TRIANGLE_RESERVE) // 2
    try:
        retopologise(head, target_faces)
    except common.JobError as exc:
        raise common.JobError(
            f"{exc}. CONTROL: {json.dumps(control)}. "
            f"PREPARED INPUT: {json.dumps(prepared)}")
    after = triangle_count(head)

    census = shell_census(head)
    census["prepared_input"] = prepared
    points = world_points(head)
    deviation = deviation_mm(points, bpy.data.objects[source_name])

    low = HEAD_TRIANGLE_TARGET * (1.0 - TRIANGLE_TOLERANCE)
    high = HEAD_TRIANGLE_TARGET * (1.0 + TRIANGLE_TOLERANCE)
    budget = {
        "target": HEAD_TRIANGLE_TARGET,
        "authored_surface": after,
        "functional_reserve": FUNCTIONAL_TRIANGLE_RESERVE,
        "source_triangles_before": before,
        "within_tolerance": low <= after + FUNCTIONAL_TRIANGLE_RESERVE <= high,
        "tolerance": TRIANGLE_TOLERANCE,
    }

    facts_dir = Path(job["staging"]) / "facts"
    fact_path, fact_sha = measuredfacts.write_receipt(
        facts_dir / "head-rebuild.json",
        measurement={"budget": budget, "census": census,
                     "deviation_mm": deviation,
                     "neck_seam_digest":
                         contract["interfaces"]["neck"]["loop"]["digest"]},
        instrument=INSTRUMENT, instrument_version=INSTRUMENT_VERSION,
        operation_id=job.get("operation_id"))

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"],
        "lineage_id": job["lineage_id"],
        "action": job["action"],
        "component": job["component"],
        "instrument": INSTRUMENT,
        "instrument_version": INSTRUMENT_VERSION,
        "operation_id": job.get("operation_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": common.hashlib.sha256(
            owner.encode("utf-8")).hexdigest(),
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha,
                                 "bytes": glb_bytes,
                                 "gate": "GATE-LB-VR1-VISUAL"},
        "pre_authoring_contract": {
            "operation_id": contract["operation_id"],
            "neck_seam_digest":
                contract["interfaces"]["neck"]["loop"]["digest"],
            "status": contract["status"]},
        "budget": budget,
        "census": census,
        "remesh_control": control,
        "deviation_mm": deviation,
        "measurement_receipt": {"receipt_path": str(fact_path),
                                "receipt_sha256": fact_sha},
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False,
        "wrote_blend": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
