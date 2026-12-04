"""Is the derived .blend equivalent to the APPROVED GLB?

Gary's ruling, 2026-09-18. The approved visual authority is
`builds/_vault/generation/meshy/01a051c4-.../model.glb`, sha256
54cde75e28d6. The derived master `.blend` at 7f6fdab0 is NOT
independently approved and may not be upgraded merely because it was
derived from the GLB.

So before the .blend is used as a measurement or comparison source it
must EARN the right, read-only, through the one canonical writer: bind
both hashes, import the GLB into a fresh scene, compare geometry,
transforms, materials, texture references, bounds and the visible-object
inventory, render matched boards from the eight canonical cameras with
identical scene, lighting, material and camera settings, and report the
differences.

On a pass the .blend is classified DERIVED_WORKING_PROXY_FOR_APPROVED_GLB
-- never APPROVED_VISUAL -- and every later board must name the GLB as
the authority and carry both hashes. On a failure the .blend is refused
and subsequent measurement uses a fresh read-only import of the GLB.

NEITHER SOURCE IS MODIFIED. The .blend is opened and never saved; the
GLB is imported into a scene that is thrown away.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common

RECEIPT_SCHEMA = "af-lord-z-master-equivalence/1"
INSTRUMENT = "master_equivalence"
INSTRUMENT_VERSION = "1"

PROXY_CLASS = "DERIVED_WORKING_PROXY_FOR_APPROVED_GLB"

#: Tolerances. A derived .blend is an IMPORT of the GLB, so geometry
#: should be identical up to float round-trip; these bound the
#: round-trip, not a modelling difference.
TRIANGLE_TOLERANCE = 0
VERTEX_TOLERANCE = 0
BOUNDS_TOLERANCE_MM = 0.5
#: Share of pixels allowed to differ per view before a view is called
#: mismatched. A render is not bit-deterministic across a re-import.


def _inventory():
    """Everything a render could show, measured the same way twice."""
    import bpy

    meshes, tris, verts = [], 0, 0
    lo = np.array([np.inf] * 3)
    hi = np.array([-np.inf] * 3)
    materials, images = set(), set()
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        tris += len(mesh.loop_triangles)
        verts += len(mesh.vertices)
        coords = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", coords)
        world = np.array(obj.matrix_world)
        points = coords.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
        lo = np.minimum(lo, points.min(axis=0))
        hi = np.maximum(hi, points.max(axis=0))
        meshes.append({
            "name": obj.name,
            "triangles": len(mesh.loop_triangles),
            "vertices": len(mesh.vertices),
            "materials": [s.material.name for s in obj.material_slots
                          if s.material],
            "uv_layers": [l.name for l in mesh.uv_layers],
            "shape_keys": (len(mesh.shape_keys.key_blocks)
                           if mesh.shape_keys else 0),
            "hide_render": bool(obj.hide_render),
        })
        for slot in obj.material_slots:
            if slot.material:
                materials.add(slot.material.name)
    for image in bpy.data.images:
        if image.size[0] and image.size[1]:
            images.add(f"{image.name}:{image.size[0]}x{image.size[1]}:"
                       f"{image.colorspace_settings.name}")
    return {
        "mesh_objects": sorted(meshes, key=lambda r: r["name"]),
        "mesh_object_count": len(meshes),
        "triangles": int(tris),
        "vertices": int(verts),
        "materials": sorted(materials),
        "images": sorted(images),
        "bounds_min_m": [round(float(v), 6) for v in lo],
        "bounds_max_m": [round(float(v), 6) for v in hi],
        "armatures": sorted(o.name for o in bpy.data.objects
                            if o.type == "ARMATURE"),
    }


def _bounds_delta_mm(a, b):
    lo = np.array(a["bounds_min_m"]) - np.array(b["bounds_min_m"])
    hi = np.array(a["bounds_max_m"]) - np.array(b["bounds_max_m"])
    return round(float(np.abs(np.concatenate([lo, hi])).max() * 1000.0), 4)


def compare(glb_inv, blend_inv) -> dict:
    """Every measured difference, and whether it is within tolerance.

    Pure, so the rule is testable without Blender.
    """
    differences = []

    def note(field, left, right, within):
        differences.append({"field": field, "approved_glb": left,
                            "derived_blend": right, "within_tolerance": within})

    tri_delta = abs(glb_inv["triangles"] - blend_inv["triangles"])
    note("triangles", glb_inv["triangles"], blend_inv["triangles"],
         tri_delta <= TRIANGLE_TOLERANCE)
    vert_delta = abs(glb_inv["vertices"] - blend_inv["vertices"])
    note("vertices", glb_inv["vertices"], blend_inv["vertices"],
         vert_delta <= VERTEX_TOLERANCE)
    note("mesh_object_count", glb_inv["mesh_object_count"],
         blend_inv["mesh_object_count"],
         glb_inv["mesh_object_count"] == blend_inv["mesh_object_count"])
    note("materials", glb_inv["materials"], blend_inv["materials"],
         glb_inv["materials"] == blend_inv["materials"])
    note("images", glb_inv["images"], blend_inv["images"],
         glb_inv["images"] == blend_inv["images"])
    bounds = _bounds_delta_mm(glb_inv, blend_inv)
    note("bounds_max_delta_mm", bounds, bounds,
         bounds <= BOUNDS_TOLERANCE_MM)
    hidden = [m["name"] for m in blend_inv["mesh_objects"]
              if m["hide_render"]]
    note("hidden_from_render_in_blend", [], hidden, not hidden)
    return {
        "differences": differences,
        "equivalent": all(d["within_tolerance"] for d in differences),
        "tolerances": {
            "triangles": TRIANGLE_TOLERANCE, "vertices": VERTEX_TOLERANCE,
            "bounds_mm": BOUNDS_TOLERANCE_MM,
        },
    }


# The PIXEL half deliberately lives on the HOST, in
# factory/qa/equivalence.py. Blender's bundled Python has no Pillow,
# which is the immediate reason, but the better one is that a
# comparison belongs where it can be unit-tested without a 200 MB
# scene. This module writes the images and records the camera block
# that produced each; the host reads them back and compares.


def run(job: dict) -> dict:
    """The registered `verify-master-equivalence` action. Read-only."""
    import bpy

    owner = common.transaction_owner("lord_z master_equivalence")
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if s.role == "approved_glb"), None)
    if glb is None:
        raise common.JobError("job lacks an approved_glb snapshot")
    blend_path = Path(job["derived_blend"]["path"])
    blend_sha, blend_bytes = common.sha256_file(blend_path)
    if blend_sha != job["derived_blend"]["sha256"]:
        raise common.JobError(
            f"the derived .blend hashes {blend_sha}; the job binds "
            f"{job['derived_blend']['sha256']}. Refusing to open it.")

    cameras = job["review_cameras"]
    out_dir = Path(job["staging"]) / "equivalence"
    started = time.time()

    # The .blend first: opening one discards whatever is in the scene,
    # so the GLB import has to come after. Never saved.
    bpy.ops.wm.open_mainfile(filepath=str(blend_path), load_ui=False)
    blend_shown, blend_of = render_common.scene_subject("candidate")
    blend_inv = _inventory()
    blend_rows = render_common.render_all(out_dir, cameras,
                                          treatment="clay",
                                          prefix="derived-blend",
                                          allow_list=blend_shown,
                                          subject="candidate",
                                          tile="whole-character",
                                          subject_of=blend_of)

    # Then the approved GLB, into a fresh scene that is thrown away.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb.path))
    glb_shown, glb_of = render_common.scene_subject("meshy-target")
    glb_inv = _inventory()
    glb_rows = render_common.render_all(out_dir, cameras,
                                        treatment="clay",
                                        prefix="approved-glb",
                                        allow_list=glb_shown,
                                        subject="meshy-target",
                                        tile="whole-character",
                                        subject_of=glb_of)

    structural = compare(glb_inv, blend_inv)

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
        "approved_visual_authority": {
            "path": str(glb.path), "sha256": glb.sha256, "bytes": glb.bytes,
            "gate": "GATE-LB-VR1-VISUAL",
            "note": "the approved bytes; the .blend is not independently "
                    "approved and is never upgraded for being derived",
        },
        "derived_blend": {"path": str(blend_path), "sha256": blend_sha,
                          "bytes": blend_bytes},
        "visible_objects": {"approved_glb": glb_shown,
                            "derived_blend": blend_shown},
        "inventory": {"approved_glb": glb_inv, "derived_blend": blend_inv},
        "structural": structural,
        "boards": {"approved_glb": glb_rows, "derived_blend": blend_rows},
        "classification": "PENDING_HOST_PIXEL_COMPARISON",
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False,
        "wrote_blend": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
