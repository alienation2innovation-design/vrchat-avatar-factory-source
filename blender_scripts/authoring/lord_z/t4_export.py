"""Dump the T4 mesh and cameras, and render the overlays for GARY.

THIS MODULE DECIDES NOTHING, and after 2026-09-18 nothing downstream of
it decides anything about pixels either. It opens the candidate, cuts
the disposable head at the contracted seam exactly as the mask was
authored against, writes out the raw mesh and the raw camera matrices,
and renders the red-on-grey overlays.

WHO JUDGES WHAT, which is Gary's ruling and the correction of my error:

  * the OVERLAYS are judged VISUALLY, by Gary, by looking at them.
    There is no pixel-certification system and none may be built. The
    one I built -- factory/qa/t4verifier.py -- is RETIRED. Trying to
    prove by machine that a diagnostic render matched a face mask grew
    a second renderer with its own camera, rasteriser, calibration and
    trust boundaries, and an independent audit forged its VERIFIED
    verdict four different ways.

  * the GEOMETRY CHANGE is verified EXACTLY, host-side, by
    factory/qa/facemultiset.py, which renders nothing and compares
    complete before/after face multisets.

So the images here are evidence for a person, and the mesh dump here is
input to an exact comparison. Neither is a certification.

What is written:

  mesh.json      every vertex coordinate and every polygon's vertex
                 indices, complete -- no sampling, no first-N, no
                 rounding beyond 9 decimal places;
  cameras.json   for each named camera, the world matrix, its inverse,
                 the projection matrix, the resolution and the lens;
  overlay PNGs   red mask on grey scaffold, unlit.

Nothing is sliced. The audit found two truncated lists feeding a gate in
the module this one replaces, and the rule here is that a dump either
contains everything or refuses.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head

RECEIPT_SCHEMA = "af-lord-z-t4-export/1"
INSTRUMENT = "t4_export"
INSTRUMENT_VERSION = "1"

#: The cameras the verifier will rasterise from. Named here, created
#: here, and exported with their matrices so the verifier never has to
#: guess or re-derive a viewpoint.
EAR_VIEWS = (("left", "outer"), ("left", "inner"),
             ("right", "outer"), ("right", "inner"))

GREY = (0.62, 0.62, 0.66, 1.0)
RED = (0.96, 0.13, 0.11, 1.0)

#: The antialias calibration subject: one triangle of known vertices,
#: rendered by the SAME treatment as the overlays. The verifier measures
#: the width of its edge blend and uses that number to erode and dilate
#: the projected mask. Calibrating on a synthetic shape means the
#: tolerance is not a number chosen after seeing Lord Z's result.
#: TWO shapes, not one. A broad triangle measures the blend on a wide
#: edge; a SLIVER measures it on a feature the width of the ear frill.
#: Calibrating only on the broad one under-measured the width and the
#: verifier then read thin-sliver antialias as paint in the wrong place.
#: Both are synthetic and both have known silhouettes, so the tolerance
#: is still the renderer's rather than one chosen from Lord Z's result.
CALIBRATION_TRIANGLE = (
    (-0.06, 0.0, -0.05), (0.06, 0.0, -0.05), (0.0, 0.0, 0.07))
CALIBRATION_SLIVER = (
    (-0.060, 0.0, 0.0), (0.060, 0.0, 0.0), (-0.058, 0.0, 0.0012))
CALIBRATION_DISTANCE_M = 0.30

#: How far from an eyeball's centre a face still belongs to its socket.
#: A multiple of the ball's own measured radius, so it scales with the
#: subject rather than with a millimetre I chose.
SOCKET_RADIUS_MULTIPLE = 2.2

#: How far from the oral opening loop a face is still the mouth.
MOUTH_REACH_M = 0.020

#: How far from the neck seam a face is still the neck.
NECK_REACH_M = 0.020


def topology_digest(vertices, polygons) -> str:
    """One digest over BOTH coordinates and winding.

    Winding is in it deliberately. Re-ordering a polygon's vertices
    leaves every coordinate untouched and changes which way the face
    points, so a digest over coordinates alone would accept a flipped
    mesh as the one that was frozen.
    """
    payload = {
        "vertices": [[round(float(c), 9) for c in p] for p in vertices],
        "polygons": [[int(v) for v in poly] for poly in polygons],
    }
    return common.hashlib.sha256(json.dumps(
        payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def dump_mesh(obj, *, candidate) -> dict:
    """Every coordinate and every polygon. Complete or not at all."""
    mesh = obj.data
    count = len(mesh.vertices)
    raw = np.empty(count * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", raw)
    local = raw.reshape(-1, 3)
    world = np.array(obj.matrix_world)
    points = local @ world[:3, :3].T + world[:3, 3]

    polygons = [[int(v) for v in p.vertices] for p in mesh.polygons]
    if len(polygons) != len(mesh.polygons):
        raise common.JobError("the polygon dump is short of the mesh")
    if len(points) != count:
        raise common.JobError("the vertex dump is short of the mesh")
    return {
        "exporter": INSTRUMENT,
        "exporter_version": INSTRUMENT_VERSION,
        "source_candidate": dict(candidate),
        "topology_digest": topology_digest(points, polygons),
        "topology_digest_covers": ("world coordinates rounded to 9 places "
                                   "AND every polygon's vertex indices in "
                                   "winding order"),
        "object": obj.name,
        "vertex_count": count,
        "polygon_count": len(polygons),
        # EDGES ARE DUMPED SO LOOSE GEOMETRY CAN BE MEASURED. Without
        # them an edge belonging to no face is invisible to the
        # host-side comparison, and "zero loose geometry" would be a
        # claim rather than a measurement.
        "edge_count": len(mesh.edges),
        "edges": [[int(v) for v in edge.vertices] for edge in mesh.edges],
        "vertices_world_m": [[round(float(c), 9) for c in p] for p in points],
        "vertices_local_m": [[round(float(c), 9) for c in p] for p in local],
        "polygons": polygons,
        "matrix_world": [[round(float(c), 9) for c in row]
                         for row in world.tolist()],
        "complete": True,
        "sampling": "none; every vertex and every polygon is present",
    }


def dump_camera(camera, resolution) -> dict:
    """Everything a CPU rasteriser needs, and nothing it must infer."""
    import bpy

    # THE VIEW LAYER MUST BE UPDATED FIRST. `place_camera` sets
    # `location` and `rotation_euler`; `matrix_world` is not recomputed
    # until the dependency graph is evaluated, so reading it straight
    # after placement yields the IDENTITY. The first export did exactly
    # that -- every camera dumped at the origin -- and the independent
    # verifier caught it as "the frozen polygons project to NOTHING",
    # which is what an unplaced camera sees.
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    world = np.array(camera.matrix_world)
    if np.allclose(world, np.eye(4)):
        raise common.JobError(
            f"{camera.name}: matrix_world is the identity after a view "
            f"layer update; the camera was never placed and nothing "
            f"downstream can project from it")
    projection = np.array(camera.calc_matrix_camera(
        bpy.context.evaluated_depsgraph_get(),
        x=resolution[0], y=resolution[1]))
    return {
        "name": camera.name,
        "matrix_world": [[round(float(c), 9) for c in row]
                         for row in world.tolist()],
        "matrix_world_inverted": [
            [round(float(c), 9) for c in row]
            for row in np.linalg.inv(world).tolist()],
        "matrix_camera": [[round(float(c), 9) for c in row]
                          for row in projection.tolist()],
        "resolution": [int(resolution[0]), int(resolution[1])],
        "lens_mm": round(float(camera.data.lens), 6),
        "sensor_width_mm": round(float(camera.data.sensor_width), 6),
        "sensor_fit": str(camera.data.sensor_fit),
        "type": str(camera.data.type),
        "clip_start": round(float(camera.data.clip_start), 9),
        "clip_end": round(float(camera.data.clip_end), 9),
        "pixel_aspect": [round(float(scene.render.pixel_aspect_x), 9),
                         round(float(scene.render.pixel_aspect_y), 9)],
    }


def ear_camera(obj, side, facing):
    """The authoring camera, by the same construction that named it."""
    points = retopo_head.world_points(obj)
    lo, hi = points.min(axis=0), points.max(axis=0)
    centre = (lo + hi) / 2.0
    aim = np.array([
        (hi[0] if side == "left" else lo[0]) * 0.72 + centre[0] * 0.28,
        centre[1],
        lo[2] + (hi[2] - lo[2]) * 0.78])
    span = float((hi - lo).max())
    lateral = 0.80 if side == "left" else -0.80
    view = (np.array([lateral * 0.45, 0.78, 0.30]) if facing == "inner"
            else np.array([lateral, -0.50, 0.32]))
    view = view / np.linalg.norm(view)
    position = aim + view * span * 0.9
    return render_common.place_camera(
        f"af-ear-{side}-{facing}",
        {"position_m": [float(v) for v in position],
         "look_at_m": [float(v) for v in aim], "focal_mm": 70.0})


def protected_regions(obj, anchors, radii, mask_indices) -> dict:
    """The regions the mask may never touch, resolved to FACE INDICES.

    COMPLETE BY CONSTRUCTION. The protected set is the complement of the
    mask, and every unmasked face lands in exactly one named region --
    the last of them is a catch-all, so "these regions cover everything
    that is not the mask" is true by how the partition is built rather
    than by a claim. The audit found ten protected region NAMES published
    in the frozen contract with no measurement anywhere resolving them.

    Resolved by ANCHOR, not by a fraction of a bounding box. A
    box-fraction rule is what once filed the real oral opening as
    "unclassified" and then refused the scaffold for lacking one.
    """
    import numpy as np

    centres = []
    for polygon in obj.data.polygons:
        centre = polygon.center
        centres.append([centre.x, centre.y, centre.z])
    centres = np.asarray(centres, dtype=np.float64)
    world = np.array(obj.matrix_world)
    centres = centres @ world[:3, :3].T + world[:3, 3]

    masked = set(int(i) for i in mask_indices)
    remaining = [i for i in range(len(obj.data.polygons)) if i not in masked]
    out, taken = {}, set()

    def claim(name, test):
        rows = [i for i in remaining
                if i not in taken and bool(test(centres[i]))]
        taken.update(rows)
        out[name] = sorted(rows)

    for name, key in (("eye-left", "LeftEye"), ("eye-right", "RightEye")):
        centre = anchors.get(key)
        radius = radii.get(key)
        if centre is None or not radius:
            out[name] = []
            continue
        centre = np.asarray(centre, dtype=np.float64)
        reach = float(radius) * SOCKET_RADIUS_MULTIPLE
        claim(name, lambda p, c=centre, r=reach:
              float(np.linalg.norm(p - c)) <= r)

    mouth = [np.asarray(anchors[k], dtype=np.float64)
             for k in ("Beeruz_Tongue", "Beeruz_TeethUpper",
                       "Beeruz_TeethLower") if k in anchors]
    if mouth:
        claim("mouth", lambda p, pts=mouth: any(
            float(np.linalg.norm(p - q)) <= MOUTH_REACH_M for q in pts))
    else:
        out["mouth"] = []

    lowest = float(centres[:, 2].min())
    claim("neck", lambda p, z=lowest: float(p[2]) <= z + NECK_REACH_M)

    lo, hi = centres.min(axis=0), centres.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    claim("ear-blade-left", lambda p, l=lo, s=span:
          float((p[0] - l[0]) / s[0]) > 0.72
          and float((p[2] - l[2]) / s[2]) > 0.45)
    claim("ear-blade-right", lambda p, l=lo, s=span:
          float((p[0] - l[0]) / s[0]) < 0.28
          and float((p[2] - l[2]) / s[2]) > 0.45)

    # The catch-all. Skull, brow, cheeks and muzzle are all here, and
    # naming it honestly beats four box rules pretending to be anatomy.
    out["other-head-surface"] = sorted(i for i in remaining
                                       if i not in taken)

    covered = sorted(i for rows in out.values() for i in rows)
    return {
        "regions": out,
        "counts": {name: len(rows) for name, rows in sorted(out.items())},
        "masked_faces": len(masked),
        "protected_faces": len(covered),
        "total_faces": len(obj.data.polygons),
        "complete": len(covered) + len(masked) == len(obj.data.polygons),
        "disjoint": len(covered) == len(set(covered)),
        "overlaps_mask": sorted(set(covered) & masked),
        "resolved_by": ("anchors -- the eyeball objects, the tongue and "
                        "teeth, the lowest faces for the neck -- with one "
                        "named catch-all so the partition is complete by "
                        "construction"),
    }


def calibration_render(out_dir, operation, resolution):
    """One known triangle, same treatment, for the antialias width.

    The verifier reads this image, measures how wide the red-to-grey
    blend is, and uses THAT to erode and dilate the projected mask. The
    point is that the tolerance comes from the renderer's own behaviour
    on a shape whose exact silhouette is known, rather than from a
    threshold picked once Lord Z's numbers were on screen.
    """
    import bmesh
    import bpy
    from mathutils import Vector

    mesh = bpy.data.meshes.new("af_calibration")
    verts = [list(p) for p in CALIBRATION_TRIANGLE] +         [list(p) for p in CALIBRATION_SLIVER]
    mesh.from_pydata(verts, [], [[0, 1, 2], [3, 4, 5]])
    mesh.update()
    obj = bpy.data.objects.new("af_calibration", mesh)
    bpy.context.scene.collection.objects.link(obj)
    paint_mask(obj, [0, 1], base=RED, mask=RED)

    camera = render_common.place_camera(
        "af-calibration",
        {"position_m": [0.0, -CALIBRATION_DISTANCE_M, 0.0],
         "look_at_m": [0.0, 0.0, 0.0], "focal_mm": 70.0})
    bpy.context.view_layer.update()

    hidden = []
    for other in bpy.data.objects:
        if other.type == "MESH" and other.name != obj.name:
            hidden.append((other, other.hide_render))
            other.hide_render = True
    path = Path(out_dir) / f"calibration-triangle-{operation}.png"
    block = render_common.render_to(
        path, camera, treatment="clay", allow_list=[obj.name],
        subject="candidate", tile="ear", subject_of={obj.name: "candidate"})
    for other, was in hidden:
        other.hide_render = was

    row = {
        "path": str(path),
        "camera": dump_camera(camera, resolution),
        "triangle_world_m": [list(p) for p in CALIBRATION_TRIANGLE]
                            + [list(p) for p in CALIBRATION_SLIVER],
        "polygons": [[0, 1, 2], [3, 4, 5]],
        "shapes": ["a broad triangle", "a sliver the width of the frill"],
        "block": block,
        "why": ("a known silhouette rendered by the same treatment; the "
                "verifier measures the edge blend here and applies it to "
                "the mask, so the tolerance is the renderer's, not mine"),
    }
    bpy.data.objects.remove(obj, do_unlink=True)
    return row


def paint_mask(obj, indices, *, base=GREY, mask=RED):
    """Two material slots: the mask, and everything else."""
    import bpy

    obj.data.materials.clear()
    for name, colour in (("af_base", base), ("af_mask", mask)):
        material = bpy.data.materials.new(name)
        material.use_nodes = False
        material.diffuse_color = colour
        obj.data.materials.append(material)
    wanted = set(int(i) for i in indices)
    slots = [1 if p.index in wanted else 0 for p in obj.data.polygons]
    obj.data.polygons.foreach_set("material_index", slots)
    obj.data.update()


def flat_scene(resolution):
    """Unlit, flat material colour, dark background."""
    scene = render_common.configure_scene(treatment="clay",
                                          resolution=resolution)
    shading = scene.display.shading
    shading.type = "SOLID"
    shading.light = "FLAT"
    shading.color_type = "MATERIAL"
    shading.show_shadows = False
    shading.show_cavity = False
    scene.world.color = (0.05, 0.05, 0.06)
    return {
        "engine": str(scene.render.engine),
        "light": str(shading.light),
        "color_type": str(shading.color_type),
        "show_shadows": bool(shading.show_shadows),
        "show_cavity": bool(shading.show_cavity),
        "world_color": [round(float(c), 6) for c in scene.world.color],
        "resolution": [int(scene.render.resolution_x),
                       int(scene.render.resolution_y)],
        "resolution_percentage": int(scene.render.resolution_percentage),
        "film_transparent": bool(scene.render.film_transparent),
        "read_back_from": ("bpy scene state AFTER configuration, not from "
                           "the values that were requested"),
    }


# --- the stage -----------------------------------------------------------

def disposable_head(job):
    """The head the mask was authored against, cut from a COPY."""
    import bmesh
    import bpy
    from mathutils import Vector

    contract = retopo_head.load_contract(job["repo_root"])
    reconciled = contract["interfaces"]["neck"][
        "reconciled_into_candidate_frame"]
    point = np.array(reconciled["centroid_m"], dtype=np.float64)
    normal = np.array(reconciled["normal"], dtype=np.float64)

    candidate_path = Path(job["candidate"]["path"])
    cand_sha, cand_bytes = common.sha256_file(candidate_path)
    if cand_sha != job["candidate"]["sha256"]:
        raise common.JobError(
            f"the candidate hashes {cand_sha}; the job binds "
            f"{job['candidate']['sha256']}")

    bpy.ops.wm.open_mainfile(filepath=str(candidate_path), load_ui=False)
    preserved = ("LeftEye", "RightEye", "Beeruz_TeethUpper",
                 "Beeruz_TeethLower", "Beeruz_Tongue")
    body = next((o for o in bpy.data.objects
                 if o.type == "MESH" and o.name not in preserved), None)
    if body is None:
        raise common.JobError("the candidate has no body mesh")

    head = body.copy()
    head.data = body.data.copy()
    head.name = "af_t4_head"
    head.data.name = "af_t4_head"
    bpy.context.scene.collection.objects.link(head)
    mesh = bmesh.new()
    mesh.from_mesh(head.data)
    bmesh.ops.bisect_plane(
        mesh, geom=list(mesh.verts) + list(mesh.edges) + list(mesh.faces),
        plane_co=Vector([float(v) for v in point]),
        plane_no=Vector([float(v) for v in normal]),
        clear_inner=True, clear_outer=False)
    mesh.to_mesh(head.data)
    mesh.free()
    head.data.update()
    body.hide_render = True
    body.hide_viewport = True
    return head, {"path": str(candidate_path), "sha256": cand_sha,
                  "bytes": cand_bytes}


def run(job: dict) -> dict:
    """`export-t4`: raw mesh, raw cameras, overlays. Judges nothing."""
    import bpy
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z t4_export")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "t4-export"
    out_dir.mkdir(parents=True, exist_ok=True)

    head, candidate = disposable_head(job)

    # WHICH MASK IS RENDERED IS THE CALLER'S DECISION AND IS RECORDED.
    # This was hard-wired to v1. A render whose subject is implicit is a
    # render that can silently show the wrong thing, which is how a
    # "selected" overlay once came out plain grey.
    version = str(job.get("mask_version") or "").strip()
    if version not in ("v1", "v2"):
        raise common.JobError(
            f"mask_version must be 'v1' or 'v2', not {version!r}; the "
            f"overlay must say which mask it shows")
    mask_path = (Path(job["repo_root"]) / "contracts" / "components"
                 / "lord-z" / f"ear-ornament-removal-{version}.json")
    mask = json.loads(mask_path.read_text(encoding="utf-8"))
    indices = sorted({int(i) for row in mask["sides"].values()
                      for i in row["polygon_indices"]})
    if not indices:
        raise common.JobError(
            f"{mask_path.name} selects NO polygons; an empty selection "
            f"paints nothing and would render a plain grey head")

    resolution = render_common.BOARD_RESOLUTION
    settings = flat_scene(resolution)
    paint_mask(head, indices)

    cameras, boards = {}, {}
    for side, facing in EAR_VIEWS:
        camera = ear_camera(head, side, facing)
        cameras[camera.name] = dump_camera(camera, resolution)
        path = out_dir / f"overlay-{side}-{facing}-{operation}.png"
        if path.exists():
            raise common.JobError(f"{path} already exists")
        boards[f"{side}|{facing}"] = {
            "path": str(path),
            "camera": camera.name,
            "block": render_common.render_to(
                path, camera, treatment="clay", allow_list=[head.name],
                subject="candidate", tile="ear",
                subject_of={head.name: "candidate"}),
        }

    calibration = calibration_render(out_dir, operation, resolution)

    anchors, radii = {}, {}
    for name in ("LeftEye", "RightEye", "Beeruz_TeethUpper",
                 "Beeruz_TeethLower", "Beeruz_Tongue"):
        other = bpy.data.objects.get(name)
        if other is None:
            continue
        points = retopo_head.world_points(other)
        anchors[name] = [float(v) for v in points.mean(axis=0)]
        if name in ("LeftEye", "RightEye"):
            extent = points.max(axis=0) - points.min(axis=0)
            radii[name] = float(extent.max()) / 2.0
    protected = protected_regions(head, anchors, radii, indices)
    if not protected["complete"] or protected["overlaps_mask"]:
        raise common.JobError(
            f"the protected partition is incomplete or overlaps the mask: "
            f"complete={protected['complete']} "
            f"overlaps={protected['overlaps_mask'][:8]}")

    mesh_dump = dump_mesh(head, candidate=candidate)
    protected["bound_to_topology_digest"] = mesh_dump["topology_digest"]
    mesh_file = out_dir / f"mesh-{operation}.json"
    common.write_json_lf(mesh_file, mesh_dump, exclusive=True)
    camera_file = out_dir / f"cameras-{operation}.json"
    common.write_json_lf(camera_file, {"cameras": cameras,
                                       "render_settings": settings},
                         exclusive=True)

    receipt = {
        "schema": RECEIPT_SCHEMA, "avatar_id": job["avatar_id"],
        "lineage_id": job["lineage_id"], "action": job["action"],
        "component": job["component"], "instrument": INSTRUMENT,
        "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation,
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": common.hashlib.sha256(
            owner.encode("utf-8")).hexdigest(),
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "candidate": candidate,
        "mask": {"path": str(mask_path),
                 "version": version,
                 "sha256": common.sha256_file(mask_path)[0],
                 "polygons": len(indices),
                 "per_side": {side: len(row["polygon_indices"])
                              for side, row in
                              sorted(mask["sides"].items())},
                 "coordinate_digests": {
                     side: row.get("coordinate_digest")
                     for side, row in sorted(mask["sides"].items())}},
        "mesh_dump": {"path": str(mesh_file),
                      "sha256": common.sha256_file(mesh_file)[0],
                      "vertices": mesh_dump["vertex_count"],
                      "polygons": mesh_dump["polygon_count"],
                      "topology_digest": mesh_dump["topology_digest"],
                      "source_candidate_sha256": candidate["sha256"],
                      "object": mesh_dump["object"]},
        "camera_dump": {"path": str(camera_file),
                        "sha256": common.sha256_file(camera_file)[0],
                        "cameras": sorted(cameras)},
        "render_settings_read_back": settings,
        "calibration": calibration,
        "protected_regions": protected,
        "camera_contract": str(
            Path(job["repo_root"]) / "contracts" / "components" / "lord-z"
            / "ear-detail-cameras.json"),
        "boards": boards,
        "judges": ("NOTHING. The overlays are for Gary to look at; the "
                   "geometry change is verified exactly by "
                   "factory/qa/facemultiset.py. The former pixel "
                   "verifier is RETIRED_WRONG_ABSTRACTION_NOT_"
                   "PRODUCTION_AUTHORITY."),
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


# ----------------------------------------------------------------------
# THE REMOVAL, ON A DISPOSABLE COPY ONLY
# ----------------------------------------------------------------------

def load_mask(job):
    """The frozen mask named by the job, resolved to indices."""
    version = str(job.get("mask_version") or "").strip()
    if version not in ("v1", "v2"):
        raise common.JobError(
            f"mask_version must be 'v1' or 'v2', not {version!r}")
    path = (Path(job["repo_root"]) / "contracts" / "components" / "lord-z"
            / f"ear-ornament-removal-{version}.json")
    mask = json.loads(path.read_text(encoding="utf-8"))
    indices = sorted({int(i) for row in mask["sides"].values()
                      for i in row["polygon_indices"]})
    if not indices:
        raise common.JobError(
            f"{path.name} selects NO polygons; sha256('[]') is a "
            f"well-formed digest for an empty selection and this refuses "
            f"it by value")
    return version, path, mask, indices


def delete_faces(obj, indices):
    """Delete exactly these polygons. Indices are read BEFORE mutation.

    The identity used afterwards is never an index. Blender renumbers
    vertices and polygons the moment geometry is removed, and a gate that
    kept using the old numbers once reported 8,310 faces deleted while
    deleting 144. So indices are used at the instant of deletion and
    never again: everything downstream compares COORDINATES.
    """
    import bmesh
    import bpy

    mesh = obj.data
    wanted = sorted({int(i) for i in indices})
    last = len(mesh.polygons) - 1
    outside = [i for i in wanted if i < 0 or i > last]
    if outside:
        raise common.JobError(
            f"the mask names polygons outside the mesh (0..{last}): "
            f"{outside[:8]}")

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    doomed = [bm.faces[i] for i in wanted]
    if len(doomed) != len(wanted):
        raise common.JobError("the mask did not resolve to distinct faces")
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return len(wanted)


def run_removal(job: dict) -> dict:
    """`remove-t4`: dump BEFORE, delete the frozen mask, dump AFTER.

    Both dumps come from ONE disposable mesh in ONE process, so the
    comparison cannot drift between runs. Nothing is saved: the
    candidate .blend is opened read-only and no .blend is ever written.
    The verdict is not reached here -- it is reached host-side by
    factory/qa/facemultiset.py, which renders nothing.
    """
    import bpy
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z t4_removal")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "t4-removal"
    out_dir.mkdir(parents=True, exist_ok=True)

    head, candidate = disposable_head(job)
    version, mask_path, mask, indices = load_mask(job)

    before = dump_mesh(head, candidate=candidate)
    before_file = out_dir / f"mesh-before-{operation}.json"
    common.write_json_lf(before_file, before, exclusive=True)

    anchors, radii = {}, {}
    for name in ("LeftEye", "RightEye", "Beeruz_TeethUpper",
                 "Beeruz_TeethLower", "Beeruz_Tongue"):
        other = bpy.data.objects.get(name)
        if other is None:
            continue
        points = retopo_head.world_points(other)
        anchors[name] = [float(v) for v in points.mean(axis=0)]
        if name in ("LeftEye", "RightEye"):
            extent = points.max(axis=0) - points.min(axis=0)
            radii[name] = float(extent.max()) / 2.0
    protected = protected_regions(head, anchors, radii, indices)
    if not protected["complete"] or protected["overlaps_mask"]:
        raise common.JobError(
            f"the protected partition is incomplete or overlaps the mask: "
            f"complete={protected['complete']} "
            f"overlaps={protected['overlaps_mask'][:8]}")

    deleted = delete_faces(head, indices)

    after = dump_mesh(head, candidate=candidate)
    after_file = out_dir / f"mesh-after-{operation}.json"
    common.write_json_lf(after_file, after, exclusive=True)

    resolution = render_common.BOARD_RESOLUTION
    settings = flat_scene(resolution)
    paint_mask(head, [])                       # uniform clay, nothing red
    cameras, boards = {}, {}
    for side, facing in EAR_VIEWS:
        camera = ear_camera(head, side, facing)
        cameras[camera.name] = dump_camera(camera, resolution)
        path = out_dir / f"removed-{side}-{facing}-{operation}.png"
        if path.exists():
            raise common.JobError(f"{path} already exists")
        boards[f"{side}|{facing}"] = {
            "path": str(path), "camera": camera.name,
            "block": render_common.render_to(
                path, camera, treatment="clay", allow_list=[head.name],
                subject="candidate", tile="ear",
                subject_of={head.name: "candidate"}),
        }

    camera_file = out_dir / f"cameras-{operation}.json"
    common.write_json_lf(camera_file, cameras, exclusive=True)

    receipt = {
        "schema": "af-lord-z-t4-removal/1",
        "action": "remove-t4",
        "instrument": INSTRUMENT,
        "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation,
        "avatar_id": job.get("avatar_id"),
        "component": job.get("component"),
        "lineage_id": job.get("lineage_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "candidate": candidate,
        "mask": {"path": str(mask_path), "version": version,
                 "sha256": common.sha256_file(mask_path)[0],
                 "polygons": len(indices),
                 "per_side": {side: len(row["polygon_indices"])
                              for side, row in sorted(mask["sides"].items())},
                 "coordinate_digests": {
                     side: row.get("coordinate_digest")
                     for side, row in sorted(mask["sides"].items())}},
        "faces_named_by_the_mask": len(indices),
        "faces_deleted_by_the_operator": deleted,
        "before": {"path": str(before_file),
                   "sha256": common.sha256_file(before_file)[0],
                   "vertices": before["vertex_count"],
                   "polygons": before["polygon_count"],
                   "edges": before["edge_count"],
                   "topology_digest": before["topology_digest"]},
        "after": {"path": str(after_file),
                  "sha256": common.sha256_file(after_file)[0],
                  "vertices": after["vertex_count"],
                  "polygons": after["polygon_count"],
                  "edges": after["edge_count"],
                  "topology_digest": after["topology_digest"]},
        "protected_regions": protected,
        "camera_dump": {"path": str(camera_file),
                        "sha256": common.sha256_file(camera_file)[0],
                        "cameras": sorted(cameras)},
        "render_settings_read_back": settings,
        "boards": boards,
        "judges": ("NOTHING. The images are for Gary to look at. The "
                   "verdict on this removal is reached host-side by "
                   "factory/qa/facemultiset.py from the two mesh dumps, "
                   "and nothing here is a gate."),
        "disposable": ("the head is a COPY cut in memory; the candidate "
                       ".blend is opened read-only and no .blend is "
                       "written by this action"),
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
