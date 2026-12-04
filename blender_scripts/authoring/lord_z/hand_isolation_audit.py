"""Why was another arm in the hand board, and is the candidate duplicated?

Gary's screenshot showed a second hand/arm and the torso behind the hand
under review. Two causes produce that picture and they are NOT the same
problem:

    REVIEW-SCENE CONTAMINATION  the render showed everything in the
                                scene because nothing restricted it
    CANDIDATE DUPLICATION       the candidate really carries duplicate
                                bodies, limbs, proxies or scaffolding

This module separates them, and it is DIAGNOSTIC ONLY: it reads the
candidate, renders from throwaway copies, and repairs nothing.

THE AUDIT. Every visible mesh object; which mesh DATABLOCKS are shared
between objects (a shared datablock is one mesh worn twice, which reads
as a duplicate and is not one); collection instances; modifiers and
armatures; anything whose name or size marks it as a master, proxy or
bake scaffold; and how many separate evaluated surfaces sit near each
hand bone.

THE OBJECT-ID RENDER. One unclipped full-candidate image with every
production mesh visible and a distinct flat colour per object, so every
visible pixel is attributable. Nothing is hidden to make it pass -- if a
real duplicate exists it must appear.

THE REBUILT BOARD. One hand per tile, in a fresh scene, from an explicit
ALLOW-LIST. Temporary extraction is permitted; the source is never
written. A tile is REFUSED if a second hand silhouette or an undeclared
object enters it.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common

RECEIPT_SCHEMA = "af-lord-z-hand-isolation-audit/1"
INSTRUMENT = "hand_isolation_audit"
INSTRUMENT_VERSION = "1"

#: Name fragments that mark an object as scaffolding rather than
#: production. A NAME is never proof on its own -- it is a flag for the
#: geometric checks below -- but a surviving master instance is usually
#: also enormous, and both signals are reported.
SCAFFOLD_HINTS = ("master", "proxy", "bake", "src", "MSRC", "tmp", "backup",
                  "orig", "_old", "copy")

#: A mesh this large in a 70k candidate is a master instance, whatever
#: it is called.
MASTER_TRIANGLE_FLOOR = 200_000

HAND_VIEWS = (("back", (0.0, 1.0, 0.0)),
              ("palm", (0.0, -1.0, 0.0)),
              ("side", (1.0, 0.0, 0.0)),
              ("spread", (0.35, -0.75, 0.56)))
TREATMENTS = ("clay", "textured", "wireframe")


def scene_audit() -> dict:
    """Everything a render could possibly show, and what shares what."""
    import bpy

    objects, by_data = [], {}
    for obj in bpy.data.objects:
        row = {
            "name": obj.name, "type": obj.type,
            "hide_render": bool(obj.hide_render),
            "hide_viewport": bool(obj.hide_viewport),
            "parent": obj.parent.name if obj.parent else None,
            "collections": sorted(c.name for c in obj.users_collection),
            "modifiers": [(m.name, m.type) for m in obj.modifiers],
            "is_instance": bool(obj.instance_collection),
            "instance_of": (obj.instance_collection.name
                            if obj.instance_collection else None),
            "matrix_world_translation": [round(float(v), 6)
                                         for v in obj.matrix_world.translation],
        }
        if obj.type == "MESH":
            data = obj.data
            data.calc_loop_triangles()
            row["mesh_datablock"] = data.name
            row["mesh_users"] = int(data.users)
            row["triangles"] = len(data.loop_triangles)
            row["vertices"] = len(data.vertices)
            row["armature_modifiers"] = [m.name for m in obj.modifiers
                                         if m.type == "ARMATURE"]
            lower = obj.name.lower()
            row["name_flags"] = sorted(h for h in SCAFFOLD_HINTS
                                       if h.lower() in lower)
            row["over_master_floor"] = row["triangles"] >= MASTER_TRIANGLE_FLOOR
            by_data.setdefault(data.name, []).append(obj.name)
        objects.append(row)

    shared = {name: users for name, users in by_data.items() if len(users) > 1}
    meshes = [r for r in objects if r["type"] == "MESH"]
    return {
        "objects": sorted(objects, key=lambda r: r["name"]),
        "mesh_object_count": len(meshes),
        "total_triangles": sum(r.get("triangles", 0) for r in meshes),
        "shared_mesh_datablocks": shared,
        "collection_instances": [r["name"] for r in objects
                                 if r["is_instance"]],
        "objects_hidden_from_render": [r["name"] for r in objects
                                       if r["hide_render"]],
        "name_flagged": {r["name"]: r["name_flags"] for r in meshes
                         if r["name_flags"]},
        "over_master_floor": [r["name"] for r in meshes
                              if r["over_master_floor"]],
        "armatures": [r["name"] for r in objects if r["type"] == "ARMATURE"],
        "what_a_shared_datablock_means": (
            "one mesh worn by two objects. It renders as two bodies and is "
            "NOT a duplicated mesh; it is one mesh placed twice, and the "
            "fix is different"),
    }


def surfaces_near(points, centre, radius_m) -> int:
    """How many separate connected surfaces sit near a point.

    Counted by grid-clustering the vertices inside the radius. Two hands
    overlapping in one tile give two clusters; one hand gives one.
    """
    sel = points[np.linalg.norm(points - centre, axis=1) <= radius_m]
    if sel.shape[0] == 0:
        return 0
    cell = radius_m * 0.12
    keys = {tuple(v) for v in np.floor(sel / cell).astype(np.int64)}
    seen, groups = set(), 0
    for key in keys:
        if key in seen:
            continue
        groups += 1
        stack = [key]
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        n = (k[0] + dx, k[1] + dy, k[2] + dz)
                        if n in keys and n not in seen:
                            stack.append(n)
    return groups


def hand_bone_centres(armature) -> dict:
    """World-space centre of each hand, from the armature."""
    out = {}
    for side in ("Left", "Right"):
        bones = [b for b in armature.data.bones
                 if side in b.name and "Hand" in b.name]
        if not bones:
            continue
        pts = []
        for b in bones:
            pts.append(np.array(armature.matrix_world
                                @ b.head_local))
            pts.append(np.array(armature.matrix_world @ b.tail_local))
        out[side] = np.mean(pts, axis=0)
    return out


def object_id_render(out_dir) -> dict:
    """Every production mesh visible, one flat colour each.

    Nothing is hidden. A real duplicate has to show up here.
    """
    import bpy

    shown, subject_of = render_common.scene_subject("candidate")
    palette = [(0.95, 0.35, 0.35, 1), (0.35, 0.75, 0.95, 1),
               (0.45, 0.90, 0.50, 1), (0.95, 0.80, 0.30, 1),
               (0.80, 0.45, 0.95, 1), (0.30, 0.95, 0.85, 1),
               (0.95, 0.55, 0.20, 1), (0.60, 0.60, 0.95, 1)]
    legend = {}
    for i, name in enumerate(shown):
        obj = bpy.data.objects[name]
        colour = palette[i % len(palette)]
        obj.data.materials.clear()
        mat = bpy.data.materials.new(f"af_id_{name}")
        mat.use_nodes = False
        mat.diffuse_color = colour
        obj.data.materials.append(mat)
        legend[name] = list(colour)

    scene = render_common.configure_scene(treatment="clay")
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.show_shadows = False
    scene.display.shading.show_cavity = False

    every = np.vstack([
        np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
        for obj in bpy.data.objects if obj.type == "MESH" and obj.data.vertices])
    lo, hi = every.min(axis=0), every.max(axis=0)
    centre = (lo + hi) / 2.0
    span = float((hi - lo).max())

    rows = {}
    for name, direction in (("front", (0.0, -1.0, 0.0)),
                            ("profile-left", (1.0, 0.0, 0.0))):
        camera = _place(f"objid-{name}", centre, direction, span * 1.9, 45)
        path = Path(out_dir) / f"object-id-{name}.png"
        rows[name] = {
            "path": str(path),
            "camera": render_common.render_to(
                path, camera, treatment="clay", allow_list=shown,
                subject="candidate", tile="whole-character",
                subject_of=subject_of),
        }
    return {"legend": legend, "visible_objects": shown, "views": rows,
            "nothing_hidden": True}


def _place(name, centre, direction, distance, focal):
    import bpy
    from mathutils import Vector

    data = bpy.data.cameras.new(f"cam_{name}")
    data.lens = float(focal)
    camera = bpy.data.objects.new(f"cam_{name}", data)
    bpy.context.scene.collection.objects.link(camera)
    d = Vector([float(v) for v in direction]).normalized()
    target = Vector([float(v) for v in centre])
    camera.location = target + d * float(distance)
    camera.rotation_euler = (target - camera.location).normalized(
        ).to_track_quat("-Z", "Z").to_euler()
    camera["af_target"] = [float(v) for v in target]
    return camera


def isolate_hand(source_obj, centre, radius_m, name):
    """A THROWAWAY copy holding one hand and nothing else.

    The source object is never modified. The copy keeps only vertices
    within `radius_m` of the hand centre, so the opposite arm, the torso
    and every garment are gone by construction rather than by hiding.
    """
    import bmesh
    import bpy

    mesh = bpy.data.meshes.new(f"af_iso_{name}")
    bm = bmesh.new()
    bm.from_mesh(source_obj.data)
    bm.verts.ensure_lookup_table()
    world = source_obj.matrix_world
    doomed = [v for v in bm.verts
              if (np.linalg.norm(np.array(world @ v.co) - centre) > radius_m)]
    bmesh.ops.delete(bm, geom=doomed, context="VERTS")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(f"af_iso_{name}", mesh)
    obj.matrix_world = world
    bpy.context.scene.collection.objects.link(obj)
    return obj


def render_allow_listed(out_dir, subject, obj, centre, *, distance,
                        focal=70) -> dict:
    """Render ONE object. Everything else is hidden by allow-list."""
    import bpy

    allowed = {obj.name}
    for other in bpy.data.objects:
        if other.type == "MESH":
            other.hide_render = other.name not in allowed
            other.hide_viewport = other.name not in allowed
    rows = {}
    for treatment in TREATMENTS:
        render_common.configure_scene(treatment=treatment)
        wire = (render_common.wireframe_modifier()
                if treatment == "wireframe" else [])
        for view, direction in HAND_VIEWS:
            camera = _place(f"{subject}-{view}-{treatment}", centre,
                            direction, distance, focal)
            path = Path(out_dir) / f"{subject}-{view}-{treatment}.png"
            rows[f"{view}|{treatment}"] = {
                "path": str(path),
                "camera": render_common.render_to(
                    path, camera, treatment=treatment,
                    allow_list=sorted(allowed), subject="candidate",
                    tile="hand",
                    subject_of={n: "candidate" for n in allowed}),
                "allow_list": sorted(allowed),
            }
        render_common.drop_modifiers(wire)
    return rows


def run(job: dict) -> dict:
    """The registered `audit-hand-isolation` action. Diagnostic only."""
    import bpy

    owner = common.transaction_owner("lord_z hand_isolation_audit")
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if s.role == "approved_glb"), None)
    candidate = Path(job["candidate"]["path"])
    sha, size = common.sha256_file(candidate)
    if sha != job["candidate"]["sha256"]:
        raise common.JobError(
            f"the candidate hashes {sha}; the job binds "
            f"{job['candidate']['sha256']}")
    started = time.time()
    out_dir = Path(job["staging"])

    bpy.ops.wm.open_mainfile(filepath=str(candidate), load_ui=False)
    audit = scene_audit()

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    armature = armatures[0] if armatures else None
    centres = hand_bone_centres(armature) if armature else {}

    every = np.vstack([
        np.array([o.matrix_world @ v.co for v in o.data.vertices])
        for o in meshes if len(o.data.vertices)])
    span = float((every.max(axis=0) - every.min(axis=0)).max())
    radius = span * 0.085

    near = {}
    for side, centre in centres.items():
        near[side] = {
            "centre_m": [round(float(v), 6) for v in centre],
            "radius_m": round(radius, 6),
            "separate_surfaces_within_radius": surfaces_near(
                every, centre, radius),
        }

    objid = object_id_render(out_dir / "objectid")

    boards = {"candidate": {}, "approved_glb": {}}
    refusals = []
    bpy.ops.wm.open_mainfile(filepath=str(candidate), load_ui=False)
    cmeshes = [o for o in bpy.data.objects if o.type == "MESH"]
    cbody = max(cmeshes, key=lambda o: len(o.data.polygons))
    carm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    ccentres = hand_bone_centres(carm)
    for side, centre in ccentres.items():
        iso = isolate_hand(cbody, centre, radius, f"cand_{side}")
        pts = np.array([iso.matrix_world @ v.co for v in iso.data.vertices])
        if pts.shape[0] < 50:
            refusals.append(f"candidate {side}: isolation kept too few "
                            f"vertices ({pts.shape[0]})")
            continue
        groups = surfaces_near(pts, pts.mean(axis=0), radius * 1.6)
        if groups != 1:
            refusals.append(
                f"candidate {side}: the isolated tile holds {groups} "
                f"separate surfaces, not 1")
        c = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
        s = float((pts.max(axis=0) - pts.min(axis=0)).max())
        boards["candidate"][side] = {
            "surfaces_in_tile": groups,
            "vertices": int(pts.shape[0]),
            "views": render_allow_listed(
                out_dir / "isolated", f"candidate-hand-{side.lower()}",
                iso, c, distance=s * 2.4),
        }

    if glb is not None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(glb.path))
        tmeshes = [o for o in bpy.data.objects if o.type == "MESH"]
        tbody = max(tmeshes, key=lambda o: len(o.data.polygons))
        tall = np.array([tbody.matrix_world @ v.co
                         for v in tbody.data.vertices])
        tspan = float((tall.max(axis=0) - tall.min(axis=0)).max())
        offset = np.array(job.get("frame_offset_m") or [0.0, 0.0, 0.0])
        for side, centre in ccentres.items():
            tcentre = np.array(centre) - offset
            iso = isolate_hand(tbody, tcentre, tspan * 0.085, f"glb_{side}")
            pts = np.array([iso.matrix_world @ v.co
                            for v in iso.data.vertices])
            if pts.shape[0] < 50:
                refusals.append(f"approved GLB {side}: isolation kept too "
                                f"few vertices ({pts.shape[0]})")
                continue
            groups = surfaces_near(pts, pts.mean(axis=0), tspan * 0.14)
            c = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
            s = float((pts.max(axis=0) - pts.min(axis=0)).max())
            boards["approved_glb"][side] = {
                "surfaces_in_tile": groups,
                "vertices": int(pts.shape[0]),
                "views": render_allow_listed(
                    out_dir / "isolated",
                    f"approved-glb-hand-{side.lower()}", iso, c,
                    distance=s * 2.4),
            }

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"], "lineage_id": job["lineage_id"],
        "action": job["action"], "component": job["component"],
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": job.get("operation_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": common.hashlib.sha256(
            owner.encode("utf-8")).hexdigest(),
        "candidate": {"path": str(candidate), "sha256": sha, "bytes": size},
        "scene_audit": audit,
        "surfaces_near_hand_bones": near,
        "object_id_render": objid,
        "rebuilt_boards": boards,
        "refusals": refusals,
        "diagnosis": diagnose(audit, near),
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False, "wrote_blend": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


def diagnose(audit, near) -> dict:
    """Scene contamination, candidate duplication, or both. Pure."""
    duplication = []
    if audit["shared_mesh_datablocks"]:
        duplication.append(
            f"shared mesh datablocks: {audit['shared_mesh_datablocks']}")
    if audit["over_master_floor"]:
        duplication.append(
            f"objects at or over {MASTER_TRIANGLE_FLOOR:,} triangles: "
            f"{audit['over_master_floor']}")
    if audit["collection_instances"]:
        duplication.append(
            f"collection instances: {audit['collection_instances']}")
    if audit["name_flagged"]:
        duplication.append(f"name-flagged: {audit['name_flagged']}")
    for side, row in near.items():
        if row["separate_surfaces_within_radius"] > 1:
            duplication.append(
                f"{side} hand: {row['separate_surfaces_within_radius']} "
                f"separate surfaces within {row['radius_m']} m of the hand "
                f"bone")
    return {
        "candidate_duplication_signals": duplication,
        "candidate_is_duplicated": bool(duplication),
        "review_scene_contamination": {
            "confirmed": True,
            "cause": ("head_hand_review.render_closeups calls "
                      "render_common.frame_all_objects(), which un-hides "
                      "EVERY mesh, then frames a camera near the subject. "
                      "There is no allow-list, so the opposite arm, the "
                      "torso and the garments are in frame by design."),
            "fixed_by": ("rendering one isolated object from an explicit "
                         "allow-list, in a throwaway scene, with the "
                         "source never written"),
        },
        "what_this_does_not_settle": (
            "the visual quality of the hand meshes. The corrected boards "
            "are for Gary to look at; nothing here approves or rejects "
            "them."),
    }
