"""The Lord Z measurement scene: the exact sources, imported and vouched for.

The registered `("import-sources", "source")` action. Inside the
inherited transaction it:

  1. rehashes the four snapshots the job binds (body GLB, hand4-a GLB,
     P-8k left and right blends) and refuses on any mismatch;
  2. imports each into its own collection of a fresh factory scene,
     applies object world matrices to mesh data so every vertex is in
     scene space, and offsets each SUBJECT sideways as an object
     transform so the boards can show them apart (recorded);
  3. changes NOTHING ELSE: no retopology, sculpt, rig, weld, decimate or
     material edit. Units are normalised only in the sense that the
     scene is metric at 1.0 and the assembly scale decision is RECORDED
     beside the raw stature, never applied here -- every foundation
     station is in the raw frame and stays usable in this scene;
  4. inventories geometry and materials, reports which component
     regions each subject covers at the foundation's seam stations,
     renders matched clay / textured boards from fixed cameras;
  5. saves `source-scene.blend`, files its stage report beside it, and
     writes the receipt bound to all four digests.

The receipt says `mutated_sources: false` because the snapshots are
opened read-only copies the host leased; it says `wrote_blend: true`
because the scene is the artefact.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring import stage_report
# THIS MODULE'S OWN LEASE ASSERTION. The writer census reads this import
# as the module taking the inherited transaction itself; the dispatcher's
# assertion is defence in depth, not a substitute.
from factory.supervisor.lease import assert_inherited_transaction
from blender_scripts.authoring.lord_z import common, source_board

RECEIPT_SCHEMA = "af-lord-z-source-import-receipt/1"
STAGE_NAME = "lord_z import_sources"
SCENE_NAME = "source-scene.blend"

#: role -> (collection, object prefix, sideways offset in scene metres)
SUBJECTS = {
    "full_body": ("LZ_SRC_full_body", "LZ_body", 0.0),
    "hand4a_right": ("LZ_SRC_hand4a_right", "LZ_hand4a", 3.0),
    "p8k_left": ("LZ_SRC_p8k_left", "LZ_p8kL", -3.0),
    "p8k_right": ("LZ_SRC_p8k_right", "LZ_p8kR", -6.0),
}
HAND_BONES = {"p8k_left": "LeftHand", "p8k_right": "RightHand"}


def _bpy():
    import bpy
    return bpy


def _collection(name: str):
    bpy = _bpy()
    coll = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(coll)
    return coll


def _move_to(obj, coll) -> None:
    for owner in list(obj.users_collection):
        owner.objects.unlink(obj)
    coll.objects.link(obj)


def _apply_world_to_data(obj) -> None:
    """Bake the object's world matrix into its mesh so scene space and
    data space agree; shared meshes are baked once."""
    from mathutils import Matrix
    if obj.type != "MESH" or obj.data.users != 1:
        return
    obj.data.transform(obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)


def _pack_images() -> list[dict]:
    """Every image the scene will save, and where its pixels are.

    GLB images arrive packed. A donor blend's images point at files the
    job did NOT bind (the P-8k candidates reference the predecessor's
    texture set by absolute path): this module opens no path it was not
    handed, so those are recorded EXTERNAL_NOT_BOUND with the path they
    name and left exactly as they are -- not packed, not repathed, not
    deleted. The inventory says what the scene really carries."""
    bpy = _bpy()
    rows = []
    for img in bpy.data.images:
        if img.type != "IMAGE":
            continue
        packed = img.packed_file is not None
        rows.append({"name": img.name, "size": [int(v) for v in img.size],
                     "channels": int(img.channels), "packed": packed,
                     "status": "PACKED" if packed else "EXTERNAL_NOT_BOUND",
                     "filepath": img.filepath,
                     "colorspace": img.colorspace_settings.name})
    return rows


def _mesh_summary(obj) -> dict:
    mesh = obj.data
    n = len(mesh.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(obj.matrix_world, dtype=np.float64)
    world = (m @ np.c_[co, np.ones(n)].T).T[:, :3]
    mesh.calc_loop_triangles()
    materials = []
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None:
            materials.append({"name": None})
            continue
        images = []
        if mat.use_nodes and mat.node_tree:
            for node in mat.node_tree.nodes:
                img = getattr(node, "image", None)
                if img is not None:
                    images.append(img.name)
        materials.append({"name": mat.name, "images": sorted(set(images))})
    return {
        "name": obj.name, "type": obj.type, "data": mesh.name,
        "vertices": int(n), "edges": int(len(mesh.edges)),
        "faces": int(len(mesh.polygons)), "triangles": int(len(mesh.loop_triangles)),
        "bbox_min": [float(v) for v in world.min(axis=0)] if n else None,
        "bbox_max": [float(v) for v in world.max(axis=0)] if n else None,
        "materials": materials,
        "vertex_groups": len(obj.vertex_groups),
        "shape_keys": (len(mesh.shape_keys.key_blocks) if mesh.shape_keys else 0),
        "uv_layers": [uv.name for uv in mesh.uv_layers],
        "parent": obj.parent.name if obj.parent else None,
        "modifiers": [m.type for m in obj.modifiers],
    }, world


def _armature_summary(obj) -> dict:
    m = np.array(obj.matrix_world, dtype=np.float64)
    bones = {}
    for bone in obj.data.bones:
        head = m @ np.r_[np.array(bone.head_local), 1.0]
        bones[bone.name] = {"head": [float(v) for v in head[:3]],
                            "parent": bone.parent.name if bone.parent else None}
    return {"name": obj.name, "type": obj.type, "bones": len(bones),
            "bone_heads": bones, "parent": obj.parent.name if obj.parent else None}


def _import_glb(snapshot: common.Snapshot, role: str) -> list:
    bpy = _bpy()
    coll_name, prefix, offset = SUBJECTS[role]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(snapshot.path))
    new = [o for o in bpy.data.objects if o not in before]
    if not any(o.type == "MESH" for o in new):
        raise common.JobError(f"{snapshot.source_id}: the GLB has no mesh")
    coll = _collection(coll_name)
    for obj in new:
        _apply_world_to_data(obj)
        obj.name = f"{prefix}_{obj.name}"
        _move_to(obj, coll)
    for obj in new:
        if obj.parent is None:
            obj.location.x += offset
    return new


def _append_blend(snapshot: common.Snapshot, role: str) -> list:
    """Every object of the candidate, into its own collection, through the
    data API: no operator, no name lookup from JSON."""
    bpy = _bpy()
    coll_name, prefix, offset = SUBJECTS[role]
    with bpy.data.libraries.load(str(snapshot.path), link=False) as (src, dst):
        dst.objects = list(src.objects)
    new = [o for o in dst.objects if o is not None]
    if not any(o.type == "MESH" for o in new):
        raise common.JobError(f"{snapshot.source_id}: the blend has no mesh")
    coll = _collection(coll_name)
    for obj in new:
        obj.name = f"{prefix}_{obj.name}"
        coll.objects.link(obj)
    for obj in new:
        if obj.parent is None:
            obj.location.x += offset
    return new


IMPORTERS = {
    "full_body": _import_glb,
    "hand4a_right": _import_glb,
    "p8k_left": _append_blend,
    "p8k_right": _append_blend,
}


def _inventory(subjects: dict) -> tuple[dict, dict]:
    """Per-subject object rows and the world-space vertex arrays."""
    inventory = {}
    clouds = {}
    for role, objects in subjects.items():
        coll_name, prefix, offset = SUBJECTS[role]
        rows = []
        verts = []
        tris = 0
        for obj in objects:
            if obj.type == "MESH":
                row, world = _mesh_summary(obj)
                verts.append(world)
                tris += row["triangles"]
            elif obj.type == "ARMATURE":
                row = _armature_summary(obj)
            else:
                row = {"name": obj.name, "type": obj.type,
                       "parent": obj.parent.name if obj.parent else None}
            rows.append(row)
        cloud = np.vstack(verts) if verts else np.zeros((0, 3))
        clouds[role] = cloud
        inventory[role] = {
            "collection": coll_name, "scene_offset_m": [offset, 0.0, 0.0],
            "objects": rows, "triangles": int(tris),
            "vertices": int(cloud.shape[0]),
            "bbox_min": [float(v) for v in cloud.min(axis=0)],
            "bbox_max": [float(v) for v in cloud.max(axis=0)],
        }
    return inventory, clouds


def _coverage(job: dict, inventory: dict, clouds: dict) -> dict:
    """Which subject covers which component, and whether the body has
    geometry at every measured seam station. The foundation the job
    binds is the one whose stations are checked."""
    foundation = job.get("foundation") or {}
    body = clouds["full_body"]
    z = body[:, 2] if body.shape[0] else np.zeros(0)
    stations = {}
    for iid, spec in (foundation.get("interfaces") or {}).items():
        station = spec.get("station") or {}
        z_m = station.get("z_m")
        if not isinstance(z_m, (int, float)):
            stations[iid] = {"z_m": "UNMEASURED", "vertices_within_band": None}
            continue
        band = float(spec.get("protected_band_m", 0.025))
        within = int(np.count_nonzero(np.abs(z - float(z_m)) <= band))
        stations[iid] = {"z_m": float(z_m), "band_m": band,
                         "vertices_within_band": within,
                         "status": "COVERED" if within > 0 else "EMPTY"}
    components = {}
    source_by_role = {row["role"]: row["source_id"] for row in job["snapshots"]}
    for cid, plan_sources in (job.get("component_sources") or {}).items():
        roles = [r for r, sid in source_by_role.items() if sid in plan_sources]
        seams = [iid for iid, spec in (foundation.get("interfaces") or {}).items()
                 if cid in (spec.get("between") or []) and iid in stations]
        components[cid] = {
            "subjects": roles,
            "sources": [source_by_role[r] for r in roles],
            "seam_stations": {iid: stations[iid] for iid in seams},
            "status": ("VISIBLE" if roles and all(
                stations[i].get("status") != "EMPTY" for i in seams)
                       else "NOT_VISIBLE"),
        }
    return {
        "foundation_sha256": job.get("foundation_sha256"),
        "raw_stature_m": float(z.max() - z.min()) if z.shape[0] else None,
        "assembly_scale_factor": float(job["scale_factor"]),
        "assembly_scale_applied": False,
        "why": "every foundation station is in the raw GLB frame; the "
               "stature decision is applied uniformly at assembly, not here",
        "seam_stations": stations,
        "components": components,
    }


def _boards(package: Path, job: dict, subjects: dict, inventory: dict) -> list:
    bpy = _bpy()

    def render():
        bpy.ops.render.render(write_still=True)

    out = package / "review"
    boards = []
    foundation = job.get("foundation") or {}
    body_names = {o.name for o in subjects["full_body"]}
    cameras = source_board.body_cameras(foundation.get("review_cameras") or {}, 1.0)
    if not cameras:
        inv = inventory["full_body"]
        centre = [(a + b) / 2 for a, b in zip(inv["bbox_min"], inv["bbox_max"])]
        extent = [b - a for a, b in zip(inv["bbox_min"], inv["bbox_max"])]
        cameras = source_board.orbit_cameras(centre, extent)
    boards += source_board.render_boards(out, cameras, "body", body_names,
                                         render=render)
    # the whole head, framed from the measured head-neck seam to the
    # crown: the foundation's `face` camera looks at the head-width
    # station and cuts the muzzle (inspected 2026-09-11)
    neck = ((foundation.get("interfaces") or {}).get("head-neck") or {}).get(
        "station", {}).get("z_m")
    if isinstance(neck, (int, float)):
        inv = inventory["full_body"]
        top = inv["bbox_max"][2]
        centre = [(inv["bbox_min"][0] + inv["bbox_max"][0]) / 2,
                  (inv["bbox_min"][1] + inv["bbox_max"][1]) / 2,
                  (float(neck) + top) / 2]
        span = top - float(neck)
        head_cams = source_board.orbit_cameras(centre, [span, span, span],
                                               focal_mm=85.0, distance_factor=3.4)
        head_cams = {k: v for k, v in head_cams.items()
                     if k in ("front", "three-quarter", "left", "right")}
        boards += source_board.render_boards(out, head_cams, "head", body_names,
                                             render=render)
    for role in ("hand4a_right", "p8k_left", "p8k_right"):
        inv = inventory[role]
        names = {o.name for o in subjects[role]}
        centre = [(a + b) / 2 for a, b in zip(inv["bbox_min"], inv["bbox_max"])]
        extent = [b - a for a, b in zip(inv["bbox_min"], inv["bbox_max"])]
        cams = source_board.orbit_cameras(centre, extent)
        boards += source_board.render_boards(out, cams, role.replace("_", "-"),
                                             names, render=render)
        bone = HAND_BONES.get(role)
        if bone:
            for obj in subjects[role]:
                if obj.type == "ARMATURE" and bone in obj.data.bones:
                    # frame the WHOLE hand: wrist to the middle fingertip
                    # (centred on the wrist alone, the first run cut the
                    # fingers off every close-up)
                    wrist = obj.matrix_world @ obj.data.bones[bone].head_local
                    tip_bone = obj.data.bones.get(bone.replace("Hand", "MiddleDistal"))
                    tip = (obj.matrix_world @ tip_bone.tail_local) if tip_bone else wrist
                    centre = (wrist + tip) / 2
                    span = max((tip - wrist).length * 1.6, 0.25)
                    cams = source_board.orbit_cameras(list(centre), [span, span, span],
                                                      focal_mm=85.0, distance_factor=3.0)
                    boards += source_board.render_boards(
                        out, cams, role.replace("_", "-") + "-hand", names,
                        render=render)
                    break
    all_names = {o.name for objs in subjects.values() for o in objs}
    lo = np.array([inventory[r]["bbox_min"] for r in inventory]).min(axis=0)
    hi = np.array([inventory[r]["bbox_max"] for r in inventory]).max(axis=0)
    cams = {"front": source_board.orbit_cameras(
        list((lo + hi) / 2), list(hi - lo), distance_factor=1.4)["front"]}
    boards += source_board.render_boards(out, cams, "all", all_names, render=render)
    return boards


def run(job: dict) -> dict:
    """The registered `import-sources` action."""
    owner = assert_inherited_transaction(STAGE_NAME)
    snapshots = common.require_snapshots(job)
    roles = {s.role for s in snapshots}
    missing = sorted(set(SUBJECTS) - roles)
    if missing:
        raise common.JobError(f"job lacks snapshots for roles {missing}")
    package = Path(job["package_staging"])
    if package.exists() and any(package.iterdir()):
        raise common.JobError(f"package staging {package} is not empty")
    package.mkdir(parents=True, exist_ok=True)
    started = time.time()
    bpy = _bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.name = "LordZ_Sources"

    subjects = {}
    for snap in sorted(snapshots, key=lambda s: list(SUBJECTS).index(s.role)):
        subjects[snap.role] = IMPORTERS[snap.role](snap, snap.role)
    # `matrix_world` follows `location` only after the depsgraph runs;
    # without this the inventory and every camera sit on the unshifted
    # subjects and the boards frame empty space (measured: 24 blank boards)
    bpy.context.view_layer.update()
    images = _pack_images()
    inventory, clouds = _inventory(subjects)
    coverage = _coverage(job, inventory, clouds)
    boards = _boards(package, job, subjects, inventory)

    blend = package / SCENE_NAME
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(
        blend, STAGE_NAME, extra={"action": job["action"],
                                  "component": job["component"],
                                  "snapshots": [{"source_id": s.source_id,
                                                 "sha256": s.sha256}
                                                for s in snapshots]})
    scene_sha, scene_bytes = common.sha256_file(blend)

    common.write_json_lf(package / "inventory.json", {
        "schema": "af-lord-z-source-inventory/1",
        "scene_units": {"system": scene.unit_settings.system,
                        "scale_length": float(scene.unit_settings.scale_length)},
        "subjects": inventory, "images": images,
        "blender_version": common.blender_version()})
    common.write_json_lf(package / "coverage.json", {
        "schema": "af-lord-z-source-coverage/1", **coverage})
    common.write_json_lf(package / "boards.json", {
        "schema": "af-lord-z-source-boards/1", "boards": boards})

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"],
        "lineage_id": job["lineage_id"],
        "action": job["action"],
        "component": job["component"],
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(),
        "snapshots": [{"source_id": s.source_id, "role": s.role,
                       "sha256": s.sha256, "bytes": s.bytes} for s in snapshots],
        "foundation_sha256": job.get("foundation_sha256"),
        "scale_factor": float(job["scale_factor"]),
        "scale_applied": False,
        "scene": {"path": SCENE_NAME, "sha256": scene_sha, "bytes": scene_bytes,
                  "stage_report": report_path.name},
        "members": sorted(str(p.relative_to(package)).replace("\\", "/")
                          for p in package.rglob("*") if p.is_file()),
        "subjects": {role: {"objects": len(objs), "triangles": inventory[role]["triangles"]}
                     for role, objs in subjects.items()},
        "boards": len(boards),
        "images": {row["status"]: sum(1 for r in images if r["status"] == row["status"])
                   for row in images},
        "coverage_status": {cid: row["status"]
                            for cid, row in coverage["components"].items()},
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False,
        "wrote_blend": True,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
