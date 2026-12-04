# -*- coding: utf-8 -*-
"""UNITY EXPORT of the bound whole-character candidate: the FBX Unity will read,
and proof of what survived the trip (Gary 2026-09-22: "integrate and verify
through Unity").

Same three load-bearing settings as the LB lineage's `lb_unity/u0_export.py`,
copied with their reasons: add_leaf_bones=False (no "_end" bones for Unity's
humanoid mapper to guess at), bake_space_transform=False (baking the axis
conversion rotates the rest pose relative to the skin), use_armature_deform_only=
False (Unity still maps and aims bones that own no vertex); path_mode STRIP
because the atlas is a packed image the bridge binds from the manifest's
texture list, and COPY tried to copy packed pixels into an .fbm folder and
failed (run 085457Z). The FBX is imported
back into an empty scene and MEASURED: bone count and names, mesh vertex and
triangle counts, material and UV layer names, vertex-group count -- every
claim below is read off the artefact, never off the file it was made from.
The textures Unity needs (the base-colour atlas Gary accepted and the master's
PBR maps) are written beside the FBX as PNGs with their pixel hashes.

WHAT THIS WRITES: the FBX, the texture PNGs, a round-trip report and the
receipt, all inside its own namespace. The bound candidate file is not written.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

# THIS MODULE'S OWN LEASE ASSERTION (the writer census reads this import).
from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common

RECEIPT_SCHEMA = "af-lord-z-unity-export/1"
INSTRUMENT = "unity_export"
INSTRUMENT_VERSION = "1"
DELIVERABLE = "lord-z-v1-unity.fbx"
EXPORT_SETTINGS = {
    "use_selection": True, "use_visible": False, "use_active_collection": False,
    "global_scale": 1.0, "apply_unit_scale": True, "apply_scale_options": "FBX_SCALE_NONE",
    "use_space_transform": True, "bake_space_transform": False,
    "object_types": {"ARMATURE", "MESH"}, "use_mesh_modifiers": False, "mesh_smooth_type": "FACE",
    "use_subsurf": False, "use_mesh_edges": False, "use_tspace": False, "use_triangles": False, "use_custom_props": False,
    "add_leaf_bones": False, "primary_bone_axis": "Y", "secondary_bone_axis": "X", "use_armature_deform_only": False,
    "armature_nodetype": "NULL", "bake_anim": False, "path_mode": "STRIP", "embed_textures": False, "batch_mode": "OFF",
    "axis_forward": "-Z", "axis_up": "Y",
}


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _survey(objects, rig) -> dict:
    meshes = {}
    for name, obj in sorted(objects.items()):
        me = obj.data; me.calc_loop_triangles()
        keys = me.shape_keys
        meshes[name] = {"vertices": len(me.vertices), "polygons": len(me.polygons), "triangles": len(me.loop_triangles),
                        "materials": [m.name for m in me.materials if m], "uv_layers": [uv.name for uv in me.uv_layers],
                        "vertex_groups": len(obj.vertex_groups), "shape_keys": [b.name for b in keys.key_blocks[1:]] if keys else []}
    bones = [b.name for b in rig.data.bones]
    return {"meshes": meshes, "mesh_count": len(meshes), "armature": rig.name, "bones": bones, "bone_count": len(bones),
            "total_vertices": sum(m["vertices"] for m in meshes.values()), "total_triangles": sum(m["triangles"] for m in meshes.values())}


def _filtered_settings(op) -> dict:
    props = set(op.get_rna_type().properties.keys())
    missing = [k for k in EXPORT_SETTINGS if k not in props]
    if missing:
        raise common.JobError("export_scene.fbx lacks properties %s in this Blender; refusing to export on defaults" % missing)
    return dict(EXPORT_SETTINGS)


def _write_textures(obj, out_dir: Path) -> dict:
    """Every image any material of the object binds, written as PNG with its pixel hash."""
    import bpy
    written = {}
    for slot in obj.material_slots:
        m = slot.material
        if m is None or not m.use_nodes:
            continue
        for node in m.node_tree.nodes:
            if node.type != "TEX_IMAGE" or node.image is None or node.image.size[0] == 0:
                continue
            im = node.image
            role = None
            for link in node.outputs[0].links:
                to = link.to_node
                sock = (link.to_socket.name or "").lower().replace(" ", "_")
                if to.type == "NORMAL_MAP":
                    role = "normal"
                elif to.type in ("SEPARATE_COLOR", "SEPRGB", "SEPARATE_RGB"):
                    role = "metallic_roughness_packed"
                elif to.type == "BSDF_PRINCIPLED":
                    role = sock
                else:
                    role = "%s:%s" % (to.type.lower(), sock)
            base = im.name.rsplit(".", 1)[0] if im.name.rsplit(".", 1)[-1].isdigit() else im.name
            path = out_dir / f"{base}.png"
            if base not in written:
                px = np.empty(len(im.pixels), dtype=np.float32); im.pixels.foreach_get(px)
                # a copy of a packed/generated image carries no pixel data (run 085437Z); the
                # pixels are written into a fresh image of the same size and colour space
                cp = bpy.data.images.new("af_export_" + base, im.size[0], im.size[1], alpha=(im.channels == 4), float_buffer=False)
                cp.colorspace_settings.name = im.colorspace_settings.name
                if im.channels == 4:
                    cp.pixels.foreach_set(px)
                else:
                    rgba = np.concatenate([px.reshape(-1, im.channels)[:, :3], np.ones((px.size // im.channels, 1), dtype=np.float32)], axis=1)
                    cp.pixels.foreach_set(rgba.ravel())
                out_dir.mkdir(parents=True, exist_ok=True)
                cp.filepath_raw = str(path); cp.file_format = "PNG"; cp.save(); bpy.data.images.remove(cp)
                written[base] = {"path": str(path), "sha256": _sha_file(path), "pixels_sha256": hashlib.sha256(px.tobytes()).hexdigest(),
                                 "size": [int(im.size[0]), int(im.size[1])], "colorspace": im.colorspace_settings.name, "roles": []}
            if role and role not in written[base]["roles"]:
                written[base]["roles"].append(role)
    return written


def run_export(job: dict) -> dict:
    import bpy
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z unity_export")
    started = time.time(); operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]); out_dir.mkdir(parents=True, exist_ok=True)
    problems, timeline = [], []
    def mark(what): timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    subject = Path(job["subject"]["path"]); subject_sha, subject_bytes = common.sha256_file(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the named bound candidate: %s" % subject_sha)
    bind_receipt = Path(job["bind_receipt"]); bind = json.loads(bind_receipt.read_text(encoding="utf-8"))
    #: the stage that produced this subject: the bind, or any correction stage downstream of it
    CHAIN_VERDICTS = ("RIG_BOUND_AWAITING_GARY", "HANDS_CORRECTED_AWAITING_GARY", "BODY_CORRECTED_AWAITING_GARY",
                      "HANDS_SCULPTED_AWAITING_GARY", "CORRECTIVES_AUTHORED_AWAITING_UNITY",
                      # rig-bind -> hand-integration -> wrist-corrected -> wrist-cuff-rebuild:
                      # a correction stage downstream of the bind that keeps the armature
                      # and binding (its objects/rig-unchanged gate) and names its output
                      "CUFF_REBUILD_CANDIDATE_BUILT")
    if bind.get("output", {}).get("sha256") != subject_sha or bind.get("verdict") not in CHAIN_VERDICTS:
        raise common.JobError("the receipt does not name this subject as its output with a chain verdict %s (got %r)" % (CHAIN_VERDICTS, bind.get("verdict")))

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    rig = bpy.data.objects.get(bind["output"]["armature"]); cand = bpy.data.objects.get("af_candidate")
    if rig is None or rig.type != "ARMATURE" or cand is None or cand.type != "MESH":
        raise common.JobError("the bound candidate lacks its armature or af_candidate")
    if cand.parent is not rig or not any(m.type == "ARMATURE" and m.object is rig for m in cand.modifiers):
        raise common.JobError("af_candidate is not bound to the armature")
    # rest pose, no transforms baked into anything
    for b in rig.pose.bones:
        b.rotation_euler = (0.0, 0.0, 0.0); b.location = (0.0, 0.0, 0.0); b.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    cand_name = cand.name
    before = _survey({cand_name: cand}, rig)
    used = set()
    for v in cand.data.vertices:
        for g in v.groups:
            if g.weight > 0.0:
                used.add(g.group)
    # an FBX skin carries one cluster per BONE; a weighted vertex group that
    # names no bone (af_integration_donor, af_protect: hand-integration's flag
    # groups) cannot survive and is not a deformation -- it is named, not counted
    bone_set = {b.name for b in rig.data.bones}
    used_names = {cand.vertex_groups[g].name for g in used}
    non_bone_groups = sorted(n for n in used_names if n not in bone_set)
    before_nonempty_groups = len(used_names) - len(non_bone_groups)
    textures = _write_textures(cand, out_dir / "textures")
    mark("textures: %s" % sorted(textures))

    fbx = out_dir / DELIVERABLE
    for o in bpy.data.objects:
        o.select_set(False)
    rig.select_set(True); cand.select_set(True); bpy.context.view_layer.objects.active = rig
    settings = _filtered_settings(bpy.ops.export_scene.fbx)
    bpy.ops.export_scene.fbx(filepath=str(fbx), **settings)
    fbx_sha = _sha_file(fbx); fbx_bytes = fbx.stat().st_size
    mark("exported %d bytes" % fbx_bytes)

    # ---- the round trip: read the artefact back into an empty scene and measure it ----
    bpy.ops.wm.read_homefile(use_empty=True)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.import_scene.fbx(filepath=str(fbx), use_manual_orientation=False, use_anim=False, ignore_leaf_bones=False, automatic_bone_orientation=False)
    rigs = [o for o in bpy.data.objects if o.type == "ARMATURE"]; meshes = {o.name: o for o in bpy.data.objects if o.type == "MESH"}
    if len(rigs) != 1:
        problems.append("the round trip found %d armatures" % len(rigs))
    after = _survey(meshes, rigs[0]) if rigs else {"bones": [], "bone_count": 0, "meshes": {}, "mesh_count": len(meshes), "total_vertices": 0, "total_triangles": 0}
    checks = {
        "bone_count": (before["bone_count"], after["bone_count"]),
        "bone_names": before["bones"] == after["bones"],
        "leaf_bones_added": [b for b in after["bones"] if b.endswith("_end")],
        "mesh_count": (1, after["mesh_count"]),
        "triangles": (before["total_triangles"], after["total_triangles"]),
        # the exporter drops EMPTY groups (14 finger bones own no vertex on this candidate);
        # only groups that carry weight must survive
        "vertex_groups": (before_nonempty_groups, next(iter(after["meshes"].values()))["vertex_groups"] if after["meshes"] else 0),
        "empty_groups_dropped_by_exporter": before["meshes"][cand_name]["vertex_groups"] - before_nonempty_groups - len(non_bone_groups),
        "weighted_non_bone_groups_not_exported": non_bone_groups,
        "materials": (before["meshes"][cand_name]["materials"], next(iter(after["meshes"].values()))["materials"] if after["meshes"] else []),
        "uv_layers": (len(before["meshes"][cand_name]["uv_layers"]), len(next(iter(after["meshes"].values()))["uv_layers"]) if after["meshes"] else 0),
    }
    if checks["bone_count"][0] != checks["bone_count"][1] or not checks["bone_names"]:
        problems.append("bones did not survive the round trip: %s" % str(checks["bone_count"]))
    if checks["leaf_bones_added"]:
        problems.append("leaf bones appeared: %s" % checks["leaf_bones_added"][:5])
    if checks["mesh_count"][1] != 1:
        problems.append("the round trip found %d meshes, not 1" % checks["mesh_count"][1])
    if checks["triangles"][0] != checks["triangles"][1]:
        problems.append("triangle count changed in the round trip: %s" % str(checks["triangles"]))
    if checks["vertex_groups"][0] != checks["vertex_groups"][1]:
        problems.append("vertex groups changed in the round trip: %s" % str(checks["vertex_groups"]))
    if checks["uv_layers"][1] < 1:
        problems.append("no UV layer survived the round trip")
    # the corrective shapes are only a correction if the FBX Unity reads carries them
    want = before["meshes"][cand_name]["shape_keys"]; got = next(iter(after["meshes"].values()))["shape_keys"] if after["meshes"] else []
    missing_keys = [k for k in want if k not in got]
    if missing_keys:
        problems.append("blendshapes did not survive the round trip: %s" % missing_keys)
    checks["blendshapes"] = [len(want), len(got)]
    # rest-pose geometry after the trip: the re-imported mesh in world space against the bound rest
    if meshes:
        m = next(iter(meshes.values())); me = m.data; n = len(me.vertices)
        co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3); w = np.array(m.matrix_world); pts = co @ w[:3, :3].T + w[:3, 3]
        bbox_after = [pts.min(axis=0).round(4).tolist(), pts.max(axis=0).round(4).tolist()]
    else:
        bbox_after = None
    mark("round trip measured")

    verdict = "UNITY_EXPORT_ROUND_TRIPPED" if not problems else "UNITY_EXPORT_REFUSED"
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "unity-export", "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"), "lineage_id": job.get("lineage_id"), "blender_version": common.blender_version(),
        "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(), "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "source_blend": str(subject), "source_sha256": subject_sha, "source_bytes": subject_bytes,
        "bind_receipt": {"path": str(bind_receipt), "sha256": _sha_file(bind_receipt), "operation_id": bind.get("operation_id"), "verdict": bind.get("verdict"), "accepted_candidate_sha256": bind.get("input", {}).get("sha256")},
        "blendshapes": {"exported": before["meshes"][cand_name]["shape_keys"], "after_round_trip": (next(iter(after["meshes"].values()))["shape_keys"] if after["meshes"] else [])},
        "export": {"fbx": str(fbx), "sha256": fbx_sha, "bytes": fbx_bytes, "settings": {k: (sorted(v) if isinstance(v, set) else v) for k, v in settings.items()}},
        "textures": textures, "before": before, "round_trip": {"after": after, "checks": checks, "bbox_world_after": bbox_after},
        "timeline": timeline, "problems": problems, "verdict": verdict,
        "output": {"fbx": str(fbx), "sha256": fbx_sha, "candidate_written": False},
        "approves": "NOTHING.", "seconds": round(time.time() - started, 3), "wrote_blend": False, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
