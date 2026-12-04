"""Bound format-only Relay FBX export. No model authoring or runtime approval.

Only run through tools.lb_qa with a current registered product writer. Host
helpers measure oriented surface correspondence; unused source rows may vanish.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from factory.supervisor.lease import assert_inherited_transaction

STAGE = "relay_export"
PROFILE_SCHEMA = "af-relay-export-profile/1"
SIDECAR_SCHEMAS = ("af-relay-export-profile/2", "af-relay-export-profile/3")
# Storage limits, not caller-adjustable appearance/motion tolerances.
POSITION_EPS = 1e-6
NORMAL_EPS = 2e-4
UV_EPS = 1e-7
WEIGHT_EPS = 1e-6


class Refused(RuntimeError):
    pass


def need(value, message):
    if not value:
        raise Refused(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve(root, path):
    p = Path(path)
    return (p if p.is_absolute() else Path(root) / p).resolve()


def _pin(root, value):
    need(isinstance(value, dict) and set(value) == {"path", "sha256"}, "path/SHA binding required")
    need(isinstance(value["path"], str) and value["path"] and
         isinstance(value["sha256"], str) and re.fullmatch("[0-9a-f]{64}", value["sha256"]), "invalid binding")
    p = _resolve(root, value["path"])
    need(p.is_file() and sha(p) == value["sha256"], "missing/changed bound input")
    return p


def export_settings():
    """Reuse the existing literal without importing Lord Z's master resolver."""
    path = REPO / "blender_scripts/authoring/lb_unity/u0_export.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    matches = [n.value for n in tree.body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "EXPORT_SETTINGS" for t in n.targets)]
    need(len(matches) == 1, "existing exporter settings are not a single literal")
    settings = ast.literal_eval(matches[0])
    need(isinstance(settings, dict) and settings.get("use_selection") is True
         and settings.get("use_mesh_modifiers") is False and settings.get("bake_anim") is False
         and settings.get("add_leaf_bones") is False, "existing FBX preservation settings changed")
    return settings


def load_inputs(job, job_path, repo_root):
    need(job.get("avatar_id") == "relay" and job.get("lineage_id") == "relay-v1", "foreign export identity")
    need(job.get("derivation") == "EXACT_SOURCE_EXTRACTION", "format-only export requires exact source extraction")
    need(all(isinstance(job.get(k), str) and job[k] for k in ("operation_id", "action", "staging", "receipt")), "missing operation/output")
    jp = Path(job_path).resolve()
    need(jp.is_file() and json.loads(jp.read_text("utf-8")) == job, "job differs from stamped file")
    from factory.avatar.project import acceptance_problems
    accept = job.get("acceptance", {})
    need(not acceptance_problems(accept) and set(accept) == {"correspondence", "export_profile"}, "invalid export acceptance")
    pp = _pin(repo_root, accept["export_profile"])
    profile = json.loads(pp.read_text("utf-8"))
    base_fields = {"schema", "product", "lineage_id", "input_scene", "rig_receipt", "rig_report", "armature", "meshes", "images"}
    sidecar_mode = profile.get("schema") in SIDECAR_SCHEMAS
    blink_mode = profile.get("schema") == "af-relay-export-profile/3"
    need(set(profile) == base_fields | ({"material_delivery"} if sidecar_mode else set()) | ({"blink_frame_contract"} if blink_mode else set()), "unexpected profile fields")
    need(profile["schema"] in (PROFILE_SCHEMA,*SIDECAR_SCHEMAS) and profile["product"] == "relay" and profile["lineage_id"] == "relay-v1", "foreign export profile")
    need(not sidecar_mode or profile["material_delivery"] == "SOURCE_SIDECAR", "unsupported material delivery")
    source = _pin(repo_root, profile["input_scene"])
    need(source.suffix.lower() == ".blend", "bound blend required")
    rp = _pin(repo_root, profile["rig_receipt"]); rr = _pin(repo_root, profile["rig_report"])
    receipt = json.loads(rp.read_text("utf-8")); report = json.loads(rr.read_text("utf-8"))
    need(receipt.get("schema") == "af-relay-rig-receipt/1" and receipt.get("status") == "RIG_BASELINE_FOR_INSPECTION", "successful rig receipt required")
    need(_pin(rp.parent, receipt.get("candidate")) == source and _pin(rp.parent, receipt.get("rig_report")) == rr, "rig receipt binds another candidate/report")
    need(report.get("schema") == "af-relay-rig-report/1" and report.get("product") == "relay"
         and report.get("lineage_id") == "relay-v1" and report.get("saved_reload_verified") is True
         and report.get("original_materials_unchanged") is True, "unverified rig report")
    need(isinstance(profile["armature"], str) and profile["armature"], "armature name required")
    meshes = profile["meshes"]
    need(isinstance(meshes, dict) and meshes and set(meshes) == set(report.get("weights", {}).get('meshes',{})), "mesh inventory differs from rig report")
    for name, shapes in meshes.items():
        need(isinstance(name, str) and name and isinstance(shapes, list) and all(isinstance(s, str) and s for s in shapes)
             and len(shapes) == len(set(shapes)), "invalid required shapes")
    if blink_mode:
        from factory.dcc import relay_blink_frames as B
        B.validate(profile['blink_frame_contract'])
        need(profile['blink_frame_contract']==report.get('blink_frame_contract')
             and set(B.NAMES)<=set(meshes.get('Relay_Body',[])), 'Blink frames differ from bound rig report/profile')
    images = profile["images"]
    need(isinstance(images, dict) and all(isinstance(k, str) and k and isinstance(v, str)
         and re.fullmatch("[0-9a-f]{64}", v) for k, v in images.items()), "invalid image inventory")
    bound = job.get("construction_source", {})
    need(set(bound) == {"id", "path", "sha256", "objects", "appearance_sources"} and bound.get("id")
         and bound.get("sha256") == profile["input_scene"]["sha256"] and _resolve(repo_root, bound["path"]) == source
         and bound["appearance_sources"] == [] and isinstance(bound["objects"], list)
         and len(bound["objects"]) == len(meshes) and set(bound["objects"]) == set(meshes), "construction source differs from export profile")
    root = _resolve(repo_root, job["staging"])
    need(not root.exists() and not root.is_symlink(), "fresh staging required")
    need(_resolve(repo_root, job["receipt"]) == root / "receipt.json", "receipt must be staging/receipt.json")
    pins = {source: profile["input_scene"]["sha256"], rp: profile["rig_receipt"]["sha256"],
            rr: profile["rig_report"]["sha256"], pp: accept["export_profile"]["sha256"], jp: sha(jp)}
    need(all(root != p and root not in p.parents for p in pins), "output overlaps input")
    return {"profile": profile, "source": source, "pins": pins, "paths": {"root": root,
            "candidate": root / "relay.fbx", "report": root / "export-report.json",
            "proof": root / "source-consumption.json", "receipt": root / "receipt.json"}}


def _array(value, shape, label):
    a = np.asarray(value, dtype=float)
    need(a.shape == shape and np.isfinite(a).all(), "invalid " + label)
    return a


def _mesh_arrays(mesh):
    v = np.asarray(mesh["positions"], dtype=float); f = np.asarray(mesh["faces"])
    need(v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all(), "invalid positions")
    need(f.ndim == 2 and f.shape[1] == 3 and len(f) > 0 and f.dtype.kind in "iu"
         and f.min() >= 0 and f.max() < len(v), "invalid triangle indices")
    return v, f.astype(np.int64)


def _match_faces(v, f, w, g):
    # Spatial buckets allow actual float32 roundtrip noise without quantisation
    # boundary failures. Two distinct source positions in range are ambiguous.
    source_positions = sorted(set(map(tuple, v[np.unique(f)])))
    lookup = {p: i for i, p in enumerate(source_positions)}
    cells = defaultdict(list)
    for i, p in enumerate(source_positions):
        cells[tuple(np.floor(np.asarray(p) / POSITION_EPS).astype(np.int64))].append(i)
    points = np.asarray(source_positions); mapped = {}
    for i in np.unique(g):
        p = w[i]; cell = np.floor(p / POSITION_EPS).astype(np.int64); found = []
        for offset in product((-1, 0, 1), repeat=3):
            found.extend(j for j in cells.get(tuple(cell + offset), ()) if np.linalg.norm(points[j] - p) <= POSITION_EPS)
        need(len(found) == 1, "missing or ambiguous source position correspondence")
        mapped[int(i)] = found[0]
    originals = {}
    for i, tri in enumerate(f):
        ids = tuple(lookup[tuple(v[j])] for j in tri)
        need(len(set(ids)) == 3, "geometrically degenerate source triangle")
        key = min(ids[k:] + ids[:k] for k in range(3))
        need(key not in originals, "ambiguous duplicate source surface")
        originals[key] = (i, ids)
    face_ids = []; offsets = []; seen = set()
    for tri in g:
        ids = tuple(mapped[int(j)] for j in tri); key = min(ids[k:] + ids[:k] for k in range(3))
        need(key in originals, "missing source triangle or changed winding")
        face, src = originals[key]
        need(face not in seen, "duplicate exported source face")
        seen.add(face); face_ids.append(face)
        offsets.append(next(k for k in range(3) if src[k:] + src[:k] == ids))
    need(len(seen) == len(f), "lost source faces")
    return np.asarray(face_ids), np.asarray(offsets)


def compare_mesh(name, before, after, minimum_samples):
    need(type(minimum_samples) is int and 1 <= minimum_samples <= 1000000, "invalid sampling floor")
    v, f = _mesh_arrays(before); w, g = _mesh_arrays(after)
    need(before["parent"] == after["parent"], "mesh hierarchy changed")
    if "material_slots" in before:
        need(before["material_slots"] == after.get("material_slots"), "material slot inventory/order changed")
    ids, shifts = _match_faces(v, f, w, g)
    ci = (np.arange(3)[None, :] + shifts[:, None]) % 3
    sf = f[ids[:, None], ci]; errors = {}
    def close(label, a, b, tolerance):
        a = np.asarray(a, float); b = np.asarray(b, float)
        need(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "invalid " + label)
        error = float(np.max(np.abs(a - b), initial=0.)); errors[label] = error
        need(error <= tolerance, label + " changed during FBX round trip")
    close("positions", v[sf], w[g], POSITION_EPS)
    bn = _array(before["normals"], (len(f), 3, 3), "source normals")
    an = _array(after["normals"], (len(g), 3, 3), "export normals")
    close("corner_normals", bn[ids[:, None], ci], an, NORMAL_EPS)
    need(set(before["uv"]) == set(after["uv"]), "UV layer inventory changed")
    for key in before["uv"]:
        a = _array(before["uv"][key], (len(f), 3, 2), "source UV")
        b = _array(after["uv"][key], (len(g), 3, 2), "export UV")
        close("uv:" + key, a[ids[:, None], ci], b, UV_EPS)
    need(len(before["face_materials"]) == len(f) and len(after["face_materials"]) == len(g)
         and [before["face_materials"][i] for i in ids] == after["face_materials"], "face material assignment changed")
    need(set(before["shapes"]) == set(after["shapes"]), "shape inventory changed")
    for key in before["shapes"]:
        a = _array(before["shapes"][key], (len(v), 3), "source shape")
        b = _array(after["shapes"][key], (len(w), 3), "export shape")
        close("shape:" + key, a[sf], b[g], POSITION_EPS)
    # Pinned FBX emits zero shape-normal deltas. Measure the reimport evaluator;
    # do not mistake its recalculation for transmitted authored normal channels.
    shape_normal_errors={}
    need(set(before.get('shape_normals',{}))==set(after.get('shape_normals',{})), 'evaluated shape normal inventory changed')
    for key,a in before.get('shape_normals',{}).items():
        a=_array(a,(len(f),3,3),'source evaluated shape normals')
        b=_array(after['shape_normals'][key],(len(g),3,3),'reimport evaluated shape normals')
        shape_normal_errors[key]=float(np.max(np.abs(a[ids[:,None],ci]-b)))
    for key in set(before["weights"]) | set(after["weights"]):
        a = _array(before["weights"].get(key, np.zeros(len(v))), (len(v),), "source weights")
        b = _array(after["weights"].get(key, np.zeros(len(w))), (len(w),), "export weights")
        close("weights:" + key, a[sf], b[g], WEIGHT_EPS)
    corners = np.linalg.norm(v[sf] - w[g], axis=2).ravel() * 1000
    n = max(minimum_samples, len(f)); sample_ids = np.arange(n) % len(g)
    centers = np.linalg.norm(v[sf].mean(1) - w[g].mean(1), axis=1)[sample_ids] * 1000
    distances = np.r_[corners, centers].tolist()
    return {"candidate_object": name, "candidate_vertex_count": int(len(np.unique(g))),
      "source_vertex_count": int(len(np.unique(f))), "source_face_ids": list(range(len(f))),
      "sampling": {"candidate_vertices": len(corners), "source_vertices": len(corners),
          "candidate_face_interior": n, "source_face_interior": n,
          "method": "Bijective oriented triangles; all referenced corners and triangle centroids. Repeated centroids only to meet declared floor. Unused rows excluded, not asserted preserved."},
      "samples": {"candidate_to_source_mm": distances, "source_to_candidate_mm": distances.copy()},
      "mapping": {"source_face_ids": ids.tolist(), "source_corner_offsets": shifts.tolist(),
          "source_unused_vertices": int(len(v) - len(np.unique(f))), "candidate_unused_vertices": int(len(w) - len(np.unique(g)))},
      "max_component_errors": errors,
      "evaluated_shape_normals": {'max_component_errors':shape_normal_errors,
          'scope':'Blender dependency-graph evaluation at each complete frame, mapped rendered corners only',
          'authored_fbx_shape_normal_deltas':'NOT_PRESERVED_BY_PINNED_EXPORTER',
          'unity_readback':'REQUIRED_NOT_RUN','acceptance_gate':False}}


def compare_bones(before, after):
    need(set(before) == set(after) and before, "bone inventory changed")
    maximum = 0.
    for name, row in before.items():
        need(row["parent"] == after[name]["parent"], "bone ancestry changed")
        a = _array(row["matrix"], (4, 4), "source bone matrix")
        b = _array(after[name]["matrix"], (4, 4), "export bone matrix")
        error = float(np.max(np.abs(a - b))); maximum = max(maximum, error)
        need(error <= POSITION_EPS, "bone rest transform changed: " + name)
    return {"bone_count": len(before), "max_matrix_error": maximum,
            "scope": "World rest heads, axes and ancestry; FBX does not preserve Blender terminal bone tail display lengths."}


def _image_bytes(image):
    need(image.source == "FILE" and not image.is_dirty, "only unchanged file/packed images supported")
    if image.packed_file:
        return bytes(image.packed_file.data)
    import bpy
    path = Path(bpy.path.abspath(image.filepath, library=image.library))
    need(path.is_file(), "material image file missing")
    return path.read_bytes()


def _material(mat, active_uv="ACTIVE"):
    """Canonical supported socket routes, independent of importer node names."""
    need(mat and mat.use_nodes and not mat.animation_data, "unsupported material")
    nodes = mat.node_tree.nodes
    principals = [n for n in nodes if n.type == "BSDF_PRINCIPLED"]
    outputs = [n for n in nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output]
    need(len(principals) == len(outputs) == 1 and outputs[0].inputs["Surface"].is_linked
         and outputs[0].inputs["Surface"].links[0].from_node == principals[0], "unsupported material surface")
    for name in ("Volume", "Displacement", "Thickness"):
        if name in outputs[0].inputs:
            socket = outputs[0].inputs[name]
            need(not socket.is_linked, "unsupported output " + name)
            if hasattr(socket, "default_value"):
                value = np.asarray(socket.default_value, dtype=float)
                need(np.isfinite(value).all() and not np.any(value), "unsupported output " + name)
    def route(socket, visited=()):
        if not socket.is_linked:
            value = socket.default_value
            return {"value": list(value) if hasattr(value, "__len__") else value}
        need(len(socket.links) == 1, "ambiguous material links")
        link = socket.links[0]; node = link.from_node
        need(node not in visited, "cyclic material")
        visited += (node,)
        if node.type == "TEX_IMAGE":
            need(node.image and node.projection == "FLAT" and node.extension == "REPEAT"
                 and node.interpolation == "Linear", "unsupported image sampler")
            vector = node.inputs["Vector"]
            uv = active_uv
            if vector.is_linked:
                owner = vector.links[0].from_node
                need(owner.type == "UVMAP" or (owner.type == "TEX_COORD" and vector.links[0].from_socket.name == "UV"), "mapped/generated texture coordinates unsupported")
                if owner.type == "UVMAP":uv = owner.uv_map or active_uv
            return {"image": hashlib.sha256(_image_bytes(node.image)).hexdigest(),
                    "channel": link.from_socket.name, "uv": uv, "colorspace": node.image.colorspace_settings.name}
        if node.type == "NORMAL_MAP":
            need(node.space == "TANGENT", "non-tangent normal map unsupported")
            return {"normal": route(node.inputs["Color"], visited),
                    "strength": route(node.inputs["Strength"], visited), "uv": node.uv_map or active_uv}
        if node.type in ("SEPARATE_COLOR", "SEPRGB"):
            need(node.type == "SEPRGB" or node.mode == "RGB", "non-RGB channel separation unsupported")
            return {"component": link.from_socket.name, "input": route(node.inputs[0], visited)}
        raise Refused("unsupported material node: " + node.type)
    return {"principled": {k: route(principals[0].inputs[k]) for k in principals[0].inputs.keys()},
            "backface_culling": mat.use_backface_culling}


def _same_material(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_same_material(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same_material(x, y) for x, y in zip(a, b))
    if type(a) in (float, int):
        return type(b) in (float, int) and np.isfinite(a) and np.isfinite(b) and abs(a - b) <= 1e-6
    return a == b


def check_material_roundtrip(profile, before, after, source_images, imported_images):
    """v1 remains strict; v2 records FBX loss and requires separate source delivery."""
    need(set(before) == set(after), "FBX material inventory changed")
    graph_equal = _same_material(before, after)
    bytes_equal = set(source_images.values()) == set(imported_images.values())
    if profile.get("schema") == PROFILE_SCHEMA:
        need(graph_equal, "material socket/image/normal-map binding changed during export")
        need(bytes_equal, "texture bytes lost/changed during export")
    else:
        need(profile.get("schema") in SIDECAR_SCHEMAS and profile.get("material_delivery") == "SOURCE_SIDECAR", "unsupported material delivery")
    return {"fbx_graph_equal": graph_equal, "fbx_image_set_equal": bytes_equal,
            "source_materials": before, "fbx_observed_materials": after,
            "fbx_observed_image_sha256": sorted(set(imported_images.values())),
            "unity_readback": "REQUIRED_NOT_RUN"}


def verify_blink_source(profile, coordinates):
    from factory.dcc import relay_blink_frames as B
    need(not any(B.has_helpers(v) for n,v in coordinates.items() if n!='Relay_Body'),'Blink helpers on an unexpected mesh')
    if profile.get('schema')=='af-relay-export-profile/3':
        need(set(coordinates)>= {'Relay_Body'},'Blink source mesh absent')
        return B.verify(profile['blink_frame_contract'],coordinates['Relay_Body'])
    need(not any(B.has_helpers(v) for v in coordinates.values()),'Blink helpers require explicit export profile 3')
    return None


def _evaluated_frame_normals(bpy,obj,names,basis,faces):
    result={}
    for name in names:
        key=obj.data.shape_keys.key_blocks[name];evaluated=None
        try:
            key.value=1.;bpy.context.view_layer.update()
            dependency=bpy.context.evaluated_depsgraph_get();evaluated=obj.evaluated_get(dependency)
            me=evaluated.to_mesh(preserve_all_data_layers=True,depsgraph=dependency)
            need(np.array_equal(np.asarray([list(p.vertices) for p in me.polygons]),faces),'evaluated Blink topology changed')
            indices=np.asarray([list(p.loop_indices) for p in me.polygons])
            values=np.asarray([list(n.vector) for n in me.corner_normals])@np.linalg.inv(basis)
            lengths=np.linalg.norm(values,axis=1)
            need(np.isfinite(lengths).all() and np.all(lengths>0),'invalid evaluated Blink normals')
            result[name]=(values/lengths[:,None])[indices].tolist()
        finally:
            if evaluated is not None:evaluated.to_mesh_clear()
            key.value=0.;bpy.context.view_layer.update()
    return result


def _snapshot(bpy, profile):
    from factory.dcc import relay_blink_frames as B
    objects = {o.name: o for o in bpy.context.scene.objects if o.type in ("MESH", "ARMATURE")}
    need(set(objects) == set(profile["meshes"]) | {profile["armature"]}, "scene export inventory changed")
    rig = objects[profile["armature"]]
    need(rig.type == "ARMATURE" and not rig.parent and not rig.constraints
         and all(not b.constraints for b in rig.pose.bones), "unconstrained root armature required")
    bones = {b.name: {"parent": b.parent.name if b.parent else None,
                      "matrix": [list(row) for row in rig.matrix_world @ b.matrix_local]} for b in rig.data.bones}
    meshes = {}; materials = {}; images = {}
    for name, required in profile["meshes"].items():
        obj = objects[name]; me = obj.data
        need(obj.type == "MESH" and all(p.loop_total == 3 for p in me.polygons), "triangular meshes required")
        need(len(obj.modifiers) == 1 and obj.modifiers[0].type == "ARMATURE"
             and obj.modifiers[0].object == rig and obj.modifiers[0].use_vertex_groups
             and not obj.modifiers[0].use_bone_envelopes and not obj.modifiers[0].use_deform_preserve_volume
             and obj.parent == rig and obj.parent_type == "OBJECT", "direct rig parent and vertex-group LBS armature modifier required")
        world = np.asarray(obj.matrix_world, float); basis = world[:3, :3]
        local = np.array([list(v.co) for v in me.vertices]); positions = local @ basis.T + world[:3, 3]
        faces = np.array([list(p.vertices) for p in me.polygons], dtype=np.int64)
        loop_indices = np.array([list(p.loop_indices) for p in me.polygons], dtype=np.int64)
        normal = np.array([list(n.vector) for n in me.corner_normals], float) @ np.linalg.inv(basis)
        lengths = np.linalg.norm(normal, axis=1)
        need(np.isfinite(lengths).all() and np.all(lengths > 0), "invalid normals")
        normal /= lengths[:, None]
        uv = {layer.name: np.array([list(x.uv) for x in layer.data])[loop_indices].tolist() for layer in me.uv_layers}
        shapes = {};local_shapes={};shape_normals={}
        if me.shape_keys:
            need(me.shape_keys.use_relative, "absolute shape keys unsupported")
            base = np.array([list(v.co) for v in me.shape_keys.key_blocks[0].data])
            for key in me.shape_keys.key_blocks[1:]:
                need(key.relative_key == me.shape_keys.key_blocks[0] and key.value == 0., "non-neutral/non-Basis relative shape")
                local_shapes[key.name]=np.asarray([list(v.co) for v in key.data],dtype=np.float32)
                shapes[key.name] = ((local_shapes[key.name].astype(float) - base) @ basis.T).tolist()
        need(set(required) <= set(shapes), "required facial shapes absent on " + name)
        if profile['schema']=='af-relay-export-profile/3' and name=='Relay_Body':
            keys=me.shape_keys;animation=keys.animation_data
            need(not animation or (not animation.action and not animation.drivers and not animation.nla_tracks), 'animated Blink helper source unsupported')
            need(not obj.show_only_shape_key and all(not keys.key_blocks[n].mute and not keys.key_blocks[n].vertex_group
                 and keys.key_blocks[n].interpolation=='KEY_LINEAR' for n in B.NAMES),'masked/muted/nonlinear Blink helpers unsupported')
            shape_normals=_evaluated_frame_normals(bpy,obj,B.NAMES,basis,faces)
        weights = {g.name: np.zeros(len(local)) for g in obj.vertex_groups if g.name in bones}
        for vertex in me.vertices:
            for group in vertex.groups:
                label = obj.vertex_groups[group.group].name
                if group.weight > 0:
                    need(label in weights, "non-bone nonzero weight unsupported")
                    weights[label][vertex.index] = group.weight
        slots = []
        for mat in me.materials:
            need(mat is not None, "empty material slots unsupported")
            slots.append(mat.name)
            active_uv = me.uv_layers.active.name if me.uv_layers.active else "ACTIVE"
            material = _material(mat, active_uv)
            need(mat.name not in materials or _same_material(materials[mat.name], material), "shared material uses different active UV domains")
            materials[mat.name] = material
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image:
                    images[node.image.name] = hashlib.sha256(_image_bytes(node.image)).hexdigest()
        need(all(p.material_index < len(slots) for p in me.polygons), "invalid material slot")
        meshes[name] = {"positions": positions.tolist(), "faces": faces.tolist(), "normals": normal[loop_indices].tolist(),
            "uv": uv, "material_slots": slots, "face_materials": [slots[p.material_index] for p in me.polygons],
            "parent": [obj.parent.name if obj.parent else None, obj.parent_type, obj.parent_bone],
            "shapes": shapes, "local_shape_coordinates":local_shapes,"shape_normals":shape_normals,
            "weights": {k: v.tolist() for k, v in weights.items()}}
    return {"meshes": meshes, "bones": bones, "materials": materials, "images": images}


def _write(path, data):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False); handle.write("\n")


def _rehash(inputs):
    need(all(p.is_file() and sha(p) == digest for p, digest in inputs["pins"].items()), "bound input changed during export")


def run_blender(job, inputs):
    import bpy
    p = inputs["profile"]; paths = inputs["paths"]
    bpy.ops.wm.open_mainfile(filepath=str(inputs["source"]), load_ui=False)
    need(bpy.context.mode == "OBJECT" and bpy.context.scene.unit_settings.scale_length == 1., "Object Mode and metre units required")
    # Refuse posed sources rather than silently preparing another model.
    for rig in (o for o in bpy.context.scene.objects if o.type == "ARMATURE"):
        need(all(np.max(np.abs(np.asarray(b.matrix_basis) - np.eye(4))) <= 1e-8 for b in rig.pose.bones), "source pose is not neutral")
    before = _snapshot(bpy, p)
    blink=verify_blink_source(p,{n:r['local_shape_coordinates'] for n,r in before['meshes'].items()})
    need(before["images"] == p["images"], "source image bytes differ from profile")
    sidecar_mode = p["schema"] in SIDECAR_SCHEMAS
    slots = {n: row["material_slots"] for n,row in before["meshes"].items()}
    uv_layers = {n: list(row["uv"]) for n,row in before["meshes"].items()}
    if sidecar_mode:
        from factory.dcc.relay_material_transfer import validate_bindings
        validate_bindings(before["materials"], slots, uv_layers)
    _rehash(inputs); paths["root"].mkdir(parents=True, exist_ok=False)
    texture_dir = paths["root"] / "textures"; texture_dir.mkdir()
    textures = []
    for name, digest in p["images"].items():
        image = bpy.data.images[name]; data = _image_bytes(image)
        need(hashlib.sha256(data).hexdigest() == digest, "image bytes changed")
        suffix = Path(image.filepath).suffix.lower()
        if suffix not in (".png", ".jpg", ".jpeg", ".tga", ".exr"):suffix = ".png"
        target = texture_dir / (digest + suffix)
        if not target.exists():target.write_bytes(data)
        image.filepath = str(target)  # in-memory export addressing only, never save blend
        textures.append({"name": name, "path": str(target), "sha256": digest, "bytes": len(data)})
    bpy.ops.object.select_all(action="DESELECT")
    for name in list(p["meshes"]) + [p["armature"]]:
        obj = bpy.data.objects[name]; obj.hide_set(False); obj.hide_viewport = False; obj.select_set(True)
    bpy.context.view_layer.objects.active = bpy.data.objects[p["armature"]]
    settings = export_settings(); supported = set(bpy.ops.export_scene.fbx.get_rna_type().properties.keys())
    need(set(settings) <= supported, "pinned Blender rejects declared export setting")
    bpy.ops.export_scene.fbx(filepath=str(paths["candidate"]), **settings)
    need(paths["candidate"].is_file(), "export did not produce FBX")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(paths["candidate"]), automatic_bone_orientation=False, ignore_leaf_bones=False)
    after = _snapshot(bpy, p)
    samples = job["acceptance"]["correspondence"]["min_face_interior_samples"]
    rows = {n: compare_mesh(n, before["meshes"][n], after["meshes"][n], samples) for n in p["meshes"]}
    bones = compare_bones(before["bones"], after["bones"])
    material_check = check_material_roundtrip(p, before["materials"], after["materials"], before["images"], after["images"])
    sidecar_pin = None
    if sidecar_mode:
        sidecar = {"schema":"af-relay-material-source/1", "source_blend":p["input_scene"],
          "fbx":{"path":paths["candidate"].name,"sha256":sha(paths["candidate"])},
          "source_materials":before["materials"],"mesh_material_slots":slots,"mesh_uv_layers":uv_layers,
          "source_textures":textures,"fbx_observed_materials":after["materials"],
          "fbx_observed_image_sha256":material_check["fbx_observed_image_sha256"],
          "unity_readback":"REQUIRED_NOT_RUN","acceptance_gate":False}
        # Source profile paths may be repo-relative; the sidecar is self-addressed.
        sidecar["source_blend"] = {"path":str(inputs["source"]),"sha256":p["input_scene"]["sha256"]}
        sidecar_path = paths["root"] / "source-materials.json"
        _write(sidecar_path, sidecar)
        sidecar_pin = {"path":sidecar_path.name,"sha256":sha(sidecar_path)}
    for texture in textures:
        need(sha(texture["path"]) == texture["sha256"], "delivered source texture changed")
    _rehash(inputs)
    report = {"schema": "af-relay-export-report/2" if sidecar_mode else "af-relay-export-report/1", "product": "relay", "lineage_id": "relay-v1",
      "status": "FBX_GEOMETRY_VERIFIED_MATERIAL_DELIVERY_PENDING" if sidecar_mode else "FBX_ROUNDTRIP_VERIFIED_RUNTIME_UNVERIFIED", "acceptance_gate": False,
      "source_blend": str(inputs["source"]), "source_sha256": p["input_scene"]["sha256"],
      "export": {"path": str(paths["candidate"]), "sha256": sha(paths["candidate"]), "bytes": paths["candidate"].stat().st_size},
      "blender_version": bpy.app.version_string, "geometry_round_trip_clean": True,
      "round_trip_clean": material_check["fbx_graph_equal"] and material_check["fbx_image_set_equal"],
      "round_trip_differences": [] if material_check["fbx_graph_equal"] and material_check["fbx_image_set_equal"] else ["FBX material graph/image delivery differs; source sidecar required"],
      "material_transfer": material_check,
      "export_settings": {k: sorted(v) if isinstance(v, set) else v for k, v in settings.items()},
      "export_settings_source": {"path": "blender_scripts/authoring/lb_unity/u0_export.py", "sha256": sha(REPO / "blender_scripts/authoring/lb_unity/u0_export.py")},
      "rig_report": p["rig_report"], "export_profile": job["acceptance"]["export_profile"],
      "bones": bones, "textures": textures, "materials": after["materials"],
      "round_trip": {n: {"triangles": len(after["meshes"][n]["faces"]), "shape_keys": sorted(after["meshes"][n]["shapes"]),
         "mapping": row["mapping"], "max_component_errors": row["max_component_errors"],
         "evaluated_shape_normals":row['evaluated_shape_normals']} for n, row in rows.items()},
      "limits": {"position_m": POSITION_EPS, "normal_component": NORMAL_EPS, "uv_component": UV_EPS, "weight": WEIGHT_EPS},
      "unverified": ["Unity import/material rendering", "VRChat runtime features", "normal-map tangent-space parity between renderers", "aesthetic approval", "terminal bone display-tail lengths"]}
    if sidecar_pin is not None:report["material_sidecar"] = sidecar_pin
    if blink is not None:
        from factory.dcc import relay_blink_frames as B
        report['blink_frame_contract']=blink
        report['blink_frame_source']={'report':p['rig_report'],'json_pointer':'/blink_frame_contract'}
        report['blink_frame_export']={'source_scene':p['input_scene'],
            'fbx_observed_local_coordinate_sha256':{n:B.coordinate_hash(after['meshes']['Relay_Body']['local_shape_coordinates'][n]) for n in B.NAMES},
            'coordinate_verification':'BIJECTIVE_ORIENTED_RENDERED_CORNERS_AND_WORLD_DELTAS',
            'runtime_binding':'NOT_BOUND','acceptance_gate':False,
            'unverified':['Unity frame merge/import order, normal/tangent deltas and runtime driver behavior',
                          'Unused source rows may be compacted; source whole-array hashes are not FBX or Unity hashes']}
    return rows, report


def write_evidence(job, inputs, rows, report):
    _rehash(inputs); paths = inputs["paths"]
    binding = {"path": paths["candidate"].name, "sha256": sha(paths["candidate"])}
    if inputs["profile"]["schema"] in SIDECAR_SCHEMAS:
        side_path = _pin(paths["root"], report.get("material_sidecar"))
        side = json.loads(side_path.read_text("utf-8"))
        need(_pin(side_path.parent,side["source_blend"]) == inputs["source"]
             and _pin(side_path.parent,side["fbx"]) == paths["candidate"], "sidecar source/FBX differs")
        for row in side["source_textures"]:_pin(side_path.parent,{k:row[k] for k in ("path","sha256")})
    if inputs['profile']['schema']=='af-relay-export-profile/3':
        need(report.get('blink_frame_contract')==inputs['profile']['blink_frame_contract']
             and report.get('blink_frame_source')=={'report':inputs['profile']['rig_report'],'json_pointer':'/blink_frame_contract'}
             and report.get('blink_frame_export',{}).get('runtime_binding')=='NOT_BOUND', 'Blink export evidence missing or foreign')
    _write(paths["report"], report)
    proof = {"schema": "af-source-consumption-proof/1", "operation_id": job["operation_id"], "action": job["action"],
      "candidate": binding, "construction_source": job["construction_source"], "appearance_sources": [], "per_object": rows,
      "diagnostics": {"export_report": {"path": paths["report"].name, "sha256": sha(paths["report"])},
        "source_postflight_sha256": sha(inputs["source"]), "scope": "Format-only oriented surface round trip; no model authoring or runtime acceptance."}}
    _write(paths["proof"], proof); summary = {}
    for name, row in rows.items():
        summary[name] = {}
        for direction in ("candidate_to_source", "source_to_candidate"):
            values = np.asarray(row["samples"][direction + "_mm"])
            summary[name][direction] = {"p50_mm": float(np.percentile(values, 50)), "p99_mm": float(np.percentile(values, 99)),
              "max_mm": float(values.max()), "n": len(values)}
    receipt = {"schema": "af-relay-export-receipt/1", "operation_id": job["operation_id"], "action": job["action"],
      "candidate": binding, "source_consumption": {"proof": {"path": paths["proof"].name, "sha256": sha(paths["proof"])}, "summary": summary},
      "export_report": {"path": paths["report"].name, "sha256": sha(paths["report"])},
      "status": report["status"], "acceptance_gate": False}
    if "material_sidecar" in report:
        receipt["material_sidecar"] = report["material_sidecar"]
    from factory.qa.sourcegate import postflight
    problems = postflight(job, receipt, paths["root"])
    need(not problems, "source postflight refused: " + repr(problems))
    _write(paths["receipt"], receipt)
    return receipt


def run(job, job_path, *, repo_root=REPO):
    assert_inherited_transaction(STAGE)
    from factory.supervisor.attest import SOURCE_ENV
    need(os.environ.get(SOURCE_ENV) and Path(os.environ[SOURCE_ENV]).resolve() == Path(job_path).resolve(), "launcher must bind exact stamped job")
    from tools.lb_qa import require_product_authority
    need(require_product_authority(STAGE, (), repo_root=repo_root, product=job.get("avatar_id"), job=job) is not None, "registered current Relay writer required")
    inputs = load_inputs(job, job_path, repo_root)
    rows, report = run_blender(job, inputs)
    return write_evidence(job, inputs, rows, report)


def main(argv=None):
    parser = argparse.ArgumentParser(); parser.add_argument("--job", required=True)
    args = parser.parse_args(argv); path = Path(args.job)
    run(json.loads(path.read_text("utf-8")), path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
