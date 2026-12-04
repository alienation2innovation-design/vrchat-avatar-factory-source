"""Read-only Blender extractor: the plain-array SNAPSHOT of a blend that tools/phase/component_digest.py compares (every mesh object, material values, armature bones).

    blender -b --factory-startup --python tools/phase/component_snapshot.py -- <blend> <out base path>

Writes <out>.json + <out>.npz and never saves the blend.  The snapshot records the blend's own sha256 (bytes read before opening), so a snapshot is bound to the file it was taken from."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _simple(v):
    """A JSON-able exact form of an RNA value (floats keep their exact repr through float())."""
    if isinstance(v, (bool, int, str)) or v is None:
        return v
    if isinstance(v, float):
        return float(v)
    if hasattr(v, "name") and hasattr(v, "rna_type"):
        return {"ref": v.name}
    try:
        return [_simple(x) for x in v]
    except TypeError:
        return repr(v)


def _rna_props(obj, skip=("rna_type", "name")):
    out = {}
    for p in obj.bl_rna.properties:
        if p.identifier in skip or p.type in ("COLLECTION",):
            continue
        try:
            out[p.identifier] = _simple(getattr(obj, p.identifier))
        except Exception:
            continue
    return out


def _image_sha(img):
    try:
        if img.packed_file is not None:
            return hashlib.sha256(img.packed_file.data).hexdigest()
        import bpy
        p = Path(bpy.path.abspath(img.filepath))
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    except Exception:
        return None


def _material(mat):
    rec = {"blend_method": getattr(mat, "blend_method", None), "use_backface_culling": bool(getattr(mat, "use_backface_culling", False)), "alpha_threshold": float(getattr(mat, "alpha_threshold", 0.0)),
           "diffuse_color": [float(x) for x in mat.diffuse_color], "metallic": float(mat.metallic), "roughness": float(mat.roughness), "use_nodes": bool(mat.use_nodes), "nodes": [], "links": []}
    if mat.use_nodes and mat.node_tree is not None:
        for n in sorted(mat.node_tree.nodes, key=lambda n: n.name):
            node = {"name": n.name, "type": n.bl_idname, "inputs": {}, "props": {}}
            for s in n.inputs:
                if not s.is_linked and hasattr(s, "default_value"):
                    node["inputs"][s.identifier] = _simple(s.default_value)
            img = getattr(n, "image", None)
            if img is not None:
                node["props"]["image"] = {"name": img.name, "sha256": _image_sha(img), "colorspace": img.colorspace_settings.name, "size": [int(x) for x in img.size]}
            for k in ("interpolation", "extension", "projection", "blend_type", "operation", "space", "uv_map"):
                if hasattr(n, k):
                    node["props"][k] = _simple(getattr(n, k))
            rec["nodes"].append(node)
        rec["links"] = sorted([l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier] for l in mat.node_tree.links)
    return rec


def _object_record(o):
    return {"matrix_world": [float(x) for row in o.matrix_world for x in row], "parent": o.parent.name if o.parent else None, "parent_type": o.parent_type, "parent_bone": o.parent_bone,
            "hide_render": bool(o.hide_render), "modifiers": [{"name": m.name, "type": m.type, "props": _rna_props(m)} for m in o.modifiers]}


def _mesh(o):
    me = o.data
    n, nl, npoly, ne = len(me.vertices), len(me.loops), len(me.polygons), len(me.edges)
    verts = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", verts)
    loop_vert = np.empty(nl, np.int32)
    me.loops.foreach_get("vertex_index", loop_vert)
    start, total, pmat = np.empty(npoly, np.int32), np.empty(npoly, np.int32), np.empty(npoly, np.int32)
    smooth = np.empty(npoly, bool)
    me.polygons.foreach_get("loop_start", start)
    me.polygons.foreach_get("loop_total", total)
    me.polygons.foreach_get("material_index", pmat)
    me.polygons.foreach_get("use_smooth", smooth)
    edges = np.empty(ne * 2, np.int32)
    me.edges.foreach_get("vertices", edges)
    sharp = np.empty(ne, bool)
    me.edges.foreach_get("use_edge_sharp", sharp)
    custom = None
    if me.has_custom_normals:
        custom = np.empty(nl * 3, np.float32)
        me.corner_normals.foreach_get("vector", custom)
        custom = custom.reshape(-1, 3)
    uv = {}
    for layer in me.uv_layers:
        a = np.empty(nl * 2, np.float32)
        layer.data.foreach_get("uv", a)
        uv[layer.name] = a.reshape(-1, 2)
    keys, order, rel = {}, [], {}
    if me.shape_keys is not None:
        for kb in me.shape_keys.key_blocks:
            a = np.empty(n * 3, np.float32)
            kb.data.foreach_get("co", a)
            keys[kb.name] = a.reshape(-1, 3)
            order.append(kb.name)
            rel[kb.name] = kb.relative_key.name
    groups = [g.name for g in o.vertex_groups]
    w = np.zeros((n, len(groups)), np.float32)
    for v in me.vertices:
        for g in v.groups:
            w[v.index, g.group] = g.weight
    return {"verts": verts.reshape(-1, 3), "loop_vert": loop_vert, "poly_start": start, "poly_total": total, "poly_mat": pmat, "poly_smooth": smooth, "edges": edges.reshape(-1, 2), "edge_sharp": sharp,
            "custom_normals": custom, "uv": uv, "keys": keys, "key_order": order, "key_relative": rel, "groups": groups, "weights": w,
            "slots": [s.material.name if s.material else "" for s in o.material_slots], "object": _object_record(o)}


def _armature(o):
    bones = {}
    for b in o.data.bones:
        bones[b.name] = {"parent": b.parent.name if b.parent else None, "matrix_local": [float(x) for row in b.matrix_local for x in row], "length": float(b.length), "use_connect": bool(b.use_connect),
                         "use_deform": bool(b.use_deform), "inherit_scale": b.inherit_scale}
    for pb in o.pose.bones:
        bones[pb.name]["constraints"] = [{"name": c.name, "type": c.type, "props": _rna_props(c)} for c in pb.constraints]
    drivers = sorted(d.data_path for d in (o.animation_data.drivers if o.animation_data else []))
    return {"object": {**_object_record(o), "drivers": drivers}, "bones": bones}


def take(blend_path):
    import bpy
    sha = hashlib.sha256(Path(blend_path).read_bytes()).hexdigest()
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    snap = {"blend": {"path": str(blend_path).replace("\\", "/"), "sha256": sha}, "objects": {}, "materials": {}, "rig": {}}
    for o in bpy.data.objects:
        if o.type == "MESH":
            snap["objects"][o.name] = _mesh(o)
            for s in o.material_slots:
                if s.material and s.material.name not in snap["materials"]:
                    snap["materials"][s.material.name] = _material(s.material)
        elif o.type == "ARMATURE":
            snap["rig"][o.name] = _armature(o)
    return snap


if __name__ == "__main__":
    from tools.phase import component_digest as CD

    argv = sys.argv[sys.argv.index("--") + 1:]
    s = take(argv[0])
    js, npz = CD.save(s, argv[1])
    print("COMPONENT SNAPSHOT OK", s["blend"]["sha256"], {k: int(v["verts"].shape[0]) for k, v in s["objects"].items()}, js)
