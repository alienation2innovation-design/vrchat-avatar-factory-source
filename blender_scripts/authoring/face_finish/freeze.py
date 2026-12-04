"""Candidate freeze proof (wording is deliberately narrow: what is digested is listed below; anything not listed is NOT proven): digest everything a face-finish stage must NOT change, before and after, and compare against an explicit allow-list.

`snapshot(bpy)` reads (never writes) the open file: per object (type, parent, world matrix), per mesh (vertex positions, edges, loops, UV layers, every attribute -
including custom normals, sharp flags, `lb_interior`, regions - vertex groups and weights, material slots, per-key coordinates), armatures (bones and matrices) and
images (name, path, size, and the source file's sha256 when it exists on disk). `diff(before, after)` returns every path that changed; the stage refuses to save unless every
changed path is covered by the allow-list it declares for the mode it runs. The pure functions import no bpy and are host-tested.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

ATTR_PROP = {"FLOAT": ("value", 1), "INT": ("value", 1), "BOOLEAN": ("value", 1), "INT8": ("value", 1), "FLOAT_VECTOR": ("vector", 3), "FLOAT_COLOR": ("color", 4),
             "BYTE_COLOR": ("color", 4), "FLOAT2": ("vector", 2), "INT32_2D": ("value", 2), "INT16_2D": ("value", 2)}


def digest(array) -> str:
    a = np.ascontiguousarray(np.asarray(array))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def flatten(tree, prefix=""):
    """{"/"-joined path: leaf} of a nested dict/list of digests and scalars."""
    out = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(flatten(v, "%s%s/" % (prefix, k)))
    elif isinstance(tree, (list, tuple)):
        for i, v in enumerate(tree):
            out.update(flatten(v, "%s%d/" % (prefix, i)))
    else:
        out[prefix[:-1]] = tree
    return out


def diff(before: dict, after: dict) -> list[str]:
    """Every "/"-joined path whose value differs (or exists on one side only)."""
    b, a = flatten(before), flatten(after)
    return sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))


def uncovered(changed: list[str], allowed_prefixes: list[str]) -> list[str]:
    """Changed paths not under any allowed prefix (prefix match on whole "/" components; names may contain dots)."""
    out = []
    for path in changed:
        if not any(path == p or path.startswith(p + "/") for p in allowed_prefixes):
            out.append(path)
    return out


def orphans(raw) -> dict:
    """Datablocks Blender will NOT write: zero users and no fake user. `raw["users"]` is recorded by `snapshot` from the live file."""
    out = {}
    for coll, rows in (raw.get("users") or {}).items():
        names = sorted(n for n, (users, fake) in rows.items() if users == 0 and not fake)
        if names:
            out[coll] = names
    return out


def drop(snap: dict, dropped: dict) -> dict:
    """A copy of `snap` without the named orphan datablocks (they cannot survive a save, so they cannot be compared after it)."""
    import copy
    s = copy.deepcopy(snap)
    for name in dropped.get("images", ()):
        s["images"].pop(name, None)
    for name in dropped.get("materials", ()):
        s["materials"].pop(name, None)
    for name in dropped.get("objects", ()):
        s["objects"].pop(name, None)
    return s


def difference_rows(before: dict, after: dict) -> list[dict]:
    """Actionable diff: every changed leaf with BOTH values (absent shown as <absent>), so a failure says what changed, not just where."""
    b, a = flatten(before), flatten(after)
    return [{"path": k, "before": b.get(k, "<absent>"), "after": a.get(k, "<absent>")} for k in sorted(set(a) | set(b)) if a.get(k, "<absent>") != b.get(k, "<absent>")]


def sha256_file(path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


#: attributes whose change would alter appearance or the authored face; if one of these cannot be measured the stage REFUSES (it never calls it proven)
CRITICAL_ATTRIBUTES = ("custom_normal", "sharp_edge", "sharp_face", "lb_interior", "UVMap", "lb_region", "lb_matclass", "lb_basecolour", "af_derived")
#: pure UI selection state: not geometry, not appearance, rewritten by Blender on save/open
SELECTION_STATE = (".select_vert", ".select_edge", ".select_poly")


def _attr_digest(attr):
    """Digest of one attribute, or "UNMEASURED:<why>". UNMEASURED is NOT a value to compare: `unmeasured(snap)` lists them and the stage refuses on a critical one."""
    spec = ATTR_PROP.get(attr.data_type)
    if spec is None:
        return "UNMEASURED:type:" + attr.data_type
    prop, k = spec
    n = len(attr.data)
    buf = np.empty(n * k, dtype=np.float64)
    try:
        attr.data.foreach_get(prop, buf)
    except Exception as exc:
        return "UNMEASURED:%s:%s" % (attr.data_type, type(exc).__name__)
    return digest(buf)


def unmeasured(snap) -> list[str]:
    """Every digest in a snapshot that is an UNMEASURED marker (path list)."""
    return sorted(k for k, v in flatten(snap).items() if isinstance(v, str) and v.startswith("UNMEASURED"))


def critical_unmeasured(snap) -> list[str]:
    return [p for p in unmeasured(snap) if any("/attributes/%s" % c in p or p.endswith("/%s" % c) for c in CRITICAL_ATTRIBUTES)]


def rows_changed(old, new, tol=0.0):
    """Row indices where two (N,3) arrays differ (exactly when tol == 0)."""
    d = np.abs(np.asarray(new, dtype=np.float64) - np.asarray(old, dtype=np.float64)).max(axis=1)
    return [int(i) for i in np.nonzero(d > tol)[0]]


def exact_support(old, new, expected) -> list[str]:
    """Problems if `new` differs from `old` on any row other than `expected`, or fails to differ on an expected row. Empty list = exactly the expected support."""
    got = set(rows_changed(old, new))
    want = set(int(v) for v in expected)
    problems = []
    if got - want:
        problems.append("rows changed outside the solved support: %s" % sorted(got - want)[:10])
    if want - got:
        problems.append("expected rows did not change: %s" % sorted(want - got)[:10])
    return problems


def material_fingerprint(mat):
    """Everything about a material that decides how it renders: colours, node graph (type, every input default, image binding), links."""
    d = {"use_nodes": bool(mat.use_nodes), "diffuse_color": digest(np.array(mat.diffuse_color, dtype=np.float64)), "metallic": round(float(mat.metallic), 9),
         "roughness": round(float(mat.roughness), 9), "blend_method": str(getattr(mat, "blend_method", None)), "backface_culling": bool(getattr(mat, "use_backface_culling", False))}
    tree = mat.node_tree if mat.use_nodes else None
    if tree is not None:
        nodes = {}
        for n in tree.nodes:
            ins = {}
            for i, s in enumerate(n.inputs):
                dv = getattr(s, "default_value", None)
                try:
                    ins["%d:%s" % (i, s.identifier)] = digest(np.array(dv, dtype=np.float64).ravel()) if hasattr(dv, "__len__") else repr(round(float(dv), 9))
                except Exception:
                    ins["%d:%s" % (i, s.identifier)] = repr(dv)
            entry = {"type": n.type, "inputs": ins}
            if n.type == "TEX_IMAGE":
                entry["image"] = n.image.name if n.image else None
            nodes[n.name] = entry
        d["nodes"] = nodes
        d["links"] = sorted("%s.%s->%s.%s" % (l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier) for l in tree.links)
    return d


def rig_fingerprint(obj):
    """Armature identity: per bone parent, deform flag, connect, head/tail/matrix; plus modifiers and constraints of the object. NOT a deformation proof."""
    out = {}
    if obj.type == "ARMATURE":
        out["bones"] = {b.name: {"parent": b.parent.name if b.parent else None, "deform": bool(b.use_deform), "connected": bool(b.use_connect),
                                 "head": digest(np.array(b.head_local, dtype=np.float64)), "tail": digest(np.array(b.tail_local, dtype=np.float64)),
                                 "matrix": digest(np.array(b.matrix_local, dtype=np.float64))} for b in obj.data.bones}
        out["pose_constraints"] = {pb.name: [(c.type, c.name) for c in pb.constraints] for pb in obj.pose.bones} if obj.pose else {}
    out["modifiers"] = [(m.name, m.type, getattr(getattr(m, "object", None), "name", None)) for m in obj.modifiers]
    out["constraints"] = [(c.type, c.name) for c in obj.constraints]
    return out


def snapshot(bpy):
    """(digests, raw) of the open file. `raw` keeps material_index arrays per mesh object for face-level comparison."""
    snap, raw = {"objects": {}, "images": {}, "materials": []}, {}
    for o in sorted(bpy.data.objects, key=lambda x: x.name):
        e = {"type": o.type, "parent": o.parent.name if o.parent else None, "matrix_world": digest(np.array(o.matrix_world, dtype=np.float64)),
             "material_slots": [s.material.name if s.material else None for s in o.material_slots]}
        if o.type == "MESH":
            m = o.data
            nv, nf, nl = len(m.vertices), len(m.polygons), len(m.loops)
            co = np.empty(nv * 3)
            m.vertices.foreach_get("co", co)
            ls = np.empty(nf, dtype=np.int64)
            lt = np.empty(nf, dtype=np.int64)
            m.polygons.foreach_get("loop_start", ls)
            m.polygons.foreach_get("loop_total", lt)
            lv = np.empty(nl, dtype=np.int64)
            m.loops.foreach_get("vertex_index", lv)
            ed = np.empty(len(m.edges) * 2, dtype=np.int64)
            m.edges.foreach_get("vertices", ed)
            mi = np.empty(nf, dtype=np.int64)
            m.polygons.foreach_get("material_index", mi)
            raw[o.name] = {"material_index": mi.copy()}
            e["mesh"] = {"vertices": digest(co), "faces": digest(np.c_[ls, lt]), "loops": digest(lv), "edges": digest(ed), "material_index": digest(mi),
                         "uv": {u.name: digest(_uv(u, nl)) for u in m.uv_layers},
                         "attributes": {a.name: _attr_digest(a) for a in m.attributes if a.name != "material_index" and a.name not in SELECTION_STATE},
                         "corner_normals": _corner_normals(m),
                         "has_custom_normals": bool(m.has_custom_normals),
                         "vertex_groups": {"names": [g.name for g in o.vertex_groups], "weights": _groups(m)},
                         "shape_keys": _keys(m)}
        e["rig"] = rig_fingerprint(o)
        snap["objects"][o.name] = e
    for im in sorted(bpy.data.images, key=lambda x: x.name):
        path = bpy.path.abspath(im.filepath) if im.filepath else ""
        # the RESOLVED absolute path, not the stored string: save_as remaps relative image paths to the new file's location, the file they name is the same
        packed = hashlib.sha256(bytes(im.packed_file.data)).hexdigest() if im.packed_file else None
        snap["images"][im.name] = {"path": os.path.normcase(os.path.normpath(path)) if (path and not im.packed_file) else "", "size": list(im.size), "source": im.source,
                                   "file_sha256": None if im.packed_file else (sha256_file(path) if path else None), "packed_sha256": packed}
    snap["materials"] = {x.name: material_fingerprint(x) for x in sorted(bpy.data.materials, key=lambda x: x.name)}
    raw["users"] = {coll: {x.name: (int(x.users), bool(x.use_fake_user)) for x in getattr(bpy.data, coll)} for coll in ("images", "materials", "objects", "meshes")}
    for im in bpy.data.images:                                                              # context for a failure diagnostic, never compared
        raw.setdefault("image_context", {})[im.name] = {"source": im.source, "users": int(im.users), "fake_user": bool(im.use_fake_user), "is_dirty": bool(im.is_dirty),
                                                        "filepath": im.filepath, "packed": bool(im.packed_file), "size": list(im.size), "has_data": bool(im.has_data)}
    return snap, raw


def _corner_normals(mesh):
    """The EVALUATED corner normals (custom normals included) - measured independently of the raw custom_normal attribute encoding."""
    try:
        n = len(mesh.corner_normals)
        a = np.empty(n * 3)
        mesh.corner_normals.foreach_get("vector", a)
        return digest(a)
    except Exception as exc:
        return "UNMEASURED:corner_normals:%s" % type(exc).__name__


def _uv(layer, n):
    a = np.empty(n * 2)
    layer.data.foreach_get("uv", a)
    return a


def _groups(mesh):
    rows = []
    for v in mesh.vertices:
        for g in v.groups:
            rows.append((v.index, g.group, round(g.weight, 9)))
    return digest(np.array(rows, dtype=np.float64)) if rows else "empty"


def _keys(mesh):
    keys = mesh.shape_keys
    if keys is None:
        return None
    out = {}
    for kb in keys.key_blocks:
        a = np.empty(len(kb.data) * 3)
        kb.data.foreach_get("co", a)
        out[kb.name] = {"relative": kb.relative_key.name, "value": round(float(kb.value), 9), "mute": bool(kb.mute), "co": digest(a)}
    return out
