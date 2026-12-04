"""Shared helpers for the hinge-fix lane (OPT-1 coplanar forearm / OPT-2 elbow-to-plane). Import from a Blender stage.

snapshot()   -> everything a candidate must prove unchanged (mesh coords, shape keys, UVs, materials, weights, bones, objects)
diff(a, b)   -> which vertices / bones / groups differ, per object
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import bpy

REPO = Path(r"C:\Projects\vrchat-avatar-factory")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1))))


def rodrigues(axis, deg):
    a = unit(axis)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def mesh_co(me):
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def weights(ob):
    names = [g.name for g in ob.vertex_groups]
    W = np.zeros((len(ob.data.vertices), len(names)))
    for v in ob.data.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight
    return names, W


def evaluated_world(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    co = mesh_co(me)
    ev.to_mesh_clear()
    M = np.array(ob.matrix_world)
    return co @ M[:3, :3].T + M[:3, 3]


def snapshot():
    snap = {"objects": {}, "bones": {}}
    for o in bpy.data.objects:
        e = {"type": o.type, "matrix": np.array(o.matrix_world), "parent": o.parent.name if o.parent else None}
        if o.type == "MESH":
            me = o.data
            e["co"] = mesh_co(me)
            e["nv"] = len(me.vertices); e["np"] = len(me.polygons)
            e["mat_idx"] = np.array([p.material_index for p in me.polygons])
            e["materials"] = [m.name if m else None for m in me.materials]
            e["poly_verts"] = h(np.array([len(p.vertices) for p in me.polygons]))
            e["uv"] = {}
            for uv in me.uv_layers:
                a = np.empty(len(me.loops) * 2); uv.data.foreach_get("uv", a); e["uv"][uv.name] = a
            e["shape_keys"] = {}
            if me.shape_keys:
                for kb in me.shape_keys.key_blocks:
                    a = np.empty(len(me.vertices) * 3); kb.data.foreach_get("co", a)
                    e["shape_keys"][kb.name] = (a.reshape(-1, 3), float(kb.value), kb.relative_key.name, kb.mute)
            e["groups"], e["W"] = weights(o)
            e["modifiers"] = [(m.type, m.object.name if getattr(m, "object", None) else None) for m in o.modifiers]
        snap["objects"][o.name] = e
    for o in bpy.data.objects:
        if o.type == "ARMATURE":
            for b in o.data.bones:
                snap["bones"][b.name] = {"head": np.array(b.head_local), "tail": np.array(b.tail_local),
                                         "matrix": np.array(b.matrix_local), "parent": b.parent.name if b.parent else None,
                                         "connect": b.use_connect, "deform": b.use_deform, "roll": None}
    return snap


def diff(a, b, tol=0.0):
    """What changed between two snapshots. Returns a JSON-able dict."""
    out = {"objects_added": sorted(set(b["objects"]) - set(a["objects"])), "objects_removed": sorted(set(a["objects"]) - set(b["objects"])),
           "meshes": {}, "bones_changed": {}, "objects_moved": [], "structure_problems": []}
    for n, ea in a["objects"].items():
        eb = b["objects"].get(n)
        if eb is None:
            continue
        if np.abs(ea["matrix"] - eb["matrix"]).max() > 0:
            out["objects_moved"].append(n)
        if ea["type"] != "MESH":
            continue
        d = {}
        cd = np.abs(ea["co"] - eb["co"]).max(axis=1)
        d["vertices_moved"] = np.flatnonzero(cd > tol)
        d["max_move_mm"] = float(cd.max() * 1000) if len(cd) else 0.0
        for key in ("nv", "np", "poly_verts", "materials", "groups", "modifiers", "parent"):
            if ea[key] != eb[key]:
                out["structure_problems"].append("%s.%s changed" % (n, key))
        if not np.array_equal(ea["mat_idx"], eb["mat_idx"]):
            out["structure_problems"].append(n + ".material indices changed")
        for k in set(ea["uv"]) | set(eb["uv"]):
            if k not in ea["uv"] or k not in eb["uv"] or not np.array_equal(ea["uv"][k], eb["uv"][k]):
                out["structure_problems"].append("%s.UV %s changed" % (n, k))
        if list(ea["shape_keys"]) != list(eb["shape_keys"]):
            out["structure_problems"].append(n + ".shape key names/order changed")
        sk = {}
        for k, (ca, va, ra, ma) in ea["shape_keys"].items():
            if k not in eb["shape_keys"]:
                continue
            cb, vb, rb, mb = eb["shape_keys"][k]
            if (va, ra, ma) != (vb, rb, mb):
                out["structure_problems"].append("%s.shape key %s value/relative/mute changed" % (n, k))
            sk[k] = np.flatnonzero(np.abs(ca - cb).max(axis=1) > tol)
        d["shape_key_vertices_moved"] = sk
        if ea["W"].shape == eb["W"].shape:
            dw = np.abs(ea["W"] - eb["W"])
            d["weight_rows_changed"] = np.flatnonzero(dw.max(axis=1) > tol)
            d["weight_groups_changed"] = [ea["groups"][j] for j in np.flatnonzero(dw.max(axis=0) > tol)]
            d["max_weight_change"] = float(dw.max()) if dw.size else 0.0
        out["meshes"][n] = d
    for n, ba in a["bones"].items():
        bb = b["bones"].get(n)
        if bb is None:
            out["structure_problems"].append("bone %s removed" % n); continue
        dm = float(np.abs(ba["matrix"] - bb["matrix"]).max())
        for key in ("parent", "connect", "deform"):
            if ba[key] != bb[key]:
                out["structure_problems"].append("bone %s.%s changed" % (n, key))
        if dm > tol:
            out["bones_changed"][n] = dm
    for n in b["bones"]:
        if n not in a["bones"]:
            out["structure_problems"].append("bone %s added" % n)
    return out


def summarize_diff(d):
    s = {k: v for k, v in d.items() if k != "meshes"}
    s["meshes"] = {}
    for n, m in d["meshes"].items():
        s["meshes"][n] = {"vertices_moved": int(len(m["vertices_moved"])), "max_move_mm": round(m["max_move_mm"], 4),
                          "shape_key_vertices_moved": {k: int(len(v)) for k, v in m["shape_key_vertices_moved"].items() if len(v)},
                          "weight_rows_changed": int(len(m.get("weight_rows_changed", []))),
                          "weight_groups_changed": m.get("weight_groups_changed", []), "max_weight_change": round(m.get("max_weight_change", 0), 6)}
    return s


def side_bones(arm, side):
    """Names of {side}LowerArm and every descendant (Hand + digits)."""
    out = []
    def visit(b):
        out.append(b.name)
        for c in b.children:
            visit(c)
    visit(arm.data.bones[side + "LowerArm"])
    return out
