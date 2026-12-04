# blender_scripts/authoring/preserve/bpyio.py
"""Mesh <-> numpy. The only bpy mesh accessors the preserve stages use."""
from __future__ import annotations

import numpy as np


def mesh_arrays(obj):
    """World-space vertices (N,3) and a triangle list (M,3) of a MESH object.
    Works on a bmesh COPY; the object's own mesh is untouched."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    n = len(bm.verts)
    V = np.array([v.co[:] for v in bm.verts], dtype=np.float64).reshape(n, 3)
    result = bmesh.ops.triangulate(bm, faces=bm.faces[:])
    face_map = result.get("face_map", {})
    F = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.int64).reshape(-1, 3)
    # original polygon index per triangle (for face attributes)
    origin = np.array([face_map.get(f, f).index if f in face_map else f.index
                       for f in bm.faces], dtype=np.int64)
    bm.free()
    m = np.array(obj.matrix_world, dtype=np.float64)
    V = V @ m[:3, :3].T + m[:3, 3]
    return V, F, origin


def face_int_attribute(obj, name: str) -> np.ndarray:
    attr = obj.data.attributes.get(name)
    if attr is None or attr.domain != "FACE" or attr.data_type != "INT":
        raise KeyError(f"{obj.name} has no INT FACE attribute {name!r}")
    out = np.empty(len(attr.data), dtype=np.int64)
    attr.data.foreach_get("value", out)
    return out


def object_from_arrays(name: str, V, F, face_int_attrs=None):
    import bpy
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(map(float, p)) for p in np.asarray(V)], [],
                     [tuple(map(int, f)) for f in np.asarray(F)])
    mesh.update()
    for attr_name, values in (face_int_attrs or {}).items():
        attr = mesh.attributes.new(attr_name, "INT", "FACE")
        attr.data.foreach_set("value", np.asarray(values, dtype=np.int32))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj
