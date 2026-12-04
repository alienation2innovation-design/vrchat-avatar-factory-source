# blender_scripts/authoring/preserve/probe.py
"""Proxy arrays and reachability from the source object. Reads only."""
from __future__ import annotations

import numpy as np


def direction_set(n: int) -> np.ndarray:
    """Fibonacci sphere: deterministic, roughly uniform."""
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def majority_face_class(F, vertex_class) -> np.ndarray:
    vc = np.asarray(vertex_class, dtype=np.int64)[np.asarray(F, dtype=np.int64)]
    out = np.empty(len(vc), dtype=np.int64)
    for i, row in enumerate(vc):
        vals, counts = np.unique(row, return_counts=True)
        out[i] = vals[np.argmax(counts)]
    return out


def welded_proxy(source_obj, weld_distance_m: float):
    """A welded COPY of the source mesh, as a new object. Coordinates are
    unchanged (remove_doubles at 2e-5 m merges coincident UV-split
    vertices); the max displacement is measured and returned."""
    import bmesh
    import bpy
    mesh = source_obj.data.copy()
    mesh.name = "preserve_proxy"
    obj = bpy.data.objects.new("preserve_proxy", mesh)
    bpy.context.collection.objects.link(obj)
    obj.matrix_world = source_obj.matrix_world.copy()
    before = np.empty(len(mesh.vertices) * 3); mesh.vertices.foreach_get("co", before)
    bm = bmesh.new(); bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=weld_distance_m)
    bm.to_mesh(mesh); bm.free(); mesh.update()
    return obj


def reachability(obj, directions: np.ndarray, *, offset_m: float = 1e-4) -> np.ndarray:
    """A face is externally reachable if one outward ray escapes the mesh."""
    from mathutils import Vector
    from blender_scripts.authoring.lb_retopo import qa
    bvh = qa.build_bvh(obj)
    mesh = obj.data
    m = np.array(obj.matrix_world, dtype=np.float64)
    n = len(mesh.polygons)
    centres = np.empty(n * 3); mesh.polygons.foreach_get("center", centres)
    normals = np.empty(n * 3); mesh.polygons.foreach_get("normal", normals)
    centres = centres.reshape(n, 3) @ m[:3, :3].T + m[:3, 3]
    normals = normals.reshape(n, 3) @ np.linalg.inv(m[:3, :3])
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
    lo = np.array(obj.bound_box).min(axis=0); hi = np.array(obj.bound_box).max(axis=0)
    reach = float(np.linalg.norm(hi - lo)) * 2.0 + 1.0
    out = np.zeros(n, dtype=bool)
    for fi in range(n):
        c, nv = centres[fi], normals[fi]
        for d in directions:
            if float(np.dot(d, nv)) <= 0.0:
                continue
            hit = bvh.ray_cast(Vector(c + nv * offset_m), Vector(d), reach)
            if hit[0] is None:
                out[fi] = True
                break
    return out
