"""Measure the bound sources. Raw numbers out, nothing in.

WHAT THIS EMITS. For the full-body master: object inventory, world-space
extents, triangle and material inventory, and 201 horizontal slices of
the mesh with the connected cross-section components at each (count,
centroid, extents, area proxy). For the right-hand master: the same
inventory plus slices along its principal axis. For each P-8k
candidate: the armature's bone heads and tails, every mesh's vertex
groups with counts and extents, and the coordinates of every small
group (a seam ring, a landmark set). Every value is in the source's own
frame and units.

WHAT IT DOES NOT DO. It does not normalize, scale, re-pose, sculpt,
rig, decimate, or write a source. It derives no station and names no
interface: `tools.af.lord_z_components write-foundation` does that on
the host, from this receipt, where the derivation is testable without
Blender. A value the mesh does not support is absent here and
UNMEASURED there.

WHY SLICES AND NOT LANDMARKS. A fused Meshy body has no vertex identity
to reuse and no separated garments to measure through. Horizontal
cross-sections are what the mesh actually supports: where the neck
narrows, where the arms leave the torso, where the legs split, all read
directly from the number and extent of contour components per height.
The confidence of anything derived from them is reported by the host.

Imports are opened only after every snapshot rehashes to the digest the
job bound; the host held a deny-write/delete lease meanwhile.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common

RECEIPT_SCHEMA = "af-lord-z-foundation-measurement/1"
BODY_SLICES = 201
HAND_SLICES = 61
#: Grid cell for cross-section clustering, as a fraction of the mesh's
#: longest extent. Two contour points closer than this share a cell or
#: an adjacent one and belong to one component.
CLUSTER_CELL_FRACTION = 0.012
SMALL_GROUP_COORDS_MAX = 400


# --- geometry helpers (numpy, no bpy) ------------------------------------

def _components(points: np.ndarray, cell: float) -> list[dict]:
    """Connected components of 2-D points on a grid with 8-neighbourhood."""
    if points.shape[0] == 0:
        return []
    cells = np.floor(points / cell).astype(np.int64)
    keys = {}
    for i, (cx, cy) in enumerate(map(tuple, cells)):
        keys.setdefault((cx, cy), []).append(i)
    seen = set()
    comps = []
    for start in keys:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        members = []
        while stack:
            cx, cy = stack.pop()
            members.extend(keys[(cx, cy)])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (cx + dx, cy + dy)
                    if nb in keys and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        pts = points[members]
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        comps.append({
            "count": int(len(members)),
            "centroid": [float(v) for v in pts.mean(axis=0)],
            "min": [float(v) for v in lo],
            "max": [float(v) for v in hi],
            "extent": [float(v) for v in (hi - lo)],
        })
    comps.sort(key=lambda c: (c["centroid"][0], c["centroid"][1]))
    return comps


def _slice_points(verts: np.ndarray, edges: np.ndarray, axis_values: np.ndarray,
                  level: float, plane_axes: np.ndarray) -> np.ndarray:
    a0 = axis_values[edges[:, 0]]
    a1 = axis_values[edges[:, 1]]
    crossing = (a0 <= level) != (a1 <= level)
    if not crossing.any():
        return np.zeros((0, 2))
    e = edges[crossing]
    t = (level - a0[crossing]) / (a1[crossing] - a0[crossing])
    p = verts[e[:, 0]] + (verts[e[:, 1]] - verts[e[:, 0]]) * t[:, None]
    return p @ plane_axes.T


def slices_along(verts: np.ndarray, edges: np.ndarray, axis: np.ndarray,
                 plane_axes: np.ndarray, count: int) -> dict:
    """`count` evenly spaced cross-sections along `axis`."""
    axis = axis / np.linalg.norm(axis)
    values = verts @ axis
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    extent = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    cell = max(extent * CLUSTER_CELL_FRACTION, 1e-6)
    levels = np.linspace(lo, hi, count)
    rows = []
    for level in levels:
        pts = _slice_points(verts, edges, values, float(level), plane_axes)
        rows.append({
            "level": float(level),
            "t": float((level - lo) / span) if span > 0 else 0.0,
            "components": _components(pts, cell),
        })
    return {"axis": [float(v) for v in axis],
            "plane_axes": [[float(v) for v in row] for row in plane_axes],
            "min": lo, "max": hi, "span": span, "cell": cell,
            "count": count, "rows": rows}


def principal_axes(verts: np.ndarray) -> np.ndarray:
    centred = verts - verts.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return vt  # rows: principal, second, third


def _stats(verts: np.ndarray) -> dict:
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    return {"min": [float(v) for v in lo], "max": [float(v) for v in hi],
            "extent": [float(v) for v in (hi - lo)],
            "centroid": [float(v) for v in verts.mean(axis=0)],
            "vertices": int(verts.shape[0])}


# --- bpy side ----------------------------------------------------------------

def _mesh_arrays(obj):
    import bpy  # noqa: F401
    mesh = obj.data
    n = len(mesh.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(obj.matrix_world, dtype=np.float64)
    world = (m @ np.c_[co, np.ones(n)].T).T[:, :3]
    ne = len(mesh.edges)
    edges = np.empty(ne * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    mesh.calc_loop_triangles()
    tris = len(mesh.loop_triangles)
    return world, edges, tris


def _materials_of(obj) -> list:
    out = []
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None:
            out.append({"name": None})
            continue
        images = []
        if mat.use_nodes and mat.node_tree:
            for node in mat.node_tree.nodes:
                img = getattr(node, "image", None)
                if img is not None:
                    images.append({"name": img.name,
                                   "size": [int(v) for v in img.size],
                                   "channels": int(img.channels)})
        out.append({"name": mat.name, "images": images})
    return out


def _import_glb(snapshot: common.Snapshot) -> dict:
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    started = time.time()
    bpy.ops.import_scene.gltf(filepath=str(snapshot.path))
    objects = []
    all_verts = []
    all_edges = []
    offset = 0
    tris_total = 0
    for obj in bpy.data.objects:
        row = {"name": obj.name, "type": obj.type,
               "matrix_world": [[float(v) for v in r] for r in obj.matrix_world],
               "parent": obj.parent.name if obj.parent else None}
        if obj.type == "MESH":
            verts, edges, tris = _mesh_arrays(obj)
            row.update(_stats(verts))
            row["triangles"] = int(tris)
            row["edges"] = int(edges.shape[0])
            row["materials"] = _materials_of(obj)
            row["shape_keys"] = (len(obj.data.shape_keys.key_blocks)
                                 if obj.data.shape_keys else 0)
            row["vertex_groups"] = [vg.name for vg in obj.vertex_groups]
            all_verts.append(verts)
            all_edges.append(edges + offset)
            offset += verts.shape[0]
            tris_total += tris
        elif obj.type == "ARMATURE":
            row["bones"] = [b.name for b in obj.data.bones]
        objects.append(row)
    if not all_verts:
        raise common.JobError(f"{snapshot.source_id}: the GLB has no mesh")
    verts = np.vstack(all_verts)
    edges = np.vstack(all_edges)
    return {"objects": objects, "verts": verts, "edges": edges,
            "triangles": int(tris_total), "whole": _stats(verts),
            "import_seconds": round(time.time() - started, 3),
            "scene_unit_settings": {
                "system": bpy.context.scene.unit_settings.system,
                "scale_length": float(
                    bpy.context.scene.unit_settings.scale_length)}}


def measure_full_body(snapshot: common.Snapshot) -> dict:
    data = _import_glb(snapshot)
    verts, edges = data.pop("verts"), data.pop("edges")
    z = np.array([0.0, 0.0, 1.0])
    plane = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    data["slices_z"] = slices_along(verts, edges, z, plane, BODY_SLICES)
    axes = principal_axes(verts)
    data["principal_axes"] = [[float(v) for v in row] for row in axes]
    return data


def measure_hand(snapshot: common.Snapshot) -> dict:
    data = _import_glb(snapshot)
    verts, edges = data.pop("verts"), data.pop("edges")
    axes = principal_axes(verts)
    data["principal_axes"] = [[float(v) for v in row] for row in axes]
    data["slices_principal"] = slices_along(verts, edges, axes[0], axes[1:3],
                                            HAND_SLICES)
    return data


HAND_BONE_PREFIXES = {
    "left": ("LeftHand", "LeftThumb", "LeftIndex", "LeftMiddle", "LeftRing",
             "LeftLittle"),
    "right": ("RightHand", "RightThumb", "RightIndex", "RightMiddle",
              "RightRing", "RightLittle"),
}


def _hand_regions(obj, verts: np.ndarray, edges: np.ndarray) -> dict:
    """The hand region per side by DOMINANT bone weight, and its boundary
    loop: the region vertices that share an edge with a non-region vertex.
    Nothing here is a landmark; it is the welded seam the P-8k hand
    already carries, read back from the weights the candidate ships."""
    index_to_name = {g.index: g.name for g in obj.vertex_groups}
    n = len(obj.data.vertices)
    dominant = [None] * n
    for v in obj.data.vertices:
        best, best_w = None, 0.0
        for g in v.groups:
            if g.weight > best_w:
                best, best_w = index_to_name.get(g.group), g.weight
        dominant[v.index] = best
    out = {}
    for side, prefixes in HAND_BONE_PREFIXES.items():
        mask = np.array([bool(d and d.startswith(prefixes)) for d in dominant])
        if not mask.any():
            out[side] = {"vertices": 0, "boundary_vertices": 0}
            continue
        e0 = mask[edges[:, 0]]
        e1 = mask[edges[:, 1]]
        crossing = e0 != e1
        ring_idx = np.unique(np.where(e0[crossing], edges[crossing, 0],
                                      edges[crossing, 1]))
        region = verts[mask]
        row = {
            "label_bones": list(prefixes),
            "label_rule": "dominant weight, no floor",
            "vertices": int(mask.sum()),
            "boundary_vertices": int(ring_idx.shape[0]),
            "region_centroid": [float(v) for v in region.mean(axis=0)],
            "region_min": [float(v) for v in region.min(axis=0)],
            "region_max": [float(v) for v in region.max(axis=0)],
        }
        if 0 < ring_idx.shape[0] <= SMALL_GROUP_COORDS_MAX:
            row["boundary_indices"] = [int(i) for i in ring_idx]
            row["boundary_coords"] = [[float(c) for c in p]
                                      for p in verts[ring_idx]]
        out[side] = row
    return out


def measure_p8k(snapshot: common.Snapshot) -> dict:
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(snapshot.path), load_ui=False)
    armatures = []
    meshes = []
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE":
            m = np.array(obj.matrix_world, dtype=np.float64)
            bones = {}
            for bone in obj.data.bones:
                head = m @ np.r_[np.array(bone.head_local), 1.0]
                tail = m @ np.r_[np.array(bone.tail_local), 1.0]
                bones[bone.name] = {
                    "head": [float(v) for v in head[:3]],
                    "tail": [float(v) for v in tail[:3]],
                    "parent": bone.parent.name if bone.parent else None,
                }
            armatures.append({"name": obj.name, "bones": bones})
        elif obj.type == "MESH":
            verts, edges, tris = _mesh_arrays(obj)
            groups = {}
            index_to_name = {g.index: g.name for g in obj.vertex_groups}
            members: dict[str, list] = {name: [] for name in index_to_name.values()}
            for v in obj.data.vertices:
                for g in v.groups:
                    name = index_to_name.get(g.group)
                    if name is not None and g.weight > 0.0:
                        members[name].append(v.index)
            for name, idx in members.items():
                row = {"count": len(idx)}
                if idx:
                    pts = verts[np.array(idx)]
                    row.update({k: v for k, v in _stats(pts).items()
                                if k != "vertices"})
                    if len(idx) <= SMALL_GROUP_COORDS_MAX:
                        row["indices"] = [int(i) for i in idx]
                        row["coords"] = [[float(c) for c in p] for p in pts]
                groups[name] = row
            meshes.append({
                "name": obj.name, "triangles": int(tris),
                "edges": int(edges.shape[0]), "vertex_groups": groups,
                "hand_regions": (_hand_regions(obj, verts, edges)
                                 if len(obj.vertex_groups) > 1 else {}),
                "shape_keys": (len(obj.data.shape_keys.key_blocks)
                               if obj.data.shape_keys else 0),
                "materials": _materials_of(obj),
                **_stats(verts),
            })
    return {"blend_filepath_after_open": bpy.data.filepath,
            "armatures": armatures, "meshes": meshes}


MEASURERS = {
    "full_body": measure_full_body,
    "hand4a_right": measure_hand,
    "p8k_left": measure_p8k,
    "p8k_right": measure_p8k,
}


def run(job: dict) -> dict:
    """The registered `measure-foundation` action. Mutates no source."""
    owner = common.transaction_owner("lord_z foundation_probe")
    snapshots = common.require_snapshots(job)
    roles = {s.role for s in snapshots}
    missing = sorted(set(MEASURERS) - roles)
    if missing:
        raise common.JobError(f"job lacks snapshots for roles {missing}")
    started = time.time()
    measured = {}
    # GLB imports first (they replace the empty scene); the .blend opens
    # last, because opening a .blend discards whatever is in the scene.
    ordered = sorted(snapshots, key=lambda s: (s.role.startswith("p8k"), s.role))
    for snap in ordered:
        fn = MEASURERS.get(snap.role)
        if fn is None:
            raise common.JobError(f"unknown snapshot role {snap.role!r}")
        measured[snap.role] = {
            "source_id": snap.source_id, "snapshot_path": str(snap.path),
            "sha256": snap.sha256, "bytes": snap.bytes,
            "measurement": fn(snap),
        }
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"],
        "lineage_id": job["lineage_id"],
        "action": job["action"],
        "component": job["component"],
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": common.hashlib.sha256(
            owner.encode("utf-8")).hexdigest(),
        "snapshots": [{"source_id": s.source_id, "role": s.role,
                       "sha256": s.sha256, "bytes": s.bytes}
                      for s in snapshots],
        "measured": measured,
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False,
        "wrote_blend": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
