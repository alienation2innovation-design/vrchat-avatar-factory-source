"""Freeze proofs over a host mesh: what a coordinate-only stage must leave alone.

The deform family's stages proved "nothing else changed" with three
small helpers that lived in a product module
(`hand_integration._uv_census`, `_content_sha`, `changed_vertex_count`)
and one in a stage (`joint_weight_resplit.shape_key_digest`). A generic
limb stage may not import a product module for them, so they are
re-stated here over the HOST MESH API BY DUCK TYPE: every function takes
an object shaped like `bpy.types.Mesh` (`vertices`, `loops`, `polygons`,
`uv_layers`, `materials`, `shape_keys`) and imports nothing from Blender,
so a unit test can hand it a stub and check what it digests.

Each digest names ONE attribute, so a report can say WHICH attribute
changed rather than "the content hash differs":

  corners          -- loop -> vertex index (the topology of faces)
  material_index   -- per-face slot index
  material_slots   -- the slot NAMES, in order
  uv:<layer>       -- every loop's UV of that layer
  shape_keys       -- every key block's name and coordinates
  vertex_groups    -- the group NAMES, in order
  weights          -- every (vertex, group, weight) triple

Coordinates are deliberately NOT here: a coordinate digest changes on
purpose in a restoration, and its proof is `restore.frozen_rows_changed`
(index-aligned) or `restore.changed_vertex_count` (index-free), over the
frozen set only.
"""
from __future__ import annotations

import hashlib

import numpy as np

UV_AREA_EPS = 1e-9
NO_SHAPE_KEYS = "NO_SHAPE_KEYS"


def polygon_area_2d(uvs) -> float:
    a = np.asarray(uvs, dtype=np.float64)
    if a.ndim != 2 or len(a) < 3:
        return 0.0
    x, y = a[:, 0], a[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype.str).encode("ascii"))
        h.update(repr(tuple(a.shape)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def _get(collection, attr, count, dtype, width=1):
    """`foreach_get` when the host offers it, else a Python loop."""
    out = np.empty(count * width, dtype=dtype)
    if hasattr(collection, "foreach_get"):
        collection.foreach_get(attr, out)
    else:
        vals = [getattr(item, attr) for item in collection]
        out[:] = np.asarray(vals, dtype=dtype).reshape(-1) if count else out
    return out


def uv_census(me) -> dict:
    """Faces at zero UV area, faces pointing at an empty material slot,
    faces per material name, and the slot names, off the mesh as it is."""
    uvl = me.uv_layers.active if me.uv_layers else None
    slots = [m.name if m is not None else None for m in me.materials]
    counts: dict = {}
    on_empty = 0
    degenerate = 0 if uvl is not None else None
    for poly in me.polygons:
        mi = int(poly.material_index)
        name = slots[mi] if 0 <= mi < len(slots) else None
        if name is None:
            on_empty += 1
        else:
            counts[name] = counts.get(name, 0) + 1
        if uvl is not None:
            uvs = [tuple(uvl.data[li].uv) for li in poly.loop_indices]
            if polygon_area_2d(uvs) < UV_AREA_EPS:
                degenerate += 1
    return {"degenerate_uv_faces": degenerate, "faces_on_empty_slot": on_empty,
            "faces_by_material": counts, "material_slots": slots,
            "uv_layer": uvl.name if uvl is not None else None,
            "faces": len(me.polygons)}


def shape_key_digest(me) -> str:
    if getattr(me, "shape_keys", None) is None:
        return NO_SHAPE_KEYS
    h = hashlib.sha256()
    for kb in me.shape_keys.key_blocks:
        co = _get(kb.data, "co", len(kb.data), np.float32, 3)
        h.update(kb.name.encode("utf-8"))
        h.update(co.tobytes())
    return h.hexdigest()


def weights_digest(me) -> str:
    """Every (vertex index, group index, weight) triple, in vertex order."""
    h = hashlib.sha256()
    for v in me.vertices:
        for g in v.groups:
            h.update(np.array([v.index, g.group], dtype=np.int64).tobytes())
            h.update(np.array([g.weight], dtype=np.float32).tobytes())
    return h.hexdigest()


def attribute_digests(me, vertex_group_names=()) -> dict:
    """One sha256 per attribute (see the module docstring)."""
    out = {}
    corners = _get(me.loops, "vertex_index", len(me.loops), np.int32)
    out["corners"] = _digest(corners)
    mat = _get(me.polygons, "material_index", len(me.polygons), np.int32)
    out["material_index"] = _digest(mat)
    slots = [m.name if m is not None else "" for m in me.materials]
    out["material_slots"] = hashlib.sha256("\n".join(slots).encode("utf-8")).hexdigest()
    for layer in me.uv_layers:
        uv = _get(layer.data, "uv", len(layer.data), np.float32, 2)
        out["uv:" + layer.name] = _digest(uv)
    out["shape_keys"] = shape_key_digest(me)
    out["vertex_groups"] = hashlib.sha256(
        "\n".join(vertex_group_names).encode("utf-8")).hexdigest()
    out["weights"] = weights_digest(me)
    return out


def changed_attributes(before: dict, after: dict) -> list[str]:
    """Attribute names whose digest differs, plus any present on one side only."""
    keys = sorted(set(before) | set(after))
    return [k for k in keys if before.get(k) != after.get(k)]


# --------------------------------------------------------------------------
# outside a scope, in BOTH directions
# --------------------------------------------------------------------------

def _position_keys(points, quantum_m: float):
    import numpy as _np
    return [tuple(k) for k in _np.round(_np.asarray(points, dtype=_np.float64) / quantum_m).astype(_np.int64)]


def outside_scope_diff(base_points, base_in_scope, cand_points, cand_in_scope, quantum_m: float = 1e-7) -> dict:
    """Index-free proof that nothing OUTSIDE a scope changed.

    `*_in_scope` are boolean masks the caller computed with ONE scope
    (the baseline's). A rebuilt region renumbers vertices, so positions are
    compared as rounded keys. BOTH directions are required: baseline ->
    candidate finds vertices that moved or vanished, and candidate ->
    baseline finds vertices that were ADDED. The second direction is the
    one a one-way check cannot see -- a socket cut whose infinite plane
    sliced edge loops through the thighs and the tail added 317 vertices
    outside the hand scope of an accepted candidate while every baseline
    vertex stayed exactly where it was (2026-09-28).

    Returns {"missing": [baseline indices], "added": [candidate indices]}."""
    import numpy as _np
    bp = _np.asarray(base_points, dtype=_np.float64)
    cp = _np.asarray(cand_points, dtype=_np.float64)
    b_out = _np.flatnonzero(~_np.asarray(base_in_scope, dtype=bool))
    c_out = _np.flatnonzero(~_np.asarray(cand_in_scope, dtype=bool))
    ck = set(_position_keys(cp, quantum_m))
    bk = set(_position_keys(bp, quantum_m))
    missing = [int(i) for i, k in zip(b_out, _position_keys(bp[b_out], quantum_m)) if k not in ck]
    added = [int(i) for i, k in zip(c_out, _position_keys(cp[c_out], quantum_m)) if k not in bk]
    return {"missing": missing, "added": added}
