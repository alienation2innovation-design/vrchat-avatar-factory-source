"""Read-only, leased Edit Mode / BMesh normal-storage compatibility probe.

Each trial reloads the hash-bound original. Only JSON is written; no scene is
saved, and no normals are repaired, normalized or explicitly recalculated.
Host helpers compare actual arrays but cannot establish Blender compatibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

STAGE = "relay_normal_roundtrip"
ARRAYS = ("positions", "loop_vertices", "polygon_loop_start", "polygon_loop_total",
          "polygon_material_index", "polygon_use_smooth", "corner_normals", "matrix_world")


def array_hash(value):
    value = np.ascontiguousarray(value)
    prefix = json.dumps([value.dtype.str, list(value.shape)], separators=(",", ":")).encode()
    return hashlib.sha256(prefix + b"\0" + value.tobytes()).hexdigest()


def _validate(snapshot):
    for name in ARRAYS:
        array = np.asarray(snapshot[name])
        if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
            raise ValueError(name + " has nonfinite or nonnumeric values")
    vertices, loops, faces = len(snapshot["positions"]), len(snapshot["loop_vertices"]), len(snapshot["polygon_loop_start"])
    if vertices == 0 or loops == 0 or faces == 0:
        raise ValueError("empty mesh is not a normal-storage probe")
    if np.shape(snapshot["positions"]) != (vertices, 3):
        raise ValueError("invalid positions shape")
    if np.shape(snapshot["corner_normals"]) != (loops, 3):
        raise ValueError("corner normal count/shape differs from the mesh loops")
    for name in ("polygon_loop_start", "polygon_loop_total", "polygon_material_index", "polygon_use_smooth"):
        if np.shape(snapshot[name]) != (faces,):
            raise ValueError("invalid " + name + " count/shape")
    if np.shape(snapshot["matrix_world"]) != (4, 4):
        raise ValueError("invalid object matrix shape")
    for name, values in snapshot["uv_layers"].items():
        if np.shape(values) != (loops, 2) or not np.isfinite(values).all():
            raise ValueError("invalid or nonfinite UV layer " + name)


def summarize(snapshot):
    _validate(snapshot)
    return {
        "counts": {"vertices": len(snapshot["positions"]), "loops": len(snapshot["loop_vertices"]),
                   "polygons": len(snapshot["polygon_loop_start"]), "uv_layers": len(snapshot["uv_layers"])},
        "arrays_sha256": {name: array_hash(snapshot[name]) for name in ARRAYS},
        "uv_sha256": {name: array_hash(array) for name, array in snapshot["uv_layers"].items()},
        "uv_active": snapshot["uv_active"], "uv_render": snapshot["uv_render"],
        "custom_normal": snapshot["custom_normal"], "has_custom_normals": snapshot["has_custom_normals"],
    }


def compare_snapshots(before, after):
    """Compare all raw arrays; report vector deltas only for unchanged corner IDs."""
    left, right = summarize(before), summarize(after)
    equal = {name: left["arrays_sha256"][name] == right["arrays_sha256"][name] for name in ARRAYS}
    uv_equal = all(left[k] == right[k] for k in ("uv_sha256", "uv_active", "uv_render"))
    geometry_equal = uv_equal and all(value for key, value in equal.items() if key != "corner_normals")
    storage_equal = all(left[k] == right[k] for k in ("custom_normal", "has_custom_normals"))
    comparable = all(equal[k] for k in ("loop_vertices", "polygon_loop_start", "polygon_loop_total"))
    delta = {"comparable": comparable, "max_vector_error": None, "p99_vector_error": None,
             "changed_corners": None, "corners_over_2e4": None}
    if comparable:
        error = np.linalg.norm(np.asarray(after["corner_normals"], dtype=np.float64)
                               - np.asarray(before["corner_normals"], dtype=np.float64), axis=1)
        delta.update(max_vector_error=float(error.max()), p99_vector_error=float(np.percentile(error, 99)),
                     changed_corners=int(np.count_nonzero(error)), corners_over_2e4=int(np.count_nonzero(error > 2e-4)))
    return {"before": left, "after": right, "array_equality": equal, "uv_preserved": uv_equal,
            "geometry_preserved": geometry_equal, "normal_vectors_preserved": equal["corner_normals"],
            "normal_storage_preserved": storage_equal, "normal_delta": delta,
            "exactly_preserved": geometry_equal and equal["corner_normals"] and storage_equal}


def _read(collection, property_name, dtype, width=1):
    out = np.empty(len(collection) * width, dtype=dtype)
    collection.foreach_get(property_name, out)
    return out.reshape(-1, width) if width != 1 else out


def _snapshot(obj):
    mesh = obj.data
    attribute = mesh.attributes.get("custom_normal")
    storage = None if attribute is None else {"name": attribute.name, "type": attribute.data_type,
        "domain": attribute.domain, "length": len(attribute.data)}
    return {
        "positions": _read(mesh.vertices, "co", np.float32, 3),
        "loop_vertices": _read(mesh.loops, "vertex_index", np.int32),
        "polygon_loop_start": _read(mesh.polygons, "loop_start", np.int32),
        "polygon_loop_total": _read(mesh.polygons, "loop_total", np.int32),
        "polygon_material_index": _read(mesh.polygons, "material_index", np.int32),
        "polygon_use_smooth": _read(mesh.polygons, "use_smooth", np.bool_),
        "corner_normals": _read(mesh.corner_normals, "vector", np.float32, 3),
        "matrix_world": np.asarray(obj.matrix_world, dtype=np.float64),
        "uv_layers": {layer.name: _read(layer.data, "uv", np.float32, 2) for layer in mesh.uv_layers},
        "uv_active": mesh.uv_layers.active.name if mesh.uv_layers.active else None,
        "uv_render": [layer.name for layer in mesh.uv_layers if layer.active_render],
        "custom_normal": storage, "has_custom_normals": bool(mesh.has_custom_normals),
    }


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(bpy, source, names):
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    if bpy.context.mode != "OBJECT":
        raise ValueError("source must load in Object Mode; baseline cannot be altered before measurement")
    available = {obj.name: obj for obj in bpy.context.view_layer.objects if obj.type == "MESH"}
    selected = sorted(available) if names is None else names
    if not selected or len(selected) != len(set(selected)) or any(name not in available for name in selected):
        raise ValueError("mesh selection is empty, duplicated or absent from the loaded view layer")
    objects = [available[name] for name in selected]
    if len({obj.data.as_pointer() for obj in objects}) != len(objects):
        raise ValueError("shared mesh datablocks are unsupported by this bounded probe")
    return objects


def _edit_roundtrip(bpy, objects):
    for obj in objects:
        for other in bpy.context.view_layer.objects:
            other.select_set(False)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        if not bpy.ops.object.mode_set.poll():
            raise ValueError("Edit Mode unavailable for " + obj.name)
        if bpy.ops.object.mode_set(mode="EDIT") != {"FINISHED"} or bpy.context.mode != "EDIT_MESH":
            raise ValueError("Edit Mode did not start for " + obj.name)
        if bpy.ops.object.mode_set(mode="OBJECT") != {"FINISHED"} or bpy.context.mode != "OBJECT":
            raise ValueError("Edit Mode did not exit for " + obj.name)


def _bmesh_roundtrip(objects):
    import bmesh
    for obj in objects:
        bm = bmesh.new()
        try:
            # These flags are supported by the pinned 4.5.12 API. Avoid an
            # explicit normal calculation; observe conversion itself.
            bm.from_mesh(obj.data, face_normals=False, vertex_normals=False, use_shape_key=False)
            bm.to_mesh(obj.data)
        finally:
            bm.free()
        obj.data.update()


def run(blend, source_sha256, out_dir, objects=None):
    from factory.supervisor.lease import assert_inherited_transaction
    from factory.supervisor.attest import SOURCE_ENV
    assert_inherited_transaction(STAGE)
    source, out = Path(blend).resolve(), Path(out_dir).resolve()
    attested = os.environ.get(SOURCE_ENV)
    if not attested or Path(attested).resolve() != source:
        raise ValueError("the launcher --source must match the opened --blend")
    if source.suffix.lower() != ".blend" or not source.is_file():
        raise ValueError("an existing source .blend is required")
    if not re.fullmatch(r"[0-9a-f]{64}", str(source_sha256)) or _sha(source) != source_sha256:
        raise ValueError("explicit source SHA-256 does not match the source")
    if out.exists():
        raise ValueError("out-dir must be fresh, including when an existing directory is empty")
    out.mkdir(parents=True, exist_ok=False)
    import bpy
    report = {"schema": "af-relay-normal-roundtrip/1", "source": {"path": str(source), "sha256": source_sha256},
              "blender_version": bpy.app.version_string, "blender_version_tuple": list(bpy.app.version),
              "requested_objects": objects, "operations": {}, "acceptance_gate": False,
              "interpretation": "Exact in-memory compatibility only; no repair, saved derivative, mechanics or runtime approval",
              "diagnostic_threshold": {"vector_error": 2e-4, "used_for_acceptance": False},
              "bmesh_options": {"face_normals": False, "vertex_normals": False, "use_shape_key": False}}
    try:
        for operation in ("edit_mode_roundtrip", "bmesh_roundtrip"):
            trial = {"reloaded_original": False, "objects": {}, "status": "UNMEASURED"}
            report["operations"][operation] = trial
            try:
                if _sha(source) != source_sha256:
                    raise ValueError("source changed before trial")
                selected = _load(bpy, source, objects)
                trial["reloaded_original"] = True
                before = {obj.name: _snapshot(obj) for obj in selected}
                trial["before"] = {name: summarize(snap) for name, snap in before.items()}
                if operation == "edit_mode_roundtrip":
                    _edit_roundtrip(bpy, selected)
                else:
                    _bmesh_roundtrip(selected)
                for obj in selected:
                    trial["objects"][obj.name] = compare_snapshots(before[obj.name], _snapshot(obj))
                trial["status"] = "PRESERVED" if all(r["exactly_preserved"] for r in trial["objects"].values()) else "CHANGED"
            except Exception as exc:
                trial["status"] = "ERROR"
                trial["error"] = type(exc).__name__ + ": " + str(exc)
    finally:
        report["source_sha256_after"] = _sha(source) if source.is_file() else None
        report["source_bytes_unchanged"] = report["source_sha256_after"] == source_sha256
        report["all_operations_preserved"] = (report["source_bytes_unchanged"] and
            len(report["operations"]) == 2 and all(t["status"] == "PRESERVED" for t in report["operations"].values()))
        report["status"] = "EXACT_COMPATIBILITY_PRESERVED" if report["all_operations_preserved"] else "COMPATIBILITY_NOT_PRESERVED"
        with (out / "normal-roundtrip.json").open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"status": report["status"], "report": str(out / "normal-roundtrip.json"),
                      "source_bytes_unchanged": report["source_bytes_unchanged"]}))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--blend", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--object", action="append", dest="objects")
    args = parser.parse_args(argv)
    report = run(args.blend, args.source_sha256, args.out_dir, args.objects)
    return 0 if report["all_operations_preserved"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
