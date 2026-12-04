"""Synthetic-only S4 normal-transfer experiment. Never opens or saves a model.

Run through tools.lb_qa with this script as its attested --source. Host imports
are safe: bpy and the real bake kernel are imported only inside run_blender.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CASES = ("flat", "tilted", "map_off", "rotated_uv", "mirrored_uv")
SIZE = 64
MAX_ANGLE_DEGREES = 2.0  # Synthetic constant-field / 8-bit quantization bound.
MIN_ON_OFF_ANGLE_DEGREES = 25.0
TILTED = (.36, .48, .8)  # Unit vector; flat plane's WORLD shading normal.
UVS = {
    "identity": ((0., 0.), (1., 0.), (1., 1.), (0., 1.)),
    "rotated_uv": ((1., 0.), (1., 1.), (0., 1.), (0., 0.)),
    "mirrored_uv": ((1., 0.), (0., 0.), (0., 1.), (1., 1.)),
}


def expected_direction(name):
    """Analytic target TBN: identity, T=-Y/B=X, or T=-X/B=Y (mirror)."""
    return {"flat": (0., 0., 1.), "map_off": (0., 0., 1.),
            "tilted": TILTED, "rotated_uv": (-.48, .36, .8),
            "mirrored_uv": (-.36, .48, .8)}[name]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _angle(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) /
                                              (np.linalg.norm(a) * np.linalg.norm(b)), -1., 1.))))


def evaluate_case(name, pixels, before, after):
    """Addressed interior texels only; not a general texture-transfer verifier."""
    expected = np.asarray(expected_direction(name))
    image = np.asarray(pixels, dtype=float)
    if image.shape != (SIZE, SIZE, 4) or not np.isfinite(image).all():
        raise ValueError("expected finite 64x64 RGBA output")
    if (image < 0).any() or (image > 1).any():
        raise ValueError("normal PNG components must be in [0,1]")
    # Explicit lower-left image coordinate addresses, not a whole-island claim.
    addresses = [(x, y) for y in range(20, 44) for x in range(20, 44)]
    decoded = np.array([2. * image[y, x, :3] - 1. for x, y in addresses])
    lengths = np.linalg.norm(decoded, axis=1)
    directions = decoded / np.maximum(lengths[:, None], 1e-30)
    angles = np.degrees(np.arccos(np.clip(directions @ expected, -1., 1.)))
    bad = (angles > MAX_ANGLE_DEGREES) | (lengths < .95) | (lengths > 1.05)
    mean = directions.mean(axis=0)
    mean_length = np.linalg.norm(mean)
    if mean_length < 1e-12:
        raise ValueError("normal sample directions cancel; no direction evidence")
    unchanged = _digest(before) == _digest(after)
    return {
        "case": name, "passed": bool(not bad.any() and unchanged),
        "expected_target_tangent_direction": expected.tolist(),
        "mean_decoded_direction": (mean / mean_length).tolist(),
        "sample_addresses_xy": [list(v) for v in addresses],
        "sample_count": len(addresses), "sample_origin": "LOWER_LEFT",
        "max_angle_degrees": float(angles.max()),
        "mean_angle_degrees": float(angles.mean()),
        "decoded_length_range": [float(lengths.min()), float(lengths.max())],
        "bad_sample_count": int(bad.sum()),
        "bad_sample_addresses_xy": [list(addresses[i]) for i in np.flatnonzero(bad)[:32]],
        "bad_addresses_truncated": bool(bad.sum() > 32),
        "geometry_uv_normals_unchanged": unchanged,
        "before_sha256": _digest(before), "after_sha256": _digest(after),
    }


def evaluate_suite(cases):
    if len(cases) != len(CASES) or {row["case"] for row in cases} != set(CASES):
        raise ValueError("exactly the five distinct synthetic cases are required")
    by_name = {row["case"]: row for row in cases}
    delta = _angle(by_name["tilted"]["mean_decoded_direction"],
                   by_name["map_off"]["mean_decoded_direction"])
    passed = all(row["passed"] for row in cases) and delta >= MIN_ON_OFF_ANGLE_DEGREES
    return {
        "schema": "af-normal-transfer-synthetic-probe/1",
        "status": "SYNTHETIC_TRANSFER_OBSERVED" if passed else "SYNTHETIC_TRANSFER_NOT_OBSERVED",
        "acceptance_gate": False, "runtime_acceptance": "UNVERIFIED",
        "relay_transfer": "UNVERIFIED", "full_island_coverage": "UNVERIFIED",
        "source_shader_detail_on_off_angle_degrees": delta,
        "thresholds": {"max_sample_angle_degrees": MAX_ANGLE_DEGREES,
                       "decoded_length_min": .95, "decoded_length_max": 1.05,
                       "min_map_on_off_angle_degrees": MIN_ON_OFF_ANGLE_DEGREES},
        "cases": cases,
        "unverified": ["real source projection correspondence and cage",
                       "nonconstant normal texture transfer and UV seam padding",
                       "mip filtering", "Unity / VRChat tangent and shader parity",
                       "visual quality", "rigging and runtime behavior"],
    }


def prepare_output(out_dir):
    """Use the existing inherited cooperative lease, then reserve a fresh output."""
    from factory.supervisor.attest import SOURCE_ENV
    from factory.supervisor.lease import assert_inherited_transaction
    holder = assert_inherited_transaction("synthetic normal transfer probe")
    source = os.environ.get(SOURCE_ENV)
    if source is None or Path(source).resolve() != Path(__file__).resolve():
        raise ValueError("launcher --source must bind this synthetic probe script, never an avatar")
    path = Path(out_dir)
    # mkdir(exist_ok=False) also refuses symlinks / existing empty directories.
    path.mkdir(parents=True, exist_ok=False)
    return {"source_kind": "SYNTHETIC_PROBE_CODE", "path": str(Path(__file__).resolve()),
            "sha256": _sha(__file__), "inherited_lease_holder": holder}


def _snapshot(obj):
    mesh = obj.data
    return {"vertices": [list(v.co) for v in mesh.vertices],
            "triangles": [list(p.vertices) for p in mesh.polygons],
            "loop_vertices": [v.vertex_index for v in mesh.loops],
            "smooth": [p.use_smooth for p in mesh.polygons],
            "corner_normals": [list(n.vector) for n in mesh.corner_normals],
            "uv_layers": {uv.name: [list(v.uv) for v in uv.data] for uv in mesh.uv_layers},
            "active_uv": mesh.uv_layers.active.name,
            "matrix_world": [list(row) for row in obj.matrix_world]}


def _plane(bpy, name, z, uv_name):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-1., -1., z), (1., -1., z), (1., 1., z), (-1., 1., z)],
                     [], [(0, 1, 2), (0, 2, 3)])
    mesh.update()
    uv = mesh.uv_layers.new(name="UVMap")
    uv.active_render = True
    for loop in mesh.loops:
        uv.data[loop.index].uv = UVS[uv_name][loop.vertex_index]
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _image(bpy, name, size, rgba, *, floating=False):
    image = bpy.data.images.new(name, width=size, height=size, alpha=True, float_buffer=floating)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(np.tile(np.asarray(rgba, dtype=np.float32), size * size))
    image.update()
    return image


def _source_material(bpy, source):
    material = bpy.data.materials.new("NT_source_shader")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    tex = nodes.new("ShaderNodeTexImage")
    tex.interpolation = "Closest"
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    normal = nodes.new("ShaderNodeNormalMap")
    normal.space = "TANGENT"
    normal.uv_map = "UVMap"
    normal.inputs["Strength"].default_value = 1.
    links.new(uv.outputs["UV"], tex.inputs["Vector"])
    links.new(tex.outputs["Color"], normal.inputs["Color"])
    source.data.materials.append(material)
    return material, bsdf, tex, normal


def run_blender(out_dir, launch):
    import bpy
    from blender_scripts.authoring.lb_retopo import s4_uvbake as kernel

    if bpy.data.filepath:
        raise ValueError("synthetic probe requires a fresh factory-startup session")
    if any(obj.name.startswith("NT_") for obj in bpy.data.objects):
        raise ValueError("synthetic namespace already exists")
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    # Explicit convention; the existing kernel sets TANGENT but not swizzles.
    scene.render.bake.normal_r = "POS_X"
    scene.render.bake.normal_g = "POS_Y"
    scene.render.bake.normal_b = "POS_Z"
    source = _plane(bpy, "NT_source", .01, "identity")
    material, bsdf, tex, normal = _source_material(bpy, source)
    flat = _image(bpy, "NT_flat_source", 4, (.5, .5, 1., 1.), floating=True)
    tilt = _image(bpy, "NT_tilt_source", 4, (.68, .74, .9, 1.), floating=True)
    source_original = _snapshot(source)
    rows = []
    for name in CASES:
        for link in list(bsdf.inputs["Normal"].links):
            material.node_tree.links.remove(link)
        tex.image = flat if name == "flat" else tilt
        if name != "map_off":
            material.node_tree.links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
        low = _plane(bpy, "NT_target_" + name, 0., name if name in UVS else "identity")
        target_material = bpy.data.materials.new("NT_target_material_" + name)
        target_material.use_nodes = True
        # Black initialization cannot fake any of the expected +Z normal fields.
        output = _image(bpy, "NT_result_" + name, SIZE, (0., 0., 0., 1.))
        node = target_material.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = output
        low.data.materials.append(target_material)
        bpy.context.view_layer.update()
        before = {"source": source_original, "target": _snapshot(low)}
        kernel.bake_into(source, [low], {low.name: node}, "NORMAL", extrusion=.05,
                         ray=.10, margin=2)
        bpy.context.view_layer.update()
        after = {"source": _snapshot(source), "target": _snapshot(low)}
        path = Path(out_dir) / (name + ".png")
        if path.exists():
            raise FileExistsError(path)
        output.filepath_raw = str(path)
        output.file_format = "PNG"
        output.save()
        # Analyze saved bytes after reload, not only an in-memory bake buffer.
        reread = bpy.data.images.load(str(path), check_existing=False)
        reread.colorspace_settings.name = "Non-Color"
        rgba = np.empty(SIZE * SIZE * 4, dtype=np.float32)
        reread.pixels.foreach_get(rgba)
        row = evaluate_case(name, rgba.reshape(SIZE, SIZE, 4), before, after)
        row.update({"output_path": str(path), "output_sha256": _sha(path),
                    "target_uv_frame": name if name in UVS else "identity",
                    "source_normal_map_connected": name != "map_off",
                    "source_texture_encoded_rgb": [.5, .5, 1.] if name == "flat" else [.68, .74, .9]})
        rows.append(row)
        # Only objects created by this probe are removed, never any loaded model.
        bpy.data.objects.remove(low, do_unlink=True)
    result = evaluate_suite(rows)
    result.update({"launcher_binding": launch, "blender_version": bpy.app.version_string,
                   "kernel": {"path": str(Path(kernel.__file__).resolve()),
                              "sha256": _sha(kernel.__file__), "function": "bake_into"},
                   "bake": {"engine": "CYCLES", "device": "CPU", "samples": 1,
                            "selected_to_active": True, "normal_space": "TANGENT",
                            "swizzle": ["+X", "+Y", "+Z"], "resolution": SIZE,
                            "extrusion": .05, "max_ray_distance": .10, "margin": 2},
                   "scene_saved": False, "avatar_inputs": []})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    launch = prepare_output(args.out_dir)
    report_path = args.out_dir / "report.json"
    try:
        result = run_blender(args.out_dir, launch)
    except Exception as exc:
        result = {"schema": "af-normal-transfer-synthetic-probe/1", "status": "PROBE_ERROR",
                  "acceptance_gate": False, "runtime_acceptance": "UNVERIFIED",
                  "launcher_binding": launch, "error_type": type(exc).__name__, "error": str(exc)}
        report_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        raise
    report_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "report": str(report_path), "acceptance_gate": False}))
    if result["status"] != "SYNTHETIC_TRANSFER_OBSERVED":
        raise RuntimeError("synthetic normal transfer was not observed; inspect report.json")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
