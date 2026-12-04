"""Post-build scene inspection: checks, report, structural fingerprint.

Runs inside Blender in two modes:
- imported by entry.py right after a build (inspects the live scene);
- standalone against an existing .blend for reopen verification:
  blender --background --factory-startup --python inspect_scene.py -- \
      --blend <avatar.blend> --spec <spec.json> --out <report-path>

The structural fingerprint is a SHA-256 over a canonical JSON of the
scene's structure (names, hierarchy, bone geometry, mesh counts,
material values) with floats rounded to 6 decimals — the same code
path computes it at build time and at reopen time, which is what makes
reproducibility (AT-5) and round-trip verification (AT-7a) real
assertions rather than vibes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy  # noqa: E402

from builder.skeleton import BONE_NAMES, PART_BONES, WEIGHTING_MODE  # noqa: E402
from builder.features import feature_object_name  # noqa: E402

TRIANGLE_BUDGET = 70000  # VRChat PC "Good" budget
MATERIAL_TOLERANCE = 1e-4
HEIGHT_TOLERANCE = 0.02  # +/- 2% of body.height_m
BODY_PREFIX = "Geo_"


def _round(value: float) -> float:
    result = round(float(value), 6)
    return 0.0 if result == 0.0 else result  # normalize -0.0


def _vec(values) -> list[float]:
    return [_round(v) for v in values]


def _material_values(material) -> dict:
    if not material.use_nodes:
        return {"name": material.name, "nodes": False}
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        return {"name": material.name, "nodes": True, "principled": False}
    return {
        "name": material.name,
        "base_color": _vec(bsdf.inputs["Base Color"].default_value),
        "metallic": _round(bsdf.inputs["Metallic"].default_value),
        "roughness": _round(bsdf.inputs["Roughness"].default_value),
        "emission_color": _vec(bsdf.inputs["Emission Color"].default_value)[:3],
        "emission_strength": _round(bsdf.inputs["Emission Strength"].default_value),
    }


def scene_structure() -> dict:
    objects = []
    for obj in sorted(bpy.data.objects, key=lambda o: o.name):
        objects.append(
            {
                "name": obj.name,
                "type": obj.type,
                "parent": obj.parent.name if obj.parent else None,
                "location": _vec(obj.location),
                "scale": _vec(obj.scale),
                "modifiers": [m.type for m in obj.modifiers],
            }
        )
    armatures = []
    for obj in sorted((o for o in bpy.data.objects if o.type == "ARMATURE"), key=lambda o: o.name):
        bones = []
        for bone in sorted(obj.data.bones, key=lambda b: b.name):
            bones.append(
                {
                    "name": bone.name,
                    "parent": bone.parent.name if bone.parent else None,
                    "head": _vec(bone.head_local),
                    "tail": _vec(bone.tail_local),
                }
            )
        armatures.append({"name": obj.name, "bones": bones})
    meshes = []
    for obj in sorted((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: o.name):
        mesh = obj.data
        mesh.calc_loop_triangles()
        meshes.append(
            {
                "name": obj.name,
                "vertices": len(mesh.vertices),
                "edges": len(mesh.edges),
                "polygons": len(mesh.polygons),
                "triangles": len(mesh.loop_triangles),
                "vertex_groups": sorted(g.name for g in obj.vertex_groups),
                "material_slots": [slot.name for slot in obj.material_slots],
            }
        )
    materials = [_material_values(m) for m in sorted(bpy.data.materials, key=lambda m: m.name)]
    return {"objects": objects, "armatures": armatures, "meshes": meshes, "materials": materials}


def structural_fingerprint(structure: dict) -> str:
    canonical = json.dumps(structure, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def inspect_current_scene(spec: dict) -> dict:
    checks: list[dict] = []

    def check(name: str, ok: bool, expected, actual) -> None:
        checks.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual})

    armature_objs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    other_objs = [o for o in bpy.data.objects if o.type not in ("ARMATURE", "MESH")]
    check("exactly_one_armature", len(armature_objs) == 1, 1, len(armature_objs))
    check("no_stray_objects", not other_objs, [], [o.name for o in other_objs])

    armature = armature_objs[0] if armature_objs else None
    if armature is not None:
        found_bones = sorted(b.name for b in armature.data.bones)
        check("bones_exact_set", found_bones == sorted(BONE_NAMES), sorted(BONE_NAMES), found_bones)
        check(
            "armature_at_world_origin",
            _vec(armature.location) == [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            _vec(armature.location),
        )
        check(
            "armature_scale_identity",
            _vec(armature.scale) == [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            _vec(armature.scale),
        )
        check(
            "armature_rotation_identity",
            _vec(armature.rotation_euler) == [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            _vec(armature.rotation_euler),
        )

    check("at_least_one_mesh", len(mesh_objs) >= 1, ">=1", len(mesh_objs))
    bone_set = set(BONE_NAMES)
    bad_parent = [o.name for o in mesh_objs if o.parent is not armature]
    check("meshes_parented_to_armature", not bad_parent, [], bad_parent)
    bad_modifier = [
        o.name
        for o in mesh_objs
        if not any(m.type == "ARMATURE" and m.object is armature for m in o.modifiers)
    ]
    check("meshes_have_armature_modifier", not bad_modifier, [], bad_modifier)
    bad_transform = [
        o.name
        for o in mesh_objs
        if _vec(o.location) != [0.0, 0.0, 0.0]
        or _vec(o.scale) != [1.0, 1.0, 1.0]
        or _vec(o.rotation_euler) != [0.0, 0.0, 0.0]
    ]
    check("mesh_transforms_applied", not bad_transform, [], bad_transform)
    bad_groups = [
        o.name
        for o in mesh_objs
        if not any(g.name in bone_set for g in o.vertex_groups)
    ]
    check("meshes_weighted_to_bones", not bad_groups, [], bad_groups)

    triangle_count = 0
    for obj in mesh_objs:
        obj.data.calc_loop_triangles()
        triangle_count += len(obj.data.loop_triangles)
    check("triangle_budget", 0 < triangle_count < TRIANGLE_BUDGET, f"0 < n < {TRIANGLE_BUDGET}", triangle_count)

    # Materials: every spec material exists with matching values...
    for entry in spec["materials"]:
        material = bpy.data.materials.get(entry["name"])
        if material is None:
            check(f"material_exists:{entry['name']}", False, "present", "missing")
            continue
        values = _material_values(material)
        expected = {
            "base_color": entry["base_color"],
            "metallic": entry["metallic"],
            "roughness": entry["roughness"],
            "emission_color": entry.get("emission_color", [0.0, 0.0, 0.0]),
            "emission_strength": entry.get("emission_strength", 0.0),
        }
        deltas = (
            [abs(a - b) for a, b in zip(values["base_color"], expected["base_color"])]
            + [abs(values["metallic"] - expected["metallic"])]
            + [abs(values["roughness"] - expected["roughness"])]
            + [abs(a - b) for a, b in zip(values["emission_color"], expected["emission_color"])]
            + [abs(values["emission_strength"] - expected["emission_strength"])]
        )
        check(
            f"material_values:{entry['name']}",
            max(deltas) <= MATERIAL_TOLERANCE,
            expected,
            values,
        )

    # ...and is assigned to the right part meshes.
    objects_by_name = {o.name: o for o in mesh_objs}
    for part, bones in PART_BONES.items():
        expected_material = spec["parts"][part]
        wrong = []
        for bone in bones:
            obj = objects_by_name.get(BODY_PREFIX + bone)
            if obj is None:
                wrong.append(f"{BODY_PREFIX}{bone}: missing")
            elif [s.name for s in obj.material_slots] != [expected_material]:
                wrong.append(f"{BODY_PREFIX}{bone}: {[s.name for s in obj.material_slots]}")
        check(f"part_material:{part}", not wrong, expected_material, wrong or "assigned")
    for index, feature in enumerate(spec["features"]):
        name = feature_object_name(index, feature["type"])
        obj = objects_by_name.get(name)
        ok = obj is not None and [s.name for s in obj.material_slots] == [feature["material"]]
        check(
            f"feature_material:{name}",
            ok,
            feature["material"],
            "missing" if obj is None else [s.name for s in obj.material_slots],
        )

    # Height: the mannequin body (Geo_*) must land on spec height within
    # tolerance; features may legitimately extend beyond it.
    body_max_z = max(
        (v.co.z for o in mesh_objs if o.name.startswith(BODY_PREFIX) for v in o.data.vertices),
        default=0.0,
    )
    total_max_z = max((v.co.z for o in mesh_objs for v in o.data.vertices), default=0.0)
    height = spec["body"]["height_m"]
    check(
        "body_height_within_tolerance",
        abs(body_max_z - height) <= HEIGHT_TOLERANCE * height,
        height,
        _round(body_max_z),
    )

    structure = scene_structure()
    fingerprint = structural_fingerprint(structure)
    return {
        "status": "pass" if all(c["ok"] for c in checks) else "fail",
        "checks": checks,
        "triangle_count": triangle_count,
        "height_m_body_measured": _round(body_max_z),
        "height_m_total_with_features": _round(total_max_z),
        "weighting_mode": WEIGHTING_MODE,
        "structural_fingerprint": fingerprint,
    }


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="inspect_scene")
    parser.add_argument("--blend", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    bpy.ops.wm.open_mainfile(filepath=str(Path(args.blend).resolve()))
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    if spec.get("spec_version") == "0.2.0":
        from builder.v2 import inspect2  # v2 pipeline; v1 path stays frozen

        report = inspect2.inspect_scene_v2(spec)
    else:
        report = inspect_current_scene(spec)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
