"""v2 scene inspection: checks, report, versioned structural fingerprint.

Used by entry.py right after a v0.2.x build and by inspect_scene.py
--reopen verification. Every check is recomputable from the saved
.blend + spec alone (pose metrics and preview file lists are recorded
extras, never checked), so build-time and reopen inspection agree.

The strongest check regenerates the expected body through the SAME
pure-math pipeline (builder.v2.body_mesh) and proves the scene mesh
matches it: identical topology hash, identical counts, vertex positions
and skin weights within float32 storage tolerance. Combined with the
mesh_checks battery this is the M1A welded-topology acceptance gate.
"""

from __future__ import annotations

import hashlib
import json

import bpy

import inspect_scene
from builder.v2 import body_mesh, mesh_checks
from builder.v2.assemble import BODY_NAME, PART_ORDER
from builder.v2.skeleton2 import (
    BONE_NAMES_V2,
    BONE_PARENTS_V2,
    UNWEIGHTED_BONES_M1A,
    WEIGHTING_MODE_V2,
)
from builder.v2.weights import MAX_INFLUENCES

FINGERPRINT_VERSION = 2
POSITION_TOLERANCE = 2e-5
WEIGHT_TOLERANCE = 2e-5
HEIGHT_TOLERANCE = 1e-4
TRIANGLE_BUDGET = inspect_scene.TRIANGLE_BUDGET


def _mesh_vertex_weights(obj) -> list[dict[str, float]]:
    names = {g.index: g.name for g in obj.vertex_groups}
    result = []
    for vert in obj.data.vertices:
        result.append({names[g.group]: g.weight for g in vert.groups})
    return result


def fingerprint_v2(topology_hash: str) -> str:
    structure = inspect_scene.scene_structure()
    weight_summary = {}
    face_materials = {}
    vertex_digests = {}
    for obj in sorted((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: o.name):
        digest = hashlib.sha256()
        for vert in obj.data.vertices:
            digest.update(
                ("%.6f,%.6f,%.6f;" % (vert.co.x, vert.co.y, vert.co.z)).encode("ascii")
            )
        vertex_digests[obj.name] = digest.hexdigest()
        names = {g.index: g.name for g in obj.vertex_groups}
        sums: dict[str, list] = {name: [0, 0.0] for name in names.values()}
        for vert in obj.data.vertices:
            for g in vert.groups:
                entry = sums[names[g.group]]
                entry[0] += 1
                entry[1] += g.weight
        weight_summary[obj.name] = {
            name: [count, round(total, 4)] for name, (count, total) in sorted(sums.items())
        }
        histogram = [0] * max(1, len(obj.material_slots))
        for poly in obj.data.polygons:
            histogram[poly.material_index] += 1
        face_materials[obj.name] = histogram
    canonical = json.dumps(
        {
            "fingerprint_version": FINGERPRINT_VERSION,
            "structure": structure,
            "weight_summary": weight_summary,
            "face_materials": face_materials,
            "vertex_digests": vertex_digests,
            "topology_hash": topology_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def inspect_scene_v2(spec: dict, extras: dict | None = None) -> dict:
    checks: list[dict] = []

    def check(name: str, ok: bool, expected, actual) -> None:
        checks.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual})

    _vec = inspect_scene._vec

    armature_objs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    other_objs = [o for o in bpy.data.objects if o.type not in ("ARMATURE", "MESH")]
    check("exactly_one_armature", len(armature_objs) == 1, 1, len(armature_objs))
    check("no_stray_objects", not other_objs, [], [o.name for o in other_objs])

    armature = armature_objs[0] if armature_objs else None
    if armature is not None:
        found = sorted(b.name for b in armature.data.bones)
        # The count is DERIVED from the contract, and the check name no
        # longer encodes one -- "..._54" outlived the five-digit skeleton
        # by a commit and reported a stale number as the expectation.
        check(
            "bones_exact_set_matches_contract",
            found == sorted(BONE_NAMES_V2),
            len(BONE_NAMES_V2),
            len(found),
        )
        parents = {
            b.name: (b.parent.name if b.parent else None) for b in armature.data.bones
        }
        wrong = {
            name: parents.get(name)
            for name in BONE_NAMES_V2
            if parents.get(name, "missing") != BONE_PARENTS_V2[name]
        }
        check("bone_hierarchy_exact", not wrong, {}, wrong)
        for label, value, target in (
            ("armature_at_world_origin", armature.location, [0.0, 0.0, 0.0]),
            ("armature_scale_identity", armature.scale, [1.0, 1.0, 1.0]),
            ("armature_rotation_identity", armature.rotation_euler, [0.0, 0.0, 0.0]),
        ):
            check(label, _vec(value) == target, target, _vec(value))

        # VRChat eye-bone convention: local Y = up, local Z = forward
        # (character faces -Y). Records the ACTUAL matrix_local axes so
        # the report is auditable; verified at build time and reopen.
        axis_tolerance = 1e-6
        expected_axes = {"local_Y": (0.0, 0.0, 1.0), "local_Z": (0.0, -1.0, 0.0)}
        for eye_name in ("Eye.L", "Eye.R"):
            bone = armature.data.bones.get(eye_name)
            if bone is None:
                check(f"eye_bone_axes_convention:{eye_name}", False, expected_axes, "missing")
                continue
            m = bone.matrix_local
            actual = {
                "local_Y": tuple(round(m[r][1], 6) for r in range(3)),
                "local_Z": tuple(round(m[r][2], 6) for r in range(3)),
            }
            ok = all(
                abs(actual[axis][i] - expected_axes[axis][i]) <= axis_tolerance
                for axis in expected_axes
                for i in range(3)
            )
            check(f"eye_bone_axes_convention:{eye_name}", ok, expected_axes, actual)

    check(
        "exactly_one_body_mesh",
        len(mesh_objs) == 1 and mesh_objs[0].name == BODY_NAME,
        BODY_NAME,
        [o.name for o in mesh_objs],
    )

    body_obj = mesh_objs[0] if len(mesh_objs) == 1 else None
    expected = body_mesh.build_body_mesh(spec["body"])
    topology_hash_scene = None

    if body_obj is not None:
        check("body_parented_to_armature", body_obj.parent is armature, True, body_obj.parent is armature)
        has_mod = any(
            m.type == "ARMATURE" and m.object is armature for m in body_obj.modifiers
        )
        check("body_has_armature_modifier", has_mod, True, has_mod)
        identity = (
            _vec(body_obj.location) == [0.0, 0.0, 0.0]
            and _vec(body_obj.scale) == [1.0, 1.0, 1.0]
            and _vec(body_obj.rotation_euler) == [0.0, 0.0, 0.0]
        )
        check("body_transforms_applied", identity, True, identity)

        mesh = body_obj.data
        scene_faces = [tuple(p.vertices) for p in mesh.polygons]
        scene_verts = [tuple(v.co) for v in mesh.vertices]
        topology_hash_scene = mesh_checks.topology_hash(scene_faces)

        check(
            "vertex_count_matches_expected",
            len(scene_verts) == expected["counts"]["vertices"],
            expected["counts"]["vertices"],
            len(scene_verts),
        )
        check(
            "topology_hash_matches_expected",
            topology_hash_scene == expected["topology_hash"],
            expected["topology_hash"],
            topology_hash_scene,
        )

        if len(scene_verts) == len(expected["verts"]):
            max_delta = max(
                abs(a - b)
                for scene_vert, exp_vert in zip(scene_verts, expected["verts"])
                for a, b in zip(scene_vert, exp_vert)
            )
            check(
                "vertex_positions_match_expected",
                max_delta <= POSITION_TOLERANCE,
                f"<= {POSITION_TOLERANCE}",
                round(max_delta, 9),
            )

        for c in mesh_checks.validate_body_mesh(scene_verts, scene_faces):
            check("body_" + c["name"], c["ok"], c["expected"], c["actual"])

        # Skin-weight invariants + exact match against the pure-math weights.
        scene_weights = _mesh_vertex_weights(body_obj)
        bone_set = set(BONE_NAMES_V2)
        bad_sum = sum(
            1 for w in scene_weights if abs(sum(w.values()) - 1.0) > 1e-4
        )
        check("weights_normalized", bad_sum == 0, 0, bad_sum)
        over = sum(1 for w in scene_weights if len(w) > MAX_INFLUENCES)
        check("weights_max_influences", over == 0, 0, over)
        negative = sum(1 for w in scene_weights for v in w.values() if v < 0.0)
        check("weights_non_negative", negative == 0, 0, negative)
        unknown = sorted({k for w in scene_weights for k in w if k not in bone_set})
        check("weights_only_known_bones", not unknown, [], unknown)
        fingered = sorted(
            {k for w in scene_weights for k in w if k in UNWEIGHTED_BONES_M1A}
        )
        check("finger_bones_unweighted", not fingered, [], fingered)
        if len(scene_weights) == len(expected["weights"]):
            weight_delta = 0.0
            keys_match = True
            for scene_w, exp_w in zip(scene_weights, expected["weights"]):
                if set(scene_w) != set(exp_w):
                    keys_match = False
                    break
                for key, value in exp_w.items():
                    weight_delta = max(weight_delta, abs(scene_w[key] - value))
            check("weights_match_expected_bones", keys_match, True, keys_match)
            if keys_match:
                check(
                    "weights_match_expected_values",
                    weight_delta <= WEIGHT_TOLERANCE,
                    f"<= {WEIGHT_TOLERANCE}",
                    round(weight_delta, 9),
                )

        # Per-face part material assignment.
        slot_names = [slot.name for slot in body_obj.material_slots]
        wrong_faces = 0
        for poly, part in zip(mesh.polygons, expected["face_parts"]):
            expected_material = spec["parts"][part]
            if slot_names[poly.material_index] != expected_material:
                wrong_faces += 1
        check("face_part_materials", wrong_faces == 0, 0, wrong_faces)

        # Height contract: exact (within float32 storage tolerance).
        top = max(v[2] for v in scene_verts)
        bottom = min(v[2] for v in scene_verts)
        height = spec["body"]["height_m"]
        check(
            "body_height_exact",
            abs(top - height) <= HEIGHT_TOLERANCE,
            height,
            inspect_scene._round(top),
        )
        check(
            "soles_on_ground_plane",
            abs(bottom) <= HEIGHT_TOLERANCE,
            0.0,
            inspect_scene._round(bottom),
        )

    # Spec materials exist with matching values (same rule as v1).
    for entry in spec["materials"]:
        material = bpy.data.materials.get(entry["name"])
        if material is None:
            check(f"material_exists:{entry['name']}", False, "present", "missing")
            continue
        values = inspect_scene._material_values(material)
        wanted = {
            "base_color": entry["base_color"],
            "metallic": entry["metallic"],
            "roughness": entry["roughness"],
            "emission_color": entry.get("emission_color", [0.0, 0.0, 0.0]),
            "emission_strength": entry.get("emission_strength", 0.0),
        }
        deltas = (
            [abs(a - b) for a, b in zip(values["base_color"], wanted["base_color"])]
            + [abs(values["metallic"] - wanted["metallic"])]
            + [abs(values["roughness"] - wanted["roughness"])]
            + [abs(a - b) for a, b in zip(values["emission_color"], wanted["emission_color"])]
            + [abs(values["emission_strength"] - wanted["emission_strength"])]
        )
        check(
            f"material_values:{entry['name']}",
            max(deltas) <= inspect_scene.MATERIAL_TOLERANCE,
            wanted,
            values,
        )

    triangle_count = 0
    for obj in mesh_objs:
        obj.data.calc_loop_triangles()
        triangle_count += len(obj.data.loop_triangles)
    check("triangle_budget", 0 < triangle_count < TRIANGLE_BUDGET, f"0 < n < {TRIANGLE_BUDGET}", triangle_count)

    fingerprint = fingerprint_v2(topology_hash_scene or "")

    report = {
        "status": "pass" if all(c["ok"] for c in checks) else "fail",
        "checks": checks,
        "triangle_count": triangle_count,
        "weighting_mode": WEIGHTING_MODE_V2,
        "fingers_weighted": False,
        "toes_weighted": True,
        "subdivision_levels": expected["subdivision_levels"],
        "cage_version": expected["cage_version"],
        "counts": expected["counts"],
        "topology_hash": topology_hash_scene,
        "fingerprint_version": FINGERPRINT_VERSION,
        "structural_fingerprint": fingerprint,
    }
    if extras:
        # Recorded provenance only — never part of pass/fail so reopen
        # inspection (which has no extras) reproduces the same status.
        report["pose_checks"] = extras.get("pose_checks")
        report["preview_files"] = extras.get("preview_files")
    return report
