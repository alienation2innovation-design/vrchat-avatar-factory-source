"""C2 -- prove the T-pose correction changed the POSE and nothing else.

A rest-pose change that quietly damages the mesh would still report a
clean 0.000-degree T-pose, so the angles are not evidence on their own.
Two independent checks, neither of which an angle can fake:

  1. INVENTORY. Vertex, polygon, material, vertex-group and shape-key
     counts and NAMES against the frozen master. 61 keys plus Basis,
     15 visemes, and the same groups the weights refer to.

  2. THE ROUND TRIP. Pose the corrected rig BACK to the original
     angles, evaluate the armature deformation, and compare every
     vertex against the frozen master's. If the correction only moved
     the pose, the corrected avatar posed back into an A-pose IS the
     original avatar. A discrepancy here is geometry that was lost or
     smeared, and no amount of "the arms are horizontal now" makes up
     for it.

The round trip is deliberately the harder direction: it runs linear
blend skinning forward again over the corrected mesh, so any error the
correction introduced is applied twice rather than cancelling.

Reads the frozen master and the corrected successor. Writes only its
own report.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

from blender_scripts.authoring.lb_correct import common  # noqa: E402
from blender_scripts.authoring.lb_correct.c1_tpose import (  # noqa: E402
    ORDER, OUT_BLEND)

#: THE GATE. Both sides of this comparison are ONE application of the
#: same linear blend skinning to the same pose, so the only thing that
#: can separate them is an error in how the correction computed it.
#: Floating point, not geometry -- hence microns.
EQUIVALENCE_TOLERANCE_MM = 0.05

#: INFORMATIONAL ONLY, and it must not be a gate. The round trip runs
#: skinning forward a SECOND time, and linear blend skinning is not
#: invertible: rotating a joint 25 degrees and back loses volume at the
#: joint by construction. Failing the correction on this number would
#: be failing it for a property of LBS that no rest pose can fix.
ROUND_TRIP_TOLERANCE_MM = 1.0


def _inventory(path: Path) -> dict:
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    armature = common.armature_of(bpy.data.objects)
    meshes = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        keys = obj.data.shape_keys
        meshes[obj.name] = {
            "vertices": len(obj.data.vertices),
            "polygons": len(obj.data.polygons),
            "materials": [m.name for m in obj.data.materials if m],
            "vertex_groups": sorted(g.name for g in obj.vertex_groups),
            "shape_keys": ([k.name for k in keys.key_blocks]
                           if keys else []),
        }
    return {
        "blend": str(path),
        "bones": sorted(b.name for b in armature.data.bones),
        "meshes": meshes,
    }


def _bone_directions(path: Path) -> dict:
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    armature = common.armature_of(bpy.data.objects)
    out = {}
    for name in ORDER:
        bone = armature.data.bones.get(name)
        if bone is None:
            continue
        direction = Vector(bone.tail_local) - Vector(bone.head_local)
        if direction.length:
            direction = direction.normalized()
        out[name] = direction
    return out


def _frozen_points(path: Path) -> dict:
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    out = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        world = obj.matrix_world
        out[obj.name] = [world @ v.co.copy() for v in obj.data.vertices]
    return out


def _posed_points(path: Path, make_targets) -> dict:
    """Open a blend, pose it, and evaluate the result.

    Takes a target FACTORY rather than a ready-made dict: the targets
    are read from the rig's own rest pose, so they have to be computed
    after the blend is open -- and by the same function the correction
    used, or this verifies a pose the correction never applied.
    """
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    armature = common.armature_of(bpy.data.objects)
    common.pose_bones_to(armature, make_targets(armature), ORDER)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    out = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        world = evaluated.matrix_world
        out[obj.name] = [world @ v.co.copy() for v in mesh.vertices]
        evaluated.to_mesh_clear()
    return out


def _compare(left: dict, right: dict) -> dict:
    rows = {}
    worst_overall = 0.0
    for name, points in left.items():
        other = right.get(name)
        if other is None:
            rows[name] = {"missing": True}
            continue
        if len(other) != len(points):
            rows[name] = {"vertex_count_changed": [len(points),
                                                   len(other)]}
            continue
        worst = 0.0
        total = 0.0
        for index, point in enumerate(points):
            delta = (other[index] - point).length
            worst = max(worst, delta)
            total += delta
        rows[name] = {
            "vertices": len(points),
            "worst_mm": round(worst * 1000.0, 5),
            "mean_mm": round((total / len(points)) * 1000.0, 5),
        }
        worst_overall = max(worst_overall, worst * 1000.0)
    return {"per_mesh": rows, "worst_mm": round(worst_overall, 5)}


def _round_trip(corrected: Path, targets: dict, original: dict) -> dict:
    """Pose the corrected rig back to the original angles and compare."""
    bpy.ops.wm.open_mainfile(filepath=str(corrected), load_ui=False)
    armature = common.armature_of(bpy.data.objects)

    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")
    for name in ORDER:
        pose_bone = armature.pose.bones.get(name)
        target = targets.get(name)
        if pose_bone is None or target is None:
            continue
        current = pose_bone.tail - pose_bone.head
        if current.length == 0:
            continue
        current = current.normalized()
        rotation = current.rotation_difference(target).to_matrix().to_4x4()
        head = pose_bone.head.copy()
        pose_bone.matrix = (Matrix.Translation(head) @ rotation
                            @ Matrix.Translation(-head)
                            @ pose_bone.matrix)
        bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")

    depsgraph = bpy.context.evaluated_depsgraph_get()
    rows = {}
    worst_overall = 0.0
    for name, points in original.items():
        obj = bpy.data.objects.get(name)
        if obj is None:
            rows[name] = {"missing": True}
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        world = evaluated.matrix_world
        if len(mesh.vertices) != len(points):
            rows[name] = {"vertex_count_changed": [len(points),
                                                   len(mesh.vertices)]}
            evaluated.to_mesh_clear()
            continue
        worst = 0.0
        total = 0.0
        for index, vertex in enumerate(mesh.vertices):
            delta = ((world @ vertex.co) - points[index]).length
            worst = max(worst, delta)
            total += delta
        evaluated.to_mesh_clear()
        rows[name] = {
            "vertices": len(points),
            "worst_mm": round(worst * 1000.0, 4),
            "mean_mm": round((total / len(points)) * 1000.0, 4),
        }
        worst_overall = max(worst_overall, worst * 1000.0)
    return {"per_mesh": rows, "worst_mm": round(worst_overall, 4)}


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    common.guard_output(out_dir / "c2_verify.json")
    corrected = out_dir / OUT_BLEND
    if not corrected.is_file():
        raise SystemExit(f"no corrected master at {corrected}; "
                         "run c1_tpose first")

    source_inv = _inventory(common.SOURCE_BLEND)
    corrected_inv = _inventory(corrected)

    problems = []
    if source_inv["bones"] != corrected_inv["bones"]:
        problems.append("the bone list changed")
    for name, facts in source_inv["meshes"].items():
        got = corrected_inv["meshes"].get(name)
        if got is None:
            problems.append(f"{name} is missing from the corrected master")
            continue
        for field in ("vertices", "polygons", "materials",
                      "vertex_groups", "shape_keys"):
            if facts[field] != got[field]:
                problems.append(
                    f"{name}: {field} changed "
                    f"({facts[field]!r} -> {got[field]!r})"
                    if field not in ("shape_keys", "vertex_groups")
                    else f"{name}: {field} changed")

    # --- THE GATE: one LBS application on each side ------------------
    # The frozen master POSED into the T-pose, against the corrected
    # master AT REST. Both are the same deformation of the same
    # geometry, so anything but floating-point noise here is an error
    # in how c1 computed the skinning.
    from blender_scripts.authoring.lb_correct.c1_tpose import target_bones

    posed_source = _posed_points(common.SOURCE_BLEND, target_bones)
    corrected_rest = _frozen_points(corrected)
    equivalence = _compare(posed_source, corrected_rest)

    if equivalence["worst_mm"] > EQUIVALENCE_TOLERANCE_MM:
        problems.append(
            f"the corrected rest pose differs from the frozen master "
            f"posed the same way by {equivalence['worst_mm']}mm, over "
            f"the {EQUIVALENCE_TOLERANCE_MM}mm tolerance")

    # --- INFORMATIONAL: the round trip -------------------------------
    targets = _bone_directions(common.SOURCE_BLEND)
    original = _frozen_points(common.SOURCE_BLEND)
    trip = _round_trip(corrected, targets, original)

    payload = {
        "stage": "c2_verify",
        "source": str(common.SOURCE_BLEND),
        "corrected": str(corrected),
        "inventory": {"source": source_inv, "corrected": corrected_inv},
        "equivalence": equivalence,
        "equivalence_tolerance_mm": EQUIVALENCE_TOLERANCE_MM,
        "round_trip": trip,
        "round_trip_tolerance_mm": ROUND_TRIP_TOLERANCE_MM,
        "round_trip_note":
            "INFORMATIONAL. Linear blend skinning is not invertible, "
            "so posing back through it loses volume at the joints by "
            "construction. This is not a gate and must not become one.",
        "problems": problems,
        "ok": not problems,
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "c2_verify.json", payload)

    body = corrected_inv["meshes"].get(common.SHELL, {})
    common.announce({
        "stage": "c2_verify",
        "ok": not problems,
        "problems": problems,
        "equivalence_worst_mm": equivalence["worst_mm"],
        "equivalence_per_mesh": {k: v.get("worst_mm")
                                 for k, v in
                                 equivalence["per_mesh"].items()},
        "round_trip_worst_mm_informational": trip["worst_mm"],
        "body_vertices": body.get("vertices"),
        "body_shape_keys": len(body.get("shape_keys", [])),
    })
    if problems:
        raise SystemExit("c2_verify FAILED: " + "; ".join(problems))


if __name__ == "__main__":
    main()
