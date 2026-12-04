"""C1 -- re-rest the rig into a T-pose, carrying the mesh and all 61
shape keys with it.

WHY. Measured in Unity on the shipped build (`RigPose.cs`):

    rest    UpperArm  -23.084 deg   (what the rig models)
    neutral UpperArm  -57.194 deg   (where zeroed muscles put it)
    rest muscles  Down-Up 0.3923  Front-Back 0.3049  Twist -0.5268

`AvatarBuilder.BuildHumanAvatar` takes the supplied rest pose as the
muscle reference and runs no Enforce-T-Pose step of its own, unlike the
FBX importer path this factory deliberately does not use. So the arm's
muscle space is mis-centred by 34 degrees with over half the twist
range already spent, and every retargeted animation and IK solve starts
from there.

HOW. Not by rotating bones at runtime and not by an offset anywhere --
both would be compensation rather than repair. The rest pose itself is
corrected:

  1. pose each arm and digit so it points along its own side's X axis
  2. deform the mesh by the SAME pose, per vertex, using linear blend
     skinning read from the vertex groups
  3. deform every shape key by the same per-vertex matrix -- Blender
     shape keys are absolute coordinates, so the identical transform
     preserves every delta
  4. bake the pose as the new rest, and clear it

Step 3 is the one that makes this safe. Blender cannot apply an
Armature modifier to a mesh that has shape keys, and this mesh has 61
of them; anything that goes through `modifier_apply` loses the face.

Reads the frozen master, writes a successor. The frozen directories are
never touched, and the driver re-hashes all eight artefacts either
side.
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

OUT_BLEND = "lord-zyvrax-0.9.0-pc-corrected.blend"

#: WHY THE SOURCE AND THE OUTPUT NAME ARE BOTH OVERRIDABLE. The rest
#: correction has to run LAST, not first: `c5_hand_repair` found two
#: vertices weighted 1.000 to the wrong bone, and this stage carries
#: the mesh by each vertex's own weights, so running it on the
#: unrepaired master flung those two 183mm and 163mm away from their
#: neighbours and produced the spike Gary saw. Repair the weights,
#: then re-rest.
#:
#: The DEFAULT source is still the frozen original and the default
#: output is still the name the published master already has, so a
#: bare re-run reproduces exactly what it always did. A chained run
#: names both, `resolve_source` refuses to read its own output, and
#: the input's sha256 goes into the report.

#: A bone whose corrected direction is still this far from its target
#: means the pose did not take, and the stage refuses rather than
#: writing a master nobody measured.
ANGLE_TOLERANCE_DEG = 0.5


def _direction(pose_bone) -> Vector:
    d = pose_bone.tail - pose_bone.head
    return d.normalized() if d.length else Vector((0.0, 0.0, 0.0))


def _from_horizontal(direction: Vector) -> float:
    if direction.length == 0:
        return 0.0
    return math.degrees(math.asin(
        max(-1.0, min(1.0, direction.z / direction.length))))


def target_bones(armature) -> dict:
    """Bone name -> unit target direction, read from the rig's own rest.

    EACH BONE KEEPS ITS OWN HORIZONTAL HEADING and loses only its
    droop: the target is the rest direction PROJECTED onto the ground
    plane. The defect is that the arm hangs 23 degrees below
    horizontal; the fan of the fingers and the small forward lean of
    the arm are the character, not the defect.

    THE DIGITS ARE NOT TOUCHED, after two measured attempts that were
    both worse than leaving them alone:

      * aiming every bone at its side's pure X axis flattened the 7.631
        degrees of natural splay to 0.000 and squeezed the left
        Middle-Little gap from 4.110mm to 1.890mm -- narrowing the very
        gap the web sits in, in the name of fixing the arms
      * projecting each digit onto the ground plane preserves its
        azimuth honestly, but a digit that points mostly DOWN has a
        small horizontal component, so lifting it to horizontal
        amplifies that azimuth into a visible fan: mean splay 7.631 ->
        12.736 degrees, with the Index finger 35 degrees off the arm
        axis

    So the correction is scoped to the ARM CHAIN, and the fingers
    inherit it and keep their authored shape relative to the palm
    exactly. That is enough: the measured defect is the arm hanging 23
    degrees low and the 0.5268 of spent arm twist, and both live above
    the wrist.

    Targets are computed once from the SOURCE rest and are absolute, so
    they do not depend on the order corrections are applied in.
    """
    targets = {}
    for side in common.SIDES:
        for name in [side + part for part in common.ARM_CHAIN]:
            bone = armature.data.bones.get(name)
            if bone is None:
                raise SystemExit(f"the rig has no bone {name}")
            direction = Vector(bone.tail_local) - Vector(bone.head_local)
            flat = Vector((direction.x, direction.y, 0.0))
            if flat.length < 1e-6:
                # A bone that points straight up or down has no
                # horizontal heading to preserve; fall back to the
                # side's axis rather than inventing one.
                flat = Vector((common.side_sign(side), 0.0, 0.0))
            targets[name] = flat.normalized()
    return targets


#: Parent-first, so a child is corrected AFTER it has inherited its
#: parent's correction. Dict order is not a guarantee worth relying on.
#: The digits are absent on purpose -- see `target_bones`.
ORDER = [side + part for side in common.SIDES
         for part in common.ARM_CHAIN]


def _skin_matrices(armature) -> dict:
    """bone name -> the matrix that carries rest space into pose space."""
    out = {}
    for pose_bone in armature.pose.bones:
        rest = pose_bone.bone.matrix_local
        out[pose_bone.name] = pose_bone.matrix @ rest.inverted()
    return out


def _deform(obj, armature, skin: dict) -> dict:
    """Move the mesh, and every shape key, by linear blend skinning.

    The same per-vertex matrix is used for the base mesh and for each
    key, which is what keeps 61 shape keys intact through a rest-pose
    change that `modifier_apply` could not survive.
    """
    mesh = obj.data
    names = {g.index: g.name for g in obj.vertex_groups}

    to_arm = armature.matrix_world.inverted() @ obj.matrix_world
    from_arm = to_arm.inverted()

    per_vertex = []
    unweighted = 0
    for vertex in mesh.vertices:
        total = 0.0
        acc = Matrix(((0.0,) * 4,) * 4)
        for element in vertex.groups:
            name = names.get(element.group)
            matrix = skin.get(name) if name else None
            if matrix is None:
                continue
            weight = float(element.weight)
            if weight <= 0.0:
                continue
            total += weight
            for row in range(4):
                for col in range(4):
                    acc[row][col] += matrix[row][col] * weight
        if total <= 0.0:
            per_vertex.append(None)
            unweighted += 1
            continue
        for row in range(4):
            for col in range(4):
                acc[row][col] /= total
        per_vertex.append(from_arm @ acc @ to_arm)

    moved = 0
    largest = 0.0

    def apply(points):
        nonlocal moved, largest
        for index, matrix in enumerate(per_vertex):
            if matrix is None:
                continue
            before = points[index].co.copy()
            points[index].co = matrix @ points[index].co
            delta = (points[index].co - before).length
            if delta > 1e-9:
                moved += 1
            largest = max(largest, delta)

    apply(mesh.vertices)
    keys = mesh.shape_keys
    key_count = 0
    if keys:
        for key in keys.key_blocks:
            apply(key.data)
            key_count += 1

    return {"object": obj.name,
            "vertices": len(mesh.vertices),
            "shape_keys_moved": key_count,
            "unweighted_vertices": unweighted,
            "largest_move_mm": round(largest * 1000.0, 4),
            "point_moves": moved}


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    report_name = job.get("report_name", "c1_tpose")
    common.guard_output(out_dir / f"{report_name}.json")
    blend_out = common.guard_output(
        out_dir / job.get("out_blend", OUT_BLEND))
    source = common.resolve_source(job, common.SOURCE_BLEND, blend_out)

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    armature = common.armature_of(bpy.data.objects)

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")

    angles = common.pose_bones_to(armature, target_bones(armature),
                                  ORDER)

    # The pose is now the target. Carry the geometry into it BEFORE the
    # rest pose changes underneath it.
    skin = _skin_matrices(armature)
    deformed = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if not any(m.type == "ARMATURE" and m.object == armature
                   for m in obj.modifiers):
            continue
        deformed.append(_deform(obj, armature, skin))

    # Bake: this pose becomes the rest pose.
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # --- verify against the REST data, not the pose we just left -----
    rest_angles = {}
    worst = 0.0
    for name in ORDER:
        bone = armature.data.bones.get(name)
        if bone is None:
            continue
        direction = (Vector(bone.tail_local) - Vector(bone.head_local))
        if direction.length:
            direction = direction.normalized()
        angle = _from_horizontal(direction)
        rest_angles[name] = round(angle, 3)
        worst = max(worst, abs(angle))

    if worst > ANGLE_TOLERANCE_DEG:
        raise SystemExit(
            "REFUSED: after baking, the worst arm/digit bone is still "
            f"{worst:.3f} deg from horizontal (tolerance "
            f"{ANGLE_TOLERANCE_DEG}); the corrected master was not "
            "written")

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    payload = {
        "stage": "c1_tpose",
        "source": common.source_record(source),
        "written": str(blend_out),
        "frame": "BLENDER space, Z up; angles in degrees from horizontal",
        "angles": angles,
        "rest_after_bake_from_horizontal_deg": rest_angles,
        "worst_rest_angle_deg": round(worst, 3),
        "tolerance_deg": ANGLE_TOLERANCE_DEG,
        "meshes": deformed,
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / f"{report_name}.json", payload)
    common.announce({
        "stage": "c1_tpose", "ok": True,
        "source": payload["source"]["path"],
        "written": str(blend_out),
        "worst_rest_angle_deg": payload["worst_rest_angle_deg"],
        "before": angles["before_from_horizontal_deg"],
        "meshes": [{"object": m["object"],
                    "shape_keys_moved": m["shape_keys_moved"],
                    "unweighted_vertices": m["unweighted_vertices"],
                    "largest_move_mm": m["largest_move_mm"]}
                   for m in deformed],
    })


if __name__ == "__main__":
    main()
