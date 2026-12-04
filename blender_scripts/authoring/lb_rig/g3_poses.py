"""G3 -- pose the rig and measure what the weights actually do.

Fifteen checkpoints, each rotated hard rather than gently: a weight
fault that only appears at ninety degrees is still a weight fault, and a
review that never leaves a comfortable pose passes rigs that tear in
game.

Three measurements per pose, chosen because each catches a failure the
others miss:

  VOLUME    surface area inside a sphere at the joint, posed against
            rest. A collapsing elbow loses area; a ballooning one gains
            it.
  CLIPPING  surface samples pushed 2 mm along their own outward normal
            and then parity-tested against the posed mesh. A point 2 mm
            outside a surface should be outside the solid; if it is
            inside, some other part of the body has closed over it.
  RIGIDITY  pairwise distances inside each eyeball, posed against rest.
            An eye that is rotating keeps them; an eye that is being
            skinned does not.

A TPose action is stored alongside. It rotates bones only -- the mesh
is never moved -- because the approved retopology is frozen and Unity
enforces its own T-pose at avatar-mapping time anyway.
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

import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

from blender_scripts.authoring.lb_rig import common, rigboards  # noqa: E402

#: Which joint each pose is really testing, for the volume probe.
POSE_JOINTS = {
    "tpose": ("LeftUpperArm", "RightUpperArm"),
    "shoulder_raise": ("LeftUpperArm", "RightUpperArm"),
    "elbow_bend": ("LeftLowerArm", "RightLowerArm"),
    "wrist_bend": ("LeftHand", "RightHand"),
    "fist": ("LeftIndexProximal", "RightIndexProximal"),
    "hip_flex": ("LeftUpperLeg", "RightUpperLeg"),
    "knee_bend": ("LeftLowerLeg", "RightLowerLeg"),
    "ankle_flex": ("LeftFoot", "RightFoot"),
    "neck_turn": ("Neck",),
    "head_tilt": ("Head",),
    "jaw_open": ("Jaw",),
    "eyes_look": ("LeftEye", "RightEye"),
    "tail_sway": ("Tail2", "Tail4"),
    "ear_tilt": ("LeftEar1", "RightEar1"),
}

AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}

#: WHAT AN ANNOUNCED `ok` IS AND IS NOT. Carried in the announcement so
#: the word cannot be read as a verdict it was never entitled to make.
OK_CLAIM_SCOPE = {
    "ok_means": "this producer ran to the end and every measured pose "
                "cleared every declared threshold",
    "ok_is_derived_from": "failures",
    "not_a_qa_verdict": True,
    "not_a_visual_approval": True,
    "not_the_process_exit_code": "a producer exit code says the SCRIPT did "
                                 "not crash; it says nothing about what the "
                                 "measurements found. The two are separate "
                                 "claims and neither one is a QA verdict.",
}


def announced_ok(failures) -> bool:
    """Whether this stage may announce success.

    This was the literal `True`. The original run exited 0 and announced
    ``ok: True`` while the SAME dict carried five clipping failures --
    shoulder raise, elbow bend, hip flex, knee bend and neck turn -- so a
    caller reading `ok` was told the opposite of what the value beside it
    said. `ok` is derived from `failures` and from nothing else.
    """
    return not failures


def pose_announcement(sheet, pose_count, failures) -> dict:
    """The announcement payload, with `ok` derived and its scope stated."""
    payload = {
        "stage": "g3_poses",
        "ok": announced_ok(failures),
        "sheet": sheet,
        "poses": pose_count,
        "failures": failures,
        "failure_count": len(failures),
    }
    payload.update(OK_CLAIM_SCOPE)
    return payload


def audit_announcement(payload) -> list:
    """Complaints about an announcement that claims more than it measured.

    Empty means the announcement is self-consistent. A record announcing
    ``ok: True`` beside a non-empty ``failures`` is the exact document
    this stage used to emit, and it fails here.
    """
    problems = []
    if "ok" not in payload:
        return ["the announcement carries no ok field"]
    failures = payload.get("failures")
    if failures is None:
        problems.append(
            "ok is announced with no failures list beside it, so it cannot "
            "be checked against what was measured")
    elif bool(payload["ok"]) and failures:
        problems.append(
            f"ok is announced True beside {len(failures)} reported "
            f"failure(s); ok must be derived from failures")
    elif not payload["ok"] and not failures:
        problems.append(
            "ok is announced False with an empty failures list, so the "
            "record does not say what failed")
    count = payload.get("failure_count")
    if failures is not None and count is not None and count != len(failures):
        problems.append(
            f"failure_count says {count} and failures holds {len(failures)}")
    if payload.get("not_a_qa_verdict") is not True:
        problems.append(
            "the announcement does not say that ok is not a QA verdict")
    return problems


def clear_pose(rig):
    for bone in rig.pose.bones:
        bone.rotation_mode = "XYZ"
        bone.rotation_euler = (0.0, 0.0, 0.0)
        bone.location = (0.0, 0.0, 0.0)
        bone.scale = (1.0, 1.0, 1.0)


def apply_pose(rig, name):
    clear_pose(rig)
    rotations = dict(dict(rigboards.POSES)[name])
    for bone_name, axis, degrees in rigboards.CHAIN_POSES.get(name, []):
        rotations[bone_name] = (axis, degrees)
    applied = {}
    for bone_name, (axis, degrees) in rotations.items():
        bone = rig.pose.bones.get(bone_name)
        if bone is None:
            continue
        euler = list(bone.rotation_euler)
        euler[AXIS_INDEX[axis]] = math.radians(degrees)
        bone.rotation_euler = euler
        applied[bone_name] = [axis, degrees]
    bpy.context.view_layer.update()
    return applied


def evaluated_points(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    count = len(mesh.vertices)
    flat = np.empty(count * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", flat)
    points = flat.reshape(count, 3)
    matrix = np.array(evaluated.matrix_world, dtype=np.float64)
    points = points @ matrix[:3, :3].T + matrix[:3, 3]
    evaluated.to_mesh_clear()
    return points


def evaluated_bmesh(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.transform(evaluated.matrix_world)
    evaluated.to_mesh_clear()
    return bm


def axis_radius(points, indices, head, tail):
    """Mean perpendicular distance of a fixed vertex set from a bone."""
    axis = np.array(tail) - np.array(head)
    norm = np.linalg.norm(axis)
    if norm < 1e-9:
        return None
    axis = axis / norm
    offset = points[indices] - np.array(head)
    along = offset @ axis
    perpendicular = offset - np.outer(along, axis)
    return float(np.linalg.norm(perpendicular, axis=1).mean())


def near_indices(points, centre, radius):
    return np.nonzero(np.linalg.norm(points - np.array(centre), axis=1)
                      <= radius)[0]


def posed_bone_axis(rig, name):
    bone = rig.pose.bones.get(name)
    if bone is None:
        return None, None
    matrix = rig.matrix_world
    return (np.array(matrix @ bone.head), np.array(matrix @ bone.tail))


def bvh_of(bm):
    return BVHTree.FromBMesh(bm)


def inside_count(bvh, points, normals, offset=0.002, samples=4000, seed=3):
    """How many points 2 mm OUTSIDE the surface are inside the solid."""
    rng = np.random.default_rng(seed)
    take = rng.choice(len(points), size=min(samples, len(points)),
                      replace=False)
    inside = 0
    tested = 0
    for index in take:
        origin = Vector([float(v) for v in
                         points[index] + normals[index] * offset])
        direction = Vector((0.5773, 0.5773, 0.5773))
        crossings = 0
        cursor = origin
        for _ in range(24):
            hit, _, _, distance = bvh.ray_cast(cursor, direction, 12.0)
            if hit is None:
                break
            crossings += 1
            cursor = hit + direction * 1e-5
        tested += 1
        if crossings % 2 == 1:
            inside += 1
    return inside, tested


def surface_normals(obj):
    mesh = obj.data
    count = len(mesh.vertices)
    flat = np.empty(count * 3, dtype=np.float64)
    mesh.vertex_normals.foreach_get("vector", flat)
    normals = flat.reshape(count, 3)
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    normals = normals @ np.linalg.inv(matrix[:3, :3])
    return normals / np.maximum(np.linalg.norm(normals, axis=1),
                                1e-12)[:, None]


def rigidity(rest, posed, samples=48, seed=5):
    rng = np.random.default_rng(seed)
    take = rng.choice(len(rest), size=min(samples, len(rest)),
                      replace=False)
    a = rest[take]
    b = posed[take]
    da = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=2)
    db = np.linalg.norm(b[:, None, :] - b[None, :, :], axis=2)
    mask = da > 1e-6
    ratio = np.abs(db[mask] - da[mask]) / da[mask]
    return {
        "samples": int(len(take)),
        "max_pairwise_change_pct": round(float(ratio.max() * 100), 5),
        "mean_pairwise_change_pct": round(float(ratio.mean() * 100), 5),
        "rigid": bool(ratio.max() < 5e-4),
    }


def containment(bvh, points):
    worst = -1e9
    outside = 0
    for point in points:
        location, normal, _, _ = bvh.find_nearest(
            Vector([float(v) for v in point]))
        if location is None:
            continue
        signed = float(np.dot(np.array(point) - np.array(location),
                              np.array(normal)))
        if signed > 0:
            outside += 1
        worst = max(worst, signed)
    return {"points": len(points), "outside": outside,
            "max_protrusion_mm": round(worst * 1000, 3),
            "contained": outside == 0}


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    px = int(job.get("px", 1100))
    started = time.time()

    common.open_stage(out_dir / "stages" / "g2_weights.blend")
    rig = bpy.data.objects[common.ARMATURE_OBJECT]
    shell = bpy.data.objects[common.SHELL]
    meshes = [bpy.data.objects[n] for n in common.MESH_ORDER
              if n in bpy.data.objects]
    report = {"stage": "g3_poses"}

    clear_pose(rig)
    bpy.context.view_layer.update()
    rest_shell = evaluated_points(shell)
    rest_bm = evaluated_bmesh(shell)
    normals = surface_normals(shell)
    rest_parts = {obj.name: evaluated_points(obj) for obj in meshes}
    bounds = common.world_bounds(meshes)

    # CONTAINMENT IS A CLOSED-MOUTH PROPERTY. Asking whether the upper
    # teeth are "inside" a mouth that has just been opened 22 degrees
    # gets the answer no, and it is the question that is wrong: the
    # nearest surface to a tooth in an open mouth is a cavity wall whose
    # normal points into the cavity, so anything sitting in that void
    # reads as outside. Containment is therefore measured at REST, and
    # the open jaw is checked for what actually matters -- that each
    # part moved with the bone it belongs to, and only with that bone.
    rest_bvh = bvh_of(rest_bm)
    # THE REST POSE MUST CHANGE NOTHING. An armature modifier with an
    # unposed rig is the identity, so the rest-pose mesh has to be the
    # frozen mesh vertex for vertex -- and if it is, then anything the
    # containment probe flags at rest is a property of the probe, not a
    # change the rig made to an approved asset.
    unrigged = common.verts_array(shell)
    drift = np.linalg.norm(rest_shell - unrigged, axis=1)
    report["rest_is_identity"] = {
        "max_drift_mm": round(float(drift.max() * 1000), 9),
        "mean_drift_mm": round(float(drift.mean() * 1000), 9),
        "identical": bool(drift.max() < 1e-9),
    }
    report["rest_mouth_containment"] = {
        obj.name: containment(rest_bvh, rest_parts[obj.name])
        for obj in meshes if obj.name in (common.TEETH_UP,
                                          common.TEETH_LO, common.TONGUE)}

    joint_head = {}
    for bone in rig.data.bones:
        joint_head[bone.name] = np.array(rig.matrix_world @ bone.head_local)
    # VOLUME is measured on a FIXED vertex set, as its mean distance
    # from the bone's own axis. Measuring surface area inside a
    # world-space sphere instead -- which the first version did --
    # measures whatever swings into the sphere: a 100 degree knee bend
    # brought the calf into the knee's sphere and scored 2.36, "the knee
    # more than doubled in volume", when nothing had collapsed at all.
    rest_axis = {}
    rest_radius = {}
    for name, head in joint_head.items():
        bone = rig.data.bones.get(name)
        if bone is None:
            continue
        tail = np.array(rig.matrix_world @ bone.tail_local)
        indices = near_indices(rest_shell, head, 0.06)
        if len(indices) < 12:
            continue
        rest_axis[name] = indices
        rest_radius[name] = axis_radius(rest_shell, indices, head, tail)

    common.setup_world()
    common.add_lights(bounds)
    clay = bpy.data.materials.new("lb_clay")
    clay.use_nodes = True
    bsdf = clay.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.13, 0.125, 0.12, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    for obj in meshes:
        obj.data.materials.clear()
        obj.data.materials.append(clay)
        for poly in obj.data.polygons:
            poly.use_smooth = True

    board = out_dir / "boards" / "deformation"
    results = {}
    panels = []
    for name, _ in rigboards.POSES:
        applied = apply_pose(rig, name)
        posed_bm = evaluated_bmesh(shell)
        posed_points = evaluated_points(shell)
        bvh = bvh_of(posed_bm)

        volumes = {}
        for bone_name in POSE_JOINTS.get(name, ()):
            indices = rest_axis.get(bone_name)
            base = rest_radius.get(bone_name)
            if indices is None or not base:
                continue
            head, tail = posed_bone_axis(rig, bone_name)
            if head is None:
                continue
            posed = axis_radius(posed_points, indices, head, tail)
            volumes[bone_name] = {
                "vertices_tracked": int(len(indices)),
                "rest_radius_mm": round(base * 1000, 3),
                "posed_radius_mm": round(posed * 1000, 3),
                "ratio": round(posed / base, 4),
            }

        inside, tested = inside_count(bvh, posed_points, normals)
        row = {
            "applied": applied,
            "volume": volumes,
            "clipping": {
                "samples": tested,
                "points_enveloped": inside,
                "pct": round(inside / max(tested, 1) * 100, 4),
                "test": "surface samples pushed 2 mm along their own "
                        "outward normal, then ray-parity tested against "
                        "the posed shell",
            },
        }

        if name == "eyes_look":
            row["eye_rigidity"] = {
                obj.name: rigidity(rest_parts[obj.name],
                                   evaluated_points(obj))
                for obj in meshes if obj.name in (common.EYE_L,
                                                  common.EYE_R)}
        if name == "jaw_open":
            follow = {}
            for obj in meshes:
                if obj.name not in (common.TEETH_UP, common.TEETH_LO,
                                    common.TONGUE):
                    continue
                posed_part = evaluated_points(obj)
                displacement = np.linalg.norm(
                    posed_part - rest_parts[obj.name], axis=1)
                follow[obj.name] = {
                    "mean_displacement_mm": round(
                        float(displacement.mean() * 1000), 3),
                    "max_displacement_mm": round(
                        float(displacement.max() * 1000), 3),
                    "rigid": rigidity(rest_parts[obj.name], posed_part),
                    "expected": ("still, it belongs to Head"
                                 if obj.name == common.TEETH_UP
                                 else "moves with Jaw"),
                }
            row["mouth_follow"] = follow
        results[name] = row
        posed_bm.free()

        for view, direction, focus, span, offset in (
                ("front", (0.0, -1.0, 0.0), None, None, 0.0),
                ("profile", (-1.0, 0.0, 0.0), None, None, 0.0)):
            cam, _ = common.make_camera(bounds, direction, focus_z=focus,
                                        span=span, offset_x=offset,
                                        name=f"cam_{name}_{view}")
            path = common.render_to(board / f"{name}_{view}.png", cam,
                                    px=px, exposure=-0.9)
            if view == "front":
                panels.append(rigboards.load_png(path)[:, :, :3])
            bpy.data.objects.remove(cam, do_unlink=True)

    clear_pose(rig)
    bpy.context.view_layer.update()
    rest_bm.free()

    sheet = rigboards.save_png(board / "deformation_sheet.png",
                               rigboards.grid(panels, columns=4))
    # CLIPPING IS REPORTED AGAINST ITS OWN REST BASELINE. The rest pose
    # is not deformed at all, yet it scores 0.75%: the eye sockets and
    # the mouth bag are pockets, so a sample on a socket wall pushed
    # 2 mm "outward" is pushed into the pocket and is legitimately
    # inside the solid. Only the rise above that baseline is caused by
    # posing.
    baseline = results.get("rest", {}).get("clipping", {}).get("pct", 0.0)
    for name, row in results.items():
        row["clipping"]["rest_baseline_pct"] = baseline
        row["clipping"]["above_rest_pct"] = round(
            row["clipping"]["pct"] - baseline, 4)

    report["poses"] = results
    report["clipping_baseline_pct"] = baseline
    report["sheet"] = sheet
    report["pose_count"] = len(results)
    report["thresholds"] = {"volume_ratio_min": 0.70,
                            "volume_ratio_max": 1.45,
                            "clipping_above_rest_pct_max": 1.0}

    failures = []
    for name, row in results.items():
        for bone_name, entry in row["volume"].items():
            ratio = entry.get("ratio")
            if ratio is not None and not (0.70 <= ratio <= 1.45):
                failures.append({"pose": name, "bone": bone_name,
                                 "volume_ratio": ratio})
        if row["clipping"]["above_rest_pct"] > 1.0:
            failures.append({
                "pose": name,
                "clipping_above_rest_pct": row["clipping"]["above_rest_pct"]})
    report["failures"] = failures
    report["failure_count"] = len(failures)
    # The durable JSON carries the same derivation as the announcement,
    # so a reader of the file is not left to infer it from the stdout
    # payload it never sees.
    report["ok"] = announced_ok(failures)
    report["ok_claim_scope"] = OK_CLAIM_SCOPE

    blend = out_dir / "stages" / "g3_posed.blend"
    common.save_as(blend)
    report["blend"] = blend.as_posix()
    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "g3_poses.json", report)
    common.announce(pose_announcement(sheet, len(results), failures))


if __name__ == "__main__":
    main()
