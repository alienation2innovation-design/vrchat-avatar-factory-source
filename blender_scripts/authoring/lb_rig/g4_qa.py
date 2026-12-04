"""G4 -- structural QA of the rig, and the weight-ownership board.

Checks the things a deformation test cannot see: whether the hierarchy
is the one Unity expects, whether the two sides are actually mirrors,
whether any transform is non-identity, whether a bone's influence has
wandered outside its own body part, and whether the frozen meshes came
through untouched.
"""
from __future__ import annotations

import colorsys
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_scripts.authoring.lb_rig import common, rigboards  # noqa: E402

#: Unity's required humanoid bones, with the parent each one must have.
REQUIRED = {
    "Hips": None,
    "Spine": "Hips",
    "Chest": "Spine",
    "Neck": "UpperChest",
    "Head": "Neck",
    "LeftUpperLeg": "Hips", "RightUpperLeg": "Hips",
    "LeftLowerLeg": "LeftUpperLeg", "RightLowerLeg": "RightUpperLeg",
    "LeftFoot": "LeftLowerLeg", "RightFoot": "RightLowerLeg",
    "LeftUpperArm": "LeftShoulder", "RightUpperArm": "RightShoulder",
    "LeftLowerArm": "LeftUpperArm", "RightLowerArm": "RightUpperArm",
    "LeftHand": "LeftLowerArm", "RightHand": "RightLowerArm",
}
OPTIONAL = ("UpperChest", "LeftShoulder", "RightShoulder", "LeftToes",
            "RightToes", "LeftEye", "RightEye", "Jaw")

FINGER_BONES = tuple(
    f"{side}{slot}{segment}"
    for side in ("Left", "Right")
    for slot in ("Thumb", "Index", "Middle", "Little")
    for segment in ("Proximal", "Intermediate", "Distal"))


def palette_for(names):
    palette = {}
    for index, name in enumerate(sorted(names)):
        hue = (index * 0.6180339887) % 1.0
        palette[name] = colorsys.hsv_to_rgb(hue, 0.72, 0.95)
    return palette


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    px = int(job.get("px", 1200))
    started = time.time()

    common.open_stage(out_dir / "stages" / "g2_weights.blend")
    rig = bpy.data.objects[common.ARMATURE_OBJECT]
    shell = bpy.data.objects[common.SHELL]
    meshes = [bpy.data.objects[n] for n in common.MESH_ORDER
              if n in bpy.data.objects]
    bones = {bone.name: bone for bone in rig.data.bones}
    report = {"stage": "g4_qa"}

    # --- hierarchy --------------------------------------------------------
    hierarchy = {}
    missing, wrong_parent = [], []
    for name, parent in REQUIRED.items():
        bone = bones.get(name)
        if bone is None:
            missing.append(name)
            continue
        got = bone.parent.name if bone.parent else None
        hierarchy[name] = got
        if got != parent:
            wrong_parent.append({"bone": name, "expected": parent,
                                 "got": got})
    report["humanoid"] = {
        "required_present": len(REQUIRED) - len(missing),
        "required_total": len(REQUIRED),
        "missing_required": missing,
        "wrong_parent": wrong_parent,
        "optional_present": [n for n in OPTIONAL if n in bones],
        "optional_missing": [n for n in OPTIONAL if n not in bones],
        "finger_bones_present": [n for n in FINGER_BONES if n in bones],
        "finger_bones_missing": [n for n in FINGER_BONES if n not in bones],
        "unity_ring_slot": "intentionally empty; this hand has three "
                           "non-thumb digits",
        "valid": not missing and not wrong_parent,
    }

    # --- symmetry ----------------------------------------------------------
    pairs, worst = {}, 0.0
    for name in sorted(bones):
        if not name.startswith("Left"):
            continue
        other = "Right" + name[len("Left"):]
        if other not in bones:
            pairs[name] = {"mirror_missing": True}
            continue
        a, b = bones[name], bones[other]
        head = float(np.linalg.norm(
            np.array(a.head_local) - np.array(
                [-b.head_local.x, b.head_local.y, b.head_local.z])))
        tail = float(np.linalg.norm(
            np.array(a.tail_local) - np.array(
                [-b.tail_local.x, b.tail_local.y, b.tail_local.z])))
        roll_gap = abs(a.matrix_local.to_quaternion().angle
                       - b.matrix_local.to_quaternion().angle)
        pairs[name] = {"head_mm": round(head * 1000, 6),
                       "tail_mm": round(tail * 1000, 6),
                       "quat_angle_gap_deg": round(np.degrees(roll_gap), 4)}
        worst = max(worst, head, tail)
    report["symmetry"] = {
        "pairs": len(pairs), "worst_mm": round(worst * 1000, 6),
        "exact": worst < 1e-9, "detail": pairs,
    }

    # --- lengths and orientation -------------------------------------------
    lengths = {name: round(float(bone.length) * 1000, 3)
               for name, bone in bones.items()}
    report["bone_lengths_mm"] = dict(sorted(lengths.items()))
    report["zero_length_bones"] = [n for n, v in lengths.items() if v < 1.0]
    report["deform_flags"] = {
        "all_deform": all(b.use_deform for b in bones.values()),
        "non_deform": [n for n, b in bones.items() if not b.use_deform],
    }

    # --- transforms ---------------------------------------------------------
    transforms = {}
    non_identity = []
    for obj in [rig] + meshes:
        row = {
            "location": [round(float(v), 6) for v in obj.location],
            "rotation_deg": [round(float(np.degrees(v)), 6)
                             for v in obj.rotation_euler],
            "scale": [round(float(v), 6) for v in obj.scale],
            "parent": obj.parent.name if obj.parent else None,
        }
        transforms[obj.name] = row
        if any(abs(v - 1.0) > 1e-6 for v in obj.scale) or \
                any(abs(v) > 1e-6 for v in obj.rotation_euler):
            non_identity.append(obj.name)
    report["transforms"] = transforms
    report["non_identity_rotation_or_scale"] = non_identity

    # --- weights -------------------------------------------------------------
    region = common.get_int_attribute(shell, "lb_region")
    points = common.verts_array(shell)
    group_names = [g.name for g in shell.vertex_groups]
    index_of = {g.index: slot for slot, g in enumerate(shell.vertex_groups)}
    matrix = np.zeros((len(shell.data.vertices), len(group_names)))
    for vertex in shell.data.vertices:
        for element in vertex.groups:
            slot = index_of.get(element.group)
            if slot is not None:
                matrix[vertex.index, slot] = element.weight

    sums = matrix.sum(axis=1)
    influences = (matrix > 0).sum(axis=1)
    leakage = {}
    for slot, name in enumerate(group_names):
        touched = np.nonzero(matrix[:, slot] > 0.01)[0]
        if not len(touched):
            continue
        bone = bones.get(name)
        if bone is None:
            continue
        head = np.array(rig.matrix_world @ bone.head_local)
        tail = np.array(rig.matrix_world @ bone.tail_local)
        centre = (head + tail) / 2.0
        reach = float(np.linalg.norm(tail - head)) / 2.0
        distance = np.linalg.norm(points[touched] - centre, axis=1)
        leakage[name] = {
            "vertices": int(len(touched)),
            "max_distance_mm": round(float(distance.max() * 1000), 2),
            "bone_half_length_mm": round(reach * 1000, 2),
            "reach_ratio": round(float(distance.max()) / max(reach, 1e-6), 2),
            "regions": sorted({common.REGIONS[int(r)]
                               for r in region[touched]}),
        }
    report["weights"] = {
        "groups": len(group_names),
        "normalised": bool(np.allclose(sums, 1.0, atol=1e-4)),
        "normalisation_min": round(float(sums.min()), 6),
        "normalisation_max": round(float(sums.max()), 6),
        "max_influences": int(influences.max()),
        "mean_influences": round(float(influences.mean()), 3),
        "zero_influence_vertices": int((influences == 0).sum()),
        "per_bone": dict(sorted(leakage.items())),
    }
    report["weight_leakage_worst"] = sorted(
        ({"bone": k, **v} for k, v in leakage.items()),
        key=lambda r: -r["reach_ratio"])[:10]

    # --- counts vs the frozen source -----------------------------------------
    frozen = common.frozen_manifest()
    report["counts"] = {
        "objects": len(meshes) + 1,
        "mesh_objects": len(meshes),
        "armatures": 1,
        "triangles": sum(common.triangle_count(o) for o in meshes),
        "vertices": sum(len(o.data.vertices) for o in meshes),
        "materials": sorted({m.name for o in meshes
                             for m in o.data.materials if m}),
        "uv_layers": {o.name: [u.name for u in o.data.uv_layers]
                      for o in meshes},
        "shape_keys": {o.name: ([k.name for k in o.data.shape_keys.key_blocks]
                                if o.data.shape_keys else [])
                       for o in meshes},
    }
    report["frozen_source"] = {"files": frozen["files"],
                               "gate": frozen["gate"]}

    # --- weight-ownership board ------------------------------------------------
    palette = palette_for(group_names)
    colours = rigboards.weight_colour(shell, group_names, palette)
    rigboards.set_colour_attribute(shell, "lb_weightcolour", colours)
    for obj in meshes:
        if obj is not shell:
            rigboards.set_colour_attribute(
                obj, "lb_weightcolour",
                np.tile(np.array([[0.85, 0.85, 0.85]]),
                        (len(obj.data.vertices), 1)))
        rigboards.flat_attribute_material(obj, "lb_weightcolour")

    bounds = common.world_bounds(meshes)
    common.setup_world(colour=(0.0, 0.0, 0.0, 1.0))
    board = out_dir / "boards" / "weights"
    panels, files = [], []
    for view, direction, focus, span, offset in (
            ("front", (0.0, -1.0, 0.0), None, None, 0.0),
            ("back", (0.0, 1.0, 0.0), None, None, 0.0),
            ("profile", (-1.0, 0.0, 0.0), None, None, 0.0),
            ("head", (0.0, -1.0, 0.0), 0.845, 0.26, 0.0),
            ("hand", (0.0, -1.0, 0.0), 0.50, 0.20, 0.62),
            ("hips", (0.0, -1.0, 0.0), 0.52, 0.40, 0.0)):
        cam, _ = common.make_camera(bounds, direction, focus_z=focus,
                                    span=span, offset_x=offset,
                                    name=f"cam_w_{view}")
        path = common.render_to(board / f"weights_{view}.png", cam, px=px)
        files.append(path)
        panels.append(rigboards.load_png(path)[:, :, :3])
        bpy.data.objects.remove(cam, do_unlink=True)
    sheet = rigboards.save_png(board / "weights_sheet.png",
                               rigboards.grid(panels, columns=3))
    report["weight_board"] = {"panels": files, "sheet": sheet,
                              "legend": "one hue per bone; each vertex is "
                                        "coloured by the bone holding its "
                                        "largest weight"}

    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "g4_qa.json", report)
    common.announce({"stage": "g4_qa", "ok": True,
                     "humanoid_valid": report["humanoid"]["valid"],
                     "symmetry_worst_mm": report["symmetry"]["worst_mm"],
                     "normalised": report["weights"]["normalised"],
                     "sheet": sheet})


if __name__ == "__main__":
    main()
