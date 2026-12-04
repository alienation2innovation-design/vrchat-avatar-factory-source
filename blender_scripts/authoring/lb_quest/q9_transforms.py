"""Q9 -- where every build actually sits, in matrices.

Lord Zyvrax renders below the floor on a standalone Quest. The parity
checker that passed him compared bone NAMES and counts, and 59/59 name
parity is exactly what an avatar with a translation offset would also
report. So this measures placement instead of naming:

  * object transforms for the armature and every mesh
  * the root bone's rest matrix
  * every essential humanoid bone: parent, local position/rotation/scale
  * world-space bounds of the rendered mesh, and its lowest point
  * hips / head / feet world heights

PC, Medium and Good are dumped the same way so the three can be
differenced. A constant vertical delta between a build's mesh and its
armature is the signature of a merge that moved geometry without
moving its bindpose; its ABSENCE is what clears the merge.

Everything here is BLENDER world space, Z up, metres. The conversion
to Unity is a separate concern and is deliberately not applied: a
forensic dump that silently converts is a dump nobody can check.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.lb_quest import common  # noqa: E402

#: The bones VRChat's cross-platform rule actually cares about.
ESSENTIAL = [
    "Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
    "RightUpperLeg", "RightLowerLeg", "RightFoot",
]


def _round(values, places=6):
    return [round(float(v), places) for v in values]


def _object_facts(obj) -> dict:
    m = obj.matrix_world
    return {
        "name": obj.name,
        "type": obj.type,
        "location": _round(obj.location),
        "rotation_euler": _round(obj.rotation_euler),
        "scale": _round(obj.scale),
        "matrix_world_translation": _round(m.to_translation()),
        "matrix_world_scale": _round(m.to_scale()),
        "parent": obj.parent.name if obj.parent else None,
    }


def _bone_facts(armature) -> dict:
    """Rest transforms, in ARMATURE space and in world space."""
    out = {}
    world = armature.matrix_world
    for bone in armature.data.bones:
        head_local = bone.head_local
        out[bone.name] = {
            "parent": bone.parent.name if bone.parent else None,
            "head_local": _round(head_local),
            "tail_local": _round(bone.tail_local),
            "head_world": _round(world @ head_local),
            "length": round(float(bone.length), 6),
            "matrix_local_translation": _round(
                bone.matrix_local.to_translation()),
        }
    return out


def _mesh_bounds(objs) -> dict:
    """World-space bounds of the rendered geometry, at rest."""
    lo = Vector((float("inf"),) * 3)
    hi = Vector((float("-inf"),) * 3)
    total = 0
    for obj in objs:
        world = obj.matrix_world
        for vertex in obj.data.vertices:
            p = world @ vertex.co
            for i in range(3):
                lo[i] = min(lo[i], p[i])
                hi[i] = max(hi[i], p[i])
            total += 1
    return {
        "vertices": total,
        "min": _round(lo),
        "max": _round(hi),
        "size": _round([hi[i] - lo[i] for i in range(3)]),
        "lowest_z": round(float(lo.z), 6),
        "frame": "BLENDER world space, Z up, metres",
    }


def _armature_of(scene_objects):
    for obj in scene_objects:
        if obj.type == "ARMATURE":
            return obj
    raise SystemExit("no armature in this blend")


def survey(blend: Path, mesh_names) -> dict:
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    objects = list(bpy.data.objects)
    armature = _armature_of(objects)
    meshes = [bpy.data.objects[n] for n in mesh_names
              if n in bpy.data.objects]
    if not meshes:
        raise SystemExit(
            f"none of {list(mesh_names)} are in {blend.name}")

    bones = _bone_facts(armature)
    bounds = _mesh_bounds(meshes)

    essential = {}
    for name in ESSENTIAL:
        if name in bones:
            essential[name] = bones[name]

    hips = bones.get("Hips", {}).get("head_world")
    head = bones.get("Head", {}).get("head_world")
    feet = [bones[n]["head_world"][2] for n in
            ("LeftFoot", "RightFoot") if n in bones]

    return {
        "blend": str(blend),
        "armature": _object_facts(armature),
        "meshes": [_object_facts(m) for m in meshes],
        "bone_count": len(bones),
        "essential_bones": essential,
        "mesh_bounds": bounds,
        "heights": {
            "hips_world_z": hips[2] if hips else None,
            "head_world_z": head[2] if head else None,
            "lowest_foot_bone_z": round(min(feet), 6) if feet else None,
            "lowest_mesh_z": bounds["lowest_z"],
            "mesh_top_z": bounds["max"][2],
        },
    }


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    common.guard_output(out_dir / "q9_transforms.json")

    from blender_scripts.authoring.lb_quest.q6_good import GOOD_OBJECT

    builds = {
        "pc": (common.FACE_BLEND, common.MESH_ORDER),
        "medium": (out_dir / "q3_textures.blend",
                   (common.BODY_OBJECT, common.MOUTH_OBJECT)),
        "good": (out_dir / "q6_good.blend", (GOOD_OBJECT,)),
    }

    surveys = {}
    for tag, (blend, names) in builds.items():
        if not Path(blend).is_file():
            surveys[tag] = {"missing": str(blend)}
            continue
        surveys[tag] = survey(Path(blend), names)

    # --- the differential -------------------------------------------
    diffs = {}
    base = surveys.get("pc") or {}
    for tag in ("medium", "good"):
        other = surveys.get(tag) or {}
        if "heights" not in base or "heights" not in other:
            continue
        rows = {}
        for key in base["heights"]:
            a, b = base["heights"][key], other["heights"][key]
            rows[key] = {
                "pc": a, tag: b,
                "delta": (round(b - a, 6)
                          if a is not None and b is not None else None),
            }
        bone_rows = {}
        for name, facts in base.get("essential_bones", {}).items():
            got = other.get("essential_bones", {}).get(name)
            if not got:
                bone_rows[name] = {"missing_in": tag}
                continue
            delta = [round(got["head_local"][i] - facts["head_local"][i], 6)
                     for i in range(3)]
            bone_rows[name] = {
                "head_local_delta": delta,
                "identical": all(abs(v) < 1e-5 for v in delta),
                "parent_same": got["parent"] == facts["parent"],
            }
        diffs[tag] = {"heights": rows, "essential_bones": bone_rows}

    payload = {
        "stage": "q9_transforms",
        "frame": "BLENDER world space, Z up, metres",
        "surveys": surveys,
        "differences_vs_pc": diffs,
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "q9_transforms.json", payload)

    summary = {}
    for tag, s in surveys.items():
        if "heights" in s:
            summary[tag] = {
                "lowest_mesh_z": s["heights"]["lowest_mesh_z"],
                "hips_z": s["heights"]["hips_world_z"],
                "head_z": s["heights"]["head_world_z"],
                "armature_loc": s["armature"]["location"],
            }
    common.announce({"stage": "q9_transforms", "ok": True,
                     "summary": summary})


if __name__ == "__main__":
    main()
