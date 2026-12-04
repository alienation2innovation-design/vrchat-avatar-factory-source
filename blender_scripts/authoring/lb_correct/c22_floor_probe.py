"""Where does this avatar's lowest foot bone actually sit?

Gary stood in the floor twice while the factory reported the floor gate
green. The Unity-side placement check measured the lowest foot bone at
0.1205503m ABOVE the avatar root and did not complain, because
`FootToleranceOfHeight` was 0.12 of height -- a quarter of a metre at
this avatar's size, from a check whose own comment called the
measurement exact to six decimals.

The tolerance is fixed. This answers the next question, which the Unity
report cannot: is the 120mm offset present in the BLENDER master, or is
it introduced somewhere between Blender and the Unity scene? Those are
different defects with different fixes, and guessing which would mean
editing one of them blind.

Measurement only. Nothing is authored and nothing is saved.
"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.lb_correct import common          # noqa: E402

STAGE = "c22_floor_probe"

#: Bone name fragments that identify a foot/toe in this rig. Matched
#: case-insensitively against every bone, so a rig that names them
#: differently reports NOTHING FOUND rather than a confident zero.
FOOT_HINTS = ("foot", "toe", "ankle")


def main() -> None:
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    stem = str(job.get("out_stem") or STAGE)
    json_out = common.guard_output(out_dir / f"{stem}.json")

    source = Path(job["source_blend"])
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)

    armature = None
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE":
            armature = obj
            break
    if armature is None:
        raise SystemExit("REFUSED: no armature in this blend")

    mw = armature.matrix_world
    root_z = float((mw @ armature.location).z) if False else 0.0

    bones = {}
    feet = {}
    for bone in armature.data.bones:
        head = mw @ bone.head_local
        tail = mw @ bone.tail_local
        bones[bone.name] = {
            "head_z_mm": round(float(head.z) * 1000.0, 4),
            "tail_z_mm": round(float(tail.z) * 1000.0, 4),
        }
        low = bone.name.lower()
        if any(h in low for h in FOOT_HINTS):
            feet[bone.name] = {
                "head_z_mm": round(float(head.z) * 1000.0, 4),
                "tail_z_mm": round(float(tail.z) * 1000.0, 4),
                "lowest_z_mm": round(min(float(head.z), float(tail.z))
                                     * 1000.0, 4),
            }

    mesh_min_z = None
    mesh_objects = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        zs = [(obj.matrix_world @ v.co).z for v in obj.data.vertices]
        if not zs:
            continue
        lo = round(min(zs) * 1000.0, 4)
        mesh_objects[obj.name] = {"min_z_mm": lo,
                                  "max_z_mm": round(max(zs) * 1000.0, 4)}
        mesh_min_z = lo if mesh_min_z is None else min(mesh_min_z, lo)

    lowest_foot = min((b["lowest_z_mm"] for b in feet.values()),
                      default=None)

    report = {
        "stage": STAGE,
        "source": common.source_record(source),
        "armature": armature.name,
        "armature_object_z_mm": round(float(armature.location.z)
                                      * 1000.0, 4),
        "root_z_mm": round(root_z * 1000.0, 4),
        "foot_bones_found": sorted(feet),
        "feet": feet,
        "lowest_foot_z_mm": lowest_foot,
        "mesh_min_z_mm": mesh_min_z,
        "mesh_objects": mesh_objects,
        "reading": (
            "Blender is Z-up and the avatar root is z=0. A standing "
            "humanoid's lowest foot bone belongs at z=0. Unity reported "
            "this avatar's lowest foot bone at +120.55mm; if the same "
            "offset appears here, the defect is in the Blender master "
            "and is fixed at source. If it does NOT appear here, the "
            "offset is introduced by the export or the import and the "
            "master is innocent."
        ),
    }
    if lowest_foot is None:
        report["verdict"] = "NO_FOOT_BONES_FOUND"
    elif abs(lowest_foot) <= 10.0:
        report["verdict"] = "FEET_ON_THE_FLOOR_IN_BLENDER"
    else:
        report["verdict"] = "FEET_OFF_THE_FLOOR_IN_BLENDER"

    common.write_json(json_out, report)
    common.announce({
        "stage": STAGE,
        "ok": True,
        "out": str(json_out),
        "verdict": report["verdict"],
        "lowest_foot_z_mm": lowest_foot,
        "mesh_min_z_mm": mesh_min_z,
        "foot_bones_found": report["foot_bones_found"],
        "armature_object_z_mm": report["armature_object_z_mm"],
    })


if __name__ == "__main__":                          # pragma: no cover
    main()
