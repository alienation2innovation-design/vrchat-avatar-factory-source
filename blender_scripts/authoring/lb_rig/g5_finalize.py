"""G5 -- the delivered rig: a stored T-pose, and a proof of no drift.

The rest pose stays the modelled A-pose, because moving the mesh would
be a destructive change to a frozen approved asset. A TPose ACTION is
stored on the armature instead: it rotates bones only, so a rigger or
Unity's avatar configuration can reach T-pose without a vertex moving.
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
import numpy as np  # noqa: E402

from blender_scripts.authoring.lb_rig import common, rigboards  # noqa: E402

DELIVERABLE = "lord-beeruz-0.3.0-pc-rig.blend"


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()

    common.open_stage(out_dir / "stages" / "g2_weights.blend")
    rig = bpy.data.objects[common.ARMATURE_OBJECT]
    meshes = [bpy.data.objects[n] for n in common.MESH_ORDER
              if n in bpy.data.objects]
    report = {"stage": "g5_finalize"}

    for bone in rig.pose.bones:
        bone.rotation_mode = "XYZ"
        bone.rotation_euler = (0.0, 0.0, 0.0)
        bone.location = (0.0, 0.0, 0.0)
        bone.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    # --- the stored T-pose ------------------------------------------------
    action = bpy.data.actions.new("LB_TPose")
    rig.animation_data_create()
    rig.animation_data.action = action
    tpose = dict(dict(rigboards.POSES)["tpose"])
    applied = {}
    for name, (axis, degrees) in tpose.items():
        bone = rig.pose.bones.get(name)
        if bone is None:
            continue
        euler = list(bone.rotation_euler)
        euler["XYZ".index(axis)] = math.radians(degrees)
        bone.rotation_euler = euler
        bone.keyframe_insert("rotation_euler", frame=1)
        applied[name] = [axis, degrees]
    bpy.context.view_layer.update()

    tpose_bounds = common.world_bounds(meshes)

    for bone in rig.pose.bones:
        bone.rotation_euler = (0.0, 0.0, 0.0)
    rig.animation_data.action = None
    bpy.context.view_layer.update()

    report["tpose_action"] = {
        "name": action.name,
        "applied": applied,
        "bounds_when_applied": tpose_bounds,
        "why_an_action": "the rest pose stays the modelled A-pose; the "
                         "frozen mesh is never moved, and Unity enforces "
                         "its own T-pose at avatar-mapping time",
    }

    # --- proof that the rig changes nothing at rest ------------------------
    depsgraph = bpy.context.evaluated_depsgraph_get()
    drift = {}
    for obj in meshes:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        count = len(mesh.vertices)
        flat = np.empty(count * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", flat)
        posed = flat.reshape(count, 3)
        evaluated.to_mesh_clear()
        base = np.empty(count * 3, dtype=np.float64)
        obj.data.vertices.foreach_get("co", base)
        delta = np.linalg.norm(posed - base.reshape(count, 3), axis=1)
        drift[obj.name] = round(float(delta.max() * 1000), 9)
    report["rest_drift_mm"] = drift
    report["rest_is_identity"] = all(v < 1e-3 for v in drift.values())

    report["objects"] = {
        obj.name: {
            "triangles": common.triangle_count(obj),
            "vertices": len(obj.data.vertices),
            "materials": [m.name for m in obj.data.materials if m],
            "uv_layers": [uv.name for uv in obj.data.uv_layers],
            "vertex_groups": len(obj.vertex_groups),
            "modifiers": [(m.name, m.type) for m in obj.modifiers],
            "parent": obj.parent.name if obj.parent else None,
        } for obj in meshes}
    report["totals"] = {
        "objects": len(meshes) + 1,
        "mesh_objects": len(meshes),
        "armature_bones": len(rig.data.bones),
        "triangles": sum(common.triangle_count(o) for o in meshes),
        "vertices": sum(len(o.data.vertices) for o in meshes),
        "materials": sorted({m.name for o in meshes
                             for m in o.data.materials if m}),
        "shape_keys": sum(len(o.data.shape_keys.key_blocks)
                          if o.data.shape_keys else 0 for o in meshes),
    }

    blend = out_dir / DELIVERABLE
    common.save_as(blend)
    report["blend"] = blend.as_posix()
    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "g5_finalize.json", report)
    common.announce({"stage": "g5_finalize", "ok": True,
                     "blend": blend.as_posix(),
                     "bones": report["totals"]["armature_bones"],
                     "rest_is_identity": report["rest_is_identity"]})


if __name__ == "__main__":
    main()
