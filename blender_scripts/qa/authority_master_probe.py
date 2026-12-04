"""What is actually IN the appearance authority. Read-only, no writes.

WHY THIS EXISTS. Gary ruled the original Lord Z 3D master the
appearance authority for the arm reconstruction, superseding the older
concept-sheet-over-master rule for this lineage. Before anything is
measured against it, the file has to be opened and described, because
every earlier arm mistake in this campaign came from measuring one
thing and reporting another: a DELTOID row wired to a CHEST vertex, a
silhouette instrument calibrated to a reference SHEET rather than to
this rig, section-6 numbers taken in HANG pose and compared against a
REST probe.

THE AUTHORITY IS NEVER POSED AND NEVER SAVED. This module opens the
file, reads it, and writes one JSON report somewhere else. It sets no
pose, applies no modifier, adds no armature, and calls no save. The
authority's own words for what it is -- as-authored, unrigged, A-pose
-- are a CLAIM until this reports whether the file carries an armature
at all and what its limbs are actually doing, so both are reported
rather than assumed.

A-POSE AGAINST T-POSE IS NOT_COMPARABLE, and this refuses to paper
over it. A raw silhouette measured on an A-pose master and one measured
on the T-pose production rig differ by the pose before they differ by
anything else, so every measurement here is labelled with the pose it
was taken in and with the frame it was taken in. Nothing is normalised
silently.

It writes one JSON file and touches nothing else.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _world_bounds(obj, matrix):
    n = len(obj.data.vertices)
    flat = np.empty(n * 3, dtype=np.float64)
    obj.data.vertices.foreach_get("co", flat)
    co = flat.reshape(n, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    return co


def main() -> int:
    import bpy

    args = _args()
    subject = Path(args["subject"])
    out_path = Path(args["out"]).resolve()

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)

    report = {
        "schema": "af-authority-inventory/1",
        "subject": subject.as_posix(),
        "blender": bpy.app.version_string,
        "objects": [],
        "armatures": [],
        "materials": [],
        "images": [],
        "collections": [o.name for o in bpy.data.collections],
    }

    for obj in bpy.data.objects:
        row = {"name": obj.name, "type": obj.type,
               "parent": obj.parent.name if obj.parent else None,
               "matrix_world_is_identity": bool(
                   np.allclose(np.array(obj.matrix_world), np.eye(4)))}
        if obj.type == "MESH":
            m = np.array(obj.matrix_world, dtype=np.float64)
            co = _world_bounds(obj, m)
            row.update({
                "vertices": int(len(obj.data.vertices)),
                "polygons": int(len(obj.data.polygons)),
                "uv_layers": [l.name for l in obj.data.uv_layers],
                "shape_keys": (len(obj.data.shape_keys.key_blocks)
                               if obj.data.shape_keys else 0),
                "material_slots": [
                    (s.name, s.material.name if s.material else None)
                    for s in obj.material_slots],
                "vertex_groups": len(obj.vertex_groups),
                "world_min": [round(float(v), 6) for v in co.min(axis=0)],
                "world_max": [round(float(v), 6) for v in co.max(axis=0)],
                "modifiers": [(mo.name, mo.type) for mo in obj.modifiers],
            })
        report["objects"].append(row)

        if obj.type == "ARMATURE":
            bones = []
            for b in obj.data.bones:
                bones.append({
                    "name": b.name,
                    "parent": b.parent.name if b.parent else None,
                    "head": [round(float(c), 6) for c in
                             (obj.matrix_world @ b.head_local)],
                    "tail": [round(float(c), 6) for c in
                             (obj.matrix_world @ b.tail_local)],
                    "length_mm": round(float(b.length) * 1000.0, 4),
                })
            posed = []
            for pb in obj.pose.bones:
                q = pb.rotation_quaternion
                e = pb.rotation_euler
                moved = (abs(q.w - 1.0) > 1e-6 or abs(q.x) > 1e-6
                         or abs(q.y) > 1e-6 or abs(q.z) > 1e-6
                         or any(abs(float(v)) > 1e-6 for v in e)
                         or any(abs(float(v) - 1.0) > 1e-6 for v in pb.scale)
                         or any(abs(float(v)) > 1e-6 for v in pb.location))
                if moved:
                    posed.append(pb.name)
            report["armatures"].append({
                "object": obj.name,
                "bone_count": len(bones),
                "bones": bones,
                # A REST FILE IS NOT THE SAME CLAIM AS AN UNPOSED ONE.
                # `pose_bones_moved` is what the file actually carries;
                # "A-pose" is a statement about the REST geometry, which
                # a zeroed pose does not contradict and does not prove.
                "pose_bones_moved": posed,
                "pose_is_identity": not posed,
            })

    for mat in bpy.data.materials:
        imgs = []
        if mat.use_nodes and mat.node_tree:
            imgs = [n.image.name for n in mat.node_tree.nodes
                    if n.type == "TEX_IMAGE" and n.image]
        report["materials"].append({"name": mat.name, "images": imgs})
    report["images"] = [{"name": i.name, "size": list(i.size),
                         "filepath": i.filepath} for i in bpy.data.images]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8",
                        newline="\n")

    meshes = [o for o in report["objects"] if o["type"] == "MESH"]
    print("[authority] %s" % subject.name)
    print("[authority] objects %d  meshes %d  armatures %d  materials %d"
          % (len(report["objects"]), len(meshes), len(report["armatures"]),
             len(report["materials"])))
    for m in sorted(meshes, key=lambda r: -r["vertices"])[:12]:
        print("[authority]   MESH %-28s %9d verts  %2d mat  %d shapekeys"
              % (m["name"], m["vertices"], len(m["material_slots"]),
                 m["shape_keys"]))
    for a in report["armatures"]:
        print("[authority]   ARMATURE %s  %d bones  pose_identity=%s"
              % (a["object"], a["bone_count"], a["pose_is_identity"]))
    print("[authority] wrote %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
