"""Display author-selected elbow regions on an unchanged exact candidate.

This is a neutral inspection artifact, not a relocated rig or motion proof.
Run through the factory's owned, attested Blender transaction. Input points
must be independently supplied for both sides and bound to the candidate hash.
The depth midpoint is explicitly a geometric estimate, never anatomical truth.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from factory.supervisor.lease import assert_inherited_transaction


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert_inherited_transaction("elbow_landmark_checkpoint")
    import bpy
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from blender_scripts.authoring.limb.elbow_relocate import (
        _bones, _evaluated, _mesh_digest, _weights, _world_points,
    )
    from blender_scripts.authoring import stage_report

    argv = sys.argv[sys.argv.index("--") + 1:]
    args = dict(zip(argv[::2], argv[1::2]))
    source, points_path, out = (Path(args[n]).resolve() for n in ("--source", "--points", "--out"))
    if out.exists() or out.with_suffix(".checkpoint.json").exists():
        raise FileExistsError(out)
    points = json.loads(points_path.read_text(encoding="utf-8"))
    source_sha = sha(source)
    if source_sha != points["source_sha256"]:
        raise ValueError("Landmark selections belong to a different candidate")
    if set(points["sides"]) != {"Left", "Right"}:
        raise ValueError("Independent Left and Right measurements are required")
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    before = {o.name: (_mesh_digest(o), _evaluated(bpy, o), _weights(o)) for o in meshes}
    bones_before = _bones(arm)
    body = bpy.data.objects["Beeruz_Body"]
    tree = BVHTree.FromPolygons(_world_points(body).tolist(), [list(p.vertices) for p in body.data.polygons])
    collection = bpy.data.collections.new("AF_REVIEW_ONLY_NOT_FOR_EXPORT")
    bpy.context.scene.collection.children.link(collection)

    def own(obj, colour):
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        collection.objects.link(obj)
        obj.color = (*colour, 1.0)
        obj.show_in_front = True
        obj.hide_render = True
        obj["review_only"] = True
        return obj

    def dot(name, location, colour, radius):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=radius, location=location)
        ob = own(bpy.context.object, colour)
        ob.name = name
        return ob

    def line(name, vertices, colour, thickness=0.0015):
        curve = bpy.data.curves.new(name, "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = thickness
        curve.bevel_resolution = 1
        spline = curve.splines.new("POLY")
        spline.points.add(len(vertices) - 1)
        for p, v in zip(spline.points, vertices):
            p.co = (*v, 1.0)
        ob = bpy.data.objects.new(name, curve)
        collection.objects.link(ob)
        return own(ob, colour)

    def label(name, text, location, colour, size=0.018):
        curve = bpy.data.curves.new(name, "FONT")
        curve.body = text
        curve.size = size
        curve.align_x = "CENTER"
        ob = bpy.data.objects.new(name, curve)
        ob.location = location
        ob.rotation_euler = (np.pi / 2, 0, 0)
        collection.objects.link(ob)
        return own(ob, colour)

    green, red, amber = (0.1, 0.8, 0.3), (1.0, 0.15, 0.1), (1.0, 0.65, 0.05)
    measured = {}
    for side, p in points["sides"].items():
        x, picked_y, z = p["cursor_world_m"]
        front = tree.ray_cast(Vector((x, -2, z)), Vector((0, 1, 0)), 4)[0]
        back = tree.ray_cast(Vector((x, 2, z)), Vector((0, -1, 0)), 4)[0]
        if front is None or back is None or back.y <= front.y:
            raise ValueError(f"{side}: no closed depth interval at the picked surface region")
        if abs(front.y - picked_y) > 0.005:
            raise ValueError(f"{side}: picked point does not match this candidate surface")
        centre = np.array((x, (front.y + back.y) / 2, z))
        hinge = np.array(arm.matrix_world @ arm.data.bones[side + "LowerArm"].head_local)
        shoulder = np.array(arm.matrix_world @ arm.data.bones[side + "UpperArm"].head_local)
        measured[side] = {
            "proposed_region_centre_world_m": centre.tolist(),
            "front_back_y_m": [front.y, back.y],
            "cursor_front_residual_mm": abs(front.y - picked_y) * 1000,
            "current_hinge_world_m": hinge.tolist(),
            "current_upperarm_origin_world_m": shoulder.tolist(),
            "current_hinge_to_proposed_region_centre_mm": float(np.linalg.norm(hinge - centre) * 1000),
            "status": "PROPOSAL_NOT_ELECTED_ANATOMY",
        }
        dot("AF_CURRENT_ELBOW_" + side, hinge, red, 0.006)
        dot("AF_CURRENT_UPPERARM_ORIGIN_" + side, shoulder, amber, 0.006)
        dot("AF_PROPOSED_REGION_CENTRE_" + side, centre, green, 0.004)
        radius = float(p["review_radius_m"])
        ring = [centre + (radius*np.cos(t), 0, radius*np.sin(t)) for t in np.linspace(0, 2*np.pi, 65)]
        line("AF_REVIEW_REGION_" + side, ring, green)
        line("AF_PIVOT_DISAGREEMENT_" + side, [centre, hinge], red, 0.001)
        sx = 1 if side == "Left" else -1
        label("AF_LABEL_PROPOSED_" + side, "PROPOSED REGION", (sx*.55, -.16, 1.255), green, .014)
        label("AF_LABEL_CURRENT_" + side, "CURRENT PIVOT", (sx*.58, -.16, 1.095), red, .014)
    label("AF_TITLE", "ELBOW LANDMARK REVIEW - RIG UNCHANGED", (0, -.20, 1.60), amber, .022)
    label("AF_LEGEND", "GREEN: proposed region   RED: current elbow   AMBER: current shoulder origin", (0, -.20, .88), amber, .013)
    bpy.context.scene.frame_set(1)
    bpy.context.scene.frame_start = bpy.context.scene.frame_end = 1
    arm.show_in_front = True
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = arm
    bpy.context.view_layer.update()
    proofs = {}
    for ob in meshes:
        digest, evaluated, weights = before[ob.name]
        after_names, after_weights = _weights(ob)
        proofs[ob.name] = {
            "data_unchanged": _mesh_digest(ob) == digest,
            "weights_unchanged": weights[0] == after_names and np.array_equal(weights[1], after_weights),
            "evaluated_max_delta_m": float(np.abs(_evaluated(bpy, ob) - evaluated).max()),
        }
    bones_after = _bones(arm)
    bones_same = bones_before.keys() == bones_after.keys() and all(
        np.array_equal(bones_before[n], bones_after[n]) for n in bones_before)
    if not bones_same or not all(p["data_unchanged"] and p["weights_unchanged"] and p["evaluated_max_delta_m"] <= 1e-9 for p in proofs.values()):
        raise ValueError("Inspection annotations changed candidate data")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.shading.color_type = "OBJECT"
                area.spaces.active.shading.show_xray = False
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    rep = {
        "schema": "af-elbow-landmark-checkpoint/1", "status": "REVIEW_ONLY_RIG_UNCHANGED",
        "candidate": {"path": source.as_posix(), "sha256": source_sha},
        "landmark_proposal": {"path": points_path.as_posix(), "sha256": sha(points_path)},
        "sides": measured, "proofs": proofs, "bones_unchanged": bones_same,
        "output_frames": 1, "pose_evidence": "NEUTRAL_LANDMARK_REVIEW_ONLY",
        "output": {"blend": out.as_posix(), "sha256": sha(out)}, "refusals": [],
    }
    out.with_suffix(".checkpoint.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    stage_report.write_stage_report(out, "elbow_landmark_checkpoint", extra={"review_only": True})
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
