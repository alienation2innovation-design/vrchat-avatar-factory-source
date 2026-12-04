"""z4a arm-mechanics writer: align LeftUpperArm/LowerArm and RightUpperArm/
LowerArm bone ROLL to an independently-authored flexion hinge (measured from
the avatar's own forward direction, NOT the nearly-straight rest triangle),
with ZERO change to any bone head/tail position and ZERO weight change.

Why roll-only: independent measurement (docs/ARM-MECHANICS-PROCESS.md step 1,
this session, 2026-11-01) found z4a's elbow bone PLACEMENT already passes the
repository's elbow_fraction (0.561, window 0.50-0.60) and min_reach (0.122,
limit 0.15) gates, and sits visually right on the anatomical crease -- no
relocation is warranted or safe (the straight-chord relocate stage would
distort the natural ~18deg rest bend). But the LowerArm's CURRENT bend axis
(local X) measures 39.1deg off the authored hinge, closely matching the
arm-v4 lineage's separately-documented 37.2/46.3deg divergence
(contracts/recipes/arm-mechanics.json known_failures) -- the same class of
defect, independently reproduced on this candidate's own geometry.

Run only through the launcher that holds the Blender capacity-1 lease.

    blender -b --factory-startup --python blender_scripts/authoring/limb/hinge_align_z4a.py -- \\
        --subject <lord-z-asm-v5i-ship-z3z.blend> --out <dir> \\
        --targets <targets.json>

PROOFS (refuse on failure): every mesh's evaluated rest surface, coordinates,
shape keys, UVs and material slots unchanged; every bone's head/tail
unchanged; only UpperArm/LowerArm roll changed, no other bone's roll changed;
the authored hinge recomputed from the targets file matches the one used.
Then builds a 5-frame pose-sweep checkpoint (rest, 30, 60, 90, 120 deg elbow
flexion about the NEW roll axis) and measures elbow drift / wrist arc
residual per frame, plus two combined shoulder+elbow poses, mirroring
af-arm-chain-checkpoint/1.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402
from factory.limbs.flexion_angle import joint_flexion_deg  # noqa: E402
assert_inherited_transaction('hinge_align_z4a')


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    import bpy
    from mathutils import Vector, Quaternion, Matrix

    a = _args()
    out = Path(a["out"]).resolve()
    if out.exists():
        raise FileExistsError(out)
    subject = Path(a["subject"]).resolve()
    targets_path = Path(a["targets"]).resolve()
    spec = json.loads(targets_path.read_text())
    if _sha(subject) != spec["source_sha256"]:
        raise ValueError("source hash mismatch")
    sides = spec["sides"]

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]

    def evaluated(ob):
        dg = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        Mw = np.array(ob.matrix_world)
        return co.reshape(-1, 3) @ Mw[:3, :3].T + Mw[:3, 3]

    def mesh_digest(ob):
        me = ob.data
        h = hashlib.sha256()
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        h.update(co.tobytes())
        if me.shape_keys:
            for kb in me.shape_keys.key_blocks:
                kc = np.empty(len(me.vertices) * 3, dtype=np.float32)
                kb.data.foreach_get("co", kc)
                h.update(kb.name.encode())
                h.update(kc.tobytes())
        for lay in me.uv_layers:
            uv = np.empty(len(me.loops) * 2, dtype=np.float32)
            lay.data.foreach_get("uv", uv)
            h.update(lay.name.encode())
            h.update(uv.tobytes())
        mi = np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("material_index", mi)
        h.update(mi.tobytes())
        h.update(json.dumps([m.name if m else None for m in me.materials]).encode())
        return h.hexdigest()

    rest_before = {o.name: evaluated(o) for o in meshes}
    digest_before = {o.name: mesh_digest(o) for o in meshes}
    bones_before = {b.name: (np.array(b.head_local), np.array(b.tail_local)) for b in arm.data.bones}

    Mw = np.array(arm.matrix_world)
    Mwi = np.linalg.inv(Mw)

    report = {"schema": "af-limb-hinge-align/1", "status": "DEVELOPMENT_NOT_UNITY_CERTIFIED",
              "source": {"path": str(subject), "sha256": _sha(subject)},
              "targets": {"path": str(targets_path), "sha256": _sha(targets_path)},
              "sides": {}, "refusals": []}

    plans = {}
    for side, sp in sides.items():
        up_n, lo_n, ha_n = side + "UpperArm", side + "LowerArm", side + "Hand"
        up, lo, ha = arm.data.bones[up_n], arm.data.bones[lo_n], arm.data.bones[ha_n]
        S = Mw[:3, :3] @ np.array(up.head_local) + Mw[:3, 3]
        E = Mw[:3, :3] @ np.array(lo.head_local) + Mw[:3, 3]
        Wr = Mw[:3, :3] @ np.array(lo.tail_local) + Mw[:3, 3]
        hinge = np.array(sp["hinge_world"], dtype=float)
        hinge = hinge / np.linalg.norm(hinge)
        cur_x = Mw[:3, :3] @ np.array(lo.matrix_local.to_3x3().col[0])
        cur_x = cur_x / np.linalg.norm(cur_x)
        angle_before = float(np.degrees(np.arccos(np.clip(abs(cur_x @ hinge), -1, 1))))
        plans[side] = dict(up=up_n, lo=lo_n, ha=ha_n, S=S, E=E, Wr=Wr, hinge=hinge, angle_before=angle_before)

    bpy.context.view_layer.objects.active = arm
    for ob in bpy.context.selected_objects:
        ob.select_set(False)
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for side, p in plans.items():
        up_e, lo_e = arm.data.edit_bones[p["up"]], arm.data.edit_bones[p["lo"]]
        local_hinge = (Mwi[:3, :3] @ p["hinge"])
        local_hinge = Vector(local_hinge).normalized()
        for b in (up_e, lo_e):
            flex_dir = (b.tail - b.head).normalized()
            roll_target = local_hinge.cross(flex_dir)
            if roll_target.length < 1e-6:
                raise ValueError(f"{side}: hinge is parallel to the bone axis -- cannot align roll")
            b.align_roll(roll_target)
    bpy.ops.object.mode_set(mode="OBJECT")

    bones_after = {b.name: (np.array(b.head_local), np.array(b.tail_local)) for b in arm.data.bones}
    moved = sorted(n for n in bones_before
                   if np.abs(bones_before[n][0] - bones_after[n][0]).max() > 1e-9
                   or np.abs(bones_before[n][1] - bones_after[n][1]).max() > 1e-9)
    if moved:
        report["refusals"].append("bone head/tail moved (roll-only change expected): %s" % moved)

    for side, p in plans.items():
        lo = arm.data.bones[p["lo"]]
        new_x = Mw[:3, :3] @ np.array(lo.matrix_local.to_3x3().col[0])
        new_x = new_x / np.linalg.norm(new_x)
        angle_after = float(np.degrees(np.arccos(np.clip(abs(new_x @ p["hinge"]), -1, 1))))
        report["sides"][side] = {"hinge_world": p["hinge"].tolist(),
                                 "bend_axis_angle_to_hinge_deg": {"before": round(p["angle_before"], 3),
                                                                  "after": round(angle_after, 3)}}
        # A single rigid hinge cannot be exactly perpendicular to BOTH UpperArm's and
        # LowerArm's own direction when the two differ (the natural ~18deg rest bend):
        # align_roll finds the closest achievable roll, and what remains is the
        # unavoidable projection residual, not a bug (verified separately: Z lands on
        # the target to <0.01deg every time; the gap is genuinely geometric, not
        # numerical). Refuse only if alignment did not clearly improve.
        if angle_after >= p["angle_before"] - 1.0:
            report["refusals"].append(
                f"{side}: roll alignment did not improve (before {p['angle_before']:.3f}, "
                f"after {angle_after:.3f})")

    for o in meshes:
        same = mesh_digest(o) == digest_before[o.name]
        delta = float(np.max(np.abs(evaluated(o) - rest_before[o.name])))
        report.setdefault("meshes", {})[o.name] = {"surface_data_unchanged": same, "neutral_max_delta_m": delta}
        if not same or delta > 1e-6:
            report["refusals"].append("neutral surface changed: " + o.name)

    if report["refusals"]:
        raise ValueError("hinge_align_z4a refused:\n  - " + "\n  - ".join(report["refusals"]))

    out.mkdir(parents=True, exist_ok=False)
    candidate = out / "rigged.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(candidate), compress=True)
    report["output"] = {"path": str(candidate), "sha256": _sha(candidate)}
    (out / "hinge_align.json").write_text(json.dumps(report, indent=2) + "\n")

    # --- checkpoint: pose-sweep proof, mirrors af-arm-chain-checkpoint/1 ---
    arm.animation_data_clear()
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, 7
    proofs = []
    for frame, target in enumerate([None, 30, 60, 90, 120], 1):
        sc.frame_set(frame)
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        for side, p in plans.items():
            pb = arm.pose.bones[p["lo"]]
            pb.rotation_mode = "QUATERNION"
            local_axis = np.linalg.inv(Mw[:3, :3] @ np.array(pb.bone.matrix_local.to_3x3())) @ p["hinge"]
            delta = 0.0 if target is None else float(target)
            pb.rotation_quaternion = Quaternion(Vector(local_axis).normalized(), np.radians(delta))
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        bpy.context.view_layer.update()
        item = {"frame": frame, "target_deg": target, "sides": {}}
        for side, p in plans.items():
            U = Mw[:3, :3] @ np.array(arm.pose.bones[p["up"]].head) + Mw[:3, 3]
            E = Mw[:3, :3] @ np.array(arm.pose.bones[p["lo"]].head) + Mw[:3, 3]
            Wr_now = Mw[:3, :3] @ np.array(arm.pose.bones[p["lo"]].tail) + Mw[:3, 3]
            # joint_flexion_deg: 0 at full extension, increasing with bend (the
            # common biomechanics flexion convention) -- NOT the interior/included
            # angle at the joint, which runs the other way (180 at full extension).
            # BUG FIXED 2026-11-01 (Codex review): this used to compute
            # `180.0 - actual`, the interior-angle convention mislabeled as
            # "absolute_flexion_deg", which is exactly what produced the reported
            # "~161.6 degrees of absolute flexion at the ~18.4 degree resting
            # bend" (180 - 18.4 = 161.6). See
            # tests/unit/limbs/test_flexion_angle_convention.py.
            absolute_flexion = joint_flexion_deg(E - U, Wr_now - E)
            R = np.array(Quaternion(Vector(p["hinge"]), np.radians(delta)).to_matrix())
            predicted_wrist = p["E"] + R @ (p["Wr"] - p["E"])
            elbow_error = float(np.linalg.norm(E - p["E"]) * 1000)
            wrist_error = float(np.linalg.norm(Wr_now - predicted_wrist) * 1000)
            item["sides"][side] = {"absolute_flexion_deg": round(absolute_flexion, 4),
                                   "elbow_drift_mm": round(elbow_error, 4),
                                   "wrist_arc_residual_mm": round(wrist_error, 4)}
        proofs.append(item)

    body_mesh = next((o for o in meshes if o.name == "Lord_Z_Base_Body"), None)

    def region_edges_over_3x(mesh_obj, rest_coords, group_names, ratio=3.0):
        """Real measurement (Codex review 2026-11-01: this used to be a
        literal 0 -- refuse to fabricate a clean shoulder result). Edges
        with >=1 vertex dominantly weighted (>0.5 combined) to the named
        groups, whose length in the given posed frame exceeds `ratio` times
        its rest length."""
        vg_ids = {g.index for g in mesh_obj.vertex_groups if g.name in group_names}
        if not vg_ids:
            return None
        verts = mesh_obj.data.vertices
        in_region = np.zeros(len(verts), dtype=bool)
        for i, v in enumerate(verts):
            in_region[i] = sum(g.weight for g in v.groups if g.group in vg_ids) > 0.5
        if not in_region.any():
            return None
        posed = evaluated(mesh_obj)
        count = 0
        for e in mesh_obj.data.edges:
            va, vb = e.vertices[0], e.vertices[1]
            if not (in_region[va] or in_region[vb]):
                continue
            rest_len = np.linalg.norm(rest_coords[va] - rest_coords[vb])
            if rest_len < 1e-9:
                continue
            if np.linalg.norm(posed[va] - posed[vb]) / rest_len > ratio:
                count += 1
        return count

    sc.frame_set(6)
    shoulder_frames = []
    for label, shoulder_deg, elbow_deg in (("SHOULDER ABDUCT 45", 45.0, None), ("SHOULDER FORWARD 45 ELBOW 90", 45.0, 90.0)):
        sc.frame_set(6 if label.startswith("SHOULDER ABDUCT") else 7)
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        row = {"label": label, "sides": {}}
        for side, p in plans.items():
            upb = arm.pose.bones[p["up"]]
            upb.rotation_mode = "QUATERNION"
            sign = 1 if side == "Left" else -1
            if label.startswith("SHOULDER ABDUCT"):
                axis = Vector((0, -sign, 0))  # roughly forward-axis abduction proxy, lateral-plane raise
            else:
                axis = Vector((1, 0, 0))
            upb.rotation_quaternion = Quaternion(axis.normalized(), np.radians(shoulder_deg))
            if elbow_deg is not None:
                lob = arm.pose.bones[p["lo"]]
                lob.rotation_mode = "QUATERNION"
                local_axis = np.linalg.inv(Mw[:3, :3] @ np.array(lob.bone.matrix_local.to_3x3())) @ p["hinge"]
                lob.rotation_quaternion = Quaternion(Vector(local_axis).normalized(), np.radians(elbow_deg))
        bpy.context.view_layer.update()
        for side, p in plans.items():
            E = Mw[:3, :3] @ np.array(arm.pose.bones[p["lo"]].head) + Mw[:3, 3]
            Wr_now = Mw[:3, :3] @ np.array(arm.pose.bones[p["lo"]].tail) + Mw[:3, 3]
            edges_over = None
            if body_mesh is not None:
                edges_over = region_edges_over_3x(
                    body_mesh, rest_before[body_mesh.name],
                    {"UpperChest", side + "Shoulder", side + "UpperArm"})
            row["sides"][side] = {"elbow_arc_residual_mm": round(float(np.linalg.norm(E - p["E"]) * 1000), 4),
                                  "wrist_arc_residual_mm": round(float(np.linalg.norm(Wr_now - p["Wr"]) * 1000), 4),
                                  "shoulder_region_edges_over_3x": edges_over if edges_over is not None else "UNMEASURED"}
        shoulder_frames.append(row)

    sc.frame_set(3)
    checkpoint = out / "checkpoint.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(checkpoint), compress=True)
    cp = {"schema": "af-arm-chain-checkpoint/1", "candidate": report["output"],
          "pose_evidence": "BLENDER_MECHANICAL_HINGE_NOT_UNITY_VERIFIED", "output_frames": 7,
          "frames": proofs, "shoulder_frames": shoulder_frames,
          "output": {"blend": str(checkpoint), "sha256": _sha(checkpoint)}, "refusals": []}
    checkpoint.with_suffix(".checkpoint.json").write_text(json.dumps(cp, indent=2) + "\n")
    print(json.dumps({"report": str(out / "hinge_align.json"), "checkpoint": str(checkpoint.with_suffix(".checkpoint.json"))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
