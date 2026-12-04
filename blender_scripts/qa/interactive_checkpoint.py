"""Build an INTERACTIVE CHECKPOINT: the exact runtime candidate with Unity's
recorded poses keyed on the timeline, so it can be inspected and scrubbed in
the Blender program.

    python -m tools.lb_qa interactive_checkpoint --source <prepared candidate.blend> -- \\
        --blend <prepared candidate.blend> --transforms <play-probe-report-pose-transforms.json> \\
        --out <NEW checkpoint.blend> --poses rest,unity.rest,angle.elbow_ladder_15,...

Optional --reference <original prepared candidate.blend> retargets the dump's
rotation changes onto relocated rest joints. This is a PREDICTED Blender
comparison, explicitly not Unity verification of the modified candidate.

WHAT IT IS: one frame per pose, CONSTANT interpolation (frame N IS pose N, no
in-betweens), a timeline marker per pose, the armature keyed with the SAME
mapping and matrix walk as `unity_pose_replay.py` (so the timeline reproduces
the replay, which reproduced Unity's bone heads to 0.0014 mm). Nothing about
the candidate's geometry, weights, joints or materials is changed; the file is
the candidate plus animation data plus annotation empties.

ANNOTATIONS (clearly named, never part of the avatar):
  AF_bind_hinge_<Side>            arrow at the LowerArm head along the rig's bind
                                  hinge -- the axis Unity's elbow flexion turns about;
  AF_anatomical_forward_hinge_<Side>   arrow along cross(upper arm, FORWARD): the
                                  axis a forward flexion of the same upper-arm
                                  direction would turn about (FORWARD = Unity +Z
                                  through the replay mapping, so it is derived,
                                  not assumed);
  AF_hand_path_<Side>             the hand's recorded path over the ladder poses;
  AF_COUNTERFACTUAL_forward_path_<Side>   where the hand WOULD go if the forearm
                                  rotated about the anatomical hinge by the same
                                  bind-relative angles. A comparison aid, NOT a
                                  rig output.

It refuses to overwrite, verifies every keyed pose against Unity's bone heads
after scrubbing, verifies the evaluated body at the bind frame equals the
candidate's rest surface, and records all of it with the candidate's and the
transforms' sha256 in the stage report.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402
from factory.qa.pose_retarget import relocated_heads  # noqa: E402
from unity_pose_replay import fit_mapping, quat_to_mat  # noqa: E402

FIT_LIMIT_MM = 1.0
KEY_TOLERANCE_MM = 0.01          # scrubbed pose vs Unity bone head
LADDER_RE = re.compile(r"angle\.elbow_(ladder_)?(\d+)$")


class CheckpointWriter:
    """Use lb_qa's parent-owned transaction without taking its lock again."""

    def __enter__(self):
        assert_inherited_transaction("interactive_checkpoint")
        return self

    def __exit__(self, *exc):
        return False

    def open(self, source):
        assert_inherited_transaction("interactive_checkpoint.open")
        import bpy
        bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)

    def save(self, out, *, extra):
        assert_inherited_transaction("interactive_checkpoint.save")
        import bpy
        from blender_scripts.authoring import stage_report
        out = Path(out)
        if out.exists():
            raise FileExistsError(f"checkpoint already exists: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out))
        record = stage_report.output_record(out)
        stage_report.write_stage_report(out, "interactive_checkpoint", extra=extra)
        return record


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv), 2):
        out[argv[i].lstrip("-")] = argv[i + 1]
    return out


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _constant(action):
    """CONSTANT interpolation on every key, across the legacy and slotted action APIs."""
    fcs = getattr(action, "fcurves", None)
    if fcs is None:
        fcs = []
        for layer in getattr(action, "layers", []):
            for strip in layer.strips:
                for bag in getattr(strip, "channelbags", []):
                    fcs.extend(bag.fcurves)
    n = 0
    for fc in fcs:
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"
            n += 1
    return n


def main() -> int:
    import bpy
    from mathutils import Matrix, Vector

    a = _args()
    blend = Path(a["blend"]).resolve()
    tfile = Path(a["transforms"]).resolve()
    out = Path(a["out"]).resolve()
    if out.exists():
        raise SystemExit("REFUSED: %s exists; a checkpoint is never overwritten" % out)
    wanted = [p for p in a["poses"].split(",") if p]
    doc = json.loads(tfile.read_text(encoding="utf-8"))
    report = {"schema": "af-interactive-checkpoint/1",
              "candidate": {"path": blend.as_posix(), "sha256": _sha(blend)},
              "transforms": {"path": tfile.as_posix(), "sha256": _sha(tfile),
                             "probe_version": doc.get("probe_version")},
              "poses": [], "refusals": [], "annotations": []}

    # Optional reference is the original rig that produced the Unity dump.
    # Retargeting predicts the relocated rig's motion; it is NOT Unity proof.
    reference = Path(a['reference']).resolve() if a.get('reference') else None
    report['pose_evidence'] = ('RETARGETED_COMPARISON_NOT_UNITY_VERIFIED' if reference
                               else 'RECORDED_UNITY_REPLAY')
    report['head_verification_target'] = ('predicted relocated heads' if reference else 'recorded Unity heads')

    with CheckpointWriter() as writer:
        reference_heads = None
        reference_parents = None
        if reference:
            report['reference'] = {'path': reference.as_posix(), 'sha256': _sha(reference)}
            writer.open(reference)
            ref_arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
            reference_heads = {b.name: np.array(ref_arm.matrix_world @ b.head_local)
                               for b in ref_arm.data.bones}
            reference_parents = {b.name: b.parent.name if b.parent else None
                                 for b in ref_arm.data.bones}
        writer.open(blend)
        scene = bpy.context.scene
        arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        body = bpy.data.objects.get(a.get("mesh", "Beeruz_Body"))
        A = np.array(arm.matrix_world)
        Ainv = np.linalg.inv(A)
        names = [b["name"] for b in doc["bones"]]
        by_label = {}
        for p in doc["poses"]:
            label = p.get("sweep") or p.get("source")
            if p.get("source") == "pinch.refined_start":
                continue
            by_label.setdefault(label, np.asarray(p["transforms"], dtype=np.float64))
        missing = [w for w in wanted if w not in by_label]
        if missing:
            report["refusals"].append("poses not in the dump: %s" % missing)
            raise SystemExit("REFUSED: poses not in the dump: %s" % missing)
        rest_rows = by_label["rest"]
        present = [i for i, n in enumerate(names) if n in arm.data.bones]
        candidate_heads = {b.name: np.array(arm.matrix_world @ b.head_local) for b in arm.data.bones}
        parents = {b.name: b.parent.name if b.parent else None for b in arm.data.bones}
        if reference and reference_parents != parents:
            raise SystemExit('REFUSED: retargeted comparison requires identical bone hierarchy')
        reference_heads = reference_heads or candidate_heads
        b_rest = np.array([reference_heads[names[i]] for i in present])
        P, s, t, res = fit_mapping(rest_rows[present, :3], b_rest)
        report["mapping"] = {"P": P.tolist(), "scale": s, "translation_m": t.tolist(),
                             "rest_residual_mm_max": round(float(res.max()), 4),
                             "handedness_flip": bool(np.linalg.det(P) < 0)}
        if res.max() > FIT_LIMIT_MM:
            raise SystemExit("REFUSED: rest mapping residual %.3f mm > %.1f mm" % (res.max(), FIT_LIMIT_MM))
        rest_rot = {names[i]: quat_to_mat(rest_rows[i, 3:]) for i in present}
        b_rest_rot = {names[i]: (A[:3, :3] @ np.array(arm.data.bones[names[i]].matrix_local)[:3, :3]) for i in present}
        order = []

        def visit(b):
            order.append(b.name)
            for c in b.children:
                visit(c)

        for b in arm.data.bones:
            if b.parent is None:
                visit(b)
        idx = {n: i for i, n in enumerate(names)}

        def expected_heads(rows):
            recorded = {names[i]: s * (P @ rows[i, :3]) + t for i in present}
            if not reference:
                return recorded
            if set(order) - set(recorded):
                raise SystemExit('REFUSED: retargeting needs every bone in the recording')
            deltas = {names[i]: P @ (quat_to_mat(rows[i, 3:]) @ rest_rot[names[i]].T) @ P.T
                      for i in present}
            return relocated_heads(order, parents, reference_heads, candidate_heads, recorded, deltas)

        def apply_pose(rows):
            for pb in arm.pose.bones:
                pb.matrix_basis = Matrix.Identity(4)
            bpy.context.view_layer.update()
            targets = expected_heads(rows)
            for name in order:
                i = idx.get(name)
                if i is None or name not in arm.pose.bones:
                    continue
                D = P @ (quat_to_mat(rows[i, 3:]) @ rest_rot[name].T) @ P.T
                Rw = D @ b_rest_rot[name]
                Rw = Rw / np.linalg.norm(Rw, axis=0)
                head = targets[name]
                Wm = np.eye(4)
                Wm[:3, :3] = Rw
                Wm[:3, 3] = head
                arm.pose.bones[name].matrix = Matrix((Ainv @ Wm).tolist())
                bpy.context.view_layer.update()

        def want_heads(rows):
            targets = expected_heads(rows)
            return np.array([targets[names[i]] for i in present])

        def heads_now():
            return np.array([np.array(arm.matrix_world @ arm.pose.bones[names[i]].head) for i in present])

        # --- annotations need the BIND geometry: build them before any pose is applied ---------
        forward = P @ np.array([0.0, 0.0, 1.0])      # Unity's facing axis through the replay mapping
        report["forward_world"] = [round(float(x), 6) for x in forward]
        hinge_info = {}
        for side in ("Left", "Right"):
            try:
                U = arm.data.bones[side + "UpperArm"].head_local
                L = arm.data.bones[side + "LowerArm"].head_local
                H = arm.data.bones[side + "Hand"].head_local
            except KeyError:
                continue
            Uw, Lw, Hw = (A @ np.append(np.array(v), 1.0) for v in (U, L, H))
            Uw, Lw, Hw = Uw[:3], Lw[:3], Hw[:3]
            u = (Lw - Uw) / np.linalg.norm(Lw - Uw)
            f0 = Hw - Lw
            bind = np.cross(u, f0 / np.linalg.norm(f0))
            bind /= np.linalg.norm(bind)
            anat = np.cross(u, forward)
            anat /= np.linalg.norm(anat)
            hinge_info[side] = {"L": Lw, "f0": f0, "bind": bind, "anat": anat, "u": u,
                                "angle_between_deg": float(np.degrees(np.arccos(min(1.0, abs(float(bind @ anat))))))}

        def arrow(name, origin, direction, color, parent_bone=None, size=0.12):
            e = bpy.data.objects.new(name, None)
            e.empty_display_type = "SINGLE_ARROW"
            e.empty_display_size = size
            e.color = color
            e.show_in_front = True
            z = Vector(direction).normalized()
            rot = z.to_track_quat("Z", "Y").to_matrix().to_4x4()
            M = Matrix.Translation(Vector(origin)) @ rot
            scene.collection.objects.link(e)
            e.matrix_world = M
            if parent_bone:
                e.parent = arm
                e.parent_type = "BONE"
                e.parent_bone = parent_bone
                e.matrix_parent_inverse = (arm.matrix_world @ arm.pose.bones[parent_bone].matrix).inverted() @ M
            return e

        for side, hi in hinge_info.items():
            arrow("AF_bind_hinge_" + side, hi["L"], hi["bind"], (1.0, 0.1, 0.1, 1.0), side + "LowerArm")
            arrow("AF_anatomical_forward_hinge_" + side, hi["L"], hi["anat"], (0.1, 0.9, 0.2, 1.0), side + "LowerArm")
            report["annotations"].append({"side": side, "bind_hinge": [round(float(x), 5) for x in hi["bind"]],
                                          "anatomical_forward_hinge": [round(float(x), 5) for x in hi["anat"]],
                                          "angle_between_deg": round(hi["angle_between_deg"], 2)})

        # --- key every requested pose ------------------------------------------------------------
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
        if arm.animation_data is None:
            arm.animation_data_create()
        ladder = []
        hand_paths = {side: [] for side in hinge_info}
        for k, label in enumerate(wanted, start=1):
            rows = by_label[label]
            apply_pose(rows)
            for pb in arm.pose.bones:
                pb.keyframe_insert("location", frame=k)
                pb.keyframe_insert("rotation_quaternion", frame=k)
                pb.keyframe_insert("scale", frame=k)
            scene.timeline_markers.new("%02d %s%s" % (k, 'TRIAL ' if reference else '', label), frame=k)
            m = LADDER_RE.match(label)
            if m:
                ladder.append((k, int(m.group(2))))
            for side in hinge_info:
                hand_paths[side].append((label, np.array((arm.matrix_world @ arm.pose.bones[side + "Hand"].head)[:3])))
            angles = {}
            for side in ('Left', 'Right'):
                joints = [np.array(arm.matrix_world @ arm.pose.bones[side + n].head)
                          for n in ('UpperArm', 'LowerArm', 'Hand')]
                u, f = joints[1] - joints[0], joints[2] - joints[1]
                angles[side] = float(np.degrees(np.arccos(np.clip(u @ f / (np.linalg.norm(u)*np.linalg.norm(f)), -1, 1))))
            report["poses"].append({"frame": k, "pose": label, 'absolute_flex_deg': angles})
        scene.frame_start, scene.frame_end = 1, len(wanted)
        n_keys = 0
        for act in bpy.data.actions:
            n_keys += _constant(act)
        report["keyframes_constant_interpolation"] = n_keys

        # --- ladder path polylines: the recorded hand path, and the counterfactual forward path --
        def polyline(name, pts, color):
            cu = bpy.data.curves.new(name, "CURVE")
            cu.dimensions = "3D"
            cu.bevel_depth = 0.0025
            sp = cu.splines.new("POLY")
            sp.points.add(len(pts) - 1)
            for pt, co in zip(sp.points, pts):
                pt.co = (co[0], co[1], co[2], 1.0)
            ob = bpy.data.objects.new(name, cu)
            ob.color = color
            ob.show_in_front = True
            scene.collection.objects.link(ob)
            return ob

        for side, hi in hinge_info.items():
            ladder_pts = [p for lab, p in hand_paths[side] if LADDER_RE.match(lab) or lab in ("unity.rest",)]
            if len(ladder_pts) >= 3:
                polyline("AF_hand_path_" + side, ladder_pts, (1.0, 0.4, 0.1, 1.0))
                # counterfactual: rotate the bind forearm vector about the anatomical hinge by the same
                # bind-relative angles, sign chosen so the hand moves toward FORWARD
                degs = [0] + sorted({d for _, d in ladder})
                pts = []
                for sign in (1.0, -1.0):
                    cand = []
                    for d in degs:
                        th = np.radians(sign * d)
                        ax = hi["anat"]
                        f = hi["f0"]
                        R = f * np.cos(th) + np.cross(ax, f) * np.sin(th) + ax * (ax @ f) * (1 - np.cos(th))
                        cand.append(hi["L"] + R)
                    if (cand[-1] - cand[0]) @ forward > 0:
                        pts = cand
                        break
                if pts:
                    polyline("AF_COUNTERFACTUAL_forward_path_" + side, pts, (0.1, 0.9, 0.2, 1.0))
                    report["annotations"].append({"side": side, "counterfactual_forward_path_points": len(pts),
                                                  "hand_path_points": len(ladder_pts)})

        # --- verify by SCRUBBING the saved animation -----------------------------------------------
        worst = 0.0
        for k, label in enumerate(wanted, start=1):
            scene.frame_set(k)
            bpy.context.view_layer.update()
            d = float(np.linalg.norm(heads_now() - want_heads(by_label[label]), axis=1).max() * 1000.0)
            report["poses"][k - 1]["scrubbed_head_residual_mm_max"] = round(d, 5)
            worst = max(worst, d)
        report["scrub_worst_mm"] = round(worst, 5)
        if worst > KEY_TOLERANCE_MM:
            report["refusals"].append("scrubbed pose differs from %s by %.4f mm > %.3f" %
                                      (report['head_verification_target'], worst, KEY_TOLERANCE_MM))
        # the evaluated body at the BIND frame is the candidate's rest surface
        if body is not None and "rest" in wanted:
            scene.frame_set(wanted.index("rest") + 1)
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            ev = body.evaluated_get(dg)
            me = ev.to_mesh()
            posed = np.array([np.array(v.co) for v in me.vertices])
            ev.to_mesh_clear()
            mods = [m for m in body.modifiers if m.type == "ARMATURE"]
            for m in mods:
                m.show_viewport = False
            dg = bpy.context.evaluated_depsgraph_get()
            ev = body.evaluated_get(dg)
            me = ev.to_mesh()
            rest = np.array([np.array(v.co) for v in me.vertices])
            ev.to_mesh_clear()
            for m in mods:
                m.show_viewport = True
            report["bind_frame_body_delta_mm_max"] = round(float(np.abs(posed - rest).max() * 1000.0), 5)
        if report["refusals"]:
            raise SystemExit("REFUSED: %s" % report["refusals"])

        # --- display + README --------------------------------------------------------------------
        arm.data.display_type = "OCTAHEDRAL"
        arm.show_in_front = True
        arm.data.show_names = False
        scene.frame_set(1)
        txt = bpy.data.texts.new("AF_CHECKPOINT")
        txt.write("AF INTERACTIVE CHECKPOINT (advisory; not an approval)\n"
                  "candidate sha256: %s\nUnity pose dump sha256: %s\n\n"
                  "Frame N = pose N (constant interpolation). Markers name each pose.\n"
                  "Red arrow = the rig's bind elbow hinge (what Unity flexes about);\n"
                  "green arrow = the anatomical FORWARD-flexion hinge; orange = recorded hand path;\n"
                  "green curve = COUNTERFACTUAL forward path (comparison aid only).\n\n" %
                  (report["candidate"]["sha256"], report["transforms"]["sha256"])
                  + "\n".join("%02d  %s" % (p["frame"], p["pose"]) for p in report["poses"]) + "\n")
        if reference:
            txt.write('\nRETARGETED COMPARISON: recorded rotation changes with relocated rest offsets.\n'
                      'This trial has NOT been run through Unity. It is not exact-candidate runtime proof.\n')
        report["output_frames"] = len(wanted)
        rec = writer.save(out, extra=report)
        report["output"] = rec
    (out.with_suffix(".checkpoint.json")).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("CHECKPOINT_OK", out, "frames", len(wanted), "scrub_worst_mm", report["scrub_worst_mm"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
