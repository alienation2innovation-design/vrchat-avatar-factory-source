"""THE SHOULDER JOINTS, placed from the source instead of from a percentile.

`lb_rig/g0_measure.py` put every arm joint at a percentile of an |X|
span and recorded nothing. `lord_z_arm_joint_correction` placed the
elbows from the source; this stage does the same for the other two
governed joints of each arm, from `source_shoulder_probe.py`'s
measurements of the Meshy master:

  * `{Side}UpperArm` head -> the centre of the sphere the source deltoid
    cap drapes over (radius 70 mm, RMS residual 9 mm on both sides).
    The worn rig's head sits 59 mm from it, at the BOTTOM of that sphere
    -- 0.82 of the arm-root section radius from the arm's centre --
    which is why raising the arm collapsed the deltoid by 27%: the
    skin pivoted about a point near its own surface.
  * `{Side}Shoulder` head -> the source's suprasternal notch, the visible
    notch at the top of the sternum where the clavicles meet. The worn
    rig's clavicle roots sit 285 mm below it, at mid-chest, level with
    the Spine bone. The rig's 1.9 mm lateral offset either side of the
    midline is kept; it is below the measurement's resolution.

Each side is read from its own measurement; nothing is mirrored. The
`UpperArm` TAIL (the elbow) does not move: it is the joint the elbow
stage placed and this stage refuses if it drifts. The `LowerArm`,
`Hand` and every digit bone are untouched. No vertex, weight, material
or shape key changes -- the stage digests all of them before and after
and refuses otherwise. Rolls are re-aligned so each moved bone's rest Z
axis stays as close as its new direction allows to what it was.

    python -m tools.lb_qa lord_z_shoulder_joint_correction -- \
        --subject <rigged.blend> --out <dir> \
        --shoulder-landmarks <source-shoulder-landmarks.json> \
        [--keep-upper-arm yes]

WHY `--keep-upper-arm` EXISTS, MEASURED. Moving the UpperArm head to
the humeral centre under the rig's EXISTING shoulder weights -- a heat
blend authored around the old pivot -- took the `horizontal` pose's
worst stretch from 1.12 to 2.44 (Left) and 2.67 (Right) and its worst
collapse from 0.77 to 0.59: the axilla skin, which sat at the old
pivot's height and barely moved, now hangs 57 mm below the pivot and
sweeps against the chest. The joint is right and the weights around it
are not, and re-authoring the deltoid/axilla blend is its own stage.
With `--keep-upper-arm yes` this stage moves only the clavicle roots,
records the humeral-head measurement and the 59 mm disagreement beside
the joint it did NOT move, and reports that joint's provenance as
`source_measured_not_applied` -- which gate 3 counts as generic, as it
should until the joint is actually placed there.

It approves nothing; `arm_deformation_board`'s `horizontal` and
`shoulder_elevation` poses on this output are the measurement.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Vector                             # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction('lord_z_shoulder_joint_correction')

from blender_scripts.authoring import (                  # noqa: E402
    lord_z_arm_joint_correction as joint)

SCHEMA = "af-shoulder-joint-correction/1"
STAGE = "lord_z_shoulder_joint_correction"
NEWLINE = chr(10)
#: the elbow (UpperArm tail) may not drift by more than this
ELBOW_TOLERANCE_MM = 0.001

sha256_of = joint.sha256_of
_args = joint._args
_refuse = joint._refuse


def custody_chain(subject, target_sha, max_hops=24):
    """Walk stage reports from `subject` toward the candidate a landmark
    was measured beside. A hop is admissible when its report proves the
    frame kept: every mesh identical (a bone or weight stage), or every
    OLD vertex unchanged with the new geometry being the registered
    source (the arm rebuild's reclaim, cut and assembly)."""
    def hop_proof(doc):
        u = doc.get("unchanged") or {}
        meshes = u.get("meshes") or {}
        if meshes and all(v == "identical" for v in meshes.values()):
            return "meshes identical"
        if meshes and all(v in ("identical", "rims smoothed") for v in meshes.values())                 and meshes.get("Beeruz_Body") == "identical" and u.get("body_rows_changed") == 0:
            return "body identical; garment rims smoothed"
        if meshes and all(v in ("identical", "rims smoothed", "hem ridges flattened") for v in meshes.values())                 and meshes.get("Beeruz_Body") == "hem ridges flattened" and u.get("body_rows_changed") == 0                 and u.get("hand_vertices_moved") == 0                 and float(u.get("body_hem_vertices_moved_max_mm", 99.0)) <= float(u.get("body_hem_max_allowed_mm", 0.0)) <= 12.0:
            return ("body hem ridges flattened under the garment rims (%d vertices, <= %.3f mm, no hand row); garment rims smoothed"
                    % (int(u.get("body_hem_vertices_moved", 0)), float(u.get("body_hem_vertices_moved_max_mm", 0.0))))
        if meshes and all(v in ("identical", "wrist bands re-textured", "atlas UVs rescaled") for v in meshes.values())                 and meshes.get("Beeruz_Body") == "wrist bands re-textured" and u.get("body_rows_changed") == 0:
            return "body UVs and textures re-baked on %d wrist faces; coordinates identical" % int(u.get("body_faces_retextured", 0))
        if meshes and all(v in ("identical", "uncovered skin lofted", "translated along its forearm axis") for v in meshes.values())                 and u.get("body_rows_changed") == 0 and u.get("hand_vertices_moved") == 0                 and u.get("seam_or_stub_vertices_moved") == 0                 and float(u.get("body_loft_vertices_moved_max_mm", 99.0)) <= 8.0:
            return ("cuffs translated along their forearm axes; %d uncovered body vertices lofted <= %.3f mm, no hand, seam or stub row"
                    % (int(u.get("body_loft_vertices_moved", 0)), float(u.get("body_loft_vertices_moved_max_mm", 0.0))))
        if u.get("old_vertices_moved") == 0 and u.get("old_weight_rows_changed") == 0:
            return "old vertices unchanged; new geometry is the registered source"
        if u.get("survivors_moved") == 0 and u.get("survivor_weight_rows_changed") == 0:
            return "survivors unchanged; faces removed only"
        if u.get("old_vertex_weight_rows_changed") == 0 and u.get("new_vertices_on_seams") == 0                 and u.get("old_vertices_kept"):
            return "old vertices unchanged; region removed only"
        if (u.get("approved_vertices_moved") == 0 and u.get("old_weight_rows_changed") == 0
                and float(u.get("new_vertices_off_surface_mm", 1.0)) <= 1e-3
                and float(u.get("approved_vertices_removed_max_deviation_mm", 0.0)) <= 0.5):
            return ("approved vertices unchanged; new vertices on the approved surface"
                    + ("; %d collinear vertices dissolved within 0.5 mm" % u["approved_vertices_removed"]
                       if u.get("approved_vertices_removed") else ""))
        return None

    hops, current = [], Path(subject)
    for _ in range(max_hops):
        report_path = current.with_suffix(".json")
        if not report_path.is_file():
            return False, hops
        doc = json.loads(report_path.read_text(encoding="utf-8"))
        proof = hop_proof(doc)
        if proof is None:
            return False, hops
        parent_subject = doc.get("subject") or (doc.get("socket") or {}).get("path")
        parent_sha = doc.get("subject_sha256") or (doc.get("socket") or {}).get("sha256")
        hops.append({"stage_report": str(report_path), "stage": doc.get("stage"),
                     "subject_sha256": parent_sha, "proof": proof})
        if parent_sha == target_sha:
            return True, hops
        if not parent_subject or not Path(parent_subject).is_file():
            return False, hops
        current = Path(parent_subject)
    return False, hops


def parent_provenance(subject):
    """Every `joint_provenance` recorded beside the subject, merged.

    A stage's full report and its stage report both live in the subject's
    directory; whichever carries provenance is read, so a joint measured
    two stages up is not silently demoted to generic here.
    """
    merged, unmeasured = {}, set()
    # WALK THE LINEAGE. The arm rebuild put four stages between the joint
    # stages and their successors (reclaim, cut, extract, assembly), none
    # of which moves a bone; provenance recorded two stages up must not
    # be demoted to generic by a hop that carries none. Each stage report
    # names its subject (or its socket); older reports are read first so
    # the nearest record wins.
    chain, current = [], Path(subject)
    for _ in range(12):
        chain.append(current)
        nxt = None
        for path in sorted(current.parent.glob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(doc, dict):
                continue
            cand = doc.get("subject") or (doc.get("socket") or {}).get("path")
            if isinstance(cand, str) and Path(cand).is_file() and Path(cand).resolve() != current.resolve():
                nxt = Path(cand)
        if nxt is None:
            break
        current = nxt
    for stage_dir in reversed([c.parent for c in chain]):
        for path in sorted(stage_dir.glob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(doc, dict) and isinstance(doc.get("joint_provenance"), dict):
                merged.update(doc["joint_provenance"])
                unmeasured.update(doc.get("joint_provenance_inherited_unmeasured") or [])
                # the citation an approved_protected joint rests on travels with it
                if isinstance(doc.get("joint_provenance_citation"), dict):
                    parent_provenance.last_citation = doc["joint_provenance_citation"]
    return merged, unmeasured - set(merged)


parent_provenance.last_citation = None


def parent_citation(subject):
    """The `joint_provenance_citation` nearest to `subject` in its lineage
    (the human-test record an approved_protected Hand rests on), or None."""
    parent_provenance.last_citation = None
    parent_provenance(subject)
    return parent_provenance.last_citation


def main():
    args = _args()
    for required in ("subject", "out", "shoulder_landmarks"):
        if not args.get(required):
            _refuse("--%s is required" % required)
    subject = Path(args["subject"]).resolve()
    out_dir = Path(args["out"]).resolve()
    blend_out = out_dir / "rigged.blend"
    if blend_out.exists():
        _refuse("%s already exists; a stage directory is written once" % blend_out)
    subject_sha = sha256_of(subject)
    keep_upper_arm = str(args.get("keep_upper_arm", "no")).lower() in ("yes", "true", "1")
    lm_path = Path(args["shoulder_landmarks"])
    lm = json.loads(lm_path.read_text(encoding="utf-8"))
    if lm.get("schema") != "af-source-shoulder-landmarks/1":
        _refuse("shoulder landmarks schema is %r" % lm.get("schema"))
    lm_sha = (lm.get("candidate") or {}).get("sha256")
    custody = {"landmark_candidate_sha256": lm_sha, "subject_sha256": subject_sha, "hops": []}
    if lm_sha != subject_sha:
        reached, hops = custody_chain(subject, lm_sha)
        custody["hops"] = hops
        if not reached:
            _refuse("the shoulder landmarks were measured beside candidate %s, not this subject %s, "
                    "and no chain of stage reports keeps the frame between them"
                    % (str(lm_sha)[:12], subject_sha[:12]))

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(args.get("mesh", "Beeruz_Body"))
    arm = bpy.data.objects.get(args.get("armature", "Beeruz_Armature"))
    if body is None or arm is None:
        _refuse("the subject lacks the body mesh or the armature")
    scale_mm = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    if arm.matrix_world != arm.matrix_world.Identity(4):
        _refuse("armature carries a non-identity world transform")

    before = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
              "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}

    report = {"schema": SCHEMA, "stage": STAGE,
              "subject": str(subject), "subject_sha256": subject_sha,
              "armature": arm.name,
              "evidence": {"shoulder_landmarks": {"path": str(lm_path),
                                                  "sha256": sha256_of(lm_path),
                                                  "producer": lm.get("producer"),
                                                  "source": lm.get("source")}},
              "parameters": {"keep_upper_arm": keep_upper_arm},
              "custody": custody,
              "sides": {}, "refusals": []}

    notch = np.array(lm["suprasternal_notch"]["point_candidate_mm"], dtype=np.float64)
    plan = {}
    for side in ("Left", "Right"):
        sh, up, lo = ("%s%s" % (side, k) for k in ("Shoulder", "UpperArm", "LowerArm"))
        for name in (sh, up, lo):
            if name not in arm.data.bones:
                _refuse("bone %s is absent" % name)
        b_up = arm.data.bones[up]
        if not (b_up.parent and b_up.parent.name == sh and b_up.use_connect):
            _refuse("%s UpperArm is not connected to its Shoulder" % side)
        head_target = np.array(lm["sides"][side]["humeral_head"]["centre_candidate_mm"]) / scale_mm
        shoulder_x = float(arm.data.bones[sh].head_local.x)
        notch_target = np.array([shoulder_x, notch[1] / scale_mm, notch[2] / scale_mm])
        plan[side] = {"sh": sh, "up": up, "lo": lo,
                      "head_target": head_target, "notch_target": notch_target}
        report["sides"][side] = {
            "upper_arm_head": {
                "landmark": "humeral_head (sphere fitted to the source deltoid cap)",
                "sphere_radius_mm": lm["sides"][side]["humeral_head"]["radius_mm"],
                "sphere_rms_residual_mm": lm["sides"][side]["humeral_head"]["rms_residual_mm"],
                "cap_points": lm["sides"][side]["humeral_head"]["cap_points"],
                "old_head_mm": [round(v * scale_mm, 4) for v in b_up.head_local],
                "target_mm": [round(v * scale_mm, 4) for v in head_target],
                "move_mm": round(float(np.linalg.norm(head_target - np.array(b_up.head_local))) * scale_mm, 4)},
            "shoulder_head": {
                "landmark": "suprasternal_notch, lateral offset kept",
                "old_head_mm": [round(v * scale_mm, 4) for v in arm.data.bones[sh].head_local],
                "target_mm": [round(v * scale_mm, 4) for v in notch_target],
                "lateral_offset_kept_mm": round(shoulder_x * scale_mm, 4),
                "move_mm": round(float(np.linalg.norm(notch_target - np.array(arm.data.bones[sh].head_local))) * scale_mm, 4)}}

    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        ebs = arm.data.edit_bones
        for side, p in plan.items():
            e_sh, e_up, e_lo = ebs[p["sh"]], ebs[p["up"]], ebs[p["lo"]]
            elbow_before = Vector(e_up.tail)
            lower_before = (Vector(e_lo.head), Vector(e_lo.tail), float(e_lo.roll))
            old_z = {name: Vector(ebs[name].z_axis) for name in (p["sh"], p["up"])}
            if not keep_upper_arm:
                e_up.head = Vector(p["head_target"].tolist())  # connected: Shoulder tail follows
            e_sh.head = Vector(p["notch_target"].tolist())
            if (Vector(e_sh.tail) - Vector(e_up.head)).length > 1e-9:
                _refuse("%s Shoulder tail did not follow the UpperArm head" % side)
            for name in (p["sh"], p["up"]):
                ebs[name].align_roll(old_z[name])
            if (Vector(e_up.tail) - elbow_before).length * scale_mm > ELBOW_TOLERANCE_MM:
                _refuse("%s elbow moved by %.4f mm; this stage may not move it" % (
                    side, (Vector(e_up.tail) - elbow_before).length * scale_mm))
            lower_after = (Vector(e_lo.head), Vector(e_lo.tail), float(e_lo.roll))
            if any((a - b).length > 1e-12 for a, b in zip(lower_before[:2], lower_after[:2])) \
                    or abs(lower_before[2] - lower_after[2]) > 1e-12:
                _refuse("%s LowerArm changed" % side)
            report["sides"][side]["bones"] = {
                name: {"head_mm": [round(v * scale_mm, 4) for v in ebs[name].head],
                       "tail_mm": [round(v * scale_mm, 4) for v in ebs[name].tail],
                       "length_mm": round(ebs[name].length * scale_mm, 4),
                       "roll_deg": round(np.degrees(ebs[name].roll), 4),
                       "z_axis_kept_deg": round(np.degrees(
                           Vector(ebs[name].z_axis).angle(old_z[name])), 4)}
                for name in (p["sh"], p["up"])}
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    for side, p in plan.items():
        b_up, b_lo = arm.data.bones[p["up"]], arm.data.bones[p["lo"]]
        u = np.array(b_lo.head_local) - np.array(b_up.head_local)
        l_ = np.array(b_lo.tail_local) - np.array(b_lo.head_local)
        report["sides"][side]["chain"] = {
            "upper_mm": round(float(np.linalg.norm(u)) * scale_mm, 4),
            "lower_mm": round(float(np.linalg.norm(l_)) * scale_mm, 4),
            "chain_fraction": round(float(np.linalg.norm(u) / (np.linalg.norm(u) + np.linalg.norm(l_))), 5),
            "rest_bend_deg": round(float(np.degrees(np.arccos(np.clip(
                (u @ l_) / (np.linalg.norm(u) * np.linalg.norm(l_)), -1, 1)))), 4)}

    after = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
             "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}
    unchanged = {"materials": before["materials"] == after["materials"], "meshes": {},
                 "bones_changed": [], "bones_unchanged": 0, "bones_float_noise_max": 0.0,
                 "weight_rows_changed": 0}
    for name, d in before["meshes"].items():
        diff = [k for k, v in d.items() if after["meshes"].get(name, {}).get(k) != v]
        unchanged["meshes"][name] = "identical" if not diff else diff
        if diff:
            report["refusals"].append("mesh %s changed in %s" % (name, diff))
    if not unchanged["materials"]:
        report["refusals"].append("materials changed")
    expected = ({p["sh"] for p in plan.values()} if keep_upper_arm
                else {p[k] for p in plan.values() for k in ("sh", "up")})
    for name, d in before["bones"].items():
        delta = float(np.abs(after["bones"][name]["matrix_local"] - d["matrix_local"]).max())
        if delta > joint.BONE_TOLERANCE:
            unchanged["bones_changed"].append(name)
            if name not in expected:
                report["refusals"].append("bone %s changed by %.3e" % (name, delta))
        else:
            unchanged["bones_unchanged"] += 1
            unchanged["bones_float_noise_max"] = max(unchanged["bones_float_noise_max"], delta)
    for vi, row in before["rows"].items():
        if row != after["rows"][vi]:
            unchanged["weight_rows_changed"] += 1
    if unchanged["weight_rows_changed"]:
        report["refusals"].append("%d weight rows changed" % unchanged["weight_rows_changed"])
    report["unchanged"] = unchanged
    provenance, unmeasured = parent_provenance(subject)
    for side, p in plan.items():
        provenance[p["up"]] = ("source_measured_not_applied" if keep_upper_arm
                               else "source_measured")
        provenance[p["sh"]] = "source_measured"
        if keep_upper_arm:
            report["sides"][side]["upper_arm_head"]["applied"] = False
            report["sides"][side]["upper_arm_head"]["why_not"] = (
                "moving it under the existing shoulder weights took the horizontal "
                "pose's worst stretch from 1.12 to 2.44/2.67 and its collapse from "
                "0.77 to 0.59; the deltoid/axilla blend must be authored around the "
                "measured centre first, which is its own stage")
    report["joint_provenance"] = provenance
    report["joint_provenance_inherited_unmeasured"] = sorted(unmeasured - set(provenance))
    report["approves"] = "NOTHING. Two joints per side placed from the source; the shoulder poses of arm_deformation_board are the measurement."

    if report["refusals"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "shoulder_joint_correction.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
            encoding="utf-8", newline="\n")
        _refuse("; ".join(report["refusals"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage=STAGE,
        extra={"schema": SCHEMA, "subject": report["subject"],
               "subject_sha256": subject_sha,
               "sides": {s: {k: v for k, v in r.items() if k != "bones"} for s, r in report["sides"].items()},
               "joint_provenance": provenance,
               "joint_provenance_inherited_unmeasured": report["joint_provenance_inherited_unmeasured"],
               "unchanged": unchanged}))
    (out_dir / "shoulder_joint_correction.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
        encoding="utf-8", newline="\n")
    print(json.dumps({s: {k: v for k, v in r.items() if k != "bones"} for s, r in report["sides"].items()},
                     indent=2, sort_keys=True, default=float))
    print(json.dumps({"unchanged": unchanged, "output": report["output"],
                      "joint_provenance": provenance}, indent=2, sort_keys=True, default=float))
    print("<<<SHOULDER_JOINT_CORRECTION_OK>>>")


if __name__ == "__main__":
    main()
