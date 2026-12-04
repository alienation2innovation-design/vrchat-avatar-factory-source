"""Hand repair 2: re-seat the ThumbProximal HEAD onto the mesh thumb's own
cross-section centre. Nothing else moves.

Stage args: --blend <in.blend> --regions <regions.json>
            --out-blend <new.blend> --report <json> [--sides Left,Right]

The mesh-derived landmark: the centroid of the thumb-region vertices
(independent regions, no weights) in a +-4 mm slab through the current
head, perpendicular to the bone. The head moves by the PERPENDICULAR part of
(centroid - head); its tail (the Intermediate head) does not move, and the
bone's old local Z axis is re-aligned so the roll stays where it was.

Proof, by hash: coordinates, shape keys, UVs, materials, topology,
transforms and every vertex's weights are identical; every bone other than
the listed ThumbProximal bones has an identical matrix_local and identical
head/tail. The input is opened in memory and never saved.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.hand.hr2_roll import bone_table  # noqa: E402
from blender_scripts.authoring.hand.hr_probe import load, weights_digest  # noqa: E402
from blender_scripts.authoring.hand.hr_thumb_probe import records  # noqa: E402
from blender_scripts.authoring.hand.hr_weights import fingerprints  # noqa: E402
from factory.motion import hand as hand_mod  # noqa: E402


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--regions", required=True)
    ap.add_argument("--out-blend", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--sides", default="Left,Right")
    ap.add_argument("--avatar", default="lord-z")
    ap.add_argument("--mode", default="centroid",
                    choices=("centroid", "mirror-right"),
                    help="centroid: head to the mesh thumb section centre "
                         "(each side); mirror-right: LEFT head placed at the "
                         "Right head's palm-frame position, reflected")
    a = ap.parse_args(argv)
    regions = json.load(open(a.regions, encoding="utf-8"))
    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    before_fp, w_before = fingerprints(mesh, armature)
    w_sha_before = weights_digest(mesh)
    table_before = bone_table(armature)
    to_arm = armature.matrix_world.inverted() @ mesh.matrix_world
    plan = {}
    for side in a.sides.split(","):
        bone = armature.data.bones[f"{side}ThumbProximal"]
        head = np.array(bone.head_local)
        tail = np.array(bone.tail_local)
        u = (tail - head) / np.linalg.norm(tail - head)
        verts = [int(v) for v, lab in regions["labels"].items()
                 if lab == f"FINGER:{side}:Thumb"]
        pts = np.array([list(to_arm @ mesh.data.vertices[v].co)
                        for v in verts])
        rel = pts - head
        along = rel @ u
        perp = rel - np.outer(along, u)
        sel = (np.abs(along) <= 0.004) & (np.linalg.norm(perp, axis=1) < 0.04)
        if sel.sum() < 8:
            raise RuntimeError(f"{side}: only {int(sel.sum())} section "
                               "vertices; refusing to guess a landmark")
        centroid = pts[sel].mean(axis=0)
        off = centroid - head
        off_perp = off - (off @ u) * u
        plan[side] = {"section_vertices": int(sel.sum()),
                      "old_head_mm": [round(float(x) * 1000, 3) for x in head],
                      "new_head_mm": [round(float(x) * 1000, 3)
                                      for x in head + off_perp],
                      "shift_mm": round(float(np.linalg.norm(off_perp)) * 1000, 3),
                      "old_z_axis": [float(x) for x in
                                     np.array(bone.matrix_local)[:3, 2]]}
        plan[side]["_new"] = head + off_perp
    if a.mode == "mirror-right":
        assert a.sides == "Left", "mirror-right moves the Left head only"
        fl = hand_mod.palm_frame(records(armature, "Left"))
        fr_ = hand_mod.palm_frame(records(armature, "Right"))
        hr = np.array(armature.data.bones["RightThumbProximal"].head_local)
        wr = np.array(fr_["wrist"])
        rel = hr - wr
        Fr, Sr, Nr = (float(rel @ np.array(fr_[k])) for k in "FSN")
        wl = np.array(fl["wrist"])
        target = (wl + np.array(fl["F"]) * Fr - np.array(fl["S"]) * Sr
                  + np.array(fl["N"]) * Nr)
        old = np.array(armature.data.bones["LeftThumbProximal"].head_local)
        plan["Left"]["mirror_target_mm"] = [round(float(x) * 1000, 3)
                                            for x in target]
        plan["Left"]["new_head_mm"] = plan["Left"]["mirror_target_mm"]
        plan["Left"]["shift_mm"] = round(float(np.linalg.norm(target - old))
                                         * 1000, 3)
        plan["Left"]["_new"] = target
    before_o1 = {}
    for side in a.sides.split(","):
        fr = hand_mod.palm_frame(records(armature, side))
        b = armature.data.bones[f"{side}ThumbProximal"]
        d = np.array(b.tail_local) - np.array(b.head_local)
        d /= np.linalg.norm(d)
        before_o1[side] = float(np.degrees(np.arcsin(np.dot(d, fr["N"]))))
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    eb = armature.data.edit_bones
    for side, rec in plan.items():
        e = eb[f"{side}ThumbProximal"]
        e.head = Vector(rec.pop("_new"))
        e.align_roll(Vector(rec["old_z_axis"]))
    bpy.ops.object.mode_set(mode="OBJECT")
    table_after = bone_table(armature)
    after_fp, w_after = fingerprints(mesh, armature)
    listed = {f"{s}ThumbProximal" for s in plan}
    matrix_changed = sorted(n for n in table_before if
                            table_before[n]["matrix_local"]
                            != table_after[n]["matrix_local"])
    headtail_changed = sorted(n for n in table_before if (
        table_before[n]["head"] != table_after[n]["head"]
        or table_before[n]["tail"] != table_after[n]["tail"]))
    diffs = {}
    for n in matrix_changed:
        diffs[n] = round(max(abs(x - y) for x, y in zip(
            table_before[n]["matrix_local"],
            table_after[n]["matrix_local"])), 6)
    Path(a.out_blend).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out_blend), copy=True)
    fp_same = {k: before_fp[k] == after_fp[k] for k in before_fp
               if k != "bones"}
    after_o1 = {}
    for side in plan:
        fr = hand_mod.palm_frame(records(armature, side))
        b = armature.data.bones[f"{side}ThumbProximal"]
        d = np.array(b.tail_local) - np.array(b.head_local)
        d /= np.linalg.norm(d)
        after_o1[side] = float(np.degrees(np.arcsin(np.dot(d, fr["N"]))))
    report = {
        "input": a.blend, "output": a.out_blend,
        "regions_sha256": regions["content_sha256"],
        "plan": plan, "o1_gate_value_before_deg": before_o1,
        "o1_gate_value_after_deg": after_o1,
        "mode": a.mode,
        "bones_matrix_changed": matrix_changed,
        "matrix_local_max_abs_diff": diffs,
        "bones_head_or_tail_changed": headtail_changed,
        "unlisted_bones_changed": sorted(
            (set(matrix_changed) | set(headtail_changed)) - listed
            - {f"{s}ThumbIntermediate" for s in plan}),
        "identical_fingerprints_except_bones": fp_same,
        "all_identical_except_bones": all(fp_same.values()),
        "weights_sha256_before": w_sha_before,
        "weights_sha256_after": weights_digest(mesh),
        "weights_identical": w_before == w_after,
    }
    with open(a.report, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    from blender_scripts.authoring import stage_report as _stage_report
    _extra = json.loads(json.dumps(report, default=str))
    if not isinstance(_extra.get("output"), dict):
        _extra["output_path"] = _extra.pop("output", None)
    _extra.update({
        "script": "blender_scripts/authoring/hand/hr2_thumbfix.py",
        "kind": "hand_rig_candidate", "approval": "UNAPPROVED_DIAGNOSTIC_CANDIDATE",
        "purpose": "thumb bone repair; freeze proof = fingerprints identical except bones, weights identical",
        "source": {"path": str(a.blend),
                   "sha256": _stage_report.sha256_of(a.blend)}})
    _stage_report.write_stage_report(a.out_blend, stage="hand hr2_thumbfix", extra=_extra)
    print("<<<HR2THUMBFIX>>>" + json.dumps({k: report[k] for k in (
        "o1_gate_value_before_deg", "o1_gate_value_after_deg",
        "bones_head_or_tail_changed", "unlisted_bones_changed",
        "all_identical_except_bones", "weights_identical")}) + "<<<END>>>")
    print("<<<PLAN>>>" + json.dumps({s: {k: v for k, v in r.items()
                                        if k != "old_z_axis"}
                                    for s, r in plan.items()}) + "<<<END>>>")


if __name__ == "__main__":
    main()
