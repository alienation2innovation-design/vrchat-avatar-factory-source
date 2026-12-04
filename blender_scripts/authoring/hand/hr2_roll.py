"""Hand repair 2: align digit bone ROLL to the palm, nothing else.

Stage args: --blend <in.blend> --out-blend <new.blend> --report <json>
            --digits Left:Index,Right:Index,...   [--avatar lord-z]

Each listed digit's bones (all joints) get `align_roll(palm normal)`: the
bone's local Z axis is turned about its OWN long axis until it lies along
the hand's palm normal, so the local X axis is the anatomical flexion hinge.
Head and tail positions do not move, so at rest the skin is unchanged (the
skin matrix is pose * rest^-1 = identity), and the report proves it:

  * every bone's head/tail is identical;
  * every bone NOT listed has an identical matrix_local;
  * coordinates, shape keys, UVs, materials, topology, transforms and every
    vertex's weights are identical (hr_weights.fingerprints + weights sha).

The input is opened in memory and never saved; the output is a new file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.hand.hr_probe import load, weights_digest  # noqa: E402
from blender_scripts.authoring.hand.hr_thumb_probe import records  # noqa: E402
from blender_scripts.authoring.hand.hr_weights import fingerprints  # noqa: E402
from factory.motion import hand as hand_mod  # noqa: E402


def bone_table(armature):
    out = {}
    for b in armature.data.bones:
        m = b.matrix_local
        out[b.name] = {
            "head": tuple(round(c, 7) for c in b.head_local),
            "tail": tuple(round(c, 7) for c in b.tail_local),
            "matrix_local": tuple(round(c, 6) for row in m for c in row)}
    return out


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out-blend", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--digits", required=True)
    ap.add_argument("--avatar", default="lord-z")
    a = ap.parse_args(argv)
    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    before_fp, w_before = fingerprints(mesh, armature)
    w_sha_before = weights_digest(mesh)
    table_before = bone_table(armature)
    targets = [tuple(x.split(":")) for x in a.digits.split(",") if x]
    normals = {}
    for side in anatomy.sides:
        fr = hand_mod.palm_frame(records(armature, side))
        normals[side] = Vector(fr["N"]).normalized()
    changed = {}
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    eb = armature.data.edit_bones
    for side, digit in targets:
        for joint in anatomy.joints(digit):
            name = anatomy.bone(side, digit, joint)
            bone = eb[name]
            old = bone.roll
            bone.align_roll(normals[side])
            changed[name] = {"roll_before_deg": round(
                180.0 / 3.141592653589793 * old, 3),
                "roll_after_deg": round(
                    180.0 / 3.141592653589793 * bone.roll, 3)}
    bpy.ops.object.mode_set(mode="OBJECT")
    table_after = bone_table(armature)
    after_fp, w_after = fingerprints(mesh, armature)
    heads_tails_same = all(
        table_before[n]["head"] == table_after[n]["head"]
        and table_before[n]["tail"] == table_after[n]["tail"]
        for n in table_before)
    max_head_tail_shift = 0.0
    for n in table_before:
        for k in ("head", "tail"):
            d = max(abs(x - y) for x, y in zip(table_before[n][k],
                                               table_after[n][k]))
            max_head_tail_shift = max(max_head_tail_shift, d)
    matrix_changed = sorted(
        n for n in table_before
        if table_before[n]["matrix_local"] != table_after[n]["matrix_local"])
    unlisted_changed = sorted(set(matrix_changed) - set(changed))
    Path(a.out_blend).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out_blend), copy=True)
    fp_keys_same = {k: before_fp[k] == after_fp[k] for k in before_fp
                    if k != "bones"}
    report = {
        "input": a.blend, "output": a.out_blend, "digits": a.digits,
        "aligned_to": "palm normal (hand_mod.palm_frame N, armature space)",
        "roll_changes": changed,
        "bones_whose_matrix_local_changed": matrix_changed,
        "unlisted_bones_with_changed_matrix": unlisted_changed,
        "max_head_tail_shift_m": max_head_tail_shift,
        "heads_and_tails_identical": heads_tails_same,
        "identical_fingerprints_except_bones": fp_keys_same,
        "all_identical_except_roll": all(fp_keys_same.values()),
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
        "script": "blender_scripts/authoring/hand/hr2_roll.py",
        "kind": "hand_rig_candidate", "approval": "UNAPPROVED_DIAGNOSTIC_CANDIDATE",
        "purpose": "bone roll alignment to palm normal; freeze proof = fingerprints identical except roll, weights identical",
        "source": {"path": str(a.blend),
                   "sha256": _stage_report.sha256_of(a.blend)}})
    _stage_report.write_stage_report(a.out_blend, stage="hand hr2_roll", extra=_extra)
    print("<<<HR2ROLL>>>" + json.dumps({k: report[k] for k in (
        "roll_changes", "unlisted_bones_with_changed_matrix",
        "max_head_tail_shift_m", "all_identical_except_roll",
        "weights_identical")}) + "<<<END>>>")


if __name__ == "__main__":
    main()
