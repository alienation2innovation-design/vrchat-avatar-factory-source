"""Did Unity import the arm skeleton it was given? Measured, not assumed.

`factory/qa/armgates.py` gate 6, `arm_unity_bind_matches_blender`, reads
`arms_unity.worst_bone_position_delta_mm`. Until the Unity bridge
recorded bone positions there was nothing to read and the gate said
UNMEASURED, which was the honest answer and was not PASS.

`unity/bridge/RigPose.cs` now records `rig_pose.bone_positions_m` in
the assemble report: each mapped arm-chain bone's position relative to
the avatar root, in metres, in Unity's frame, as imported and before
any probe drives it. This module compares those against the FBX's own
bind translations -- `factory.qa.fbxbind` reads them straight out of
the binary Unity was handed, in centimetres, Y-up, right-handed -- and
writes the per-bone delta the gate consumes.

THE AXIS CONVENTION IS DETECTED, NOT DECLARED. Unity converts a
right-handed FBX to its left-handed frame by negating one axis, and
which one depends on the importer's settings. Rather than encode one
belief, every sign combination of the three axes is tried and the one
with the smallest total residual over the whole chain is reported,
BY NAME, beside the residual it left. A wrong belief would show up as
a residual the size of the arm; the chosen mapping is recorded so a
reader can see it was one of the eight sign flips and not a fit.

NO TRANSLATION IS FITTED. The avatar root and the armature both sit at
the origin in this lineage, so a constant offset between the two frames
would itself be a finding, not noise to subtract.

    python -m factory.qa.armunity --assemble <assemble-report.json>
        --fbx-bind <fbx-bind.json> --out <arm-unity-bind.json>
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

SCHEMA = "af-arm-unity-bind/1"

#: The bones compared. Every bone the bridge records for the arm chain,
#: plus the helper bones when a rig carries them -- absent on a rig
#: without helpers, and absent from neither document when it has them,
#: because a helper Unity did not import would be a missing bone here.
CHAIN = ("LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
         "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
         "LeftElbowSupport", "LeftLowerArmTwist", "LeftLowerArmTwistHalf",
         "RightElbowSupport", "RightLowerArmTwist", "RightLowerArmTwistHalf")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare(assemble: dict, fbx_bind: dict) -> dict:
    """Per-bone Unity-vs-FBX position delta, in millimetres."""
    unity_rows = ((assemble.get("rig_pose") or {}).get("bone_positions_m")
                  or {})
    fbx_bones = fbx_bind.get("bones") or {}
    unity = {}
    fbx = {}
    missing = []
    for name in CHAIN:
        u = unity_rows.get(name)
        f = fbx_bones.get(name)
        if f is not None and not isinstance(u, dict):
            missing.append(name)          # in the FBX, not imported: a finding
        if not isinstance(u, dict) or f is None:
            continue
        tl = ((f.get("bind") or {}).get("transform_link_translation"))
        if not tl:
            continue
        unity[name] = (float(u["x"]), float(u["y"]), float(u["z"]))
        fbx[name] = tuple(float(v) / 100.0 for v in tl)      # cm -> m

    out = {"schema": SCHEMA, "bones_compared": len(unity),
           "in_fbx_but_not_recorded_by_unity": missing,
           "unity_frame": unity_rows.get("frame"), "bones": {}}
    if not unity:
        out["why"] = ("the assemble report records no "
                      "rig_pose.bone_positions_m, or the FBX bind carries "
                      "none of the chain; nothing was compared")
        return out

    best = None
    for signs in itertools.product((1.0, -1.0), repeat=3):
        total = 0.0
        for name, u in unity.items():
            f = fbx[name]
            total += sum((u[i] - signs[i] * f[i]) ** 2 for i in range(3)) ** 0.5
        if best is None or total < best[0]:
            best = (total, signs)
    _, signs = best
    worst = 0.0
    for name, u in unity.items():
        f = tuple(signs[i] * fbx[name][i] for i in range(3))
        delta_mm = 1000.0 * sum((u[i] - f[i]) ** 2 for i in range(3)) ** 0.5
        worst = max(worst, delta_mm)
        out["bones"][name] = {
            "unity_m": [round(v, 6) for v in u],
            "fbx_bind_m_in_unity_axes": [round(v, 6) for v in f],
            "position_delta_mm": round(delta_mm, 6)}
    out["axis_signs_detected"] = {"x": signs[0], "y": signs[1], "z": signs[2]}
    out["worst_bone_position_delta_mm"] = round(worst, 6)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m factory.qa.armunity")
    parser.add_argument("--assemble", required=True)
    parser.add_argument("--fbx-bind", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    result = compare(_read(args.assemble), _read(args.fbx_bind))
    result["inputs"] = {
        "assemble": {"path": args.assemble, "sha256": _sha256(args.assemble)},
        "fbx_bind": {"path": args.fbx_bind, "sha256": _sha256(args.fbx_bind)}}
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(result, indent=1, sort_keys=True) + chr(10))
    for name, row in sorted(result["bones"].items()):
        print("%-16s delta %.6f mm" % (name, row["position_delta_mm"]))
    print("bones", result["bones_compared"], "worst",
          result.get("worst_bone_position_delta_mm"), "signs",
          result.get("axis_signs_detected"), "->", target)
    return 0 if result["bones_compared"] else 1


if __name__ == "__main__":                                # pragma: no cover
    raise SystemExit(main())
