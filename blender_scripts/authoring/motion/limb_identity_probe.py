"""Is this the character we think it is? Report the facts; judge nothing.

Productionised from `rescued/p4_verify.py`, which is the only code that
has ever asserted four digits and no fifth against a LIVE rig.

    blender --background <file.blend> --python limb_identity_probe.py -- \
        --avatar-id lord-beeruz --expect-digits Thumb,Index,Middle,Little \
        --out identity.json

**THIS PROBE REPORTS. IT DOES NOT REFUSE.** The rescued script emitted
`"status": "PASS"` / `"FAIL"` on bilateral symmetry, and a probe that
decides is a probe that has to be re-argued every time the threshold
moves. Refusal belongs to `factory/avatar/identity.py`, which Z1-B is
writing concurrently; this produces the facts that module will judge.
Nothing here is imported from `factory/avatar/` -- that package does not
exist at this lane's base commit, and a probe that cannot run without
its judge is not a probe.

Consistent with that: the exit code NEVER carries a verdict. Non-zero
means the probe crashed.

WHAT IT REPORTS.

  digits      Which digits are present, per side, with the bones that
              back each one; which EXPECTED digits are missing; and
              which UNEXPECTED digit-shaped bones and vertex groups
              exist. `Ring` is not special-cased -- it falls out of
              "expected vs found", so an avatar whose fifth digit is
              called something else is caught by the same code.

  bilateral   The per-pair Left/Right bone-length delta, the worst pair
              and its size. `REFERENCE_BILATERAL_THRESHOLD_MM` is
              carried as INFORMATION, so a reader can see the number the
              rescued script judged against, and is not applied.

  headline    Shoulder-to-wrist, upper/lower arm, hand bone, MCP spread,
              elbow fraction, per-digit total and straightness.

  mesh        Vertex, polygon and shape-key counts, and the names of the
              mesh and armature actually read.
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

from blender_scripts.authoring.motion.limb_shell_probe import (  # noqa: E402
    framed_json, length, sub)

try:                                              # pragma: no cover
    import bpy
except ImportError:                               # pragma: no cover
    bpy = None

JSON_BEGIN = "LIMB_IDENTITY_JSON_BEGIN"
JSON_END = "LIMB_IDENTITY_JSON_END"

DEFAULT_SIDES = ("Left", "Right")
DEFAULT_DIGITS = ("Thumb", "Index", "Middle", "Little")
DEFAULT_JOINTS = ("Proximal", "Intermediate", "Distal")

#: Every digit name a humanoid rig might carry, so "unexpected" can be
#: computed instead of grepping for the one name that bit us. `Ring` is
#: in this list only because it is a digit name, not because it is the
#: villain: the villain is any digit present that the caller did not
#: expect.
KNOWN_DIGIT_NAMES = ("Thumb", "Index", "Middle", "Ring", "Little",
                     "Pinky", "Fourth", "Fifth")

#: What `rescued/p4_verify.py:53` judged bilateral symmetry against.
#: Carried as INFORMATION and deliberately not applied. The measured
#: worst delta on the z-blender-1 candidate was 0.000201 mm.
REFERENCE_BILATERAL_THRESHOLD_MM = 0.01


def digit_census(bone_names, expect_digits=DEFAULT_DIGITS,
                 sides=DEFAULT_SIDES, joints=DEFAULT_JOINTS,
                 known=KNOWN_DIGIT_NAMES):
    """Which digits this rig has, against which it was expected to have.

    `bone_names` is any iterable of bone names. A digit counts as
    present on a side when its FIRST joint bone exists there, which is
    the same rule the rescued script used, and the joints actually
    found are listed so a half-built digit is visible rather than
    rounded up to "present".
    """
    names = set(bone_names)
    first = joints[0]
    per_side = {}
    for side in sides:
        found = {}
        for digit in known:
            if f"{side}{digit}{first}" not in names:
                continue
            found[digit] = [j for j in joints
                            if f"{side}{digit}{j}" in names]
        per_side[side] = found

    present = sorted({d for found in per_side.values() for d in found})
    expected = set(expect_digits)
    return {
        "expected": sorted(expected),
        "present": present,
        "missing": sorted(expected.difference(present)),
        "unexpected": sorted(set(present).difference(expected)),
        "per_side": {side: {d: found[d] for d in sorted(found)}
                     for side, found in per_side.items()},
        # Kept as its own line because every downstream document talks
        # about "no fifth digit" in these words.
        "digit_count_per_side": {side: len(found)
                                 for side, found in per_side.items()},
    }


def unexpected_digit_groups(group_names, expect_digits=DEFAULT_DIGITS,
                            known=KNOWN_DIGIT_NAMES):
    """Vertex groups naming a digit the caller did not expect.

    A rig can lose a bone and keep its skinning weights. The rescued
    script checked `Ring` vertex groups for exactly that reason; this
    generalises it to any unexpected digit name.
    """
    unexpected = [d for d in known if d not in set(expect_digits)]
    return sorted(name for name in group_names
                  if any(d in name for d in unexpected))


def bilateral_deltas(bone_lengths_mm, sides=DEFAULT_SIDES):
    """Left/Right bone-length deltas, in mm. Facts only, no verdict.

    `bone_lengths_mm` is `{bone_name: length_mm}`. Bones with no mate
    on the other side are reported under `unpaired` rather than
    silently dropped -- an unpaired arm bone is exactly the kind of
    asymmetry this is looking for, and the rescued script's `continue`
    made it invisible.
    """
    left, right = sides
    pairs, worst, worst_name = {}, 0.0, None
    for name, value in bone_lengths_mm.items():
        if not name.startswith(left):
            continue
        mate = right + name[len(left):]
        if mate not in bone_lengths_mm:
            continue
        delta = abs(value - bone_lengths_mm[mate])
        pairs[name] = round(delta, 6)
        if delta > worst:
            worst, worst_name = delta, name

    paired = set(pairs) | {right + n[len(left):] for n in pairs}
    unpaired = sorted(n for n in bone_lengths_mm
                      if (n.startswith(left) or n.startswith(right))
                      and n not in paired)
    return {
        "pairs_compared": len(pairs),
        "worst_length_delta_mm": round(worst, 6),
        "worst_bone": worst_name,
        "unpaired_sided_bones": unpaired,
        "pairs": dict(sorted(pairs.items())),
        # INFORMATION. Not applied here; see the module docstring.
        "reference_threshold_mm": REFERENCE_BILATERAL_THRESHOLD_MM,
    }


def headline_side(bone_lengths_mm, points, side, digits=DEFAULT_DIGITS,
                  joints=DEFAULT_JOINTS):
    """The arm/hand numbers every spec document quotes.

    `points` is `{bone_name: (head, tail)}` in metres. A digit whose
    bones are absent is reported as absent instead of raising: this
    probe runs against rigs that are wrong, which is the whole point.
    """
    out = {}
    for digit in digits:
        segs = [f"{side}{digit}{j}" for j in joints]
        present = [b for b in segs if b in bone_lengths_mm and b in points]
        if not present:
            out[digit] = {"present": False}
            continue
        total = sum(bone_lengths_mm[b] for b in present)
        straight = length(sub(points[present[-1]][1],
                              points[present[0]][0])) * 1000
        out[digit] = {"present": True,
                      "joints_found": len(present),
                      "bone_total_mm": round(total, 4),
                      "straight_mm": round(straight, 4),
                      "straightness": (round(straight / total, 5)
                                       if total else None)}

    upper = bone_lengths_mm.get(f"{side}UpperArm")
    lower = bone_lengths_mm.get(f"{side}LowerArm")
    hand = bone_lengths_mm.get(f"{side}Hand")
    row = {
        "upper_arm_mm": round(upper, 4) if upper is not None else None,
        "lower_arm_mm": round(lower, 4) if lower is not None else None,
        "hand_bone_mm": round(hand, 4) if hand is not None else None,
        "digits": out,
    }
    if f"{side}UpperArm" in points and f"{side}Hand" in points:
        row["shoulder_to_wrist_mm"] = round(
            length(sub(points[f"{side}Hand"][0],
                       points[f"{side}UpperArm"][0])) * 1000, 4)
    if f"{side}IndexProximal" in points and f"{side}LittleProximal" in points:
        row["mcp_spread_mm"] = round(
            length(sub(points[f"{side}IndexProximal"][0],
                       points[f"{side}LittleProximal"][0])) * 1000, 4)
    if upper and lower:
        row["elbow_fraction"] = round(upper / (upper + lower), 5)
    middle = out.get("Middle", {})
    if hand and middle.get("bone_total_mm"):
        row["digit_over_palm"] = round(middle["bone_total_mm"] / hand, 4)
    return row


# ---------------------------------------------------------------------
# Blender driver
# ---------------------------------------------------------------------

def measure(mesh, armature, expect_digits=DEFAULT_DIGITS,
            sides=DEFAULT_SIDES):                 # pragma: no cover
    bones = armature.data.bones
    lengths = {b.name: b.length * 1000 for b in bones}
    points = {b.name: (tuple(b.head_local), tuple(b.tail_local))
              for b in bones}
    groups = [g.name for g in mesh.vertex_groups]

    rec = {
        "bone_count": len(bones),
        "digits": digit_census([b.name for b in bones], expect_digits,
                               sides),
        "unexpected_digit_vertex_groups": unexpected_digit_groups(
            groups, expect_digits),
        "bilateral": bilateral_deltas(lengths, sides),
        "sides": {side: headline_side(lengths, points, side,
                                      tuple(expect_digits))
                  for side in sides},
        "mesh": {"vertices": len(mesh.data.vertices),
                 "polygons": len(mesh.data.polygons),
                 "shape_keys": (len(mesh.data.shape_keys.key_blocks)
                                if mesh.data.shape_keys else 0),
                 "vertex_groups": len(groups)},
        "verdict": None,
        "verdict_owner": "factory/avatar/identity.py (Z1-B); this probe "
                         "reports facts and never refuses",
    }
    if all(f"{s}UpperArm" in points for s in sides):
        rec["joint_separation_mm"] = round(
            length(sub(points[f"{sides[0]}UpperArm"][0],
                       points[f"{sides[1]}UpperArm"][0])) * 1000, 4)
    return rec


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--avatar-id", required=True)
    ap.add_argument("--expect-digits", default=",".join(DEFAULT_DIGITS),
                    help="comma-separated; the digits this character is "
                         "supposed to have")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--src", type=Path)
    ap.add_argument("--mesh-object", default=None)
    ap.add_argument("--armature", default=None)
    args = ap.parse_args(_probe_argv(argv))

    if bpy is None:
        raise SystemExit("REFUSED: this driver needs Blender; the "
                         "measurement functions import without it")
    if args.src:
        bpy.ops.wm.open_mainfile(filepath=str(args.src), load_ui=False)

    from blender_scripts.authoring.motion.limb_shell_probe import (
        _resolve_armature, _resolve_mesh)
    mesh, how_mesh = _resolve_mesh(args.mesh_object)
    arm, how_arm = _resolve_armature(args.armature)
    expect = tuple(d.strip() for d in args.expect_digits.split(",")
                   if d.strip())
    rec = measure(mesh, arm, expect)
    rec.update({
        "probe": "limb_identity_probe",
        "avatar_id": args.avatar_id,
        "expect_digits": list(expect),
        "source": bpy.data.filepath or (str(args.src) if args.src else ""),
        "read": {
            "mesh_object": mesh.name, "mesh_resolved_by": how_mesh,
            "mesh_vertices": len(mesh.data.vertices),
            "armature_object": arm.name, "armature_resolved_by": how_arm,
            "bones": len(arm.data.bones)},
    })
    print(framed_json(JSON_BEGIN, JSON_END, rec))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rec, indent=2), encoding="utf-8")


def _probe_argv(argv):                            # pragma: no cover
    if argv is not None:
        return argv
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


if __name__ == "__main__":                        # pragma: no cover
    main()
