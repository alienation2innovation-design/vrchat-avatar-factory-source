"""Answer plan item 1b: is the palm normal reachable by the CMC at all?

`docs/r14/ZYVRAX-HUMANLIMIT-AUTHORING.md` section 4 computes authored
HumanLimit values for a thumb decomposition it INFERRED. Its own plan
says the inference must be checked first, because if the palm normal
does not lie in the plane the two CMC muscles span, those values
describe a rotation the rig cannot make and the rest of the plan changes
shape.

WHAT MAKES THIS CHECKABLE AT ALL is that `MotionProbe.ThumbFrameCensus`
emits the palm frame's INPUTS in Unity world metres rather than a palm
frame of its own. This module feeds them to
`factory.motion.hand.palm_frame` -- the one implementation, the same one
the Blender side uses -- so no convention is assumed and no second
mirror is expressible.

The muscle axes come from the MODEL-FREE route: each muscle driven to
0.05 and 0.10, far inside every limit, with the axis taken from the
delta quaternion. Linearity (ratio 2.0) and reversal (dot -1.0) are
asserted here rather than trusted, because an axis measured through an
engaged clamp would be biased and would still look plausible.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.motion.hand import palm_frame  # noqa: E402

#: A muscle axis measured through an engaged clamp is biased and still
#: looks like an axis. These are the two properties that rule that out.
LINEARITY_TOL = 0.02
REVERSAL_TOL = 0.005


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    if n <= 1e-12:
        raise ValueError("cannot normalise a zero vector")
    return [x / n for x in a]


def _angle_deg(a, b):
    c = max(-1.0, min(1.0, _dot(_unit(a), _unit(b))))
    return math.degrees(math.acos(c))


def _acute_deg(a, b):
    """Angle between two LINES, ignoring which way each is pointing.

    A rotation axis and its negation are the same hinge, so a question
    about geometry -- "is this axis in that plane" -- must not depend on
    the sign convention of either input.
    """
    a = _angle_deg(a, b)
    return min(a, 180.0 - a)


def load_palm_frames(census):
    """The palm frame per side, built by the ONE implementation."""
    frames = {}
    for side in census["palm_inputs"]["sides"]:
        if not side["complete"]:
            frames[side["side"]] = {
                "STOP": "palm_inputs incomplete; palm_frame not called"}
            continue
        bones = {}
        for bone in side["bones"]:
            entry = {"head": bone["head"]}
            if bone.get("direction") is not None:
                entry["direction"] = bone["direction"]
            bones[bone["name"]] = entry
        frames[side["side"]] = palm_frame(bones)
    return frames


def muscle_axes(census):
    """The measured axes, keyed by (side, muscle name), with the checks.

    `usable` is False when linearity or reversal failed. A failed axis is
    reported, never silently dropped and never quietly used.
    """
    out = {}
    for row in census["model_free"]["muscles"]:
        bone = row["bone"]
        side = "Left" if bone.startswith("Left") else "Right"
        ratio = row["angle_ratio_10_over_05"]
        reversal = row["negative_dot_positive"]
        linear = abs(ratio - 2.0) <= LINEARITY_TOL
        reversed_ok = abs(reversal + 1.0) <= REVERSAL_TOL
        out[(side, row["muscle_name"])] = {
            "bone": bone,
            "dof": row["dof"],
            "muscle": row["muscle"],
            "axis_world": row["at_plus_005"]["axis_world"],
            "baseline_muscle_value": row["baseline_muscle_value"],
            "angle_at_005_deg": row["at_plus_005"]["angle_deg"],
            "angle_ratio_10_over_05": ratio,
            "negative_dot_positive": reversal,
            "linear": linear,
            "reverses": reversed_ok,
            "usable": linear and reversed_ok,
        }
    return out


def in_palm_frame(axis, frame):
    """(F, S, N) components of a world-space axis."""
    return {"F": _dot(axis, frame["F"]),
            "S": _dot(axis, frame["S"]),
            "N": _dot(axis, frame["N"])}


def analyse(census):
    frames = load_palm_frames(census)
    axes = muscle_axes(census)
    report = {
        "schema": "af-thumb-frame-analysis/1",
        "question": (
            "Does the palm normal lie in the plane the two CMC muscles "
            "span? Section 4 of ZYVRAX-HUMANLIMIT-AUTHORING.md assumes "
            "a decomposition that requires it."),
        "method": (
            "palm frame from factory.motion.hand.palm_frame on Unity "
            "world inputs; muscle axes from the model-free small-drive "
            "delta quaternion, per side independently"),
        "sides": {},
    }

    for side in ("Left", "Right"):
        frame = frames[side]
        if "STOP" in frame:
            report["sides"][side] = {"STOP": frame["STOP"]}
            continue

        spread = axes.get((side, f"{side} Thumb Spread"))
        stretch1 = axes.get((side, f"{side} Thumb 1 Stretched"))
        stretch2 = axes.get((side, f"{side} Thumb 2 Stretched"))
        stretch3 = axes.get((side, f"{side} Thumb 3 Stretched"))
        missing = [n for n, v in (("Thumb Spread", spread),
                                  ("Thumb 1 Stretched", stretch1),
                                  ("Thumb 2 Stretched", stretch2),
                                  ("Thumb 3 Stretched", stretch3))
                   if v is None]
        if missing:
            report["sides"][side] = {
                "STOP": f"muscle axes absent: {missing}"}
            continue

        unusable = [n for n, v in (("Thumb Spread", spread),
                                   ("Thumb 1 Stretched", stretch1),
                                   ("Thumb 2 Stretched", stretch2),
                                   ("Thumb 3 Stretched", stretch3))
                    if not v["usable"]]

        N = frame["N"]
        a_spread = spread["axis_world"]
        a_str1 = stretch1["axis_world"]

        # The CMC 2-plane. Its normal is the cross product of the two
        # muscle axes, so the palm normal lies IN the plane exactly when
        # it is perpendicular to that.
        plane_n = _cross(a_spread, a_str1)
        plane_ok = _norm(plane_n) > 1e-9
        out_of_plane = (90.0 - _acute_deg(N, plane_n)) if plane_ok else None

        entry = {
            "palm_frame": {"F": frame["F"], "S": frame["S"], "N": N,
                           "palm_length_mm": frame["palm_length_mm"]},
            "cmc_axes_usable": not unusable,
            "unusable_axes": unusable,
            "cmc_axis_separation_deg": _acute_deg(a_spread, a_str1),
            "palm_normal_to_spread_deg": _acute_deg(N, a_spread),
            "palm_normal_to_stretch1_deg": _acute_deg(N, a_str1),
            "palm_normal_out_of_cmc_plane_deg": out_of_plane,
            "mcp_to_ip_axis_deg": _acute_deg(stretch2["axis_world"],
                                             stretch3["axis_world"]),
            "axes_in_palm_frame": {
                name: in_palm_frame(v["axis_world"], frame)
                for name, v in (("Thumb Spread", spread),
                                ("Thumb 1 Stretched", stretch1),
                                ("Thumb 2 Stretched", stretch2),
                                ("Thumb 3 Stretched", stretch3))
            },
            "rest_pose_muscle_values": {
                name: v["baseline_muscle_value"]
                for name, v in (("Thumb Spread", spread),
                                ("Thumb 1 Stretched", stretch1),
                                ("Thumb 2 Stretched", stretch2),
                                ("Thumb 3 Stretched", stretch3))
            },
        }
        report["sides"][side] = entry

    report["mirror_check"] = mirror_check(axes)
    report["reachable_set"] = reachable_set(census, frames, axes)
    return report


def reachable_set(census, frames, axes):
    """What the CMC can actually reach, measured over a grid.

    THE POINT OF MEASURING IT. Two large rotations about fixed axes
    compose into a net rotation whose axis generally leaves their span,
    so an axis-in-plane test would have been wrong on its face. It is
    not wrong here -- but only because Unity's 2-DOF joint is a SWING,
    whose axis is constrained to a plane by construction. That is a
    measurement, not a deduction, and it is what licenses the
    in-plane test that follows.

    The consequence is the one that matters to authoring:
    **HumanLimit widens the RANGE inside a fixed plane. It does not
    move the plane.** So a rotation whose axis is out of plane is
    unreachable at every possible authored limit.
    """
    reach = census.get("cmc_reach", {})
    if not reach.get("measured"):
        return {"STOP": reach.get("reason", "cmc_reach absent")}

    out = {"why": reachable_set.__doc__.strip().splitlines()[0]}
    for side_row in reach.get("sides", []):
        side = side_row["side"]
        spread = axes.get((side, f"{side} Thumb Spread"))
        stretch1 = axes.get((side, f"{side} Thumb 1 Stretched"))
        if spread is None or stretch1 is None:
            out[side] = {"STOP": "a CMC axis is missing"}
            continue
        plane_n = _unit(_cross(spread["axis_world"],
                               stretch1["axis_world"]))

        worst = 0.0
        worst_at = None
        biggest = 0.0
        for s in side_row["samples"]:
            if s["angle_deg"] < 1e-6:
                continue
            biggest = max(biggest, s["angle_deg"])
            dev = 90.0 - _acute_deg(s["axis_world"], plane_n)
            if abs(dev) > abs(worst):
                worst = dev
                worst_at = {"spread": s["spread"],
                            "stretch1": s["stretch1"],
                            "rotation_deg": s["angle_deg"]}

        frame = frames[side]
        entry = {
            "samples": len(side_row["samples"]),
            "largest_rotation_sampled_deg": biggest,
            "worst_out_of_plane_deg": worst,
            "worst_out_of_plane_at": worst_at,
            "swing_plane_normal_world": plane_n,
            "verdict": (
                "PLANAR: every sampled net axis lies in the two-axis "
                "plane, so the reachable CMC rotations are exactly the "
                "rotations about axes in that plane"
                if abs(worst) < 0.05 else
                "NOT PLANAR: the reachable set leaves the two-axis "
                "plane, so an in-plane test is not valid here"),
        }
        if "STOP" not in frame:
            entry["palm_normal_out_of_swing_plane_deg"] = (
                90.0 - _acute_deg(frame["N"], plane_n))
            entry["swing_plane_normal_in_palm_frame"] = in_palm_frame(
                plane_n, frame)
        out[side] = entry

    out["authoring_consequence"] = (
        "An authored HumanLimit changes how many degrees a muscle unit "
        "buys. It does not move the swing plane, which comes from the "
        "bone's pre-rotation. A CMC rotation whose axis is out of plane "
        "is therefore unreachable at EVERY authored limit, and widening "
        "cannot be the remedy for it.")
    return out


def mirror_check(axes):
    """The pseudo-vector rule, measured rather than asserted.

    Unity mirrors this rig across x = 0. Under a reflection a TRUE
    vector flips its perpendicular component; a rotation axis is a
    PSEUDO-vector and does the opposite -- it keeps x and flips y and z.

    The campaign has enforced that rule from theory since a
    component-wise mirror inverted one eyelid. This measures it on the
    built avatar.
    """
    rows = {}
    for name in ("Thumb Spread", "Thumb 1 Stretched",
                 "Thumb 2 Stretched", "Thumb 3 Stretched"):
        left = axes.get(("Left", f"Left {name}"))
        right = axes.get(("Right", f"Right {name}"))
        if left is None or right is None:
            rows[name] = {"STOP": "one side absent"}
            continue
        lx, ly, lz = left["axis_world"]
        # What a PSEUDO-vector reflection of the left axis predicts.
        pseudo = [lx, -ly, -lz]
        # What a naive component-wise mirror would predict instead.
        true_vec = [-lx, ly, lz]
        # SIGNED, and that is the whole point. The two predictions are
        # exact negatives of each other, so an acute-angle comparison --
        # which is what this check first used -- returns the same number
        # for both and distinguishes nothing. The sign IS the question.
        rows[name] = {
            "left_axis": left["axis_world"],
            "right_axis": right["axis_world"],
            "pseudo_vector_prediction": pseudo,
            "true_vector_prediction": true_vec,
            "deg_from_pseudo_vector": _angle_deg(pseudo,
                                                 right["axis_world"]),
            "deg_from_true_vector": _angle_deg(true_vec,
                                               right["axis_world"]),
            "note": (
                "the two predictions are antiparallel: one of these is "
                "near 0 and the other near 180. Near 0 on the pseudo "
                "row is the rule this campaign enforces, measured."),
        }
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", help="motion-probe-report.json")
    ap.add_argument("--out", help="write the analysis here")
    args = ap.parse_args(argv)

    doc = json.loads(pathlib.Path(args.report).read_text(encoding="utf-8"))
    census = doc.get("thumb_frame")
    if not census or not census.get("checked"):
        print(json.dumps({"result": "STOP",
                          "why": "no thumb_frame census in the report"},
                         indent=2))
        return 2

    analysis = analyse(census)
    analysis["source_report"] = args.report
    analysis["unity_version"] = doc.get("unity_version")
    analysis["avatar"] = doc.get("avatar")

    text = json.dumps(analysis, indent=2, sort_keys=True)
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
