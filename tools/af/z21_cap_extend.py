"""C3 and C4 of the z21 collar-scope ruling: the same tool, one digit over.

C1 measured which residual crossings the thumb is actually in. C3 says
the thumb-caused ones are z21's whatever digit name they wear, and that
the remedy is the SAME graded `cap_out`, extended to the middle and
little chains. C4 scores the result against a target restated by cause.

WHY A GEOMETRIC RULE AND NOT C1's VERTEX LIST. C1 names 29 vertices on
the Left and 67 on the Right. Capping exactly those would be fitting the
weights to the residual that was measured, on one trajectory, and it
would not survive a different pose. `cap_out` is a geometric rule --
below the 0.35 digit cut, graded to full effect at the palm -- and
extending the rule is what "same class C, one digit over" means. How the
rule's reach intersects C1's named vertices is REPORTED rather than
assumed.

WHY THE DIGITS ARE CAPPED SIMULTANEOUSLY. Capping the thumb first and
the middle second would hand freed thumb mass to the middle bone and
then cap that, which is not the same operation and depends on the order.
Every capped digit's mass is computed against the ORIGINAL row, and the
freed mass goes only to bones no capped digit owns.

FALSIFIED AGAINST THE SHAPE IT GENERALISES. `--selftest` requires
`cap_out_digits` restricted to the thumb to reproduce
`z21_collar_override.cap_out` bit for bit on both hands. A generalisation
nobody checked against the thing it generalises is how a scored table
silently stops describing the shape that was scored.

No lease, no Blender, no writer.

Usage:
    python -m tools.af.z21_cap_extend --selftest
    python -m tools.af.z21_cap_extend --sweep
    python -m tools.af.z21_cap_extend --confirm --finger 0.75
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

from factory.motion import lbs
from factory.motion import pinchcontinuity as cont
from factory.motion import pinchfeasibility as pf

from tools.af.z21_collar_override import (
    CUT, PINCH_CEILING_MM, _load, build_subject, cap_out)
from tools.af.z21_thumb_cause import (
    WINNER, collect_outside, partition, _summarise, _serialise)

#: The chains C3 authorises. Index is NOT here: C1 puts every index
#: crossing in the non-thumb set, so reaching into the index chain would
#: be z21 repairing somebody else's defect.
EXTEND = ("Middle", "Little")


def cap_out_digits(weights, subject, side, chains, strengths):
    """`cap_out` over an arbitrary set of chains, applied simultaneously.

    ``strengths`` maps a digit ("Thumb", "Middle", ...) to its strength.
    A digit with strength 0.0 is left alone. Reduces exactly to
    `z21_collar_override.cap_out` when only the thumb is named.
    """
    fractions = subject["vertex_fraction"]
    hand = "{0}Hand".format(side)
    owned = {}
    for digit, strength in strengths.items():
        if strength <= 0.0:
            continue
        owned[digit] = {"{0}{1}".format(side, name)
                        for name in lbs.CHAIN_BONES[digit]}
    capped_bones = set().union(*owned.values()) if owned else set()
    out, touched = {}, 0
    for vertex, row in weights.items():
        fraction = fractions.get(vertex)
        if fraction is None or float(fraction) >= CUT or not owned:
            out[vertex] = dict(row)
            continue
        # Graded, not a step: full effect at the palm, none at the cut.
        ramp = max(0.0, min(1.0, 1.0 - (float(fraction) / CUT)))
        new = dict(row)
        freed = 0.0
        for digit, bones in owned.items():
            mass = sum(w for b, w in row.items() if b in bones)
            if mass <= 0.0:
                continue
            cap = mass * (1.0 - strengths[digit] * ramp)
            if cap >= mass:
                continue
            freed += mass - cap
            scale = cap / mass
            for bone in bones:
                if bone in new:
                    new[bone] = new[bone] * scale
        if freed <= 0.0:
            out[vertex] = dict(row)
            continue
        others = {b: w for b, w in new.items()
                  if b not in capped_bones and w > 0.0}
        total_other = sum(others.values())
        if total_other > 0.0:
            for bone in others:
                new[bone] += freed * (others[bone] / total_other)
        else:
            new[hand] = new.get(hand, 0.0) + freed
        total = sum(new.values())
        out[vertex] = {b: w / total for b, w in new.items() if w > 0.0}
        touched += 1
    return out, touched


def _identical(left, right, tolerance=1e-12):
    """Every vertex, every bone, both ways -- not just the keys."""
    if set(left) != set(right):
        return False, "vertex sets differ"
    for vertex in left:
        a, b = left[vertex], right[vertex]
        if set(a) != set(b):
            return False, "bone set differs at vertex {0}".format(vertex)
        for bone in a:
            if abs(float(a[bone]) - float(b[bone])) > tolerance:
                return False, ("weight differs at vertex {0} bone {1}: "
                               "{2!r} vs {3!r}".format(
                                   vertex, bone, a[bone], b[bone]))
    return True, "identical"


def _side_inputs(loaded, side):
    coarse, deform, pads, geom, cfg, allow = loaded
    subject, chains, joints = build_subject(
        side, coarse, deform, pads, geom, cfg, False)
    ids = [int(v) for v in deform["sides"][side]["vertex_ids"]]
    base = {v: dict(r) for v, r in
            zip(ids, deform["sides"][side]["deform_weights"])}
    return subject, chains, joints, base, allow["sides"][side]


def run_selftest(loaded, sides):
    ok = True
    for side in sides:
        subject, chains, joints, base, _ = _side_inputs(loaded, side)
        for strength in (0.25, 0.5, 0.75, 1.0):
            reference, ref_touched = cap_out(
                base, subject, side, chains, strength)
            general, gen_touched = cap_out_digits(
                base, subject, side, chains, {"Thumb": strength})
            same, why = _identical(reference, general)
            status = "PASS" if same and ref_touched == gen_touched else "FAIL"
            ok = ok and status == "PASS"
            print("  selftest {0} thumb@{1:<4g} {2}  "
                  "touched {3} vs {4}  ({5})".format(
                      side, strength, status, ref_touched, gen_touched, why))
    print("SELFTEST {0}".format("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def _score(subject, joints, weights, allowance, side, control_joints=None):
    """Driven run, and the parked-thumb control only when asked for.

    The direct criterion -- thumb geometry inside the crossing -- needs
    no control run, so a sweep can be honest without paying for one.
    The control is still required before any crossing LEAVES z21's
    scope, which is what `control_joints` buys.
    """
    driven, totals, gap = collect_outside(
        subject, joints, weights, allowance, side)
    direct = {k: v for k, v in driven.items() if v.get("thumb_present")}
    plain = {k: v for k, v in driven.items() if not v.get("thumb_present")}
    result = {
        "outside": totals[pf.FORBIDDEN_OUTSIDE_COLLAR],
        "above_cut": totals[pf.FORBIDDEN_ABOVE_CUT],
        "allowed": totals[pf.ALLOWED_SEAM],
        "min_pad_gap_mm": gap,
        "direct": direct,
        "no_thumb_geometry": plain,
        "indirect": None,
        "not_caused": None,
    }
    if control_joints is not None:
        at_rest, rest_totals, rest_gap = collect_outside(
            subject, control_joints, weights, allowance, side)
        d2, indirect, not_caused = partition(driven, at_rest)
        result["indirect"] = indirect
        result["not_caused"] = not_caused
        result["at_rest_outside"] = rest_totals[pf.FORBIDDEN_OUTSIDE_COLLAR]
        result["at_rest_above_cut"] = rest_totals[pf.FORBIDDEN_ABOVE_CUT]
    return result


def run_sweep(loaded, sides, fingers, out, thumbs=None):
    """Sweep the middle and little chains, and optionally the thumb too.

    `above_cut` is printed because it is a HARD condition of the target,
    not a tie-breaker: a profile that reduces crossings while pushing a
    crossing above the attachment cut has moved the defect, not fixed
    it, and is refused whatever its `outside` count says.
    """
    report = {}
    for side in sides:
        subject, chains, joints, base, allowance = _side_inputs(loaded, side)
        thumb_values = thumbs or [WINNER[side]]
        print("=== C3/C4 sweep  {0}  ({1} frames)".format(
            side, len(subject["frames"])))
        print("  {0:>6s} {1:>7s} {2:>6s} {3:>8s} {4:>10s} {5:>10s} "
              "{6:>9s} {7:>13s}".format(
                  "thumb", "finger", "v", "outside", "thumb-dir",
                  "no-thumb", "above_cut", "min_pad_gap"))
        rows = []
        for thumb in thumb_values:
            for finger in fingers:
                strengths = {"Thumb": thumb}
                for digit in EXTEND:
                    strengths[digit] = finger
                weights, touched = cap_out_digits(
                    base, subject, side, chains, strengths)
                scored = _score(subject, joints, weights, allowance, side)
                direct = sum(r["count"] for r in scored["direct"].values())
                plain = sum(r["count"]
                            for r in scored["no_thumb_geometry"].values())
                flag = ""
                if scored["min_pad_gap_mm"] > PINCH_CEILING_MM:
                    flag += "  PINCH BROKEN"
                if scored["above_cut"]:
                    flag += "  ABOVE_CUT"
                print("  {0:>6s} {1:>7s} {2:6d} {3:8d} {4:10d} {5:10d} "
                      "{6:9d} {7:11.4f} mm{8}".format(
                          "{0:g}".format(thumb), "{0:g}".format(finger),
                          touched, scored["outside"], direct, plain,
                          scored["above_cut"], scored["min_pad_gap_mm"],
                          flag))
                rows.append({
                    "finger_strength": finger,
                    "thumb_strength": thumb,
                    "vertices_touched": touched,
                    "outside": scored["outside"],
                    "thumb_caused_direct": direct,
                    "no_thumb_geometry": plain,
                    "above_cut": scored["above_cut"],
                    "allowed": scored["allowed"],
                    "min_pad_gap_mm": scored["min_pad_gap_mm"],
                })
        report[side] = rows
        print()
    if out:
        (out / "c4-finger-sweep.json").write_text(
            json.dumps({"extended_chains": list(EXTEND), "sides": report},
                       indent=2), encoding="utf-8", newline="\n")
    return report


def run_confirm(loaded, sides, chosen, out, thumb=None):
    """The full two-criterion partition on one chosen profile per hand."""
    report = {}
    for side in sides:
        subject, chains, joints, base, allowance = _side_inputs(loaded, side)
        joints_rest = {d: c for d, c in joints.items() if d != "Thumb"}
        thumb_strength = (thumb or WINNER)[side]
        strengths = {"Thumb": thumb_strength}
        for digit in EXTEND:
            strengths[digit] = chosen[side]
        weights, touched = cap_out_digits(
            base, subject, side, chains, strengths)
        scored = _score(subject, joints, weights, allowance, side,
                        control_joints=joints_rest)
        direct = _summarise(scored["direct"])
        indirect = _summarise(scored["indirect"])
        not_caused = _summarise(scored["not_caused"])
        caused = direct["occurrences"] + indirect["occurrences"]
        print("=== C4 confirm  {0}  thumb@{1} {2}@{3}  "
              "({4} vertices touched)".format(
                  side, thumb_strength, "+".join(EXTEND),
                  chosen[side], touched))
        print("  outside={0}  above_cut={1}  min_pad_gap={2:.4f} mm"
              .format(scored["outside"], scored["above_cut"],
                      scored["min_pad_gap_mm"]))
        print("  THUMB-CAUSED  direct {0} + indirect {1} = {2}".format(
            direct["occurrences"], indirect["occurrences"], caused))
        for digit, count in direct["by_attachment_digit"].items():
            print("      direct   {0:<24s} {1:5d}".format(digit, count))
        for digit, count in indirect["by_attachment_digit"].items():
            print("      indirect {0:<24s} {1:5d}".format(digit, count))
        print("  NOT thumb-caused {0} occurrences over {1} pairs, "
              "{2} vertices".format(not_caused["occurrences"],
                                    not_caused["pairs"],
                                    len(not_caused["vertices"])))
        for signature, count in not_caused["by_region_signature"].items():
            print("      {0:<46s} {1:5d}".format(signature, count))
        verdict = ("MET" if caused == 0 and scored["above_cut"] == 0
                   and scored["min_pad_gap_mm"] <= PINCH_CEILING_MM
                   else "NOT MET")
        print("  C4 TARGET: {0}".format(verdict))
        print()
        report[side] = {
            "strengths": strengths,
            "vertices_touched": touched,
            "outside": scored["outside"],
            "above_cut": scored["above_cut"],
            "allowed": scored["allowed"],
            "min_pad_gap_mm": scored["min_pad_gap_mm"],
            "at_rest_outside": scored.get("at_rest_outside"),
            "at_rest_above_cut": scored.get("at_rest_above_cut"),
            "thumb_caused_occurrences": caused,
            "partition": {"thumb_caused_direct": direct,
                          "thumb_caused_indirect": indirect,
                          "not_thumb_caused": not_caused},
            "thumb_caused_direct_pairs": _serialise(scored["direct"]),
            "thumb_caused_indirect_pairs": _serialise(scored["indirect"]),
            "not_thumb_caused_pairs": _serialise(scored["not_caused"]),
            "c4_target": verdict,
        }
    if out:
        (out / "c4-confirm.json").write_text(
            json.dumps({"extended_chains": list(EXTEND), "sides": report},
                       indent=2), encoding="utf-8", newline="\n")
    return report


def run_reach(loaded, sides, chosen, out, thumb=None):
    """STOP GATE C4-A: WHY the residual is out of a weight cap's reach.

    A sweep that stops improving proves only that the values tried
    stopped improving. This asks the structural question instead: every
    vertex left in the thumb-caused residual is located against the 0.35
    digit cut that `cap_out` is defined by. A vertex at or above the cut
    is one the shape CANNOT touch at any strength -- not one it touched
    too weakly -- and that is a different finding with a different
    remedy.
    """
    report = {}
    for side in sides:
        subject, chains, joints, base, allowance = _side_inputs(loaded, side)
        fractions = {int(v): float(f)
                     for v, f in subject["vertex_fraction"].items()}
        regions = {int(v): r for v, r in subject["vertex_region"].items()}
        thumb_strength = (thumb or WINNER)[side]
        strengths = {"Thumb": thumb_strength}
        for digit in EXTEND:
            strengths[digit] = chosen[side]
        weights, _ = cap_out_digits(base, subject, side, chains, strengths)
        scored = _score(subject, joints, weights, allowance, side)
        residual = scored["direct"]
        vertices = set()
        for record in residual.values():
            vertices.update(record["vertices"])
        capped = {d for d, s in strengths.items() if s > 0.0}
        capped_bones = set()
        for digit in capped:
            capped_bones |= {"{0}{1}".format(side, n)
                             for n in lbs.CHAIN_BONES[digit]}
        rows, reachable, no_fraction, above = [], 0, 0, 0
        for vertex in sorted(vertices):
            fraction = fractions.get(vertex)
            mass = sum(base.get(vertex, {}).get(b, 0.0)
                       for b in capped_bones)
            if fraction is None:
                state = "palm: no fraction, cap_out never applies"
                no_fraction += 1
            elif fraction >= CUT:
                state = "at/above the 0.35 cut: out of reach at ANY strength"
                above += 1
            elif mass <= 0.0:
                state = "below the cut but carries no capped-chain mass"
                above += 1
            else:
                state = "below the cut and carries mass: reachable"
                reachable += 1
            rows.append({
                "vertex": vertex,
                "region": regions.get(vertex),
                "fraction": fraction,
                "capped_chain_mass": mass,
                "reach": state,
            })
        print("=== C4-A reach  {0}  thumb@{1} {2}@{3}".format(
            side, thumb_strength, "+".join(EXTEND), chosen[side]))
        print("  residual {0} occurrences over {1} pairs, {2} vertices"
              .format(sum(r["count"] for r in residual.values()),
                      len(residual), len(vertices)))
        print("  reachable by cap_out at some strength : {0}".format(
            reachable))
        print("  at/above the cut or carrying no mass  : {0}".format(above))
        print("  palm vertices with no fraction at all : {0}".format(
            no_fraction))
        by_region = collections.Counter(
            r["region"] for r in rows if r["reach"].startswith("at/above"))
        for region, count in by_region.most_common():
            print("      out of reach in region {0:<16s} {1:4d}".format(
                str(region), count))
        worst = [r for r in rows if r["reach"].startswith("below the cut and")]
        if worst:
            print("  reachable vertices and their remaining mass:")
            for row in sorted(worst,
                              key=lambda r: -r["capped_chain_mass"])[:12]:
                print("      v{0:<5d} {1:<14s} frac {2:>8.4f}  mass "
                      "{3:.4f}".format(row["vertex"], str(row["region"]),
                                       row["fraction"],
                                       row["capped_chain_mass"]))
        print()
        report[side] = {
            "strengths": strengths,
            "residual_occurrences": sum(r["count"]
                                        for r in residual.values()),
            "residual_pairs": len(residual),
            "reachable": reachable,
            "out_of_reach": above,
            "palm_no_fraction": no_fraction,
            "vertices": rows,
        }
    if out:
        (out / "c4a-residual-reach.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    return report


#: The profiles the C4 verdict and the published C1 table rest on. Both
#: are re-accounted per frame, so the correction covers the numbers
#: already written down and not only the newest ones.
ACCOUNTED = {
    "Left": [("cap_out@0.75 (published winner)", {"Thumb": 0.75}),
             ("thumb@0.8 middle@0.75 (optimum)",
              {"Thumb": 0.8, "Middle": 0.75})],
    "Right": [("cap_out@0.50 (published winner)", {"Thumb": 0.5}),
              ("thumb@0.8 middle@0.5 (optimum)",
               {"Thumb": 0.8, "Middle": 0.5})],
}


def run_frames(loaded, sides, out):
    """Per-FRAME collision accounting, with occurrence identity kept.

    Records triangle ids, vertex ids and the frames on both sides of the
    comparison, so a later reader can re-derive the classification
    instead of trusting this one.
    """
    from tools.af.z21_thumb_cause import (
        IN_SCOPE, OUT_OF_SCOPE, partition_occurrences)
    report = {}
    for side in sides:
        subject, chains, joints, base, allowance = _side_inputs(loaded, side)
        joints_rest = {d: c for d, c in joints.items() if d != "Thumb"}
        side_out = {}
        for label, strengths in ACCOUNTED[side]:
            weights, touched = cap_out_digits(
                base, subject, side, chains, strengths)
            driven, totals, gap = collect_outside(
                subject, joints, weights, allowance, side)
            at_rest, rest_totals, _ = collect_outside(
                subject, joints_rest, weights, allowance, side)
            classes = partition_occurrences(driven, at_rest)
            counts = {n: sum(r["count"] for r in classes[n].values())
                      for n in classes}
            in_scope = sum(counts[n] for n in IN_SCOPE)
            out_scope = sum(counts[n] for n in OUT_OF_SCOPE)
            total = sum(r["count"] for r in driven.values())
            print("=== {0}  {1}".format(side, label))
            print("   outside={0}  above_cut={1}  min_pad_gap={2:.4f} mm"
                  "  ({3} vertices touched)".format(
                      totals[pf.FORBIDDEN_OUTSIDE_COLLAR],
                      totals[pf.FORBIDDEN_ABOVE_CUT], gap, touched))
            for name in IN_SCOPE:
                print("   IN  SCOPE  {0:<24s} {1:5d}".format(
                    name, counts[name]))
            for name in OUT_OF_SCOPE:
                print("   OUT SCOPE  {0:<24s} {1:5d}".format(
                    name, counts[name]))
            print("   z21 residual (in scope) = {0} of {1}".format(
                in_scope, total))
            if in_scope + out_scope != total:
                raise AssertionError("occurrence accounting does not close")
            side_out[label] = {
                "strengths": strengths,
                "vertices_touched": touched,
                "outside": totals[pf.FORBIDDEN_OUTSIDE_COLLAR],
                "above_cut": totals[pf.FORBIDDEN_ABOVE_CUT],
                "min_pad_gap_mm": gap,
                "at_rest_outside": rest_totals[pf.FORBIDDEN_OUTSIDE_COLLAR],
                "at_rest_above_cut": rest_totals[pf.FORBIDDEN_ABOVE_CUT],
                "counts": counts,
                "in_scope_total": in_scope,
                "out_of_scope_total": out_scope,
                "occurrence_total": total,
                "classes": {n: _serialise(classes[n]) for n in classes},
            }
            print()
        report[side] = side_out
    if out:
        (out / "c3-perframe-accounting.json").write_text(
            json.dumps({"in_scope_classes": list(IN_SCOPE),
                        "out_of_scope_classes": list(OUT_OF_SCOPE),
                        "sides": report}, indent=2),
            encoding="utf-8", newline="\n")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="z21-cap-extend")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--reach", action="store_true")
    parser.add_argument("--frames", action="store_true")
    parser.add_argument("--chain", action="append",
                        choices=("Middle", "Little"))
    parser.add_argument("--finger", type=float, action="append")
    parser.add_argument("--thumb", type=float, action="append")
    parser.add_argument("--side", choices=("Left", "Right"), action="append")
    parser.add_argument("--json", type=pathlib.Path)
    args = parser.parse_args(argv)
    if not (args.selftest or args.sweep or args.confirm
            or args.reach or args.frames):
        parser.error("choose --selftest, --sweep, --confirm, "
                     "--reach or --frames")
    sides = args.side or ["Left", "Right"]
    out = args.json
    if out:
        out.mkdir(parents=True, exist_ok=True)
    loaded = _load()
    if args.chain:
        globals()["EXTEND"] = tuple(args.chain)
    status = 0
    if args.selftest:
        status = run_selftest(loaded, sides)
        if status:
            return status
    fingers = args.finger or [0.25, 0.5, 0.75, 1.0]
    if args.frames:
        run_frames(loaded, sides, out)
    if args.sweep:
        run_sweep(loaded, sides, fingers, out, thumbs=args.thumb)
    if args.confirm or args.reach:
        if not args.finger:
            parser.error("--confirm/--reach need --finger")
        chosen = {side: args.finger[-1] for side in sides}
        if len(args.finger) == len(sides):
            chosen = dict(zip(sides, args.finger))
        thumb = dict(WINNER)
        if args.thumb:
            if len(args.thumb) == len(sides):
                thumb.update(dict(zip(sides, args.thumb)))
            else:
                thumb.update({s: args.thumb[-1] for s in sides})
        if args.confirm:
            run_confirm(loaded, sides, chosen, out, thumb)
        if args.reach:
            run_reach(loaded, sides, chosen, out, thumb)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
