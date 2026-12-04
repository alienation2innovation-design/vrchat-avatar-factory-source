"""C1 and C2 of the z21 collar-scope ruling: measure the cause, do not judge it.

The ruling of 2026-09-07 refuses to settle the override's scope from the
residual's *name*. `middle+thumb` on the Right and
`index_nonpad|palm x index_nonpad|palm` on the Left are digit labels, not
causes, and the whole scope question turns on which crossings the THUMB
actually produces.

C1 -- THE CONTROL. Run the identical trajectory with the thumb held at
its rest pose and only index, middle and little curling to their table.
A `FORBIDDEN_OUTSIDE_COLLAR` crossing that STILL APPEARS with the thumb
at rest is NOT thumb-caused, by measurement. One that DISAPPEARS is
thumb-caused. Identity is the `pair_key` -- the two triangles' sorted
vertex ids -- which is stable across weight sets and across pose sets.

Holding the thumb at rest is not a fudge factor: `lbs.bone_transforms`
builds a transform only for the digits present in `joints`, and
`lbs.skin` treats a bone with no transform as the identity, which is
exactly the probe's own pose reset (`UNDRIVEN_IS_IDENTITY`). Dropping
"Thumb" from the joint dict therefore holds the thumb at rest and drives
nothing else differently.

C2 -- THE MECHANISM, WITH NO COLLISION INVOLVED. `c30683e` found palm
flesh at NEGATIVE digit fraction -- sitting proximal of its own digit's
root -- carrying that digit's influence because `ARMATURE_AUTO` gave it
one. That is a weighting property, measurable straight from the deform
probe with no trajectory, no collision and no collar. This census sizes
it per hand and per digit, with the non-negative vertices of the same
digit as the control, so the negative set is shown to be anomalous
rather than merely present. Movement is taken from the probe's OWN
recorded frame positions, not from the re-skinner, so nothing here
depends on the model under test.

No lease, no Blender, no writer. Nothing here authors anything.

Usage:
    python -m tools.af.z21_thumb_cause --c1
    python -m tools.af.z21_thumb_cause --c2
    python -m tools.af.z21_thumb_cause --c1 --c2 --json <dir>
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

from factory.motion import lbs
from factory.motion import pinchcontinuity as cont
from factory.motion import pinchfeasibility as pf

from tools.af.z21_collar_override import SHAPES, _load, build_subject

#: The per-hand `cap_out` optimum the scored table already established.
#: Not re-derived here -- C1 is a control ON the winner, not a re-sweep.
WINNER = {"Left": 0.75, "Right": 0.50}

#: A vertex "moves at all" if the probe's own recorded position leaves
#: rest by more than this. The re-skinner agrees with the evaluated mesh
#: to ~0.001 mm, so anything at or under that is measurement floor.
MOVE_EPS_MM = 0.001

DIGITS = ("Thumb", "Index", "Middle", "Little")

#: Depth buckets for the negative set. A vertex at -0.003 is the ordinary
#: blend band where a finger meets the palm; one at -0.38 is 38 % of a
#: digit length BEHIND that digit's root and is the thing c30683e found.
#: Reporting only the range would let the two hide inside one row.
DEPTH_BUCKETS = (-0.05, -0.10, -0.20, -0.30)


def _median(values):
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def _region_signature(row):
    """`index_nonpad|palm x index_nonpad|palm`, the doc's own notation."""
    halves = ["|".join(sorted(str(name) for name in half))
              for half in row.get("surface_regions") or []]
    return " x ".join(halves)


def _rest_positions(subject):
    rest = [f for f in subject["frames"] if float(f["frac"]) == 0.0][0]
    return {int(v): tuple(float(c) for c in p)
            for v, p in rest["positions_mm"].items()}


def collect_outside(subject, joints, weights, allowance, side):
    """Every FORBIDDEN_OUTSIDE_COLLAR crossing, keyed by triangle pair.

    Returns (by_pair, totals, min_pad_gap_mm). `by_pair` is keyed by the
    stable pair key so the same crossing can be looked for in a second
    run under a different pose set.
    """
    regions = subject["vertex_region"]
    by_id = {int(v): r for v, r in regions.items()}
    fractions = subject["vertex_fraction"]
    faces = subject["faces"]
    thumb_pad = subject["thumb_pad_vertices"]
    index_pad = subject["index_pad_vertices"]
    rest_positions = _rest_positions(subject)
    by_pair = {}
    totals = collections.Counter()
    min_gap = None
    for frame in subject["frames"]:
        frac = float(frame["frac"])
        placed, _ = lbs.skin(rest_positions, weights, joints, frac, side)
        measured = pf.analyse_collisions(faces, placed, regions, fractions)
        for row in measured["intersections"]:
            verdict = pf.classify_against_collar(row, allowance)["verdict"]
            totals[verdict] += 1
            if verdict != pf.FORBIDDEN_OUTSIDE_COLLAR:
                continue
            key = row["pair_key"]
            record = by_pair.get(key)
            if record is None:
                record = by_pair[key] = {
                    "digit": row.get("attachment_digit"),
                    "regions": _region_signature(row),
                    "vertices": set(),
                    "frames": [],
                    "count": 0,
                }
            record["count"] += 1
            record["frames"].append(frac)
            for triangle in row["triangles"]:
                record["vertices"].update(int(v) for v in triangle)
            # THUMB GEOMETRY PRESENT is a direct measurement of the
            # crossing itself and no control run can fool it. It is here
            # because the thumb-at-rest control turned out NOT to be a
            # clean world: a parked thumb stands in the fingers' sweep,
            # so "still appears at rest" alone would let a
            # finger-hits-parked-thumb artefact be read as "the thumb is
            # not in it".
            record["thumb_present"] = any(
                pf._DIGIT.get(by_id.get(v)) == "thumb"
                for v in record["vertices"])
        gap = min(cont._distance(placed[a], placed[b])
                  for a in thumb_pad for b in index_pad)
        min_gap = gap if min_gap is None else min(min_gap, gap)
    return by_pair, totals, min_gap


def partition(driven, at_rest):
    """Split the driven run's crossings by TWO independent measurements.

    The ruling's control is "present with the thumb at rest -> not
    thumb-caused". Measurement showed that control is not clean on its
    own: parking the thumb puts it in the fingers' sweep path, which
    manufactures crossings the real trajectory never has (`above_cut`
    goes 0 -> 450 on the Right). So a second criterion is applied that
    the artefact cannot fool -- IS ANY THUMB-REGION VERTEX ACTUALLY IN
    THE CROSSING.

      caused_direct    thumb geometry is one of the two triangles. The
                       thumb is in it by measurement, whatever digit
                       label the classification wears, and whatever the
                       control run says.
      caused_indirect  no thumb geometry, but the crossing DISAPPEARS
                       when the thumb is parked -- the thumb's motion
                       drives flesh that then crosses elsewhere.
      not_caused       no thumb geometry AND it survives the control.
                       Two independent measurements agree the thumb is
                       not in it. Only this set leaves z21's scope, and
                       C3 still gives every member a defect row.
    """
    caused_direct, caused_indirect, not_caused = {}, {}, {}
    for key, record in driven.items():
        if record.get("thumb_present"):
            caused_direct[key] = record
        elif key in at_rest:
            not_caused[key] = record
        else:
            caused_indirect[key] = record
    return caused_direct, caused_indirect, not_caused


#: The classes an OCCURRENCE -- one triangle pair at one frame -- can
#: take. Only `not_thumb_caused` leaves z21's scope, and it needs the
#: control to agree AT THE SAME FRAME. Everything else stays in scope,
#: including the ambiguous class, because excluding a crossing on weaker
#: evidence than admitting one is how a residual quietly shrinks.
IN_SCOPE = ("thumb_involved", "thumb_caused_indirect", "ambiguous_frame")
OUT_OF_SCOPE = ("not_thumb_caused",)


def partition_occurrences(driven, at_rest):
    """Classify every (pair, frame) OCCURRENCE, not every pair.

    The whole-trajectory partition asked "does this triangle pair ever
    appear in the control". That is the wrong question: a pair crossing
    at frames 0.375-1.000 driven and at 0.031-0.062 parked is not one
    crossing surviving a control, it is two different events sharing a
    name. Frame identity is carried so the comparison is like for like.

    THUMB INVOLVEMENT IS NOT THUMB CAUSATION, and the two are no longer
    spelled the same. `thumb_involved` says a thumb-region vertex is one
    of the six in the crossing -- a fact about the crossing, not a claim
    about what moved it. It keeps the occurrence IN scope precisely
    because it is the weaker statement: z21 does not get to hand away a
    crossing its own digit is standing in.
    """
    classes = {name: {} for name in IN_SCOPE + OUT_OF_SCOPE}
    for key, record in driven.items():
        control = at_rest.get(key)
        control_frames = set(control["frames"]) if control else set()
        for frame in record["frames"]:
            if record.get("thumb_present"):
                name = "thumb_involved"
            elif frame in control_frames:
                name = "not_thumb_caused"
            elif control is not None:
                # The pair crosses in the control, but NOT at this
                # frame. Neither statement is supported; it stays in.
                name = "ambiguous_frame"
            else:
                name = "thumb_caused_indirect"
            bucket = classes[name].setdefault(key, {
                "digit": record["digit"], "regions": record["regions"],
                "vertices": set(record["vertices"]), "frames": [],
                "count": 0, "thumb_present": record.get("thumb_present"),
                "control_frames": sorted(control_frames)})
            bucket["frames"].append(frame)
            bucket["count"] += 1
    return classes


def _summarise(group):
    occurrences = sum(r["count"] for r in group.values())
    vertices = set()
    by_digit = collections.Counter()
    by_regions = collections.Counter()
    for record in group.values():
        vertices.update(record["vertices"])
        by_digit[record["digit"] or "(none)"] += record["count"]
        by_regions[record["regions"]] += record["count"]
    return {
        "pairs": len(group),
        "occurrences": occurrences,
        "vertices": sorted(vertices),
        "by_attachment_digit": dict(by_digit.most_common()),
        "by_region_signature": dict(by_regions.most_common()),
    }


def _serialise(group):
    out = []
    for key, record in sorted(group.items()):
        row = {"pair_key": [list(half) for half in key]}
        for name, value in record.items():
            row[name] = sorted(value) if isinstance(value, set) else value
        out.append(row)
    return out


def _print_group(title, summary):
    print("    {0}: {1} occurrences over {2} triangle pairs, "
          "{3} vertices".format(title, summary["occurrences"],
                                summary["pairs"],
                                len(summary["vertices"])))
    for digit, count in summary["by_attachment_digit"].items():
        print("        digit {0:<22s} {1:5d}".format(digit, count))
    for signature, count in list(summary["by_region_signature"].items())[:6]:
        print("        {0:<46s} {1:5d}".format(signature, count))


def run_c1(loaded, sides, out):
    coarse, deform, pads, geom, cfg, allow = loaded
    result = {}
    for side in sides:
        subject, chains, joints = build_subject(
            side, coarse, deform, pads, geom, cfg, False)
        ids = [int(v) for v in deform["sides"][side]["vertex_ids"]]
        base = {v: dict(r) for v, r in
                zip(ids, deform["sides"][side]["deform_weights"])}
        capped, touched = SHAPES["cap_out"](
            base, subject, side, chains, WINNER[side])
        allowance = allow["sides"][side]
        joints_rest = {d: c for d, c in joints.items() if d != "Thumb"}
        if "Thumb" not in joints or "Thumb" in joints_rest:
            raise AssertionError("the thumb-at-rest control is not a control")
        print("=== C1  {0}  ({1} frames, cap_out@{2} touches {3} vertices)"
              .format(side, len(subject["frames"]), WINNER[side], touched))
        side_out = {}
        for label, weights in (("baseline", base),
                               ("cap_out@{0}".format(WINNER[side]), capped)):
            driven, t_driven, gap_driven = collect_outside(
                subject, joints, weights, allowance, side)
            at_rest, t_rest, gap_rest = collect_outside(
                subject, joints_rest, weights, allowance, side)
            direct, indirect, not_caused = partition(driven, at_rest)
            caused = dict(direct)
            caused.update(indirect)
            only_rest = {k: v for k, v in at_rest.items() if k not in driven}
            print("  -- {0}".format(label))
            print("    thumb DRIVEN   outside={0:5d}  above_cut={1:4d}"
                  "  min_pad_gap={2:.4f} mm".format(
                      t_driven[pf.FORBIDDEN_OUTSIDE_COLLAR],
                      t_driven[pf.FORBIDDEN_ABOVE_CUT], gap_driven))
            print("    thumb AT REST  outside={0:5d}  above_cut={1:4d}"
                  "  (pad gap is not a pinch measure here: {2:.4f} mm)"
                  .format(t_rest[pf.FORBIDDEN_OUTSIDE_COLLAR],
                          t_rest[pf.FORBIDDEN_ABOVE_CUT], gap_rest))
            summaries = {
                "thumb_caused_direct": _summarise(direct),
                "thumb_caused_indirect": _summarise(indirect),
                "thumb_caused_total": _summarise(caused),
                "not_thumb_caused": _summarise(not_caused),
                "only_at_rest": _summarise(only_rest),
            }
            _print_group("THUMB-CAUSED direct  (thumb geometry in it)",
                         summaries["thumb_caused_direct"])
            _print_group("THUMB-CAUSED indirect (gone when parked)",
                         summaries["thumb_caused_indirect"])
            _print_group("NOT thumb-caused (no thumb geometry AND survives)",
                         summaries["not_thumb_caused"])
            if only_rest:
                _print_group("CONTROL ARTEFACT: only at rest, absent from "
                             "the driven set", summaries["only_at_rest"])
            side_out[label] = {
                "driven_totals": dict(t_driven),
                "at_rest_totals": dict(t_rest),
                "min_pad_gap_driven_mm": gap_driven,
                "min_pad_gap_at_rest_mm": gap_rest,
                "partition": summaries,
                "thumb_caused_direct_pairs": _serialise(direct),
                "thumb_caused_indirect_pairs": _serialise(indirect),
                "not_thumb_caused_pairs": _serialise(not_caused),
            }
            print()
        result[side] = side_out
    if out:
        (out / "c1-thumb-caused-partition.json").write_text(
            json.dumps({"winner": WINNER, "sides": result}, indent=2),
            encoding="utf-8", newline="\n")
    return result


def run_c2(loaded, sides, out):
    coarse, deform, pads, geom, cfg, allow = loaded
    result = {}
    for side in sides:
        subject, chains, joints = build_subject(
            side, coarse, deform, pads, geom, cfg, False)
        ids = [int(v) for v in deform["sides"][side]["vertex_ids"]]
        base = {v: dict(r) for v, r in
                zip(ids, deform["sides"][side]["deform_weights"])}
        fractions = {int(v): float(f)
                     for v, f in subject["vertex_fraction"].items()}
        regions = {int(v): r for v, r in subject["vertex_region"].items()}
        # Movement is the PROBE's own recorded surface, not the re-skin.
        rest = _rest_positions(subject)
        travel = {v: 0.0 for v in rest}
        for frame in subject["frames"]:
            for vertex, point in frame["positions_mm"].items():
                key = int(vertex)
                if key not in rest:
                    continue
                moved = cont._distance(
                    rest[key], tuple(float(c) for c in point))
                if moved > travel[key]:
                    travel[key] = moved
        print("=== C2  {0}  (deform probe, {1} weighted vertices, "
              "{2} recorded frames)".format(
                  side, len(base), len(subject["frames"])))
        print("  {0:<8s} {1:<9s} {2:>5s} {3:>6s} {4:>9s} {5:>9s} {6:>9s} "
              "{7:>7s} {8:>6s} {9:>9s} {10:>9s} {11:>12s}".format(
                  "digit", "set", "n", "of", "frac min", "frac max",
                  "sum w", "mean w", "moves", "trav med", "trav max",
                  "<.05/.1/.2/.3"))
        rows = []
        for digit in DIGITS:
            bones = {"{0}{1}".format(side, name)
                     for name in lbs.CHAIN_BONES[digit]}
            owned = [v for v, region in regions.items()
                     if pf._DIGIT.get(region) == digit.lower()
                     and v in fractions]
            for label, negative in (("negative", True), ("control", False)):
                pool = [v for v in owned
                        if (fractions[v] < 0.0) is negative]
                carrying = [v for v in pool
                            if sum(base.get(v, {}).get(b, 0.0)
                                   for b in bones) > 0.0]
                influence = [sum(base.get(v, {}).get(b, 0.0) for b in bones)
                             for v in carrying]
                moving = [v for v in carrying
                          if travel.get(v, 0.0) > MOVE_EPS_MM]
                fracs = [fractions[v] for v in carrying]
                travels = [travel.get(v, 0.0) for v in carrying]
                depth = {"below_{0}".format(abs(edge)):
                         sum(1 for v in carrying if fractions[v] < edge)
                         for edge in DEPTH_BUCKETS}
                rows.append({
                    "digit": digit,
                    "set": label,
                    "carrying": len(carrying),
                    "of_region_set": len(pool),
                    "fraction_min": min(fracs) if fracs else None,
                    "fraction_max": max(fracs) if fracs else None,
                    "influence_sum": sum(influence),
                    "influence_mean": (sum(influence) / len(influence)
                                       if influence else None),
                    "moving": len(moving),
                    "travel_median_mm": _median(travels),
                    "travel_max_mm": max(travels) if travels else None,
                    "depth_counts": depth if label == "negative" else None,
                    "vertices": (sorted(carrying) if label == "negative"
                                 else None),
                })
                print("  {0:<8s} {1:<9s} {2:5d} {3:6d} {4:>9s} {5:>9s} "
                      "{6:9.4f} {7:>7s} {8:6d} {9:>9s} {10:>9s} {11:>12s}"
                      .format(
                          digit, label, len(carrying), len(pool),
                          ("{0:.4f}".format(min(fracs)) if fracs else "-"),
                          ("{0:.4f}".format(max(fracs)) if fracs else "-"),
                          sum(influence),
                          ("{0:.4f}".format(sum(influence) / len(influence))
                           if influence else "-"),
                          len(moving),
                          ("{0:.3f}".format(_median(travels))
                           if travels else "-"),
                          ("{0:.3f}".format(max(travels))
                           if travels else "-"),
                          ("{0}/{1}/{2}/{3}".format(
                              depth["below_0.05"], depth["below_0.1"],
                              depth["below_0.2"], depth["below_0.3"])
                           if label == "negative" else "-")))
        result[side] = rows
        print()
    if out:
        (out / "c2-negative-fraction-census.json").write_text(
            json.dumps({"move_eps_mm": MOVE_EPS_MM, "sides": result},
                       indent=2),
            encoding="utf-8", newline="\n")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="z21-thumb-cause")
    parser.add_argument("--c1", action="store_true")
    parser.add_argument("--c2", action="store_true")
    parser.add_argument("--side", choices=("Left", "Right"), action="append")
    parser.add_argument("--json", type=pathlib.Path)
    args = parser.parse_args(argv)
    if not (args.c1 or args.c2):
        parser.error("choose --c1, --c2 or both")
    sides = args.side or ["Left", "Right"]
    out = args.json
    if out:
        out.mkdir(parents=True, exist_ok=True)
    loaded = _load()
    if args.c2:
        run_c2(loaded, sides, out)
    if args.c1:
        run_c1(loaded, sides, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
