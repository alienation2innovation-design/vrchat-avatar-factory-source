"""The targeted little-chain control, scored against the RESIDUAL.

WHY THIS EXISTS, AND WHY IT IS NOT ANOTHER SWEEP. The middle-chain
plateau ended the last search on the GLOBAL count, and the Lead review
then showed why that was the wrong stopping rule: middle-cap changes move
NONE of the sixteen residual vertices on either hand, while little-cap
changes move TWELVE of them. The axis that was still moving the number
was not the axis touching the defect. This control changes exactly one
parameter off the reported C4 baseline -- the little chain -- and scores
it against the residual rather than against the total.

THE BASELINE IS THE REPORTED ONE, NOT A NEW ONE. Left thumb 0.80 /
middle 0.75, Right thumb 0.80 / middle 0.50. Everything else is held:
same candidate, same recorded 33-frame trajectory, same frame identities,
same collar allowance, same 0.35 cut, same ring, same labels. No
relabelling is performed anywhere in this module.

WHAT IS RECORDED SEPARATELY, and why each. A weight change can lower the
forbidden count three different ways, and only one of them is progress:
by removing an intersection (real), by moving it somewhere the collar
allows (attribution), or by trading it for a new one elsewhere (a wash).
So the PHYSICAL set -- every interpenetration keyed by (triangle pair,
frame) -- is diffed against the baseline's physical set independently of
any verdict, and crossings CLEARED and crossings INTRODUCED are reported
as two numbers that are never netted against each other.

Usage:
    python -m tools.af.z21_little_control --ladder
    python -m tools.af.z21_little_control --confirm --little 0.2
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib

from factory.motion import lbs
from factory.motion import pinchcontinuity as cont
from factory.motion import pinchfeasibility as pf

from tools.af.z21_collar_override import _load, PINCH_CEILING_MM
from tools.af.z21_cap_extend import cap_out_digits, _side_inputs
from tools.af.z21_thumb_cause import _rest_positions, partition_occurrences

#: The C4 baseline this control starts from, exactly as reported at
#: 5f7b372. Not re-derived, not re-optimised.
BASELINE = {"Left": {"Thumb": 0.8, "Middle": 0.75},
            "Right": {"Thumb": 0.8, "Middle": 0.5}}

#: A short ladder, not a search. The admissible window is already known
#: from the recorded little-only sweep: above_cut stayed 0 at 0.25 and
#: broke by 0.5, so the ladder brackets that edge and stops.
LADDER = (0.1, 0.2, 0.25, 0.3, 0.5)

OUTSIDE = "FORBIDDEN_OUTSIDE_COLLAR"


def measure(subject, joints, weights, allowance, side):
    """One pass: the physical set, the attribution, and the pinch.

    Physical identity is (triangle pair, frame). It is built from the
    same rows the classifier sees, BEFORE its verdict is applied, so the
    two can never be confused for one another.
    """
    regions = subject["vertex_region"]
    by_id = {int(v): r for v, r in regions.items()}
    fractions = subject["vertex_fraction"]
    faces = subject["faces"]
    thumb_pad = subject["thumb_pad_vertices"]
    index_pad = subject["index_pad_vertices"]
    rest = _rest_positions(subject)
    physical = {}
    forbidden = {}
    totals = collections.Counter()
    min_gap = None
    for frame in subject["frames"]:
        frac = float(frame["frac"])
        placed, _ = lbs.skin(rest, weights, joints, frac, side)
        measured = pf.analyse_collisions(faces, placed, regions, fractions)
        for row in measured["intersections"]:
            key = (row["pair_key"], frac)
            physical[key] = row["classification"]
            verdict = pf.classify_against_collar(row, allowance)["verdict"]
            totals[verdict] += 1
            if verdict != OUTSIDE:
                continue
            vertices = set()
            for triangle in row["triangles"]:
                vertices.update(int(v) for v in triangle)
            forbidden[key] = {
                "digit": row.get("attachment_digit"),
                "vertices": sorted(vertices),
                "thumb_present": any(
                    pf._DIGIT.get(by_id.get(v)) == "thumb" for v in vertices),
            }
        gap = min(cont._distance(placed[a], placed[b])
                  for a in thumb_pad for b in index_pad)
        min_gap = gap if min_gap is None else min(min_gap, gap)
    return {"physical": physical, "forbidden": forbidden,
            "totals": totals, "min_gap_mm": min_gap}


def _weight_delta(before, after):
    """Which vertices moved, and by how much, between two weightings."""
    touched, worst, rows = 0, 0.0, []
    for vertex, row in after.items():
        old = before.get(vertex, {})
        bones = set(old) | set(row)
        delta = max(abs(row.get(b, 0.0) - old.get(b, 0.0)) for b in bones)
        if delta > 1e-12:
            touched += 1
            worst = max(worst, delta)
            rows.append({"vertex": vertex, "max_weight_delta": delta,
                         "before": {k: v for k, v in old.items() if v > 0},
                         "after": {k: v for k, v in row.items() if v > 0}})
    return touched, worst, rows


def _digest(keys):
    blob = "\n".join(sorted("{0}|{1:.6f}".format(k[0], k[1]) for k in keys))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def evaluate(loaded, sides, littles, control, out, label):
    report = {}
    for side in sides:
        subject, chains, joints, base, allowance = _side_inputs(loaded, side)
        joints_rest = {d: c for d, c in joints.items() if d != "Thumb"}
        p0_strengths = dict(BASELINE[side])
        p0_weights, _ = cap_out_digits(base, subject, side, chains,
                                       p0_strengths)
        p0 = measure(subject, joints, p0_weights, allowance, side)
        p0_residual = sum(1 for r in p0["forbidden"].values()
                          if r["thumb_present"])
        print("=== {0}  BASELINE {1}".format(side, p0_strengths))
        print("   physical={0}  forbidden={1}  thumb-involved={2}"
              "  above_cut={3}  pad_gap={4:.4f} mm".format(
                  len(p0["physical"]), len(p0["forbidden"]), p0_residual,
                  p0["totals"][pf.FORBIDDEN_ABOVE_CUT], p0["min_gap_mm"]))
        rows = []
        for little in littles:
            strengths = dict(p0_strengths)
            strengths["Little"] = little
            weights, _ = cap_out_digits(base, subject, side, chains,
                                        strengths)
            m = measure(subject, joints, weights, allowance, side)
            cleared = set(p0["physical"]) - set(m["physical"])
            introduced = set(m["physical"]) - set(p0["physical"])
            f_cleared = set(p0["forbidden"]) - set(m["forbidden"])
            f_introduced = set(m["forbidden"]) - set(p0["forbidden"])
            residual = {k: v for k, v in m["forbidden"].items()
                        if v["thumb_present"]}
            no_thumb = {k: v for k, v in m["forbidden"].items()
                        if not v["thumb_present"]}
            touched, worst, deltas = _weight_delta(p0_weights, weights)
            admissible = (m["totals"][pf.FORBIDDEN_ABOVE_CUT] == 0
                          and m["min_gap_mm"] <= PINCH_CEILING_MM)
            flags = []
            if m["totals"][pf.FORBIDDEN_ABOVE_CUT]:
                flags.append("ABOVE_CUT")
            if m["min_gap_mm"] > PINCH_CEILING_MM:
                flags.append("PINCH BROKEN")
            print("   little@{0:<5g} residual={1:4d} (was {2})  no_thumb={3:3d}"
                  "  physical {4}->{5}  cleared={6:4d} introduced={7:4d}"
                  "  above_cut={8:4d}  gap={9:.4f}  v={10} dw<={11:.4f}  {12}"
                  .format(little, len(residual), p0_residual, len(no_thumb),
                          len(p0["physical"]), len(m["physical"]),
                          len(cleared), len(introduced),
                          m["totals"][pf.FORBIDDEN_ABOVE_CUT],
                          m["min_gap_mm"], touched, worst,
                          " ".join(flags) or ("ADMISSIBLE" if admissible
                                              else "")))
            entry = {
                "little_strength": little,
                "strengths": strengths,
                "physical_count": len(m["physical"]),
                "physical_digest": _digest(m["physical"]),
                "physical_cleared": len(cleared),
                "physical_introduced": len(introduced),
                "forbidden_count": len(m["forbidden"]),
                "forbidden_cleared": len(f_cleared),
                "forbidden_introduced": len(f_introduced),
                "forbidden_introduced_detail": [
                    {"pair": list(k[0]), "frame": k[1],
                     "digit": m["forbidden"][k]["digit"],
                     "thumb_present": m["forbidden"][k]["thumb_present"],
                     "vertices": m["forbidden"][k]["vertices"]}
                    for k in sorted(f_introduced,
                                    key=lambda k: (str(k[0]), k[1]))],
                "c4_residual_thumb_involved": len(residual),
                "no_thumb_occurrences": len(no_thumb),
                "above_cut": m["totals"][pf.FORBIDDEN_ABOVE_CUT],
                "min_pad_gap_mm": m["min_gap_mm"],
                "vertices_reweighted_vs_baseline": touched,
                "max_weight_delta": worst,
                "weight_changes": deltas,
                "admissible": admissible,
            }
            if control and admissible:
                at_rest = measure(subject, joints_rest, weights, allowance,
                                  side)
                driven_pairs, rest_pairs = {}, {}
                for (pair, frac), row in m["forbidden"].items():
                    driven_pairs.setdefault(pair, {
                        "digit": row["digit"], "regions": "",
                        "vertices": set(row["vertices"]), "frames": [],
                        "count": 0,
                        "thumb_present": row["thumb_present"]})
                    driven_pairs[pair]["frames"].append(frac)
                    driven_pairs[pair]["count"] += 1
                for (pair, frac), row in at_rest["forbidden"].items():
                    rest_pairs.setdefault(pair, {
                        "digit": row["digit"], "regions": "",
                        "vertices": set(row["vertices"]), "frames": [],
                        "count": 0,
                        "thumb_present": row["thumb_present"]})
                    rest_pairs[pair]["frames"].append(frac)
                    rest_pairs[pair]["count"] += 1
                classes = partition_occurrences(driven_pairs, rest_pairs)
                counts = {n: sum(r["count"] for r in classes[n].values())
                          for n in classes}
                entry["per_frame_classes"] = counts
                in_scope = (counts["thumb_involved"]
                            + counts["thumb_caused_indirect"]
                            + counts["ambiguous_frame"])
                entry["in_scope_total"] = in_scope
                print("        per-frame: thumb_involved={0} indirect={1}"
                      " ambiguous={2} not_thumb_caused={3}  IN SCOPE={4}"
                      .format(counts["thumb_involved"],
                              counts["thumb_caused_indirect"],
                              counts["ambiguous_frame"],
                              counts["not_thumb_caused"], in_scope))
            rows.append(entry)
        report[side] = {
            "baseline": {
                "strengths": p0_strengths,
                "physical_count": len(p0["physical"]),
                "physical_digest": _digest(p0["physical"]),
                "forbidden_count": len(p0["forbidden"]),
                "c4_residual_thumb_involved": p0_residual,
                "above_cut": p0["totals"][pf.FORBIDDEN_ABOVE_CUT],
                "min_pad_gap_mm": p0["min_gap_mm"],
            },
            "variants": rows,
        }
        print()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"label": label, "sides": report},
                                  indent=2), encoding="utf-8", newline="\n")
    return report



def edge_gradient(loaded, sides, out):
    """WHY the cap failed: the band is a weight STEP, not a magnitude.

    `cap_out` scales a chain's mass proportionally, so it preserves the
    ratio between two adjacent rings and can never close a step between
    them. This measures the thumb-chain weight change across every mesh
    EDGE and locates the band's own edges in that distribution.
    """
    import statistics
    from factory.motion import topology
    report = {}
    for side in sides:
        subject, chains, joints, base, allowance = _side_inputs(loaded, side)
        regions = subject["vertex_region"]
        triangles = topology.triangulate(subject["faces"])
        thumb_bones = {"{0}{1}".format(side, b)
                       for b in lbs.CHAIN_BONES["Thumb"]}

        def mass(vertex):
            return sum(base.get(vertex, {}).get(b, 0.0)
                       for b in thumb_bones)

        band = set()
        for triangle in triangles:
            digits = {pf._DIGIT.get(regions.get(v)) for v in triangle[0]}
            if digits == {"little", "thumb"}:
                band.update(triangle[0])
        edges = set()
        for triangle in triangles:
            a, b, c = triangle[0]
            for edge in ((a, b), (b, c), (a, c)):
                edges.add(tuple(sorted(edge)))
        every, inside = [], []
        for u, v in edges:
            delta = abs(mass(u) - mass(v))
            every.append(delta)
            if u in band and v in band:
                inside.append({"edge": [u, v], "delta": delta,
                               "thumb_mass": [mass(u), mass(v)]})
        every.sort()
        pct = lambda q: every[int(q * (len(every) - 1))]
        p99 = pct(0.99)
        above = [r for r in inside if r["delta"] > p99]
        print("=== {0}  {1} edges".format(side, len(every)))
        print("   |delta thumb weight| across ALL edges: median {0:.4f}"
              "  p90 {1:.4f}  p99 {2:.4f}  max {3:.4f}".format(
                  statistics.median(every), pct(0.90), p99, every[-1]))
        print("   band-internal edges {0}; above the hand's p99: {1}"
              .format(len(inside), len(above)))
        if above:
            print("   the step is {0:.4f} across ONE edge".format(
                max(r["delta"] for r in above)))
        report[side] = {
            "edges": len(every),
            "median": statistics.median(every),
            "p90": pct(0.90), "p99": p99, "max": every[-1],
            "band_internal_edges": len(inside),
            "band_edges_above_p99": len(above),
            "band_edge_detail": sorted(inside, key=lambda r: -r["delta"]),
        }
        print()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8",
                       newline=chr(10))
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="z21-little-control")
    parser.add_argument("--ladder", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--edges", action="store_true")
    parser.add_argument("--little", type=float, action="append")
    parser.add_argument("--side", choices=("Left", "Right"), action="append")
    parser.add_argument("--json", type=pathlib.Path)
    args = parser.parse_args(argv)
    if not (args.ladder or args.confirm or args.edges):
        parser.error("choose --ladder, --confirm or --edges")
    sides = args.side or ["Left", "Right"]
    littles = args.little or list(LADDER)
    loaded = _load()
    if args.edges:
        edge_gradient(loaded, sides, args.json)
        return 0
    evaluate(loaded, sides, littles, args.confirm, args.json,
             "confirm" if args.confirm else "ladder")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
