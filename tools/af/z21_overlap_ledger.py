"""The PHYSICAL overlap set, recorded apart from its attribution.

WHY THIS EXISTS. `analyse_collisions` does two different jobs in one
pass: it measures triangle interpenetration, which is geometry, and it
then assigns a verdict using region labels and digit fractions, which is
attribution. Only the first is a fact about the mesh. The z21 C4-A
reconciliation put the danger plainly: relabelling while leaving every
position and face untouched CHANGES THE FORBIDDEN COUNT WITHOUT CHANGING
ANY GEOMETRIC INTERSECTION. A label correction that lands as a smaller
`FORBIDDEN_OUTSIDE_COLLAR` number would look exactly like progress.

So this ledger records, per (triangle pair, frame), the things no label
can move:

  * the two triangles' vertex ids,
  * the intersection segment in millimetres,
  * the frame fraction it was measured at,

and records the verdict BESIDE them rather than instead of them. Two runs
can then be compared on the physical set first and the attribution second,
and a change in one can never be read as a change in the other.

WHAT IT IS NOT. It is not a new score, not a gate and not a threshold. It
adds no acceptance condition and relaxes none. It cannot make C4 pass.

Usage:
    python -m tools.af.z21_overlap_ledger --profile optimum
    python -m tools.af.z21_overlap_ledger --profile optimum --relabel-band
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib

from factory.motion import lbs
from factory.motion import pinchfeasibility as pf
from factory.motion import topology

from tools.af.z21_collar_override import _load
from tools.af.z21_cap_extend import cap_out_digits, _side_inputs
from tools.af.z21_thumb_cause import _rest_positions

#: The profiles this ledger is defined for. `optimum` is the pair the C4
#: verdict rests on; `baseline` is the untouched deform weighting.
PROFILES = {
    "baseline": {"Left": {}, "Right": {}},
    "optimum": {"Left": {"Thumb": 0.8, "Middle": 0.75},
                "Right": {"Thumb": 0.8, "Middle": 0.5}},
}


def _band_vertices(subject):
    """The little+thumb band, found from the mesh and not from a list."""
    regions = subject["vertex_region"]
    band = set()
    for triangle in topology.triangulate(subject["faces"]):
        digits = {pf._DIGIT.get(regions.get(v)) for v in triangle[0]}
        if digits == {"little", "thumb"}:
            band.update(triangle[0])
    return band


def build_ledger(subject, joints, weights, allowance, side, regions):
    """Every measured interpenetration, with its verdict kept beside it."""
    fractions = subject["vertex_fraction"]
    faces = subject["faces"]
    rest = _rest_positions(subject)
    physical, verdicts = {}, collections.Counter()
    for frame in subject["frames"]:
        frac = float(frame["frac"])
        placed, _ = lbs.skin(rest, weights, joints, frac, side)
        measured = pf.analyse_collisions(faces, placed, regions, fractions)
        for row in measured["intersections"]:
            key = (row["pair_key"], frac)
            verdict = pf.classify_against_collar(row, allowance)["verdict"]
            verdicts[verdict] += 1
            physical[key] = {
                "triangles": [sorted(int(v) for v in half)
                              for half in row["triangles"]],
                "frame": frac,
                "segment_mm": row["intersection_segment_mm"],
                # attribution, recorded BESIDE the geometry, never as it
                "classification": row["classification"],
                "verdict": verdict,
            }
    return physical, verdicts


def _physical_digest(physical):
    """A digest over GEOMETRY ONLY -- no label, no verdict, no fraction.

    If this digest is equal between two runs, every interpenetration is
    the same interpenetration, whatever either run decided to call it.
    """
    parts = []
    for (pair, frac) in sorted(physical, key=lambda k: (str(k[0]), k[1])):
        row = physical[(pair, frac)]
        segment = row["segment_mm"]
        parts.append("{0}|{1:.6f}|{2}".format(
            row["triangles"], frac,
            json.dumps(segment, sort_keys=True, default=str)))
    blob = "\n".join(parts).encode("utf-8")
    return hashlib.sha256(blob).hexdigest(), len(parts)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="z21-overlap-ledger")
    parser.add_argument("--profile", choices=sorted(PROFILES),
                        default="optimum")
    parser.add_argument("--relabel-band", action="store_true",
                        help="DIAGNOSTIC: label the little+thumb band as "
                             "one surface, changing attribution only")
    parser.add_argument("--side", choices=("Left", "Right"),
                        action="append")
    parser.add_argument("--json", type=pathlib.Path)
    args = parser.parse_args(argv)
    sides = args.side or ["Left", "Right"]
    loaded = _load()
    out = {}
    for side in sides:
        subject, chains, joints, base, allowance = _side_inputs(loaded, side)
        strengths = PROFILES[args.profile][side]
        weights, _ = (cap_out_digits(base, subject, side, chains, strengths)
                      if strengths else (base, 0))
        regions = dict(subject["vertex_region"])
        relabelled = []
        if args.relabel_band:
            for vertex in _band_vertices(subject):
                if pf._DIGIT.get(regions.get(vertex)) == "little":
                    regions[vertex] = "thumb_body"
                    relabelled.append(vertex)
        physical, verdicts = build_ledger(
            subject, joints, weights, allowance, side, regions)
        digest, count = _physical_digest(physical)
        print("=== {0}  profile={1}{2}".format(
            side, args.profile,
            "  RELABELLED {0} band vertices".format(len(relabelled))
            if args.relabel_band else ""))
        print("   PHYSICAL interpenetrations (label-independent): {0}"
              .format(count))
        print("   physical_digest {0}".format(digest))
        print("   ATTRIBUTION:")
        for name, n in sorted(verdicts.items()):
            print("      {0:<28s} {1:5d}".format(name, n))
        out[side] = {
            "profile": args.profile,
            "strengths": strengths,
            "relabelled_vertices": sorted(relabelled),
            "physical_interpenetrations": count,
            "physical_digest": digest,
            "attribution": dict(verdicts),
        }
        print()
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2),
                             encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
