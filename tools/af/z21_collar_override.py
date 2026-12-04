"""Score candidate thumb-collar weight overrides, host-side, no Blender.

z21's first authoring step is a weight override at the thumb collar. This
is how a candidate override is designed and scored BEFORE the single
writer run is spent, using the falsified re-skinner
(`factory/motion/lbs.py`, which reproduces the evaluated mesh to
0.001006 mm Left / 0.001058 mm Right).

TWO SHAPES, OPPOSITE SIGNS. They encode different beliefs about what is
wrong, and only measurement separates them.

  CAP_OUT   Thumb influence below the 0.35 digit cut is capped and the
            remainder handed back to whatever already carries that
            vertex. Belief: thumb weight has bled into palm flesh that
            should not move.

  THENAR_IN Palm flesh near the thumb metacarpal is GIVEN thumb
            influence, ramped down with distance from the bone. Belief:
            the thenar mass should travel with the thumb and currently
            does not, so the thumb swings into a rigid wall.

The second belief is the anatomical one. In a real hand the thenar
eminence moves with the thumb; it does not stand still and get hit. The
measured offenders say the same thing: the heaviest are PURE-PALM
vertices at `Hand` weight 1.0, which do not move at all.

WHAT A CANDIDATE MUST NOT DO. Reducing collar crossings by breaking the
pinch would be trading the thing z25 delivered for the thing it located,
so the minimum evaluated pad gap is scored beside the crossings and any
candidate that pushes it above 5 mm is refused whatever else it achieves.

Usage:
    python -m tools.af.z21_collar_override            # both shapes
    python -m tools.af.z21_collar_override --shape thenar_in
    python -m tools.af.z21_collar_override --merged   # 44/42 frames
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

from factory.motion import lbs
from factory.motion import pinchcontinuity as cont
from factory.motion import pinchfeasibility as pf

LEAD = pathlib.Path("C:/Projects/vrchat-avatar-factory/builds/_lead/z25")
REPO = pathlib.Path(__file__).resolve().parents[2]
DEFORM = LEAD / "deformation-20260907T000000Z" / "deform-probe.json"

CUT = 0.35
PINCH_CEILING_MM = 5.0


def _load():
    return (
        json.loads((LEAD / "posed-hand.json").read_bytes()),
        json.loads(DEFORM.read_bytes()),
        json.loads((REPO / "docs/r14/evidence/z24-pad-coordinates/"
                    "pad-coordinates.json").read_bytes()),
        json.loads((REPO / "tests/fixtures/motion/"
                    "zyvrax-thumb-pinch-geometry-8.4.0.json").read_bytes()),
        json.loads((LEAD / "candidate-config.json").read_bytes()),
        json.loads((REPO / "docs/r14/evidence/z25-evaluated-refinement/"
                    "collar-allowance.json").read_bytes()),
    )


def _point_segment(point, head, tail):
    """Distance from a point to a bone segment, via the segment pair."""
    return cont.segment_distance(point, point, head, tail)


def _thumb_bones(side):
    return (f"{side}ThumbProximal", f"{side}ThumbIntermediate",
            f"{side}ThumbDistal")


def cap_out(weights, subject, side, chains, strength):
    """Cap thumb influence below the cut; hand it back proportionally.

    The remainder goes to the vertex's OTHER existing influences in
    proportion, not uniformly to the hand -- dumping it all on `Hand`
    sharpens the boundary between moving flesh and a rigid wall, which
    the flat-cap sweep showed getting WORSE on the Right past cap 0.40.
    """
    fractions = subject["vertex_fraction"]
    thumb = set(_thumb_bones(side))
    hand = f"{side}Hand"
    out, touched = {}, 0
    for vertex, row in weights.items():
        fraction = fractions.get(vertex)
        mass = sum(w for b, w in row.items() if b in thumb)
        if mass <= 0.0 or fraction is None or float(fraction) >= CUT:
            out[vertex] = dict(row)
            continue
        # Graded, not a step: full effect at the palm, none at the cut.
        ramp = 1.0 - (float(fraction) / CUT)
        cap = mass * (1.0 - strength * max(0.0, min(1.0, ramp)))
        if cap >= mass:
            out[vertex] = dict(row)
            continue
        freed = mass - cap
        scale = (cap / mass) if mass > 0 else 0.0
        new = {b: (w * scale if b in thumb else w) for b, w in row.items()}
        others = {b: w for b, w in new.items() if b not in thumb and w > 0.0}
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


def thenar_in(weights, subject, side, chains, strength, radius_mm=18.0):
    """Give palm flesh near the thumb metacarpal thumb influence.

    Ramped down with distance from the bone, so it is a region, not a
    step. Pad vertices are never touched: the pinch surface is not the
    thenar and must not be dragged.
    """
    regions = subject["vertex_region"]
    rest = [f for f in subject["frames"] if float(f["frac"]) == 0.0][0]
    positions = {int(v): tuple(p) for v, p in rest["positions_mm"].items()}
    metacarpal = chains["Thumb"][0]
    head = (float(metacarpal["head_palm"]["F"]),
            float(metacarpal["head_palm"]["S"]),
            float(metacarpal["head_palm"]["N"]))
    tail = (float(metacarpal["tail_palm"]["F"]),
            float(metacarpal["tail_palm"]["S"]),
            float(metacarpal["tail_palm"]["N"]))
    proximal = f"{side}ThumbProximal"
    thumb = set(_thumb_bones(side))
    out, touched = {}, 0
    for vertex, row in weights.items():
        if regions.get(vertex) != "palm":
            out[vertex] = dict(row)
            continue
        point = positions.get(vertex)
        if point is None:
            out[vertex] = dict(row)
            continue
        distance = _point_segment(point, head, tail)
        if distance >= radius_mm:
            out[vertex] = dict(row)
            continue
        share = strength * (1.0 - distance / radius_mm)
        already = sum(w for b, w in row.items() if b in thumb)
        want = max(already, min(1.0, share))
        if want <= already:
            out[vertex] = dict(row)
            continue
        deficit = want - already
        others = {b: w for b, w in row.items() if b not in thumb and w > 0.0}
        total_other = sum(others.values())
        if total_other <= 0.0:
            out[vertex] = dict(row)
            continue
        new = dict(row)
        for bone in others:
            new[bone] -= deficit * (others[bone] / total_other)
        new[proximal] = new.get(proximal, 0.0) + deficit
        total = sum(new.values())
        out[vertex] = {b: w / total for b, w in new.items() if w > 1e-12}
        touched += 1
    return out, touched


SHAPES = {"cap_out": cap_out, "thenar_in": thenar_in}


def build_subject(side, coarse, refined, pads, geom, cfg, merged):
    subject = pf.from_probe_documents(
        coarse, pads, side, {}, probe_sha256="a" * 64, pads_sha256="b" * 64,
        opposition_facts={}, opposition_thresholds={"gate_eligible": False})
    chains = geom["sides"][side]["rest_chain_palm_mm"]
    subject["vertex_fraction"] = pf.derive_vertex_fractions(subject, chains)
    if merged:
        other = pf.from_probe_documents(
            refined, pads, side, {}, probe_sha256="c" * 64,
            pads_sha256="b" * 64, opposition_facts={},
            opposition_thresholds={"gate_eligible": False},
            candidate_id=f"{side.lower()}-current")
        other["vertex_fraction"] = subject["vertex_fraction"]
        subject = pf.merge_evaluated_subjects(subject, other)
    joints = cont.hand_joints(chains, cfg[side], cfg["finger_table"])
    return subject, chains, joints


def score(subject, joints, weights, allowance, side):
    regions = subject["vertex_region"]
    fractions = subject["vertex_fraction"]
    faces = subject["faces"]
    thumb_pad = subject["thumb_pad_vertices"]
    index_pad = subject["index_pad_vertices"]
    rest = [f for f in subject["frames"] if float(f["frac"]) == 0.0][0]
    rest_positions = {int(v): tuple(p) for v, p in
                      rest["positions_mm"].items()}
    counts = collections.Counter()
    min_gap = None
    for frame in subject["frames"]:
        placed, _ = lbs.skin(rest_positions, weights, joints,
                             float(frame["frac"]), side)
        measured = pf.analyse_collisions(faces, placed, regions, fractions)
        for row in measured["intersections"]:
            counts[pf.classify_against_collar(row, allowance)["verdict"]] += 1
        gap = min(cont._distance(placed[a], placed[b])
                  for a in thumb_pad for b in index_pad)
        min_gap = gap if min_gap is None else min(min_gap, gap)
    return counts, min_gap


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="z21-collar-override")
    parser.add_argument("--shape", choices=sorted(SHAPES), action="append")
    parser.add_argument("--strength", type=float, action="append")
    parser.add_argument("--radius-mm", type=float, default=18.0)
    parser.add_argument("--merged", action="store_true")
    args = parser.parse_args(argv)
    shapes = args.shape or sorted(SHAPES)
    strengths = args.strength or [0.25, 0.5, 0.75, 1.0]

    coarse, deform, pads, geom, cfg, allow = _load()
    refined = deform
    for side in ("Left", "Right"):
        subject, chains, joints = build_subject(
            side, coarse, refined, pads, geom, cfg, args.merged)
        ids = [int(v) for v in deform["sides"][side]["vertex_ids"]]
        base = {v: dict(r) for v, r in
                zip(ids, deform["sides"][side]["deform_weights"])}
        allowance = allow["sides"][side]
        print(f"=== {side}  ({len(subject['frames'])} frames)")
        counts, gap = score(subject, joints, base, allowance, side)
        print(f"  {'BASELINE':22s} outside={counts['FORBIDDEN_OUTSIDE_COLLAR']:5d}"
              f"  above_cut={counts['FORBIDDEN_ABOVE_CUT']:4d}"
              f"  allowed={counts['ALLOWED_SEAM']:6d}"
              f"  min_pad_gap={gap:.4f} mm")
        for shape in shapes:
            for strength in strengths:
                weights, touched = SHAPES[shape](
                    base, subject, side, chains, strength,
                    **({"radius_mm": args.radius_mm}
                       if shape == "thenar_in" else {}))
                counts, gap = score(subject, joints, weights, allowance, side)
                verdict = "" if gap <= PINCH_CEILING_MM else "  PINCH BROKEN"
                print(f"  {shape}@{strength:<4g} v={touched:<4d}      "
                      f"outside={counts['FORBIDDEN_OUTSIDE_COLLAR']:5d}"
                      f"  above_cut={counts['FORBIDDEN_ABOVE_CUT']:4d}"
                      f"  allowed={counts['ALLOWED_SEAM']:6d}"
                      f"  min_pad_gap={gap:.4f} mm{verdict}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
