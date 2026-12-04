"""What a seed actually buys, measured instead of assumed.

THE QUESTION THIS MODULE EXISTS TO ANSWER. An external prior with an
UNVERIFIED licence may "initialise and cross-check" and may never
decide. That sentence is only enforceable if somebody measures what
initialising a solver DOES. ``thumbsolve.solve_pinch`` takes the
problem's ``thumb_axis`` as the starting point of its axis search for
every regime except ``curl_only``, so a seed is not inert: it chooses
where a non-convex search begins.

THE MEASUREMENT, on ``zyvrax-thumb-pinch-geometry-8.4.0.json``, 48
deterministic seeds spread over the sphere, ``gate_constrained=True``:

* FEASIBILITY barely moves. ``reorient_root`` reaches 0.0000 mm from
  48 of 48 seeds on both sides; ``curl_and_axis`` clears 5 mm from 48 of
  48 on the Left and 46 of 48 on the Right.
* THE ANSWER MOVES ENORMOUSLY. Among solutions that all reach the
  target, the elected axis spreads up to 83 degrees, the root rotation
  ``reorient_root`` proposes ranges from 3.3 to 222.2 degrees in
  magnitude, and O1 -- the opposition angle of the resulting thumb --
  ranges from 30.00 to 80.19 degrees.

So a seed cannot decide WHETHER the pinch is reachable, and it entirely
decides WHICH RIG EDIT comes back. Reading a solved axis or a solved
root rotation off a seeded solve and building it is the prior deciding,
by the back door, and no licence review would ever see it happen. That
is the finding, and it is why this lane declines to seed the solver from
the external model even where the model's numbers exist.

WHAT IS WELL-POSED IS THE PAD. Under anatomically corresponding seeds
(the pseudo-vector mirror, :func:`factory.handref.frames.mirror_pseudo`)
the two sides' pads land in the same anatomical place to 0.000 mm on 47
of 48 pairs for both regimes, while the axes they used differ by up to
68 degrees and the root rotations by up to 238 degrees. HANDEDNESS IS
THEREFORE VERIFIED BY WHERE THE PAD TRAVELS, never by comparing signs:
the signs disagree between two solutions that put the thumb in exactly
the same place.

Nothing here opens a .blend. Every gap below is a MODEL output, so a
0.0000 here is FEASIBILITY and never a pinch result.

HOW FAR THE MODEL IS FROM BLENDER, corrected 2026-09-04. This module used
to say 5.6045 mm, against Blender's 52.7458. Both halves of that were
measured against the wrong thing: 5.6045 compares the model to the
six-way signed palm cardinal `thumbsolve.elect_curl_axis` elects, not to
the hinge Blender actually drove, and 52.7458 itself was produced by a
driver 11.264 deg off the declared axis.

Measured against the hinge Blender does drive, the model is **0.7214 mm**
away -- and it reproduces the whole 7.1 mm move between the declared axis
and the brute cardinal to **0.0106 mm** on both hands, which is what
licenses using it to compare axes at all. Confirmed by a pre-registered
prediction: 46.13 +/- 0.2 predicted on an axis the model had never been
checked against, 46.0856 measured.

The overstatement mattered. 5.6045 mm of apparent model error would have
swamped the 7.1 mm the axis comparison exists to explain.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Sequence

from factory.motion import thumbsolve as ts

from .frames import angle_between_deg, mirror_pseudo, mirror_true

Vec = tuple[float, float, float]


def fibonacci_axes(n: int = 48) -> tuple[Vec, ...]:
    """``n`` unit vectors spread evenly over the sphere. Deterministic.

    A random sweep would make every number here unrepeatable, and an
    axis-aligned sweep would test only the directions somebody already
    had in mind.
    """
    if n < 1:
        raise ValueError("n must be positive")
    out: list[Vec] = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        z = 1.0 - (2.0 * i + 1.0) / n
        r = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        out.append((r * math.cos(theta), r * math.sin(theta), z))
    return tuple(out)


def posed_chain(problem: ts.PinchProblem,
                solution: ts.ThumbSolution) -> ts.RestChain:
    """The rest chain a solution actually poses, root edits included.

    Rebuilt through ``thumbsolve.reoriented`` in the same F-then-S-then-N
    order ``solve_pinch`` uses, so this is the solver's own transform
    rather than a second implementation of it. A test asserts that the
    tip recomputed from here reproduces the solver's own
    ``solved_gap_mm``; if that ever drifts, this function is wrong and
    not the solver.
    """
    chain = problem.thumb
    rot = tuple(float(v) for v in solution.root_rotation_deg)
    off = tuple(float(v) for v in solution.root_offset_mm)
    if rot == (0.0, 0.0, 0.0) and off == (0.0, 0.0, 0.0):
        return chain
    for axis, deg in ((ts.PALM_F, rot[0]), (ts.PALM_S, rot[1]),
                      (ts.PALM_N, rot[2])):
        chain = ts.reoriented(chain, axis, deg)
    if off != (0.0, 0.0, 0.0):
        chain = ts.reoriented(chain, ts.PALM_F, 0.0, off)
    return chain


def pad_travel(problem: ts.PinchProblem,
               solution: ts.ThumbSolution) -> dict:
    """Where the thumb pad ends up, and how far it moved to get there.

    Both in palm millimetres about the knuckle-row centroid. ``tip`` is
    the quantity that decides a pinch; ``travel`` is tip minus the
    UNPOSED rest tip, so it is the motion a viewer would see.

    This is the instrument for verifying handedness. Comparing axis
    signs across sides compares two arbitrary members of a large family
    of solutions that all put the pad in the same place; comparing the
    pad compares the thing the user sees.
    """
    chain = posed_chain(problem, solution)
    tip = ts.chain_tip(chain, solution.thumb_axis, solution.thumb_angles_deg)
    rest = problem.thumb.rest_tip
    return {
        "tip_palm_mm": tuple(tip),
        "travel_palm_mm": tuple(t - r for t, r in zip(tip, rest)),
        "gap_to_target_mm": math.dist(tip, problem.finger_tip()),
    }


def _spread(values: Sequence[float]) -> dict:
    vals = sorted(float(v) for v in values)
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "min": vals[0],
        "median": vals[len(vals) // 2],
        "max": vals[-1],
    }


def seed_sensitivity(problem: ts.PinchProblem, regime: str,
                     seeds: Sequence[Sequence[float]] | None = None,
                     gate_constrained: bool = True) -> dict:
    """Solve one problem from many starting axes and report the spread.

    The output separates the two questions that a single "it solves to
    0.0000" hides:

    ``feasibility`` -- how many seeds reach the 5 mm limit at all. This
    is a property of the rig, and a seed barely moves it.

    ``answer_spread`` -- how much the SOLUTION varies across the seeds
    that succeeded: the elected axis, the proposed root rotation, and
    the opposition facts of the resulting thumb. This is the seed's real
    influence, and on this rig it is large.
    """
    if seeds is None:
        seeds = fibonacci_axes()
    rows = []
    for seed in seeds:
        sol = ts.solve_pinch(replace(problem, thumb_axis=tuple(
            float(x) for x in seed)), regime,
            gate_constrained=gate_constrained)
        rows.append({
            "seed": tuple(float(x) for x in seed),
            "solved_gap_mm": sol.solved_gap_mm,
            "meets_limit": sol.meets_limit,
            "thumb_axis": tuple(sol.thumb_axis),
            "thumb_angles_deg": tuple(sol.thumb_angles_deg),
            "root_rotation_deg": tuple(sol.root_rotation_deg),
            "opposition_facts": dict(sol.opposition_facts),
        })

    ok = [r for r in rows if r["meets_limit"]]
    reference = ok[0]["thumb_axis"] if ok else None
    axis_spread = [angle_between_deg(reference, r["thumb_axis"])
                   for r in ok] if reference else []
    rot_mag = [math.sqrt(sum(v * v for v in r["root_rotation_deg"]))
               for r in ok]
    o1 = [r["opposition_facts"]["thumb_opposition_deg"] for r in ok]
    o3 = [r["opposition_facts"]["thumb_base_proximal_fraction"] for r in ok]
    o4 = [r["opposition_facts"]["thumb_flexion_plane_deg"] for r in ok]
    return {
        "regime": regime,
        "side": problem.side,
        "gate_constrained": gate_constrained,
        "seeds": len(rows),
        "feasibility": {
            "meets_limit": len(ok),
            "of": len(rows),
            "worst_gap_mm": max(r["solved_gap_mm"] for r in rows),
            "best_gap_mm": min(r["solved_gap_mm"] for r in rows),
            "limit_mm": ts.PINCH_GAP_LIMIT_MM,
        },
        "answer_spread": {
            "axis_deg_from_first_solution": _spread(axis_spread),
            "root_rotation_magnitude_deg": _spread(rot_mag),
            "o1_thumb_opposition_deg": _spread(o1),
            "o3_base_proximal_fraction": _spread(o3),
            "o4_flexion_plane_deg": _spread(o4),
        },
        "caveat": (
            "every gap here is a MODEL output, so a 0.0000 is feasibility "
            "and never a pinch result. Against the hinge Blender actually "
            "drives the model is 0.7214 mm away, and it reproduces the "
            "7.1 mm move between the declared axis and the brute cardinal "
            "to 0.0106 mm. The 5.6045 mm this caveat used to quote was "
            "measured against a different axis and overstated the error "
            "roughly eightfold"),
        "rows": rows,
    }


def mirror_pair_sensitivity(left: ts.PinchProblem, right: ts.PinchProblem,
                            regime: str,
                            seeds: Sequence[Sequence[float]] | None = None,
                            gate_constrained: bool = True) -> dict:
    """Solve both sides from ANATOMICALLY CORRESPONDING seeds.

    The Right seed is :func:`~factory.handref.frames.mirror_pseudo` of
    the Left one, because a curl axis is a pseudo-vector. Using the same
    numeric triple on both sides -- the componentwise mistake -- is
    measured here too: on this rig it costs two of forty-eight Right
    solves, which fail at up to 27.0126 mm against a 5 mm limit while
    their correctly mirrored partners reach 0.0000.

    Reports, per seed pair: whether the two solved AXES satisfy
    ``reflect_S(axis_Right) == -axis_Left``, whether the two root
    rotations mirror, and -- the one that matters -- whether the two
    PADS land in the same anatomical place.
    """
    if seeds is None:
        seeds = fibonacci_axes()
    rows = []
    for seed in seeds:
        kL = tuple(float(x) for x in seed)
        kR = mirror_pseudo(kL)
        sL = ts.solve_pinch(replace(left, thumb_axis=kL), regime,
                            gate_constrained=gate_constrained)
        sR = ts.solve_pinch(replace(right, thumb_axis=kR), regime,
                            gate_constrained=gate_constrained)
        travelL = pad_travel(left, sL)
        travelR = pad_travel(right, sR)
        mirrored_rot = (-sL.root_rotation_deg[0], sL.root_rotation_deg[1],
                        -sL.root_rotation_deg[2])
        rows.append({
            "seed_left": kL,
            "seed_right": kR,
            "gap_left_mm": sL.solved_gap_mm,
            "gap_right_mm": sR.solved_gap_mm,
            "axis_mirror_residual_deg": angle_between_deg(
                mirror_true(sR.thumb_axis),
                tuple(-x for x in sL.thumb_axis)),
            "root_rotation_mirror_residual_deg": max(
                abs(a - b) for a, b in zip(mirrored_rot,
                                           sR.root_rotation_deg)),
            "pad_mirror_residual_mm": max(
                abs(a - b) for a, b in zip(mirror_true(
                    travelR["tip_palm_mm"]), travelL["tip_palm_mm"])),
            "travel_left_palm_mm": travelL["travel_palm_mm"],
            "travel_right_palm_mm": travelR["travel_palm_mm"],
        })
    return {
        "regime": regime,
        "gate_constrained": gate_constrained,
        "pairs": len(rows),
        "axis_mirror_residual_deg": _spread(
            [r["axis_mirror_residual_deg"] for r in rows]),
        "root_rotation_mirror_residual_deg": _spread(
            [r["root_rotation_mirror_residual_deg"] for r in rows]),
        "pad_mirror_residual_mm": _spread(
            [r["pad_mirror_residual_mm"] for r in rows]),
        "pairs_whose_pad_mirrors_within_0p01mm": sum(
            1 for r in rows if r["pad_mirror_residual_mm"] <= 0.01),
        "rows": rows,
    }


if __name__ == "__main__":  # pragma: no cover - a reading aid, not a gate
    import argparse
    import json as _json
    from pathlib import Path as _Path

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fixture", help="a frozen thumb-pinch geometry document")
    ap.add_argument("--seeds", type=int, default=48)
    ap.add_argument("--regimes", default="curl_and_axis,reorient_root")
    a = ap.parse_args()

    doc = _json.loads(_Path(a.fixture).read_text(encoding="utf-8"))
    seeds = fibonacci_axes(a.seeds)
    left = ts.problem_from_geometry(doc, "Left")
    right = ts.problem_from_geometry(doc, "Right")
    out = {"fixture": a.fixture, "seeds": a.seeds,
           "provenance": doc.get("provenance", {}),
           "per_side": {}, "mirror_pairs": {}}
    for _regime in a.regimes.split(","):
        for _side, _problem in (("Left", left), ("Right", right)):
            row = seed_sensitivity(_problem, _regime, seeds)
            row.pop("rows")
            out["per_side"].setdefault(_regime, {})[_side] = row
        pair = mirror_pair_sensitivity(left, right, _regime, seeds)
        pair.pop("rows")
        out["mirror_pairs"][_regime] = pair
    print(_json.dumps(out, indent=1))
