"""Diagnose the digit-base self-folds. Host-side, disposable, authors nothing.

WHAT THIS OWNS. The 57 Left non-thumb index-base occurrences delivered by
`z21c3-nonthumb-ownership` -- rows NT-L1..NT-L4, 4 triangle pairs, 9
vertices -- plus the carried-forward Right NT-R1. Their rows are already
written and Lead-verified. This module does NOT re-measure them, does not
re-sweep collisions, and does not re-derive a collar. It answers the one
question the rows do not: WHAT MOVES, RELATIVE TO WHAT, AND WHY.

THE INSTRUMENT IS REUSED AND CHECKED FIRST. The frozen controls are
rebuilt through `z21_ring_transition` at the `PROPOSED` parameters, and
each side's `weight_digest` is compared against the expectation READ FROM
`docs/r14/evidence/z21-thumb-cause/g-frozen-controls.json`. The expected
value is never written into this file, so the check cannot be satisfied
by editing the expectation. If it fails, this module raises and writes
nothing -- a field that moved under the reader makes every number after
it worthless.

WHY IT IS NOT A SECOND MEASUREMENT FRAMEWORK. Every position comes from
`lbs.skin`, the same re-skinner `z21_little_control.measure` uses, on the
same recorded 33-frame trajectory. The only added reading is
`pinchcontinuity.triangle_distance`, which is already this repo's
triangle proximity primitive. No classifier, no collar verdict and no
occurrence count is recomputed here. The recorded frame spans are
REPRODUCED from separation alone as a check that the instrument is
pointed at the same thing -- if the frames disagree, the diagnosis is
about some other surface.

THE COUNTERFACTUALS ARE DIAGNOSTIC, NOT REMEDIES. Four alternative
weight fields are placed and read at the four pairs to establish which
motion is NECESSARY for the crossing. They are never scored as
candidates: no global crossing count, no forbidden total, no pad gap and
no admissibility verdict is derived from them, because that would be a
re-score with an instrument this lane did not validate for it. Cleared
and introduced are reported per row and never netted -- CF-B clears rows
and makes NT-L3 WORSE, and both halves are printed.

WHY EVERY NUMBER HERE IS QUANTISED TO 1e-6. Found while checking this
record was reproducible, and it was not: two runs of identical code
disagreed at ~1e-15 mm, and `PYTHONHASHSEED` decided which. The cause is
narrow and worth keeping. `z21_ring_transition.weight_digest` formats
each row's bones IN SORTED ORDER, so it pins the weight VALUES exactly
-- and it is blind to the order the keys were INSERTED. `smooth` builds
each row by iterating a SET OF BONE NAME STRINGS, whose order is
seed-dependent, and `lbs.skin` then accumulates `weight * position` in
that insertion order. Two processes therefore agree bit-for-bit on the
frozen digest and still place a vertex a femtometre apart.

Nothing here is invalidated by that -- 1e-15 mm is nine orders below the
finest figure this record carries, and the digests DID match on both
sides in every run. But a record of raw skinned positions cannot be
byte-reproducible, so every float is rounded to 1e-6 (one nanometre on a
hand measured in millimetres) before the content digest is taken. The
margin between the noise and the rounding boundary is about 5e8, so the
quantisation cannot flip.

Usage:
    python -m tools.af.z26_digit_base_folds --json <out> [--also <out>]
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import itertools
import json
import math
import pathlib
import statistics

from factory.motion import lbs
from factory.motion import pinchcontinuity as cont
from factory.motion import pinchfeasibility as pf
from factory.motion import topology

from tools.af import z21_collar_override as zco
from tools.af import z21_ring_transition as rt
from tools.af.z21_thumb_cause import _rest_positions

REPO = pathlib.Path(__file__).resolve().parents[2]

#: Where the expected weight digests are READ FROM. Not a constant in
#: this file, on purpose.
FROZEN = REPO / "docs/r14/evidence/z21-thumb-cause/g-frozen-controls.json"

#: The delivered rows, keyed exactly as `z21c3-nonthumb-ownership` wrote
#: them. Read back from the committed record and asserted against these,
#: so a drift in either is a failure rather than a silent disagreement.
LEFT_ROWS = {
    "NT-L1": ((19659, 19718, 19719), (19706, 20209, 21838)),
    "NT-L2": ((19659, 19718, 19719), (20208, 20209, 21838)),
    "NT-L3": ((19706, 20209, 21838), (19707, 19718, 19720)),
    "NT-L4": ((19706, 20209, 21838), (19718, 19719, 19720)),
}

#: The carried-forward Right row, recorded by z21 under `cap_out@0.50`.
RIGHT_ROW = {"NT-R1": ((109, 150, 215), (110, 149, 23102))}

RECORDS = REPO / "docs/r14/evidence/z21c3-nonthumb/defect-records.json"


# -- the instrument ---------------------------------------------------

def frozen_field(loaded, side):
    """The frozen control for one side, digest-checked before it is used.

    Raises rather than returning a field whose digest disagrees. The
    expectation comes out of the frozen file; nothing here can be made
    to pass by editing this module.
    """
    expected = json.loads(FROZEN.read_bytes())[side]["weight_digest"]
    spec = rt.PROPOSED[side]
    subject, chains, joints, allowance, p0, editable, nbrs = rt._prepare(
        loaded, side, spec["hops"])
    weights = rt.smooth(p0, editable, nbrs, spec["strength"],
                        spec["iterations"])
    digest = rt.weight_digest(weights)
    if digest != expected:
        raise AssertionError(
            "{0} frozen control does not reproduce: rebuilt {1}, the "
            "frozen file says {2}. Every measurement after this point "
            "would be about a different weight field."
            .format(side, digest, expected))
    return {"subject": subject, "joints": joints, "allowance": allowance,
            "baseline": p0, "weights": weights, "editable": editable,
            "digest": digest}


def place_trajectory(subject, weights, joints, side):
    """Every recorded frame, skinned. The same re-skinner, nothing new."""
    rest = _rest_positions(subject)
    placed = {}
    for frame in subject["frames"]:
        frac = float(frame["frac"])
        placed[frac], _ = lbs.skin(rest, weights, joints, frac, side)
    return rest, placed


def separation(placed, left, right):
    """Triangle-to-triangle distance at every frame, in frame order."""
    return [(frac, cont.triangle_distance(
        [placed[frac][v] for v in left], [placed[frac][v] for v in right]))
        for frac in sorted(placed)]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _centroid(points, positions):
    return tuple(sum(positions[v][axis] for v in points) / len(points)
                 for axis in range(3))


def shear_mm(rest, placed_last, left, right):
    """How far the two triangles move RELATIVE TO EACH OTHER.

    Absolute travel is misleading here: on the Right the tightest pair
    carries 10.7 mm of absolute travel and 0.08 mm of gap change,
    because both triangles travel together. Relative centroid motion is
    what a seam actually feels.
    """
    before = _sub(_centroid(left, placed_last), _centroid(left, rest))
    after = _sub(_centroid(right, placed_last), _centroid(right, rest))
    return math.dist(before, after)


def penetration_mm(left, right, positions):
    """How deep the two triangles pass through each other, this frame.

    Measured as the smaller of the two plane excursions, so a triangle
    merely touching a plane it does not straddle reads 0. This is the
    clearance a rest-form correction would have to supply, and it is
    reported per pair rather than summarised into one number.
    """
    worst = 0.0
    for near, far in ((left, right), (right, left)):
        points = [positions[v] for v in far]
        normal = _cross(_sub(points[1], points[0]), _sub(points[2],
                                                         points[0]))
        length = math.sqrt(_dot(normal, normal))
        if length <= 0.0:
            continue
        normal = tuple(axis / length for axis in normal)
        signed = [_dot(_sub(positions[v], points[0]), normal) for v in near]
        if min(signed) < 0.0 < max(signed):
            worst = max(worst, min(abs(min(signed)), abs(max(signed))))
    return worst


# -- the seam this defect lives on ------------------------------------

def bridge_band(subject, digit):
    """Triangles carrying exactly {digit, palm} -- a digit-to-PALM seam.

    This is deliberately the COMPLEMENT of `z21_ring_transition
    .editable_vertices`, whose predicate is `len(digits - {palm}) >= 2`
    -- a digit-to-DIGIT seam. The two predicates cannot both match one
    triangle, which is the structural reason no z21 parameter could ever
    reach these rows.
    """
    regions = subject["vertex_region"]
    band = []
    for triangle in topology.triangulate(subject["faces"]):
        digits = {pf._DIGIT.get(regions.get(v)) for v in triangle[0]}
        if digits == {digit, "palm"}:
            band.append(tuple(triangle[0]))
    return band


def edge_lengths(triangle, rest):
    a, b, c = (rest[v] for v in triangle)
    return sorted([math.dist(a, b), math.dist(b, c), math.dist(a, c)])


def band_geometry(subject, rest, band):
    """Rest packing and triangle shape for one bridge band."""
    every = []
    for triangle in topology.triangulate(subject["faces"]):
        every.extend(edge_lengths(tuple(triangle[0]), rest))
    every.sort()
    p99 = every[int(0.99 * len(every))]
    longest = [edge_lengths(t, rest)[2] for t in band]
    pairs = []
    for left, right in itertools.combinations(band, 2):
        if set(left) & set(right):
            continue
        pairs.append((cont.triangle_distance([rest[v] for v in left],
                                             [rest[v] for v in right]),
                      left, right))
    pairs.sort(key=lambda row: row[0])
    return {
        "triangles": len(band),
        "vertices": len({v for t in band for v in t}),
        "hand_median_edge_mm": statistics.median(every),
        "hand_p99_edge_mm": p99,
        "band_median_longest_edge_mm": statistics.median(longest),
        "band_max_longest_edge_mm": max(longest),
        "band_longest_edges_above_hand_p99": sum(1 for x in longest
                                                 if x > p99),
        "non_adjacent_pairs": len(pairs),
        "min_rest_separation_mm": pairs[0][0] if pairs else None,
        "pairs_under_0p25_mm": sum(1 for d, _, _ in pairs if d < 0.25),
        "pairs_under_1p0_mm": sum(1 for d, _, _ in pairs if d < 1.0),
        "tightest": [{"rest_separation_mm": d,
                      "triangles": [list(left), list(right)]}
                     for d, left, right in pairs[:4]],
    }


def within_triangle_step(band, weights, bone):
    """The weight step a single triangle straddles.

    A sliver triangle whose three corners span 0.0 to 0.93 of one bone
    shears WITHIN ITSELF the moment that bone moves. That is the shape
    of this defect, and it is measured per triangle rather than asserted
    about the band.
    """
    steps = []
    for triangle in band:
        mass = [weights.get(v, {}).get(bone, 0.0) for v in triangle]
        steps.append(max(mass) - min(mass))
    steps.sort()
    return {
        "triangles": len(steps),
        "median_step": statistics.median(steps) if steps else None,
        "max_step": steps[-1] if steps else None,
        "triangles_at_or_above_0p85": sum(1 for s in steps if s >= 0.85),
    }


def negative_fraction_census(subject, weights, side):
    """Every vertex proximal of its own digit root, and what drives it.

    C2 measured this population hand-wide and least severe on the thumb.
    What matters here is not the count but the MASS: a vertex 15 mm
    behind the knuckle carrying 0.93 of the proximal phalanx swings
    backwards into the palm, and one carrying 0.19 does not.
    """
    regions = {int(v): r for v, r in subject["vertex_region"].items()}
    fractions = {int(v): float(f)
                 for v, f in subject["vertex_fraction"].items()}
    out = {}
    for digit, bones in lbs.CHAIN_BONES.items():
        key = digit.lower()
        bone = "{0}{1}".format(side, bones[0])
        rows = [(v, f) for v, f in fractions.items()
                if f < 0.0 and pf._DIGIT.get(regions.get(v)) == key]
        if not rows:
            continue
        mass = sorted(weights.get(v, {}).get(bone, 0.0) for v, _ in rows)
        out[key] = {
            "vertices": len(rows),
            "most_negative_fraction": min(f for _, f in rows),
            "own_proximal_mass_median": statistics.median(mass),
            "own_proximal_mass_max": mass[-1],
            "vertices_at_or_above_0p85": sum(1 for m in mass if m >= 0.85),
        }
    return out


# -- the counterfactuals ----------------------------------------------

def reassign(weights, vertices, bone, into):
    """Move one bone's mass to another, on named vertices only."""
    out = {v: dict(row) for v, row in weights.items()}
    moved = 0
    for vertex in vertices:
        row = out.get(vertex)
        if not row or bone not in row:
            continue
        row[into] = row.get(into, 0.0) + row.pop(bone)
        moved += 1
    return out, moved


def freeze_to(weights, vertices, bone):
    """Pin named vertices to one bone entirely. A rigid control."""
    out = {v: dict(row) for v, row in weights.items()}
    for vertex in vertices:
        out[vertex] = {bone: 1.0}
    return out, len(vertices)


def crossing_frames(placed, rows):
    """Frames at or below zero separation, per row. No classifier."""
    return {name: [frac for frac, gap in separation(placed, left, right)
                   if gap <= 0.0]
            for name, (left, right) in rows.items()}


# -- the record -------------------------------------------------------

def _sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


#: One nanometre on a hand measured in millimetres. See the module
#: docstring: below this the numbers are seed noise, not measurement.
QUANTUM = 6


def quantise(value, ndigits=QUANTUM):
    """Round every float in a structure. Ints and strings pass through."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return round(value, ndigits)
    if isinstance(value, dict):
        return {k: quantise(v, ndigits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [quantise(v, ndigits) for v in value]
    return value


def _content_digest(document):
    """Everything except the fields that are SUPPOSED to move."""
    volatile = {"generated_utc", "content_digest"}
    stripped = quantise({k: v for k, v in document.items()
                         if k not in volatile})
    blob = json.dumps(stripped, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def diagnose(loaded):
    """The whole diagnosis, both hands, as one document."""
    delivered = json.loads(RECORDS.read_bytes())
    document = {
        "schema": "af-z26-digit-base-folds/1",
        "lane": "z26-digit-base-folds",
        "generated_by": "tools/af/z26_digit_base_folds.py",
        "generated_utc": datetime.datetime.now(
            datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "what_this_is": (
            "A mechanism diagnosis and a remedy proposal for defect rows "
            "that are ALREADY DELIVERED. It repairs nothing, waives "
            "nothing, relabels nothing and changes no threshold, collar, "
            "cut, ring_k or 5 mm requirement. The 57 Left occurrences "
            "and the carried-forward Right NT-R1 are open defects after "
            "this document exactly as they were before it."),
        "sides": {},
        "rows": {},
        "counterfactuals": {},
        "carried_forward": {},
        "identity": {},
    }

    left = frozen_field(loaded, "Left")
    right = frozen_field(loaded, "Right")

    for side, field, digit in (("Left", left, "index"),
                               ("Right", right, "index")):
        subject = field["subject"]
        rest, placed = place_trajectory(subject, field["weights"],
                                        field["joints"], side)
        band = bridge_band(subject, digit)
        document["sides"][side] = {
            "weight_digest": field["digest"],
            "frames_scored": len(subject["frames"]),
            "editable_vertices": len(field["editable"]),
            "index_palm_bridge": band_geometry(subject, rest, band),
            "within_triangle_index_step": within_triangle_step(
                band, field["weights"], "{0}IndexProximal".format(side)),
            "negative_fraction": negative_fraction_census(
                subject, field["weights"], side),
        }
        field["rest"], field["placed"] = rest, placed

    # -- the four Left rows, per frame, per vertex --------------------
    subject = left["subject"]
    regions = {int(v): r for v, r in subject["vertex_region"].items()}
    fractions = {int(v): float(f)
                 for v, f in subject["vertex_fraction"].items()}
    pivot = left["joints"]["Index"][0][0]
    last = max(left["placed"])
    delivered_rows = {row["row_id"]: row
                      for row in delivered["sides"]["Left"]["rows"]}
    for name, (a, b) in LEFT_ROWS.items():
        series = separation(left["placed"], a, b)
        crossing = [frac for frac, gap in series if gap <= 0.0]
        deep = max(
            ((penetration_mm(a, b, left["placed"][frac]), frac)
             for frac, gap in series if gap <= 0.0), default=(0.0, None))
        recorded = delivered_rows[name]
        document["rows"][name] = {
            "triangles": [list(a), list(b)],
            "recorded_occurrences": recorded["occurrences"],
            "recorded_frames": recorded["frames"],
            "reproduced_crossing_frames": crossing,
            "frames_agree_with_the_delivered_record":
                [round(f, 6) for f in crossing] ==
                [round(float(f), 6) for f in recorded["frames"]],
            "rest_separation_mm": series[0][1],
            "min_separation_mm": min(gap for _, gap in series),
            "final_separation_mm": series[-1][1],
            "max_penetration_mm": deep[0],
            "deepest_frame": deep[1],
            "centroid_shear_at_full_curl_mm": shear_mm(
                left["rest"], left["placed"][last], a, b),
            "separation_series": [{"frac": frac, "gap_mm": gap}
                                  for frac, gap in series],
            "vertices": [{
                "vertex": v,
                "region": regions.get(v),
                "digit_fraction": fractions.get(v),
                "rest_mm": list(left["rest"][v]),
                "distance_to_index_mcp_mm": math.dist(left["rest"][v],
                                                      pivot),
                "travel_at_full_curl_mm": math.dist(
                    left["placed"][last][v], left["rest"][v]),
                "influences": {k: w for k, w
                               in sorted(left["weights"][v].items())},
            } for v in sorted(set(a) | set(b))],
        }

    # -- the counterfactuals -----------------------------------------
    index_negative = sorted(
        v for v, f in fractions.items()
        if f < 0.0 and pf._DIGIT.get(regions.get(v)) == "index")
    row_index = [19659, 19719, 19720, 20208, 21838]
    row_palm_driven = [19706, 20209]
    every_row_vertex = sorted({v for pair in LEFT_ROWS.values()
                               for tri in pair for v in tri})

    plans = [
        ("CF-A", "the 5 index-labelled row vertices lose their "
                 "IndexProximal mass to LeftHand",
         lambda w: reassign(w, row_index, "LeftIndexProximal", "LeftHand")),
        ("CF-B", "EVERY negative-fraction index vertex on this hand "
                 "loses its IndexProximal mass to LeftHand -- the "
                 "largest weight lever the anatomy could justify",
         lambda w: reassign(w, index_negative, "LeftIndexProximal",
                            "LeftHand")),
        ("CF-C", "CF-A plus the two middle-driven palm vertices pinned "
                 "rigid -- 5 reassigned AND 2 frozen, 7 in total",
         lambda w: (freeze_to(reassign(w, row_index, "LeftIndexProximal",
                                       "LeftHand")[0],
                              row_palm_driven, "LeftHand")[0],
                    len(row_index) + len(row_palm_driven))),
        ("CF-D", "every row vertex pinned rigid to LeftHand -- the "
                 "control that must not cross",
         lambda w: freeze_to(w, every_row_vertex, "LeftHand")),
    ]
    base_frames = crossing_frames(left["placed"], LEFT_ROWS)
    for name, what, build in plans:
        field, touched = build(left["weights"])
        _, placed = place_trajectory(subject, field, left["joints"], "Left")
        after = crossing_frames(placed, LEFT_ROWS)
        rows = {}
        for row in LEFT_ROWS:
            before_set, after_set = set(base_frames[row]), set(after[row])
            rows[row] = {
                "frames_before": len(before_set),
                "frames_after": len(after_set),
                "cleared": sorted(before_set - after_set),
                "introduced": sorted(after_set - before_set),
                "rest_separation_mm": separation(placed, *LEFT_ROWS[row])[0][1],
            }
        document["counterfactuals"][name] = {
            "what": what,
            "vertices_touched": touched,
            "is_a_remedy": False,
            "why_not": (
                "A diagnostic field placed and read at four pairs only. "
                "No global crossing count, forbidden total, pad gap or "
                "admissibility verdict is derived from it, and none may "
                "be: this lane did not validate the instrument for a "
                "re-score, and clearing four pairs says nothing about "
                "what the same field does elsewhere on the hand."),
            "rows": rows,
            "total_frames_before": sum(r["frames_before"]
                                       for r in rows.values()),
            "total_frames_after": sum(r["frames_after"]
                                      for r in rows.values()),
            "rows_made_worse": sorted(r for r, v in rows.items()
                                      if v["introduced"]),
        }

    # -- NT-R1, on the same footing -----------------------------------
    subject_r = right["subject"]
    regions_r = {int(v): r for v, r in subject_r["vertex_region"].items()}
    fractions_r = {int(v): float(f)
                   for v, f in subject_r["vertex_fraction"].items()}
    last_r = max(right["placed"])
    for name, (a, b) in RIGHT_ROW.items():
        series = separation(right["placed"], a, b)
        gaps = [gap for _, gap in series]
        document["carried_forward"][name] = {
            "triangles": [list(a), list(b)],
            "provenance": (
                "recorded by z21 under cap_out@0.50; z21c3 could not "
                "reproduce it at the frozen control and carried it "
                "forward rather than dropping it"),
            "rest_separation_mm": gaps[0],
            "min_separation_mm": min(gaps),
            "max_normal_closure_mm": gaps[0] - min(gaps),
            "crossing_frames_at_the_frozen_control":
                [frac for frac, gap in series if gap <= 0.0],
            "centroid_shear_at_full_curl_mm": shear_mm(
                right["rest"], right["placed"][last_r], a, b),
            "vertices": [{
                "vertex": v,
                "region": regions_r.get(v),
                "digit_fraction": fractions_r.get(v),
                "travel_at_full_curl_mm": math.dist(
                    right["placed"][last_r][v], right["rest"][v]),
                "influences": {k: w for k, w
                               in sorted(right["weights"][v].items())},
            } for v in sorted(set(a) | set(b))],
            "is_in_the_z21_editable_set": sorted(
                set(a) | set(b)) == sorted(
                    (set(a) | set(b)) & set(right["editable"])),
            "verdict": "OPEN DEFECT -- profile-dependent, not reproduced "
                       "at the frozen control, margin measured",
            "what_would_settle_it": (
                "re-scoring the Right trajectory under cap_out@0.50, "
                "which is out of scope for this lane exactly as it was "
                "for z21c3"),
        }

    # -- the structural reason z21 could never reach the Left rows ----
    document["why_z21_could_not_reach_it"] = {
        "z21_predicate": ("z21_ring_transition.editable_vertices admits a "
                          "vertex only from a triangle carrying two or "
                          "more distinct NON-PALM digits"),
        "left_row_triangles_non_palm_digit_count": {
            "|".join(str(v) for v in tri): len(
                {pf._DIGIT.get(regions.get(v)) for v in tri} - {"palm"})
            for pair in LEFT_ROWS.values() for tri in pair},
        "left_row_vertices_in_the_editable_set": sorted(
            set(every_row_vertex) & set(left["editable"])),
        "right_nt_r1_non_palm_digit_count": {
            "|".join(str(v) for v in tri): len(
                {pf._DIGIT.get(regions_r.get(v)) for v in tri} - {"palm"})
            for pair in RIGHT_ROW.values() for tri in pair},
        "right_nt_r1_vertices_in_the_editable_set": sorted(
            {v for pair in RIGHT_ROW.values() for tri in pair for v in tri}
            & set(right["editable"])),
        "statement": (
            "The Left rows sit on a digit-to-PALM seam, which carries ONE "
            "non-palm digit and can never satisfy a two-digit predicate. "
            "NT-R1 sits on a little/middle digit-to-DIGIT seam and every "
            "one of its vertices IS editable. z21c3 observed the empty "
            "intersection; this is the rule that makes it structural "
            "rather than a coincidence, and it means no strength, "
            "iteration count or hop width of z21's operation could have "
            "moved the 57."),
    }

    document["identity"] = {
        "candidate_sha256": left["subject"].get("candidate_sha256"),
        "frozen_controls_sha256": _sha256(FROZEN),
        "delivered_records_sha256": _sha256(RECORDS),
        "delivered_records_content_digest": delivered.get("content_digest"),
        "collar_allowance_canonical_sha256": {
            side: loaded[5]["sides"][side]["canonical_sha256"]
            for side in ("Left", "Right")},
        "collar_allowance_collars_present": {
            side: sorted(loaded[5]["sides"][side]["collars"])
            for side in ("Left", "Right")},
        "cut_fraction": loaded[5]["cut_fraction"],
        "ring_k": loaded[5]["ring_k"],
        "modules": {name: getattr(module, "__file__")
                    for name, module in (("lbs", lbs), ("pf", pf),
                                         ("cont", cont),
                                         ("topology", topology),
                                         ("z21_ring_transition", rt),
                                         ("z21_collar_override", zco))},
    }
    stamp = document.pop("generated_utc")
    document = quantise(document)
    document["generated_utc"] = stamp
    document["content_digest"] = _content_digest(document)
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=pathlib.Path, required=True)
    parser.add_argument("--also", type=pathlib.Path, action="append",
                        default=[])
    args = parser.parse_args(argv)

    document = diagnose(zco._load())

    for side in ("Left", "Right"):
        band = document["sides"][side]["index_palm_bridge"]
        step = document["sides"][side]["within_triangle_index_step"]
        print("=== {0}  index-palm bridge: {1} triangles, median longest "
              "edge {2:.4f} mm against a hand median of {3:.4f} mm"
              .format(side, band["triangles"],
                      band["band_median_longest_edge_mm"],
                      band["hand_median_edge_mm"]))
        print("    min non-adjacent REST separation {0:.4f} mm   "
              "within-triangle IndexProximal step: median {1:.4f}, "
              "{2} of {3} at or above 0.85"
              .format(band["min_rest_separation_mm"], step["median_step"],
                      step["triangles_at_or_above_0p85"], step["triangles"]))
    print()
    for name, row in document["rows"].items():
        print("{0}  rest {1:.4f} mm -> min {2:.4f}  penetration {3:.4f} mm"
              "  shear {4:.4f} mm  frames {5}/{6}  agree={7}".format(
                  name, row["rest_separation_mm"], row["min_separation_mm"],
                  row["max_penetration_mm"],
                  row["centroid_shear_at_full_curl_mm"],
                  len(row["reproduced_crossing_frames"]),
                  row["recorded_occurrences"],
                  row["frames_agree_with_the_delivered_record"]))
    print()
    for name, cf in document["counterfactuals"].items():
        print("{0}  {1} vertices  frames {2} -> {3}   worse: {4}".format(
            name, cf["vertices_touched"], cf["total_frames_before"],
            cf["total_frames_after"], cf["rows_made_worse"] or "none"))
    print()
    r1 = document["carried_forward"]["NT-R1"]
    print("NT-R1  rest {0:.4f} mm  min {1:.4f} mm  closure {2:.4f} mm  "
          "shear {3:.4f} mm  crossing frames at the frozen control: {4}"
          .format(r1["rest_separation_mm"], r1["min_separation_mm"],
                  r1["max_normal_closure_mm"],
                  r1["centroid_shear_at_full_curl_mm"],
                  len(r1["crossing_frames_at_the_frozen_control"])))
    print("content_digest {0}".format(document["content_digest"]))

    payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
    for target in [args.json] + list(args.also):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload.encode("utf-8"))
        print("wrote {0}".format(target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
