"""z27 -- reconcile the three descriptions of "which digit owns this vertex".

    python tools/af/z27_region_label_consistency.py \
        --probe2 <af-posed-hand/2 record> \
        --probe1 <af-posed-hand/1 record> \
        --z21c3  docs/r14/evidence/z21c3-nonthumb/defect-records.json \
        --out    docs/r14/evidence/z27-region-label/reconciliation.json \
        --control-out docs/r14/evidence/z27-region-label/controls.json

HOST LANE. Pure Python, no Blender, no lease, no mutation. It reads
finished records and writes JSON. It never relabels anything and it
never touches a producer.

THE THREE DESCRIPTIONS, AND WHICH OF THEM IS ACTUALLY EXPORTED
--------------------------------------------------------------

  1  RAW vertex-group weights -- what the rig stores. Produced inside
     Blender by `thumbprobe.vertex_weights`. **It has never been
     exported for this candidate.** Every artifact under
     `docs/r14/evidence/` and `builds/_lead/` was searched; the only
     per-vertex weight field that survives a Blender session is (2).
     So a host lane cannot read (1) directly, and this module does not
     pretend to. It CONSTRAINS it instead -- see below.

  2  RENORMALISED DEFORM weights -- `posed_hand_probe._deform_weights`:
     non-deforming groups dropped, the remainder divided by its own
     sum. Exported as `sides.<side>.deform_weights`.

  3  `vertex_region` -- a DOMINANT-influence label at floor 0.5
     (`thumbprobe.PAD_WEIGHT_FLOOR`), assigned first-match-wins over
     `posed_hand_probe.REGIONS` order (thumb, index, middle, little,
     palm). Built from (1), NOT from (2).

Both constants are read out of the producers by AST at run time rather
than restated here, so this instrument cannot quietly drift away from
the code it is auditing.

HOW (1) IS CONSTRAINED WITHOUT BEING READ
-----------------------------------------

Write S_v for the vertex's total RAW mass over deforming groups. Then
`norm[b] = raw[b] / S_v`, and S_v > 0 for every exported row.

The label rule says: for the labelled region R there is a bone b in R
with `raw[b] >= 0.5`, and for every region E EARLIER in REGIONS order
every bone has `raw < 0.5`. Substituting raw = norm * S_v:

    max_{b in R}  norm[b] * S_v  >=  0.5
    max_{b in E}  norm[b] * S_v  <   0.5      for each earlier E

S_v is unknown and positive, so it cancels out of the comparison:

    **max norm over the labelled region must strictly exceed max norm
    over every earlier region.**

That is a falsifiable prediction about the label which needs no raw
data at all. Where it fails, the label cannot be the stated rule
applied to any positive rescaling of the exported weights, and the
disagreement is real rather than an artifact of not having (1).

The two inequalities also bound S_v from both sides, so this module
reports the implied raw-mass interval per vertex. An interval whose
lower end exceeds 1.0 says the raw deform weights on that vertex do NOT
sum to 1 -- which is a fact about (1) recovered entirely from (2)+(3).

THE PRE-REGISTERED FRACTION
---------------------------

`SUBDOMINANT_FRACTION = 0.05`, fixed before any count was computed, and
the full grid `FRACTION_GRID` is reported beside it so the headline
cannot be chosen after the fact.

0.05 is not invented here. It is `factory.motion.topology.WEIGHT_FLOOR`,
whose docstring is "A skin weight below this is not driving anything"
and whose only use is `topology.cross_digit`, "the largest influence
this vertex takes from ANOTHER digit" -- which is exactly the quantity
this lane is measuring.

**It is NOT the floor that builds `vertex_region`.** That floor is
`thumbprobe.PAD_WEIGHT_FLOOR = 0.5`. Reading 0.05 as the label floor
invented a phantom raw-vs-normalised defect in this campaign once
already; the two uses are kept apart deliberately and the label floor
is quoted from the producer, never from here.

WHAT THIS MODULE MAY NOT DO
---------------------------

Correcting a label changes ATTRIBUTION. It must never remove a physical
intersection from the count. Nothing here relabels, reweights, waives
or re-scores anything; every output is a description of a disagreement
and its blast radius, for the Lead to rule on.
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import hashlib
import json
import pathlib
import sys

SCHEMA = "af-z27-region-label/1"
PRODUCER = "tools/af/z27_region_label_consistency.py"

#: PRE-REGISTERED. Fixed before a single count was looked at. See the
#: module docstring for the provenance of the value.
SUBDOMINANT_FRACTION = 0.05

#: PRE-REGISTERED. Reported in full so the headline cannot be tuned.
FRACTION_GRID = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20,
                 0.25, 0.30, 0.40, 0.50)

#: Float-noise guard, not a physical threshold. A margin inside this is
#: reported as a TIE rather than as an order violation, and both counts
#: are published so nothing hides behind it.
ORDER_EPS = 1e-12

PROBE_MODULE = "blender_scripts/qa/posed_hand_probe.py"
FLOOR_MODULE = "blender_scripts/authoring/thumb/thumbprobe.py"


# ---------------------------------------------------------------- utils

def sha256_of(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(pathlib.Path(path).read_bytes())


def write_json(path, doc) -> str:
    """Bytes, never `write_text` -- `write_text` emits CRLF on Windows."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(doc, sort_keys=True, indent=1) + "\n").encode("utf-8")
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


# ------------------------------------------------- constants by AST

def quote_regions(source_path):
    """`REGIONS` out of `posed_hand_probe.py`, in its own order.

    Read from the source rather than imported, because the producer
    imports `bpy` at module scope and a host lane has no Blender. Read
    from the source rather than restated, because a restated constant
    is a constant that can drift.
    """
    tree = ast.parse(pathlib.Path(source_path).read_bytes().decode("utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if "REGIONS" in targets:
            value = ast.literal_eval(node.value)
            return {str(k): tuple(str(s) for s in v)
                    for k, v in value.items()}
    raise LookupError(f"REGIONS not found in {source_path}")


def quote_floor(source_path):
    """`PAD_WEIGHT_FLOOR` out of `thumbprobe.py`."""
    tree = ast.parse(pathlib.Path(source_path).read_bytes().decode("utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if "PAD_WEIGHT_FLOOR" in targets:
            return float(ast.literal_eval(node.value))
    raise LookupError(f"PAD_WEIGHT_FLOOR not found in {source_path}")


# ------------------------------------------------------- the analysis

def region_masses(row, side, regions):
    """Per-region max and sum of the NORMALISED deform weights.

    `max` is the quantity the label rule tests, because the rule tests
    one bone at a time against the floor. `sum` is the quantity a
    physical question wants, because a digit's influence on a vertex is
    carried by its whole chain. They are different numbers and this
    lane keeps both -- collapsing them is how a chain-spread influence
    disappears from a per-bone view.
    """
    maxima, totals = {}, {}
    claimed = set()
    for region, suffixes in regions.items():
        names = [f"{side}{suffix}" for suffix in suffixes]
        claimed.update(names)
        values = [float(row.get(name, 0.0)) for name in names]
        maxima[region] = max(values) if values else 0.0
        totals[region] = sum(values)
    unregioned = {name: float(value) for name, value in row.items()
                  if name not in claimed and float(value) > 0.0}
    return maxima, totals, unregioned


def classify_vertex(label, maxima, totals, unregioned_sum, regions,
                    floor, fraction):
    """Every way this vertex's three descriptions fail to line up.

    Returns the classes, the implied raw-mass interval, and the numbers
    each verdict rests on. A vertex with no class is in AGREEMENT --
    which here means "the exported weights and the label are mutually
    consistent", not "the label is right".
    """
    order = list(regions)
    classes = []
    detail = {}

    if label not in order:
        return ["LABEL_OUTSIDE_REGIONS"], None, {"label": label}

    earlier = order[:order.index(label)]
    m_label = maxima[label]
    worst_earlier, worst_earlier_region = 0.0, None
    for region in earlier:
        if maxima[region] > worst_earlier:
            worst_earlier = maxima[region]
            worst_earlier_region = region

    margin = m_label - worst_earlier
    detail["label_region_max"] = m_label
    detail["worst_earlier_region"] = worst_earlier_region
    detail["worst_earlier_max"] = worst_earlier
    detail["order_margin"] = margin

    if worst_earlier_region is not None:
        if margin < -ORDER_EPS:
            classes.append("ORDER_INFEASIBLE")
        elif abs(margin) <= ORDER_EPS:
            classes.append("ORDER_TIE")

    # S_v is the vertex's total RAW mass over deforming groups.
    scale_lo = (floor / m_label) if m_label > 0.0 else None
    scale_hi = ((floor / worst_earlier)
                if worst_earlier > 0.0 else None)
    detail["implied_raw_deform_sum"] = {
        "lower_inclusive": scale_lo,
        "upper_exclusive": scale_hi,
    }
    if scale_lo is None:
        classes.append("LABEL_REGION_HAS_NO_NORMALISED_MASS")
    elif scale_lo > 1.0:
        classes.append("REQUIRES_RAW_DEFORM_SUM_ABOVE_ONE")

    ranked = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
    detail["aggregate_rank"] = [[name, value] for name, value in ranked]
    if ranked and ranked[0][0] != label:
        classes.append("LABEL_NOT_AGGREGATE_DOMINANT")

    second = [(name, value) for name, value in ranked if name != label]
    second_region, second_mass = (second[0] if second else (None, 0.0))
    detail["second_region"] = second_region
    detail["second_region_mass"] = second_mass
    if second_mass >= fraction:
        classes.append("SUBDOMINANT_REGION_AT_OR_ABOVE_FRACTION")

    detail["unregioned_mass"] = unregioned_sum
    if unregioned_sum >= fraction:
        classes.append("UNREGIONED_MASS_AT_OR_ABOVE_FRACTION")

    return classes, (scale_lo, scale_hi), detail


def analyse_side(side, vertex_ids, vertex_region, deform_weights,
                 regions, floor, fraction=SUBDOMINANT_FRACTION,
                 grid=FRACTION_GRID):
    """Reconcile one hand. Pure; the controls run through this exact path."""
    if not (len(vertex_ids) == len(vertex_region) == len(deform_weights)):
        raise ValueError(
            f"{side}: vertex_ids {len(vertex_ids)}, vertex_region "
            f"{len(vertex_region)} and deform_weights "
            f"{len(deform_weights)} must align exactly")

    rows = []
    label_counts = {}
    class_counts = {}
    subdominant_hist = {f"{f:.2f}": 0 for f in grid}
    unregioned_hist = {f"{f:.2f}": 0 for f in grid}
    second_by_pair = {}
    unregioned_bones = {}
    scale_lo_max = None
    agree = 0

    for vertex, label, row in zip(vertex_ids, vertex_region, deform_weights):
        maxima, totals, unregioned = region_masses(row, side, regions)
        unregioned_sum = sum(unregioned.values())
        for name, value in unregioned.items():
            unregioned_bones[name] = unregioned_bones.get(name, 0) + 1

        classes, scale, detail = classify_vertex(
            label, maxima, totals, unregioned_sum, regions, floor, fraction)

        label_counts[label] = label_counts.get(label, 0) + 1
        for name in classes:
            class_counts[name] = class_counts.get(name, 0) + 1
        if not classes:
            agree += 1

        second_mass = detail.get("second_region_mass", 0.0)
        second_region = detail.get("second_region")
        for f in grid:
            if second_mass >= f:
                subdominant_hist[f"{f:.2f}"] += 1
            if unregioned_sum >= f:
                unregioned_hist[f"{f:.2f}"] += 1
        if second_mass >= fraction and second_region is not None:
            key = f"{label}<-{second_region}"
            second_by_pair[key] = second_by_pair.get(key, 0) + 1

        if scale and scale[0] is not None:
            if scale_lo_max is None or scale[0] > scale_lo_max:
                scale_lo_max = scale[0]

        if classes:
            rows.append({
                "vertex_id": vertex,
                "label": label,
                "classes": sorted(classes),
                "region_max": {k: round(v, 12) for k, v in maxima.items()},
                "region_sum": {k: round(v, 12) for k, v in totals.items()},
                "unregioned": {k: round(v, 12)
                               for k, v in sorted(unregioned.items())},
                "detail": detail,
            })

    # Vertices the 0.5 floor dropped from the surface have no row in the
    # probe at all. Counting the gaps in the id range LOOKS like a bound
    # on that population and is NOT one: these are global mesh indices,
    # and the Right hand's surface starts at id 0, so its "span" covers
    # the whole body. The span is published as a bare fact with the
    # non-conclusion attached, because the tempting reading is wrong.
    span_lo, span_hi = (min(vertex_ids), max(vertex_ids)) if vertex_ids else (0, 0)
    span = span_hi - span_lo + 1 if vertex_ids else 0

    return {
        "vertex_count": len(vertex_ids),
        "label_counts": label_counts,
        "agreeing_vertices": agree,
        "disagreeing_vertices": len(rows),
        "class_counts": class_counts,
        "subdominant_at_or_above": subdominant_hist,
        "unregioned_mass_at_or_above": unregioned_hist,
        "subdominant_pairs_at_headline_fraction": second_by_pair,
        "bones_outside_every_region": unregioned_bones,
        "largest_implied_raw_deform_sum_lower_bound": scale_lo_max,
        "vertex_id_span": {
            "low": span_lo, "high": span_hi, "span": span,
            "ids_present": len(vertex_ids),
            "ids_absent_in_span": span - len(vertex_ids),
            "does_NOT_mean": ("the number of vertices the 0.5 floor "
                              "excluded. These are GLOBAL mesh indices "
                              "and the Right surface begins at id 0, so "
                              "the span covers the whole body, not the "
                              "hand. The excluded population is NOT "
                              "measurable from these records; it needs "
                              "the mesh, which needs a Blender lease "
                              "this lane does not hold."),
        },
        "rows": rows,
    }


# ------------------------------------------------------- the controls

def synthetic_agreeing_side(side, regions, n=40):
    """A case constructed to have NO disagreement of any class.

    Each vertex takes 0.9 on one bone of its own region and 0.1 on
    another bone of the SAME region, so: the label region's max
    dominates every earlier region (0.9 > 0.0); the implied raw sum is
    0.5/0.9 < 1; the aggregate argmax is the label; the second region
    carries exactly 0.0; and no mass sits outside the region scheme.
    """
    ids, labels, weights = [], [], []
    order = list(regions)
    for index in range(n):
        region = order[index % len(order)]
        suffixes = regions[region]
        primary = f"{side}{suffixes[0]}"
        row = {primary: 0.9}
        if len(suffixes) > 1:
            row[f"{side}{suffixes[1]}"] = 0.1
        else:
            row[primary] = 1.0
        ids.append(1000 + index)
        labels.append(region)
        weights.append(row)
    return ids, labels, weights


def mutations(side, regions):
    """One targeted break per class, so the agreement is falsifiable.

    An agreement an instrument cannot be made to report as a
    disagreement is not a measurement, so each class below is forced by
    a single edit to the control and asserted to fire.
    """
    order = list(regions)
    late = order[-1]                      # "palm" -- every region is earlier
    early = order[0]                      # "thumb"
    return [
        {
            "class": "ORDER_INFEASIBLE",
            "why": ("an EARLIER region outweighs the labelled one, so no "
                    "positive raw scale satisfies the first-match rule"),
            "label": late,
            "row": {f"{side}{regions[late][0]}": 0.4,
                    f"{side}{regions[early][0]}": 0.6},
        },
        {
            "class": "ORDER_TIE",
            "why": ("an earlier region EQUALS the labelled one, which the "
                    "strict rule cannot produce"),
            "label": late,
            "row": {f"{side}{regions[late][0]}": 0.5,
                    f"{side}{regions[early][0]}": 0.5},
        },
        {
            "class": "REQUIRES_RAW_DEFORM_SUM_ABOVE_ONE",
            "why": ("the labelled region's max is below the 0.5 floor even "
                    "after renormalisation, so the raw deform mass must "
                    "have summed above 1"),
            "label": early,
            "row": {f"{side}{regions[early][0]}": 0.3,
                    f"{side}{regions[early][1]}": 0.1,
                    f"{side}{regions[order[1]][0]}": 0.2,
                    f"{side}{regions[late][0]}": 0.4},
        },
        {
            "class": "LABEL_NOT_AGGREGATE_DOMINANT",
            "why": ("the labelled region wins on a single bone and loses "
                    "on the whole chain -- exactly what a per-bone floor "
                    "cannot see"),
            "label": early,
            "row": {f"{side}{regions[early][0]}": 0.34,
                    f"{side}{regions[late][0]}": 0.30,
                    f"{side}{regions[order[1]][0]}": 0.12,
                    f"{side}{regions[order[1]][1]}": 0.12,
                    f"{side}{regions[order[1]][2]}": 0.12},
        },
        {
            "class": "SUBDOMINANT_REGION_AT_OR_ABOVE_FRACTION",
            "why": "a second region carries mass the dominant label hides",
            "label": early,
            "row": {f"{side}{regions[early][0]}": 0.8,
                    f"{side}{regions[order[2]][0]}": 0.2},
        },
        {
            "class": "UNREGIONED_MASS_AT_OR_ABOVE_FRACTION",
            "why": ("mass on a deforming bone that belongs to NO region, "
                    "which the label scheme has no word for"),
            "label": early,
            "row": {f"{side}{regions[early][0]}": 0.8,
                    f"{side}LowerArm": 0.2},
        },
    ]


def run_controls(regions, floor, side="Left"):
    """The negative control, and the mutation that makes it fail."""
    ids, labels, weights = synthetic_agreeing_side(side, regions)
    negative = analyse_side(side, ids, labels, weights, regions, floor)

    positives = []
    for case in mutations(side, regions):
        one = analyse_side(side, [9999], [case["label"]], [case["row"]],
                           regions, floor)
        fired = sorted(one["class_counts"])
        positives.append({
            "class": case["class"],
            "why": case["why"],
            "label": case["label"],
            "weights": case["row"],
            "classes_fired": fired,
            "fired": case["class"] in fired,
        })

    return {
        "what": ("a case built to have no disagreement, and one targeted "
                 "break per class showing the same code path reports one"),
        "negative_control": {
            "vertices": negative["vertex_count"],
            "disagreeing_vertices": negative["disagreeing_vertices"],
            "class_counts": negative["class_counts"],
            "clean": negative["disagreeing_vertices"] == 0,
            "construction": synthetic_agreeing_side.__doc__.strip(),
        },
        "positive_controls": positives,
        "every_class_can_fire": all(p["fired"] for p in positives),
        "why_this_matters": ("an agreement an instrument cannot be made to "
                             "report as a disagreement is not a "
                             "measurement"),
    }


# ------------------------------------------------------ worked example

def worked_example(z21c3, analysed, deform_index, regions, floor):
    """z21c3's rows, re-read through this instrument.

    The brief names them as the worked example and predicts they
    SURVIVE, because z21c3's leg 3 measured thumb-bone mass at exactly
    zero rather than trusting the label. Zero is scale-invariant --
    `_deform_weights` keeps only strictly positive entries and divides
    by a positive sum -- so the absence of a thumb key in the
    normalised row reproduces leg 3 exactly, from (2), without (1).
    """
    out = {}
    for side in ("Left", "Right"):
        block = z21c3["sides"][side]
        vertices = list(block.get("vertices_involved") or [])
        index = deform_index[side]
        rows = []
        for vertex in vertices:
            entry = index.get(vertex)
            if entry is None:
                rows.append({"vertex_id": vertex,
                             "in_deform_record": False})
                continue
            label, weights = entry
            maxima, totals, unregioned = region_masses(weights, side, regions)
            thumb_names = [f"{side}{s}" for s in regions["thumb"]]
            thumb_mass = sum(float(weights.get(n, 0.0)) for n in thumb_names)
            classes, _scale, detail = classify_vertex(
                label, maxima, totals, sum(unregioned.values()),
                regions, floor, SUBDOMINANT_FRACTION)
            rows.append({
                "vertex_id": vertex,
                "in_deform_record": True,
                "label": label,
                "thumb_bone_mass_normalised": thumb_mass,
                "thumb_bone_keys_present": sorted(
                    n for n in thumb_names if n in weights),
                "thumb_mass_is_exactly_zero": thumb_mass == 0.0,
                "classes": sorted(classes),
                "region_sum": {k: round(v, 12) for k, v in totals.items()},
                "second_region": detail.get("second_region"),
                "second_region_mass": detail.get("second_region_mass"),
                "unregioned": {k: round(v, 12)
                               for k, v in sorted(unregioned.items())},
            })
        found = [r for r in rows if r.get("in_deform_record")]
        # THREE-VALUED ON PURPOSE. The Right side has no rows at all, and
        # "no rows" is a statement about what the record CONTAINS, not a
        # failure to survive. Collapsing an empty set to False is the
        # `record_not_live` mistake this repo has a regression category
        # for, and the first draft of this function made it.
        if not vertices:
            survives = "NOT_APPLICABLE_NO_ROWS_ON_THIS_SIDE"
        elif not found:
            survives = "UNDETERMINED_VERTICES_ABSENT_FROM_DEFORM_RECORD"
        elif all(r["thumb_mass_is_exactly_zero"] for r in found):
            survives = "SURVIVES"
        else:
            survives = "AT_RISK"
        out[side] = {
            "row_ids": [r.get("row_id") for r in block.get("rows") or []],
            "occurrences_total": block.get("occurrences_total"),
            "vertices_involved": vertices,
            "vertices_found_in_deform_record": len(found),
            "all_thumb_mass_exactly_zero": (
                all(r["thumb_mass_is_exactly_zero"] for r in found)
                if found else None),
            "conclusion_survives": survives,
            "why": ("leg 3 compared thumb-bone mass against EXACT ZERO. A "
                    "vertex with no thumb influence cannot be displaced by "
                    "thumb motion at any frame, so the conclusion never "
                    "rested on the label and label blindness cannot reach "
                    "it. Zero survives renormalisation, so (2) reproduces "
                    "leg 3 without (1)."),
            "what_this_does_not_certify": (
                "that the 57 occurrences are correctly ATTRIBUTED to index. "
                "It certifies only that they are NOT thumb-caused, which is "
                "the claim z21c3 actually made."),
            "vertices": rows,
        }
    return out


# -------------------------------------------------- consumer sensitivity

def consumer_demonstration():
    """What a relabel does to a RECORDED crossing, measured not reasoned.

    `pinchfeasibility.analyse_collisions` classifies a triangle pair by
    the SET OF DIGITS its six vertices are labelled with: one digit is
    `WITHIN_SURFACE_DIAGNOSTIC` and leaves the forbidden count; two or
    more is a cross-digit crossing and stays in it.

    The vertex ids and the labels below are the REAL ones from the
    Right's residual `little+thumb` pair
    (`z21-web-ring.json` -> `sides.Right.residual_distinct_triangle_pairs`).
    The COORDINATES ARE SYNTHETIC and chosen only to guarantee one
    intersection, because the point being measured is the label logic,
    not this geometry. Everything else -- the module, the thresholds,
    the classifier -- is the shipped one, called unmodified.

    Nothing here is written back anywhere. It is the evidence for the
    governing constraint, not an application of it.
    """
    from factory.motion import pinchfeasibility as pf

    faces = [[28980, 28981, 28990], [28991, 28992, 29001]]
    positions = {28980: (0.0, 0.0, 0.0), 28981: (10.0, 0.0, 0.0),
                 28990: (0.0, 10.0, 0.0), 28991: (3.0, 3.0, -5.0),
                 28992: (3.0, 3.0, 5.0), 29001: (8.0, 1.0, 0.0)}
    fractions = {vertex: 0.6 for vertex in positions}
    as_labelled = {28980: "little", 28981: "little", 28990: "little",
                   28991: "little", 28992: "little", 29001: "thumb_body"}
    relabelled = {**as_labelled, 29001: "little"}

    results = {}
    for name, regions in (("as_labelled", as_labelled),
                          ("if_29001_were_little", relabelled)):
        out = pf.analyse_collisions(faces, positions, regions, fractions)
        row = (out.get("intersections") or [{}])[0]
        results[name] = {
            "status": out.get("status"),
            "forbidden_intersections": out.get("forbidden_intersections"),
            "by_classification": out.get("by_classification"),
            "classification": row.get("classification"),
            "attachment_digit": row.get("attachment_digit"),
            "intersection_segment_mm": row.get("intersection_segment_mm"),
        }

    a, b = results["as_labelled"], results["if_29001_were_little"]
    return {
        "what": ("one vertex's label decides whether a measured crossing "
                 "is FORBIDDEN or DIAGNOSTIC"),
        "vertex_ids_and_labels_are_real": True,
        "coordinates_are_synthetic": True,
        "consumer": "factory.motion.pinchfeasibility.analyse_collisions",
        "consumer_was_not_modified": True,
        "results": results,
        "physical_intersection_unchanged": (
            a["intersection_segment_mm"] == b["intersection_segment_mm"]),
        "forbidden_count_changed": (
            a["forbidden_intersections"] != b["forbidden_intersections"]),
        "reading": ("the intersection segment is bit-identical across the "
                    "two runs and the forbidden count is not. A relabel "
                    "moves ATTRIBUTION and leaves the physical crossing "
                    "exactly where it was -- which is why reducing a "
                    "count by reclassification is forbidden here, and why "
                    "this lane reports it instead of applying it."),
    }


def flip_cost(pair_vertices, labels, margins, regions):
    """How much relabelling it takes to empty a pair's cross-digit verdict.

    A pair is cross-digit only while at least two distinct digits appear
    across its six vertices. `palm` is a digit for this purpose in
    `analyse_collisions` -- a pair labelled entirely `palm` collapses to
    one digit and leaves the forbidden bucket too.

    `worst_margin` is the LARGEST label margin among the vertices that
    would have to move. A small worst margin means the whole verdict
    rests on labels that are nearly ties; a large one means no plausible
    relabel reaches it.
    """
    present = {}
    for vertex in pair_vertices:
        label = labels.get(vertex)
        if label is None:
            continue
        present.setdefault(label, []).append(vertex)
    if len(present) < 2:
        return {"already_single_label": True, "labels": sorted(present)}

    best = None
    for keep in present:
        movers = [v for label, group in present.items() if label != keep
                  for v in group]
        worst = max((margins.get(v, 1.0) for v in movers), default=0.0)
        row = {"collapse_to": keep, "vertices_to_relabel": sorted(movers),
               "count": len(movers), "worst_margin": worst}
        if best is None or (row["worst_margin"], row["count"]) < (
                best["worst_margin"], best["count"]):
            best = row
    return {"already_single_label": False,
            "labels_present": {k: sorted(v) for k, v in present.items()},
            "cheapest_collapse": best}


def blast_radius(sides_labels, sides_margins, z21c3, web_ring, regions):
    """Which recorded crossings the label's blindness could actually reach.

    Two record sets name concrete triangle pairs on this candidate:
    z21c3's four Left rows (the 57 occurrences) and z21-web-ring's Right
    residual `little+thumb` pairs (the 8). Both are joined here against
    the measured label margins.
    """
    out = {"Left": {"pairs": []}, "Right": {"pairs": []}}

    if z21c3:
        for row in (z21c3.get("sides", {}).get("Left", {}).get("rows")
                    or []):
            vertices = [v for tri in row.get("triangle_pair") or []
                        for v in tri]
            out["Left"]["pairs"].append({
                "source": "z21c3 defect-records.json sides.Left.rows",
                "row_id": row.get("row_id"),
                "occurrences": row.get("occurrences"),
                "recorded_digits": row.get("digits"),
                "triangle_pair": row.get("triangle_pair"),
                "flip": flip_cost(vertices, sides_labels["Left"],
                                  sides_margins["Left"], regions),
            })

    if web_ring:
        residual = (web_ring.get("sides", {}).get("Right", {})
                    .get("residual_distinct_triangle_pairs") or {})
        for key, row in residual.items():
            vertices = row.get("vertices") or []
            out["Right"]["pairs"].append({
                "source": ("z21-web-ring.json sides.Right."
                           "residual_distinct_triangle_pairs"),
                "pair_key": key,
                "recorded_digits": row.get("digit"),
                "frames": row.get("frames"),
                "vertices": vertices,
                "flip": flip_cost(vertices, sides_labels["Right"],
                                  sides_margins["Right"], regions),
            })

    for side in ("Left", "Right"):
        pairs = out[side]["pairs"]
        reachable = [p for p in pairs
                     if not p["flip"].get("already_single_label")
                     and p["flip"]["cheapest_collapse"]["worst_margin"]
                     < 0.25]
        out[side]["pair_count"] = len(pairs)
        out[side]["pairs_whose_verdict_rests_on_a_margin_below_0.25"] = len(
            reachable)
        out[side]["thinnest_worst_margin"] = min(
            (p["flip"]["cheapest_collapse"]["worst_margin"] for p in pairs
             if not p["flip"].get("already_single_label")), default=None)
    out["margin_cut_is_descriptive"] = (
        "0.25 sorts the table; it is not a gate and nothing passes or "
        "fails on it. Every pair's exact margin is published above.")
    return out


# ------------------------------------------------------------- driver

def label_margins(side, block, regions):
    """`region_sum[label] - region_sum[runner-up]`, per vertex.

    The margin the LABEL actually has, measured on aggregate chain mass
    rather than on the single bone the floor tested. This is the number
    that says how far a label is from being a coin toss, and it is what
    the blast-radius join is ranked by.
    """
    labels, margins = {}, {}
    for vertex, label, row in zip(block["vertex_ids"],
                                  block["vertex_region"],
                                  block["deform_weights"]):
        _maxima, totals, _unregioned = region_masses(row, side, regions)
        ranked = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
        second = next((value for name, value in ranked if name != label), 0.0)
        labels[vertex] = label
        margins[vertex] = totals.get(label, 0.0) - second
    return labels, margins


def build_document(probe2_path, probe1_path, z21c3_path, web_ring_path,
                   regions_source, floor_source):
    regions = quote_regions(regions_source)
    floor = quote_floor(floor_source)

    probe2 = load_json(probe2_path)
    probe1 = load_json(probe1_path) if probe1_path else None
    z21c3 = load_json(z21c3_path) if z21c3_path else None
    web_ring = load_json(web_ring_path) if web_ring_path else None

    sides = {}
    deform_index = {}
    all_labels, all_margins = {}, {}
    for side in ("Left", "Right"):
        block = probe2["sides"][side]
        sides[side] = analyse_side(
            side, block["vertex_ids"], block["vertex_region"],
            block["deform_weights"], regions, floor)
        deform_index[side] = {
            vertex: (label, row) for vertex, label, row in zip(
                block["vertex_ids"], block["vertex_region"],
                block["deform_weights"])}
        all_labels[side], all_margins[side] = label_margins(
            side, block, regions)
        thinnest = sorted(
            ((margin, vertex) for vertex, margin in all_margins[side].items()
             if all_labels[side][vertex] != "palm"))[:15]
        sides[side]["thinnest_digit_label_margins"] = [
            {"vertex_id": vertex, "label": all_labels[side][vertex],
             "margin": margin} for margin, vertex in thinnest]
        sides[side]["margin_means"] = (
            "aggregate chain mass on the labelled region minus the "
            "runner-up region. Only digit-labelled vertices are ranked, "
            "because only they can add a digit to a triangle pair.")

    # An independent probe run on the SAME candidate. Same label, or the
    # label is not a property of the candidate.
    cross_check = None
    if probe1 is not None:
        cross_check = {}
        for side in ("Left", "Right"):
            a, b = probe2["sides"][side], probe1["sides"][side]
            same_ids = a["vertex_ids"] == b["vertex_ids"]
            mismatch = [] if not same_ids else [
                [v, x, y] for v, x, y in zip(
                    a["vertex_ids"], a["vertex_region"], b["vertex_region"])
                if x != y]
            cross_check[side] = {
                "vertex_ids_identical": same_ids,
                "label_mismatches": len(mismatch),
                "examples": mismatch[:20],
            }

    doc = {
        "schema": SCHEMA,
        "producer": PRODUCER,
        "read_only": True,
        "generated_utc": _dt.datetime.now(
            _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "what": ("where the raw vertex-group weights, the renormalised "
                 "deform weights and the vertex_region label disagree on "
                 "the SAME candidate, both hands"),
        "subject": {
            "candidate": probe2.get("subject", {}).get("candidate"),
            "candidate_sha256": probe2.get("subject", {}).get(
                "candidate_sha256"),
        },
        "sources": {
            "probe2": {"path": str(probe2_path),
                       "sha256": sha256_of(probe2_path),
                       "schema": probe2.get("schema")},
            **({"probe1": {"path": str(probe1_path),
                           "sha256": sha256_of(probe1_path),
                           "schema": probe1.get("schema")}}
               if probe1 is not None else {}),
            **({"z21c3": {"path": str(z21c3_path),
                          "sha256": sha256_of(z21c3_path)}}
               if z21c3 is not None else {}),
            **({"web_ring": {"path": str(web_ring_path),
                             "sha256": sha256_of(web_ring_path)}}
               if web_ring is not None else {}),
            "regions_from": {"path": regions_source,
                             "sha256": sha256_of(regions_source)},
            "floor_from": {"path": floor_source,
                           "sha256": sha256_of(floor_source)},
        },
        "quoted_constants": {
            "regions_order": list(regions),
            "regions": {k: list(v) for k, v in regions.items()},
            "pad_weight_floor": floor,
            "read_by": ("AST from the producers, not restated here, so "
                        "this instrument cannot drift from the code it "
                        "audits"),
        },
        "preregistration": {
            "subdominant_fraction": SUBDOMINANT_FRACTION,
            "fraction_grid": list(FRACTION_GRID),
            "order_epsilon": ORDER_EPS,
            "chosen_before_any_count": True,
            "provenance": ("factory.motion.topology.WEIGHT_FLOOR, 'a skin "
                           "weight below this is not driving anything', "
                           "used only by cross_digit, 'the largest "
                           "influence this vertex takes from another "
                           "digit'"),
            "not_the_label_floor": ("topology.WEIGHT_FLOOR is NOT the floor "
                                    "that builds vertex_region; that floor "
                                    "is thumbprobe.PAD_WEIGHT_FLOOR = 0.5, "
                                    "quoted above by AST. Conflating them "
                                    "invented a phantom defect once"),
            "grid_published_so_the_headline_cannot_be_tuned": True,
        },
        "deformation_facts": probe2.get("deformation_facts"),
        "what_this_cannot_see": [
            "RAW vertex-group weights, which have never been exported for "
            "this candidate. Description (1) is CONSTRAINED here, not read.",
            "Any vertex the 0.5 floor dropped from the surface: it has no "
            "row in the probe at all, so it has no label to disagree with.",
            "Whether a label is CORRECT. Only whether the three "
            "descriptions are mutually consistent.",
            "62 shape keys are live on this mesh; the evaluated surface is "
            "not the weights alone. Weight reconciliation is unaffected, "
            "but a positional conclusion is not this lane's to draw.",
        ],
        "governing_constraint": (
            "Correcting a label may change ATTRIBUTION and must NEVER "
            "remove a physical intersection from the count. Everything "
            "below is reported, nothing is fixed."),
        "sides": sides,
        "cross_check_independent_probe_run": cross_check,
    }
    if z21c3 is not None:
        doc["worked_example_z21c3"] = worked_example(
            z21c3, sides, deform_index, regions, floor)
    doc["consumer_sensitivity"] = consumer_demonstration()
    doc["blast_radius"] = blast_radius(
        all_labels, all_margins, z21c3, web_ring, regions)
    return doc, regions, floor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe2", required=True,
                        help="af-posed-hand/2 record (has deform_weights)")
    parser.add_argument("--probe1", default=None,
                        help="af-posed-hand/1 record, independent run")
    parser.add_argument("--z21c3", default=None)
    parser.add_argument("--web-ring", dest="web_ring", default=None)
    parser.add_argument("--repo", default=None,
                        help="repo root the producers are read from")
    parser.add_argument("--out", required=True)
    parser.add_argument("--control-out", default=None)
    args = parser.parse_args(argv)

    repo = pathlib.Path(args.repo) if args.repo else pathlib.Path(
        __file__).resolve().parents[2]
    regions_source = str(repo / PROBE_MODULE)
    floor_source = str(repo / FLOOR_MODULE)

    doc, regions, floor = build_document(
        args.probe2, args.probe1, args.z21c3, args.web_ring,
        regions_source, floor_source)

    controls = run_controls(regions, floor)
    doc["controls"] = {
        "negative_control_clean": controls["negative_control"]["clean"],
        "every_class_can_fire": controls["every_class_can_fire"],
        "detail_in": args.control_out,
    }

    digest = write_json(args.out, doc)
    print(f"wrote {args.out} sha256={digest}")
    if args.control_out:
        control_doc = {
            "schema": "af-z27-region-label-controls/1",
            "producer": PRODUCER,
            "generated_utc": doc["generated_utc"],
            **controls,
        }
        control_digest = write_json(args.control_out, control_doc)
        print(f"wrote {args.control_out} sha256={control_digest}")

    ok = (controls["negative_control"]["clean"]
          and controls["every_class_can_fire"])
    for side, block in doc["sides"].items():
        print(f"{side}: {block['vertex_count']} vertices, "
              f"{block['disagreeing_vertices']} disagree, "
              f"classes={block['class_counts']}")
    print(f"controls: negative_clean={controls['negative_control']['clean']} "
          f"every_class_can_fire={controls['every_class_can_fire']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
