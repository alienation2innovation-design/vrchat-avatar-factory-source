"""z27 -- the region-label reconciliation, and the controls under it.

WHAT THESE TESTS ARE FOR. The lane's headline is that `vertex_region` is
INTERNALLY CONSISTENT with the exported deform weights and still cannot
express two populations that exist on this candidate. Both halves of
that are easy to get wrong in the flattering direction, so the tests
here are mostly NEGATIVE FIXTURES: a case the instrument would have been
fooled by, asserted to no longer fool it.

The load-bearing one is `test_every_disagreement_class_can_actually_fire`.
An agreement an instrument cannot be made to report as a disagreement is
not a measurement, and the first draft of this lane's own mutation table
built a `LABEL_NOT_AGGREGATE_DOMINANT` case whose index chain summed to
0.33 against a thumb of 0.34 -- so it did not fire, and the "agreement"
on that class would have been the control's arithmetic error rather than
a property of the rig. The control caught it. That is the entire reason
it exists.

These tests are pure Python. They read the committed reconciliation
record and re-derive from it; they open no .blend, hold no lease and
mutate nothing.
"""
from __future__ import annotations

import json
import pathlib

import pytest

# Prose called these NEGATIVE FIXTURES; the family is a MARKER, so
# without this they contributed 0 to `pytest -m record_not_live`.
pytestmark = pytest.mark.record_not_live

from tools.af import z27_region_label_consistency as z27

REPO = pathlib.Path(__file__).resolve().parents[3]
EVIDENCE = REPO / "docs" / "r14" / "evidence" / "z27-region-label"
RECONCILIATION = EVIDENCE / "reconciliation.json"
CONTROLS = EVIDENCE / "controls.json"

PROBE = REPO / "blender_scripts" / "qa" / "posed_hand_probe.py"
THUMBPROBE = (REPO / "blender_scripts" / "authoring" / "thumb"
              / "thumbprobe.py")


@pytest.fixture(scope="module")
def regions():
    return z27.quote_regions(PROBE)


@pytest.fixture(scope="module")
def floor():
    return z27.quote_floor(THUMBPROBE)


@pytest.fixture(scope="module")
def record():
    return json.loads(RECONCILIATION.read_bytes())


@pytest.fixture(scope="module")
def controls():
    return json.loads(CONTROLS.read_bytes())


# ----------------------------------------------- the quoted constants

def test_the_label_floor_is_quoted_from_the_producer_not_restated(floor):
    """0.5, read out of `thumbprobe.py` by AST.

    A restated constant is a constant that can drift away from the code
    it claims to describe, and this campaign has already paid for
    reading the WRONG floor once.
    """
    assert floor == 0.5


def test_the_decoy_floor_is_not_the_label_floor(floor):
    """`topology.WEIGHT_FLOOR` is 0.05 and builds NOTHING here.

    Reading it as the floor behind `vertex_region` invented a phantom
    raw-vs-normalised defect in this campaign. This lane uses 0.05 for
    one thing only -- the pre-registered sub-dominant fraction -- and
    the two values are asserted DISTINCT so a future edit cannot quietly
    merge them.
    """
    from factory.motion import topology

    assert topology.WEIGHT_FLOOR == 0.05
    assert z27.SUBDOMINANT_FRACTION == topology.WEIGHT_FLOOR
    assert floor != z27.SUBDOMINANT_FRACTION
    assert floor == 10 * z27.SUBDOMINANT_FRACTION


def test_the_regions_order_is_the_producers_and_first_match_wins(regions):
    """The label is FIRST-MATCH-WINS over this exact order.

    If the producer ever reorders `REGIONS`, the meaning of every label
    in every record built before the change silently shifts, so the
    order is pinned here against the source rather than described.
    """
    assert list(regions) == ["thumb", "index", "middle", "little", "palm"]
    assert regions["palm"] == ("Hand",)


# ------------------------------------------------------- the controls

def test_the_negative_control_reports_no_disagreement(regions, floor):
    """A case constructed to have none, run through the SAME code path."""
    side = "Left"
    ids, labels, weights = z27.synthetic_agreeing_side(side, regions)
    out = z27.analyse_side(side, ids, labels, weights, regions, floor)
    assert out["vertex_count"] == len(ids)
    assert out["disagreeing_vertices"] == 0
    assert out["class_counts"] == {}
    assert out["agreeing_vertices"] == len(ids)


def test_every_disagreement_class_can_actually_fire(regions, floor):
    """The control that makes the agreement mean something.

    Each mutation is a single edit to the clean case, and each is
    asserted to produce its own class. A class that cannot be made to
    fire would report agreement on this rig for a reason that has
    nothing to do with this rig.
    """
    out = z27.run_controls(regions, floor)
    assert out["negative_control"]["clean"] is True
    assert out["every_class_can_fire"] is True
    for case in out["positive_controls"]:
        assert case["fired"], (
            f"{case['class']} did not fire on its own mutation: "
            f"{case['weights']} -> {case['classes_fired']}")


def test_the_committed_controls_record_agrees_with_a_live_run(
        controls, regions, floor):
    """The record is not trusted on its own say-so."""
    live = z27.run_controls(regions, floor)
    assert controls["negative_control"]["clean"] == \
        live["negative_control"]["clean"]
    assert controls["every_class_can_fire"] == live["every_class_can_fire"]
    assert sorted(c["class"] for c in controls["positive_controls"]) == \
        sorted(c["class"] for c in live["positive_controls"])


def test_a_clean_case_with_one_bone_moved_stops_being_clean(regions, floor):
    """The negative control is not clean by construction alone.

    Take the clean set and move ONE vertex's second bone into another
    region. If the clean result survived that, "clean" would be a
    property of the assertion rather than of the data.
    """
    side = "Left"
    ids, labels, weights = z27.synthetic_agreeing_side(side, regions)
    weights = [dict(row) for row in weights]
    weights[0][f"{side}{regions['little'][0]}"] = 0.2
    out = z27.analyse_side(side, ids, labels, weights, regions, floor)
    assert out["disagreeing_vertices"] == 1
    assert "SUBDOMINANT_REGION_AT_OR_ABOVE_FRACTION" in out["class_counts"]


# -------------------------------------------- the measured reconciliation

def test_the_record_is_bound_to_the_shipped_candidate(record):
    assert record["subject"]["candidate_sha256"] == (
        "6071c3ee54837bc4c3b43c78d696280b20041b594b7884215dd66841a7b6bec1")
    assert record["schema"] == "af-z27-region-label/1"
    assert set(record["sides"]) == {"Left", "Right"}


def test_the_label_never_contradicts_the_exported_weights(record):
    """The half of the answer that is an AGREEMENT.

    `vertex_region` is built from raw weights and the raw weights were
    never exported, so the label is checked against the constraint it
    implies instead: the labelled region's strongest bone must beat every
    earlier region's strongest bone, whatever the unknown raw scale is.
    Zero vertices violate it on either hand.
    """
    for side in ("Left", "Right"):
        counts = record["sides"][side]["class_counts"]
        assert counts.get("ORDER_INFEASIBLE", 0) == 0, side
        assert counts.get("ORDER_TIE", 0) == 0, side
        assert counts.get("LABEL_OUTSIDE_REGIONS", 0) == 0, side
        assert counts.get("LABEL_REGION_HAS_NO_NORMALISED_MASS", 0) == 0, side


def test_the_raw_weights_are_consistent_with_summing_to_one(record):
    """A fact about the UNEXPORTED raw weights, recovered from (2)+(3).

    The label forces `raw_deform_sum >= 0.5 / max_normalised_in_region`.
    The largest such lower bound on either hand is just under 1.0, so
    nothing in the record requires the raw deform mass to exceed 1 --
    which is what auto-normalised vertex groups look like from here. It
    does NOT prove they sum to exactly 1; it proves no vertex demands
    more.
    """
    for side in ("Left", "Right"):
        bound = record["sides"][side][
            "largest_implied_raw_deform_sum_lower_bound"]
        assert 0.9 < bound <= 1.0, (side, bound)
        assert record["sides"][side]["class_counts"].get(
            "REQUIRES_RAW_DEFORM_SUM_ABOVE_ONE", 0) == 0


def test_the_label_agrees_with_aggregate_chain_dominance_everywhere(record):
    """A per-bone floor and a whole-chain sum could disagree. They do not.

    Worth pinning precisely because it is the failure everyone expects
    and this rig does not have: no vertex is labelled by a region that
    loses on total chain mass.
    """
    for side in ("Left", "Right"):
        assert record["sides"][side]["class_counts"].get(
            "LABEL_NOT_AGGREGATE_DOMINANT", 0) == 0, side


def test_the_label_scheme_has_no_word_for_the_forearm(record):
    """The population `vertex_region` cannot express, measured.

    `LowerArm` deforms and belongs to no entry in `REGIONS`, so its
    influence has nowhere to go. Several hundred vertices per hand carry
    at least the pre-registered fraction of their deform mass on it and
    every one of them reads as `palm`.
    """
    for side in ("Left", "Right"):
        block = record["sides"][side]
        outside = block["bones_outside_every_region"]
        assert list(outside) == [f"{side}LowerArm"], side
        assert block["class_counts"][
            "UNREGIONED_MASS_AT_OR_ABOVE_FRACTION"] > 400, side


def test_the_subdominant_population_is_reported_across_the_whole_grid(record):
    """The headline fraction cannot have been chosen after the fact.

    The grid is pre-registered and published in full, and it must be
    monotone non-increasing -- a histogram that is not would mean the
    counting is wrong, not that the rig is interesting.
    """
    assert record["preregistration"]["subdominant_fraction"] == 0.05
    assert record["preregistration"]["chosen_before_any_count"] is True
    for side in ("Left", "Right"):
        hist = record["sides"][side]["subdominant_at_or_above"]
        keys = sorted(hist, key=float)
        assert [f"{f:.2f}" for f in z27.FRACTION_GRID] == keys
        values = [hist[k] for k in keys]
        assert values == sorted(values, reverse=True), side
        assert hist["0.05"] > 0, side


def test_an_independent_probe_run_gives_the_same_labels(record):
    """Two probe runs on the same candidate, one schema apart.

    If the label were a property of the RUN rather than of the
    candidate, this is where it would show.
    """
    cross = record["cross_check_independent_probe_run"]
    for side in ("Left", "Right"):
        assert cross[side]["vertex_ids_identical"] is True, side
        assert cross[side]["label_mismatches"] == 0, side


# ------------------------------------------- the governing constraint

def test_a_relabel_moves_attribution_and_leaves_the_crossing_alone(record):
    """THE reason this lane may not fix anything it found.

    Measured through `pinchfeasibility.analyse_collisions` unmodified:
    the same two triangles, the same coordinates, one vertex's label
    changed. The intersection segment is bit-identical across the two
    runs and the forbidden count goes 1 -> 0, FAIL -> PASS.

    Reducing a count by reclassification is exactly the false green this
    campaign refuses, so the disagreement is REPORTED and no label is
    touched.
    """
    demo = record["consumer_sensitivity"]
    before = demo["results"]["as_labelled"]
    after = demo["results"]["if_29001_were_little"]

    assert before["classification"] == "FORBIDDEN_ABOVE_CROTCH_MIXED"
    assert after["classification"] == "WITHIN_SURFACE_DIAGNOSTIC"
    assert before["forbidden_intersections"] == 1
    assert after["forbidden_intersections"] == 0
    assert before["status"] == "FAIL" and after["status"] == "PASS"

    assert before["intersection_segment_mm"] == \
        after["intersection_segment_mm"]
    assert demo["physical_intersection_unchanged"] is True
    assert demo["forbidden_count_changed"] is True


def test_the_consumer_demonstration_reproduces_live(record):
    """The recorded flip is re-run, not believed."""
    live = z27.consumer_demonstration()
    recorded = record["consumer_sensitivity"]
    assert live["results"] == recorded["results"]


def test_nothing_in_this_lane_writes_a_label_or_opens_blender(record):
    """The lane's own scope, asserted from the AST rather than promised.

    NEGATIVE FIXTURE. The first version of this test grepped the source
    for the substring `bpy` and failed on the word `bpy` inside a
    docstring -- the same substring-scan defect this repo has already
    paid for twice, in `blend_writer_census` and in the stage-report
    census. An import is a structural fact and is read structurally.
    """
    import ast

    source = (REPO / "tools" / "af"
              / "z27_region_label_consistency.py").read_bytes().decode("utf-8")
    tree = ast.parse(source)

    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "bpy" not in imported
    assert "mathutils" not in imported

    # No assignment anywhere in this module targets a region label.
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AugAssign)):
            continue
        for target in ([node.target] if isinstance(node, ast.AugAssign)
                       else node.targets):
            if isinstance(target, ast.Subscript):
                rendered = ast.dump(target)
                assert "vertex_region" not in rendered
                assert "region_of" not in rendered

    assert record["read_only"] is True


# --------------------------------------------------- the worked example

def test_z21c3s_conclusion_survives_because_it_never_used_the_label(record):
    """The brief's prediction, checked.

    z21c3 excluded its four Left rows from the thumb's account on leg 3
    -- thumb-bone mass at EXACTLY zero -- not on the region label. Zero
    survives renormalisation, so the renormalised field reproduces leg 3
    exactly and label blindness cannot reach the conclusion.
    """
    left = record["worked_example_z21c3"]["Left"]
    assert left["occurrences_total"] == 57
    assert left["vertices_found_in_deform_record"] == 9
    assert left["all_thumb_mass_exactly_zero"] is True
    assert left["conclusion_survives"] == "SURVIVES"
    for row in left["vertices"]:
        assert row["thumb_bone_mass_normalised"] == 0.0
        assert row["thumb_bone_keys_present"] == []


def test_an_empty_side_is_NOT_APPLICABLE_and_not_a_failure(record):
    """NEGATIVE FIXTURE -- `record_not_live`.

    The Right side of z21c3 has no rows at all. The first draft of
    `worked_example` computed `bool(found) and all(...)`, which reports
    an EMPTY set as "does not survive" -- reading an absence in a record
    as a fact about the world. Three-valued now, and asserted so.
    """
    right = record["worked_example_z21c3"]["Right"]
    assert right["vertices_involved"] == []
    assert right["conclusion_survives"] == \
        "NOT_APPLICABLE_NO_ROWS_ON_THIS_SIDE"
    assert right["conclusion_survives"] != "AT_RISK"
    assert right["all_thumb_mass_exactly_zero"] is None


def test_the_57s_attribution_is_far_out_of_reach_of_any_relabel(record):
    """Attribution and causation are separate, and BOTH hold here.

    Every one of z21c3's four Left pairs needs two to four vertices
    relabelled before its digit set collapses, and the thinnest label
    that would have to move has a margin above 0.86. Nothing near a tie
    is holding those 57 occurrences in the count.
    """
    left = record["blast_radius"]["Left"]
    assert left["pair_count"] == 4
    assert left["pairs_whose_verdict_rests_on_a_margin_below_0.25"] == 0
    assert left["thinnest_worst_margin"] > 0.86
    for pair in left["pairs"]:
        collapse = pair["flip"]["cheapest_collapse"]
        assert collapse["count"] >= 2
        assert collapse["worst_margin"] > 0.86


def test_the_rights_eight_crossings_hang_on_one_thin_label(record):
    """The finding the Lead has to rule on, stated as a number.

    On the Right, one residual `little+thumb` pair becomes single-digit
    if ONE vertex is relabelled, and that vertex's label margin is
    0.152. The same 8 occurrences are what z21c3 records as
    `thumb_involved`. This is reported, not acted on.
    """
    right = record["blast_radius"]["Right"]
    assert right["pair_count"] == 2
    assert right["pairs_whose_verdict_rests_on_a_margin_below_0.25"] == 2
    assert right["thinnest_worst_margin"] < 0.16

    cheapest = min(pair["flip"]["cheapest_collapse"]["count"]
                   for pair in right["pairs"])
    assert cheapest == 1


def test_the_thumb_little_web_is_where_the_thin_labels_live(record):
    """The sub-dominant population is a STRUCTURE, not scattered noise.

    Thirty contiguous vertices per hand -- ten labelled `little`, twenty
    labelled `thumb` at roughly 0.576 thumb against 0.423 little -- and
    the bilateral weights agree to six decimal places. z21 already
    characterised this ring as a GENERATED plane; the weights say the
    same thing independently.
    """
    for side, block in (("Left", (28736, 28765)),
                        ("Right", (28986, 29015))):
        pairs = record["sides"][side][
            "subdominant_pairs_at_headline_fraction"]
        assert pairs["thumb<-little"] == 20, side
        assert pairs["little<-thumb"] == 10, side

        thin = [row for row in
                record["sides"][side]["thinnest_digit_label_margins"]
                if row["label"] == "thumb"]
        assert len(thin) == 10, side
        low, high = block
        for row in thin:
            assert low <= row["vertex_id"] <= high, (side, row)


def test_the_id_span_is_not_read_as_a_count_of_excluded_vertices(record):
    """NEGATIVE FIXTURE -- the bound that is not a bound.

    Gaps in the id range look like "vertices the 0.5 floor dropped", and
    an earlier draft of this record published them under exactly that
    word. They are global mesh indices: the Right hand's surface starts
    at vertex 0, so its span covers the whole body. The record now
    carries the non-conclusion instead of the conclusion.
    """
    for side in ("Left", "Right"):
        span = record["sides"][side]["vertex_id_span"]
        assert "does_NOT_mean" in span
        assert "means" not in span
    assert record["sides"]["Right"]["vertex_id_span"]["low"] == 0
