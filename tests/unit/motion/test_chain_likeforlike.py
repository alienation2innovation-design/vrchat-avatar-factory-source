"""The wrist repair, measured through the promoted build's OWN chain.

`test_wrist_roll_carry_live` pins the repair at `c12_arm_structure`.
That is where the defect enters, and it is the right place to prove
the mechanism -- but c12 is not what shipped. Generation
`9fae9b36c7b0` (`1.7.0-pc-wave3/c15_solved`) is four more stages
downstream, and the lane that built the repair ran those four on each
stage's DEFAULTS. Defaults are not the parameterisation the promoted
build came from, so that downstream row indicated and did not compare.

WHAT MAKES THIS A COMPARISON. `docs/chain-likeforlike.json` is one
run of one instrument over four blends: the repaired master, the
rolled-back promoted build, and the two ends of the SAME chain at the
SAME recovered parameters, differing only in `wrist_carries_roll`.
The two reference blends are re-measured in that run rather than
quoted, so if the instrument had drifted the reference rows would say
so before the candidate row is read.

THE ASSERTIONS ARE COMPARISONS, NOT THRESHOLDS. The control must
reproduce the promoted build's release fact; the candidate must reach
the master's; the elected axes must be the master's, digit for digit
and side for side. Nothing here picks a number in order to pass, and
`tests/unit/motion/test_chain_likeforlike_live.py` rebuilds the whole
thing through the real pinned Blender when `builds/_work` is present.

WHAT IS DELIBERATELY NOT ASSERTED. `self_intersections` and
`cross_digit_self_intersections` are recorded and left alone. Z2
measured that a total of zero is unattainable -- linear blend skinning
creases a correct hand into itself at a full fist -- and c15's own
thenar/web/palm geometry drives the total up sharply on every build
that carries it. The gate is `no_digit_interpenetration`, on
`distal_cross_digit_self_intersections`, and turning the total into a
gate here would refuse the master too.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.motion.gates import GATE_LIBRARY, FAIL, PASS

REPO_ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = REPO_ROOT / "docs" / "chain-likeforlike.json"

SWEEP = "hand.opposition"
GESTURES = "hand.gestures"

#: The two published reference blends, by the hash their rows were
#: measured from. A row whose blend somebody swapped is not a reference.
MASTER_SHA = ("b8f1ac698a6b5299d65fd3ce29259d2d4a2f421a"
              "8daad7505148cf2b45bc4042")
PROMOTED_SHA = ("9fae9b36c7b008c80b96897f49ee20dee2313832"
                "cd24c6c12f7671484dc2ffce")


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rows(evidence) -> dict:
    return evidence["rows"]


def test_the_recovered_parameterisation_is_the_promoted_one(evidence):
    """The chain is read out of the sidecars, and it is five links.

    The promoted build's own sidecar names `c16_silhouette` as its
    source, and that names `c15_hand`, and so on back to the master.
    c15 runs TWICE -- once at the contract's own theta, and once more
    on top of c16 carrying what the c19 thumb search found. A chain
    that ran c15 once would be a different build wearing the same name.
    """
    chain = evidence["recovered_parameterisation"]
    assert [link["stage"] for link in chain] == [
        "c12_arm_structure", "c13_arm_length", "c15_hand_opposition",
        "c16_arm_silhouette", "c15_hand_opposition"]
    assert [link["stem"] for link in chain] == [
        "c12_arm_structure", "c13_hand_116", "c15_hand",
        "c16_silhouette", "c15_solved"]

    by_stem = {link["stem"]: link for link in chain}
    # c13 grew the hand by 1.16, not by the arm's own 1.327154 scale.
    assert by_stem["c13_hand_116"]["params"] == {"hand_scale": 1.16}
    # The c19 thumb answer, authored by the second c15 pass. These four
    # numbers are what makes this run a like-for-like rather than an
    # indication, and every one of them is in the promoted sidecar's
    # own `applied` block.
    assert by_stem["c15_solved"]["params"] == {
        "theta_deg": 32.0, "approach_deg": 34.0,
        "base_f_fraction": -0.282, "thumb_length_scale": 1.6}
    # The stages the sidecars recorded at their defaults stay empty
    # rather than being given invented values.
    assert by_stem["c15_hand"]["params"] == {}
    assert by_stem["c16_silhouette"]["params"] == {}
    for link in chain:
        assert link["sidecar"], link["stem"]


def test_the_reference_rows_were_re_measured_not_quoted(rows):
    """Both controls reproduce, so the other two rows mean something.

    These are the numbers `docs/ARM-HAND-DEFORMATION-BISECT.md`
    published, from a different worktree on a different day. If the
    instrument had moved, this is where it would show.
    """
    master = rows["master"]
    assert master["sha256"] == MASTER_SHA
    assert master["dx"] == 0
    assert master["worst_distal_cross_digit_overlap_mm"] == 0.0
    assert master["gest"] == 0
    assert master["cross_digit_self_intersections"] == 0
    assert master["self_intersections"] == 3
    assert master["worst_self_intersection_overlap_mm"] == 2.93444
    assert master["worst_crease_growth_deg"] == 174.2853
    assert master["worst_face_area_ratio"] == 0.06492

    promoted = rows["promoted"]
    assert promoted["sha256"] == PROMOTED_SHA
    assert promoted["dx"] == 2
    assert promoted["worst_distal_cross_digit_overlap_mm"] == 2.79941
    assert promoted["gest"] == 0
    assert promoted["cross_digit_self_intersections"] == 46
    assert promoted["self_intersections"] == 53
    assert promoted["worst_self_intersection_overlap_mm"] == 12.59858
    assert promoted["worst_crease_growth_deg"] == 152.5993
    assert promoted["worst_face_area_ratio"] == 0.12309


def test_the_control_reproduces_the_shipped_build(rows):
    """The control is the shipped behaviour, not a synthetic one.

    `wrist_carries_roll=False` is exactly what c12 did before the roll
    drift was measured, so the control lane is the promoted generation
    rebuilt. It must land on the promoted build's RELEASE fact -- the
    crossing count and its depth -- or the chain being run is not the
    chain that shipped.
    """
    control, promoted = rows["control"], rows["promoted"]
    assert control["dx"] == promoted["dx"] == 2
    assert abs(control["worst_distal_cross_digit_overlap_mm"]
               - promoted["worst_distal_cross_digit_overlap_mm"]) < 0.01
    assert control["gest"] == promoted["gest"] == 0
    assert control["thumb_pinch_gap_mm"] == promoted["thumb_pinch_gap_mm"]
    assert abs(control["worst_crease_growth_deg"]
               - promoted["worst_crease_growth_deg"]) < 0.01
    assert abs(control["worst_face_area_ratio"]
               - promoted["worst_face_area_ratio"]) < 0.0001
    assert abs(control["fist_worst_cross_digit_aspect"]
               - promoted["fist_worst_cross_digit_aspect"]) < 0.01
    # And it fails the gate the promoted build failed, at the sweep it
    # failed at and not at the one it passed.
    assert control["gate_no_digit_interpenetration"][SWEEP] == FAIL
    assert control["gate_no_digit_interpenetration"][GESTURES] == PASS


def test_the_candidate_clears_the_gate_at_the_end_of_the_real_chain(rows):
    """dx 0 after c13, two c15 passes and c16 -- not only at c12.

    This is the whole question the lane was opened to answer: does a
    later stage put the defect back? It is asserted through
    `GATE_LIBRARY` rather than by comparing a count by hand, at both
    hand sweeps.
    """
    candidate = rows["candidate"]
    gate = GATE_LIBRARY["no_digit_interpenetration"]
    for sweep in (SWEEP, GESTURES):
        assert candidate["gate_no_digit_interpenetration"][sweep] == PASS
        assert gate.evaluate(
            {"hands": {"distal_cross_digit_self_intersections":
                       candidate["dx"] if sweep == SWEEP
                       else candidate["gest"]}})["status"] == PASS
    assert candidate["dx"] == 0
    assert candidate["worst_distal_cross_digit_overlap_mm"] == 0.0
    assert candidate["gest"] == 0
    assert rows["master"]["dx"] == candidate["dx"]


def test_the_repair_did_not_buy_the_hand_by_dropping_the_wrist_fix(rows):
    """`c12_no_wrist` scored zero too, and was never a candidate.

    It cleared the interpenetration gate by leaving
    `wrist_rest_deviation_deg` at 15.462 against a 10 degree limit
    Unity bakes into every retargeted hand pose. A candidate that did
    the same would be that diagnostic with a different name, so the
    correction is asserted on the FINISHED blend rather than on c12's
    own report -- four stages later, where a downstream stage could
    have undone it.
    """
    gate = GATE_LIBRARY["wrist_rest_alignment"]
    assert rows["master"]["wrist_rest_deviation_deg"] == 15.462
    assert gate.evaluate({"arms": {"wrist_rest_deviation_deg":
                                   rows["master"]["wrist_rest_deviation_deg"]}}
                         )["status"] == FAIL
    for name in ("promoted", "control", "candidate"):
        row = rows[name]
        assert row["wrist_rest_deviation_deg"] == 0.0, name
        assert gate.evaluate(
            {"arms": {"wrist_rest_deviation_deg":
                      row["wrist_rest_deviation_deg"]}})["status"] == PASS, name
        # Same arm, too: a candidate that quietly skipped c13 would
        # score a clean hand on a body nobody asked for.
        assert row["shoulder_to_wrist_mm"] == 572.115, name


def test_little_still_elects_z_at_the_end_of_the_chain(rows):
    """Z4B-C's discriminator, applied where it had never been applied.

    Little+Middle is the tightest pair under EITHER axis election, so
    "the gap is clear" is satisfied by a wrong axis with a wide gap.
    The axis is what discriminates -- and the axis had only ever been
    read at c12. An X here would be a failure however good the
    crossing count looked.
    """
    master, candidate, control = (rows["master"]["axes"],
                                  rows["candidate"]["axes"],
                                  rows["control"]["axes"])
    for side in ("Left", "Right"):
        assert candidate[side]["Little"][0] == "Z", side
        assert control[side]["Little"][0] == "X", side
        assert rows["promoted"]["axes"][side]["Little"][0] == "X", side
        # Every digit, not only the one that moved: a repair that fixed
        # Little by re-electing Index would pass the line above.
        for digit in ("Index", "Middle", "Little", "Thumb"):
            assert candidate[side][digit][0] == master[side][digit][0], (
                side, digit)


def test_the_four_digit_contract_survives_the_chain(rows):
    """Four digits, no Ring, on the blend that was actually measured.

    A repair that quietly stopped measuring a digit would score zero
    crossings for the wrong reason, and this rig has no Ring by owner
    decision rather than by omission.
    """
    for name in ("master", "promoted", "control", "candidate"):
        row = rows[name]
        assert row["digits_measured"] == ["Index", "Little", "Middle",
                                          "Thumb"], name
        assert row["undeclared_digits_measured"] == [], name
        assert row["declared_digits_not_measured"] == [], name


def test_the_pinch_gap_is_still_red_and_is_not_claimed_otherwise(rows):
    """O5 walks worse, on every build here including the master.

    `thumb_pinch_gap_mm` has a 5.0 mm limit and reads 32.491 on the
    repaired master. It is a DIFFERENT defect with a different owner --
    the bisect says so and the rest-clearance measurement says the
    promoted build's thumb axis does not run through its thumb. This
    pins it as red so that no run of this chain can be read as having
    fixed it, and so the candidate's 3.7 mm regression against the
    control is on the record rather than buried.
    """
    limit = 5.0
    for name in ("master", "promoted", "control", "candidate"):
        assert rows[name]["thumb_pinch_gap_mm"] > limit, name
    assert rows["master"]["thumb_pinch_gap_mm"] == 32.491
    assert (rows["control"]["thumb_pinch_gap_mm"]
            == rows["promoted"]["thumb_pinch_gap_mm"])
    assert (rows["candidate"]["thumb_pinch_gap_mm"]
            > rows["control"]["thumb_pinch_gap_mm"])


def test_the_total_self_intersection_count_is_recorded_and_not_gated(rows):
    """c15's own geometry moves it, and it is not the release fact.

    The bisect recorded 53 -> 561 across the meshfix c15 with the
    distal cross-digit count unmoved at 2. The same thing happens here
    at the promoted parameters. Recording it is the point; gating it
    would refuse a correct hand, which is exactly what Z2 measured.
    """
    for name in ("control", "candidate"):
        assert rows[name]["self_intersections"] > 100, name
    # The candidate has a HIGHER total than the master and a LOWER
    # release fact, which is the whole reason the two are different
    # numbers.
    assert rows["candidate"]["self_intersections"] > rows[
        "master"]["self_intersections"]
    assert rows["candidate"]["dx"] == rows["master"]["dx"] == 0
    # And the control, which fails, has a total in the same band as the
    # candidate, which passes. The total does not separate them.
    assert abs(rows["control"]["self_intersections"]
               - rows["candidate"]["self_intersections"]) < 100
