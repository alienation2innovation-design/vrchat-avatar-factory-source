# -*- coding: utf-8 -*-
"""The deformation harness, held to the failures it exists to catch.

A gate that has never failed has never been tested, so nearly every
test here drives a KNOWN-BAD sample through the harness and asserts it
goes red. The headline one is `test_a_limb_that_moves_no_skin_fails`:
that sample passes every threshold in `deform_checks` and every check
in `poseproof`, and it is the whole reason this module exists.

Nothing here has a tuneable threshold. The floors are read back out of
the module and re-derived from the anatomy contract's own numbers, so
a test cannot drift from the thing it is testing by hard-coding a
number the module later changes.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from factory.motion import deformharness as dh
from factory.motion import poseproof
from factory.motion.rigweights import Unmeasurable
from factory.visualqa.contracts import Comparability, Leg

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = REPO_ROOT / "contracts" / "anatomy" / "lord-zyvrax.json"


@pytest.fixture(scope="module")
def contract() -> dict:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def refs(contract) -> dict:
    return dh.reference_lengths(contract)


def _sample(pose, **measures):
    return {"pose": pose, "measures": dict(measures)}


# =====================================================================
# The review matrix
# =====================================================================

def test_garys_sixteen_tokens_are_all_resolved():
    """Every token Gary said maps to a view or a pose, with none left
    over and none invented."""
    assert set(dh.TOKEN_KIND) == set(dh.REVIEW_TOKENS)
    assert len(dh.REVIEW_TOKENS) == 16

    kinds = dh.decompose_review_tokens()["counts"]
    assert kinds == {"body_view": 4, "body_pose": 5,
                     "hand_view": 2, "hand_pose": 5}


def test_the_matrix_is_thirty_cells_not_sixteen_pictures():
    """The under-planning trap: a view and a pose are orthogonal, so
    sixteen tokens are (4x5)+(2x5) = 30 cells and 90 panels."""
    counts = dh.cell_count()
    assert counts["cells_per_leg"] == 30
    assert counts["legs"] == 3
    assert counts["panels_total"] == 90
    assert len(dh.matrix()) == 30


def test_every_pose_in_the_matrix_comes_from_the_poseproof_table():
    """The pose table is not typed twice. A pose id this module used
    that `poseproof` does not define would be a second, drifting
    table."""
    for pose in set(dh.BODY_POSES) | set(dh.HAND_POSES):
        assert pose in poseproof.POSE_SPECS


def test_every_cell_carries_a_pose_digest_so_two_runs_agree():
    """'Specify each pose precisely enough that two runs produce the
    same pose' -- the digest is the mechanism, and it must be stable
    across calls."""
    first = {c["id"]: c["pose_digest"] for c in
             (cell.as_dict() for cell in dh.matrix())}
    second = {c["id"]: c["pose_digest"] for c in
              (cell.as_dict() for cell in dh.matrix())}
    assert first == second
    assert all(len(d) == 64 for d in first.values())


# =====================================================================
# What the rig can actually reach
# =====================================================================

def test_the_contract_less_count_is_an_upper_bound_on_what_is_blocked():
    """WITHOUT a contract the blocked count is a BOUND, not a
    measurement -- `cell_count`'s own docstring says so.

    This used to assert the no-contract list as "the number the Lead
    needs". It was four poses when the Thumb had no declared CURL axis;
    `z14-thumb-curl-axis` declared one, `fist` and `point` both drive
    it, and they correctly became contract-gated. The list fell to two
    and the test went red -- for the right reason, while claiming to
    measure something it never measured.
    """
    counts = dh.cell_count()
    assert counts["deformation_bearing_poses"] == [
        "elbow_90", "forward_raise"], counts["deformation_bearing_poses"]

    # These two moved here from the sibling test when it was split. They
    # describe the CONTRACT-LESS state, so `counts` is the reading they
    # belong to -- left behind, they referenced a local that no longer
    # existed and the test died with NameError rather than an assertion.
    # `fist` and `point` JOINED this list when z14-thumb-curl-axis
    # declared the Thumb's CURL axis: both drive a CURL channel, so
    # both became contract-gated. Without a contract every gated axis
    # is UNKNOWN, hence blocked -- which is the upper bound this test
    # is named for, and is why the list grows as the contract does.
    assert sorted(p for p, s in counts["poses"].items()
                  if s == dh.BLOCKED_CONTRACT) == [
        "arms_down", "fist", "opposition", "pinch", "point"]
    assert sorted(p for p, s in counts["poses"].items()
                  if s == dh.REST_EQUIVALENT) == [
        "abduction_90", "open_hand", "tpose"]


def test_supplying_the_contract_gives_gary_back_fist_and_point():
    """And THIS is the number the Lead needs, because it is measured.

    Two of Gary's sixteen review panels ride on it. A caller that does
    not hand the gate a contract under-reports what can be rendered --
    which is the honest fail-closed behaviour, and is also why the
    packet must pass one.
    """
    import json as _json
    import pathlib as _pathlib
    contract = _json.loads(
        (REPO_ROOT / "contracts" / "anatomy" / "lord-zyvrax.json")
        .read_text(encoding="utf-8"))
    seen = dh.cell_count(contract=contract)
    # SIX, not the five I guessed: `opposition` comes back too. Four of
    # Gary's review panels -- fist, point, pinch, opposition -- ride on
    # the caller handing over a contract it already has.
    assert seen["deformation_bearing_poses"] == [
        "elbow_90", "fist", "forward_raise", "opposition", "pinch",
        "point"], seen["deformation_bearing_poses"]
    recovered = set(seen["deformation_bearing_poses"]) - set(
        dh.cell_count()["deformation_bearing_poses"])
    assert recovered == {"fist", "point", "pinch", "opposition"}, recovered
    # `arms_down` STAYS BLOCKED, and correctly: z14-pose-executability
    # measured that it refuses on an abduction axis NO contract
    # declares. Supplying a contract unblocks what the contract can
    # answer for and nothing else, which is the property worth pinning
    # -- "nothing is blocked" would have been a waiver.
    still = sorted(p for p, s in seen["poses"].items()
                   if s == dh.BLOCKED_CONTRACT)
    assert still == ["arms_down"], still


def test_the_original_can_never_be_posed_in_any_cell():
    """`armatures: 0`. Not a zero and not a failure -- impossible."""
    for pose in set(dh.BODY_POSES) | set(dh.HAND_POSES):
        reach = dh.reachability(pose, leg=Leg.ORIGINAL.value)
        assert reach["state"] == dh.IMPOSSIBLE_NO_ARMATURE
        assert "armatures: 0" in reach["why"]


def test_blocked_poses_name_the_contract_key_that_unblocks_them():
    """A blocker nobody can act on is a complaint. Each one cites the
    contract field that clears it."""
    for pose in ("arms_down", "pinch", "opposition"):
        reach = dh.reachability(pose)
        assert reach["state"] == dh.BLOCKED_CONTRACT
        assert reach["unblocked_by"]
        assert reach["needs_axis"]


def test_abduction_90_is_declared_rest_equivalent_and_substituted():
    """As literally written it is the identity transform on a rig that
    rests in a T-pose. The substitute is declared, and it does NOT
    claim to be anatomical 90-degree abduction."""
    assert dh.reachability("abduction_90")["state"] == dh.REST_EQUIVALENT

    sub = dh.substitution_for("abduction_90")
    assert sub["substitute"] == "overhead"
    assert dh.reachability("overhead")["state"] == dh.STRIKEABLE
    # The honesty clause is the point of the substitution, not decoration.
    assert "not the pose Gary named" in sub["honestly"]
    assert "180" in sub["honestly"]


def test_tpose_and_abduction_90_render_the_identical_frame():
    """Both are rest-equivalent on this rig, so a ratio of 1.000 on
    either is construction, not quality."""
    for pose in ("tpose", "abduction_90"):
        assert poseproof.resolve_pose(pose).rest_equivalent is True
        assert poseproof.resolve_pose(pose).channels == ()


# =====================================================================
# The floors: derived from the avatar, never typed in
# =====================================================================

def test_the_arm_model_is_validated_against_the_contracts_own_datum(
        contract):
    """The two-segment model is only usable because it reproduces a
    number the contract measured independently."""
    u = dh.ARM_MODEL["upper_mm"]
    l = dh.ARM_MODEL["lower_mm"]
    measured = dh.ARM_MODEL["rest_separation_mm"]

    # The contract's prose is the source; assert the module did not
    # drift from it.
    prose = contract["arm_chains"][0]["elbow_bend_axis"]["measured_by"]
    assert "431.084mm" in prose
    assert "256.761" in prose and "175.587" in prose

    assert u + l == pytest.approx(432.348, abs=1e-3)
    assert abs((u + l) - measured) < 1.5   # 1.264 mm, 0.29%


def test_the_elbow_floor_is_half_the_closure_the_bones_force(refs):
    """Not a chosen number: half of what two rigid segments hinged 90
    degrees produce on this rig's own lengths."""
    u, l = dh.ARM_MODEL["upper_mm"], dh.ARM_MODEL["lower_mm"]
    predicted = dh.ARM_MODEL["rest_separation_mm"] - math.sqrt(
        u * u + l * l + 2 * u * l * math.cos(math.radians(90.0)))
    assert predicted == pytest.approx(120.026, abs=1e-3)

    expectation, = dh.expectations_for("elbow_90")
    floor = dh.resolve_floor(expectation, refs)
    assert floor == pytest.approx(predicted / 2.0, abs=1e-6)
    assert expectation.direction == dh.DECREASE


def test_digit_floors_scale_by_each_digits_own_measured_length(refs):
    """A short digit is not held to a long digit's travel."""
    expectation, = dh.expectations_for("fist")
    lengths = {"Thumb": 49.34, "Index": 42.70,
               "Middle": 57.90, "Little": 49.34}
    for digit, length in lengths.items():
        floor = dh.resolve_floor(expectation, refs, digit=digit)
        assert floor == pytest.approx(0.35 * length, abs=1e-9)

    # And the floor is far below what a real 90-degree curl produces.
    for length in lengths.values():
        single_hinge_travel = 2 * length * math.sin(math.radians(45))
        assert 0.35 * length < single_hinge_travel / 2


def test_the_pinch_limit_is_a_ceiling_on_the_posed_value(contract):
    """Gary's ruling fixes 5 mm with NO WAIVER, and it is a CEILING on
    where the two tips END UP -- not a floor on how far the gap moved.

    INVERTED 2026-09-04 by `z12-pinch-enforcement`. This test used to
    assert `expectation.absolute is True`, and `absolute` on this class
    means an absolute FLOOR ON THE CHANGE. Read that way the ruling
    ACCEPTED a gap walking 52.7458 -> 47.7458 mm -- shrank exactly
    5 mm, still 42.7458 mm away from a pinch -- and REFUSED a hand
    already pinching at 4.0 -> 3.0 mm. Both are driven below.
    """
    expectation, = dh.expectations_for("pinch")
    assert expectation.measure == "thumb_pinch_gap_mm"
    assert expectation.ceiling_mm == 5.0
    assert expectation.unwaivable is True
    assert "5 mm" in expectation.ceiling_why
    assert "NO WAIVER" in expectation.ceiling_why.upper()
    # And explicitly NOT a floor on the change. That is the correction.
    assert expectation.absolute is False
    assert expectation.absolute_mm is None

    def score(rest_mm, posed_mm):
        return dh.score_pose(
            "pinch",
            _sample("rest", thumb_pinch_gap_mm=rest_mm),
            _sample("pinch", thumb_pinch_gap_mm=posed_mm), contract)

    def ceiling_row(result):
        return next(row for row in result["rows"]
                    if row["measure"].endswith("<=ceiling"))

    # THE CASE THE OLD ENCODING PASSED. It must now fail.
    assert score(52.7458, 47.7458)["verdict"] == dh.FAIL
    # THE CASE THE OLD ENCODING FAILED. Its ceiling row must now pass.
    assert ceiling_row(score(4.0, 3.0))["verdict"] == dh.PASS
    # The boundary, to a tenth of a micron, on opposite sides.
    assert ceiling_row(score(60.0, 5.0))["verdict"] == dh.PASS
    assert ceiling_row(score(60.0, 5.0001))["verdict"] == dh.FAIL


def test_a_ceiling_without_a_reason_is_refused():
    """The guard on the new guard, matching the absolute one below."""
    with pytest.raises(ValueError, match="ceiling"):
        dh.DeformExpectation(
            measure="x", direction=dh.DECREASE, reference=None,
            floor_ratio=None, why="", ceiling_mm=5.0)
    with pytest.raises(ValueError, match="unwaivable"):
        dh.DeformExpectation(
            measure="x", direction=dh.DECREASE, reference=None,
            floor_ratio=None, why="", unwaivable=True)


def test_an_absolute_expectation_without_a_reason_is_refused():
    """The guard on the guard."""
    with pytest.raises(ValueError, match="absolute"):
        dh.DeformExpectation(
            measure="x", direction=dh.DECREASE, reference=None,
            floor_ratio=None, why="", absolute=True, absolute_mm=1.0)


# =====================================================================
# THE HEADLINE. The failure neither neighbouring module can see.
# =====================================================================

def test_a_limb_that_moves_no_skin_fails(contract):
    """THE CASE THIS MODULE EXISTS FOR.

    Bones rotate perfectly; the mesh is bound to nothing, so every
    vertex stays exactly where it was. That sample scores a PERFECT
    card on every threshold in `deform_checks` -- max_edge_stretch
    1.0, min_edge_compression 1.0, min_face_area_ratio 1.0, all of
    them ceilings on badness with no floor anywhere -- and `poseproof`
    reports APPLIED because it samples bones and never a vertex.

    Here it must go red.
    """
    rest = _sample("rest", wrist_to_shoulder_mm=431.084)
    posed = _sample("elbow_90", wrist_to_shoulder_mm=431.084)  # unmoved

    result = dh.score_pose("elbow_90", rest, posed, contract)
    assert result["verdict"] == dh.FAIL
    row, = result["rows"]
    assert row["change_mm"] == 0.0
    assert row["verdict"] == dh.FAIL


def test_a_limb_whose_skin_follows_its_bones_passes(contract):
    """The positive control. The geometric prediction, which is what a
    correctly bound mesh actually produces."""
    rest = _sample("rest", wrist_to_shoulder_mm=431.084)
    posed = _sample("elbow_90", wrist_to_shoulder_mm=311.058)

    result = dh.score_pose("elbow_90", rest, posed, contract)
    assert result["verdict"] == dh.PASS
    assert result["rows"][0]["change_mm"] == pytest.approx(-120.026,
                                                           abs=1e-3)


def test_the_sign_is_checked_not_just_the_magnitude(contract):
    """The eyelid failure, transplanted: `EyeWide` NARROWED the eye by
    5.75 mm and no render caught it. A wrist that moves 200 mm the
    WRONG WAY clears any magnitude-only check."""
    rest = _sample("rest", wrist_to_shoulder_mm=431.084)
    posed = _sample("elbow_90", wrist_to_shoulder_mm=631.084)   # +200

    result = dh.score_pose("elbow_90", rest, posed, contract)
    assert result["verdict"] == dh.FAIL
    assert result["rows"][0]["change_mm"] == pytest.approx(200.0)


def test_a_point_that_also_curled_the_index_is_a_fist(contract):
    """The negative check. Three digits closing is not enough: a
    positive-only proof calls this APPLIED and the caption lies."""
    closed = {"digit_tip_to_palm_mm:Thumb": 60.0,
              "digit_tip_to_palm_mm:Middle": 70.0,
              "digit_tip_to_palm_mm:Little": 60.0,
              "digit_tip_to_palm_mm:Index": 55.0}
    rest = _sample("rest", **closed)

    good = dict(closed)
    good.update({"digit_tip_to_palm_mm:Thumb": 20.0,
                 "digit_tip_to_palm_mm:Middle": 25.0,
                 "digit_tip_to_palm_mm:Little": 20.0})
    assert dh.score_pose("point", rest, _sample("point", **good),
                         contract)["verdict"] == dh.PASS

    bad = dict(good)
    bad["digit_tip_to_palm_mm:Index"] = 15.0        # the index curled too
    result = dh.score_pose("point", rest, _sample("point", **bad),
                           contract)
    assert result["verdict"] == dh.FAIL
    failed = [r["measure"] for r in result["rows"]
              if r["verdict"] == dh.FAIL]
    assert failed == ["digit_tip_to_palm_mm:Index"]


# =====================================================================
# The four refusals
# =====================================================================

def test_a_cross_pose_row_is_pose_confounded_and_not_certifiable():
    """The refusal the brief names. Delegated to `compare_poses`, which
    is the function that already carries the 50.370 mm."""
    row = dh.row_comparability([
        {"leg": Leg.ORIGINAL.value, "pose": "as_authored"},
        {"leg": Leg.NEW.value, "pose": "elbow_90"},
    ])
    assert row["comparability"] == Comparability.POSE_CONFOUNDED.value
    assert row["certifiable"] is False
    assert "50.370" in row["why"]


def test_a_same_pose_row_clears_the_pose_question_only():
    """It must not claim MATCHED on its own -- the camera is somebody
    else's question, and claiming otherwise is how a subject-attached
    camera gets read as world-locked."""
    row = dh.row_comparability([
        {"leg": Leg.REJECTED.value, "pose": "elbow_90"},
        {"leg": Leg.NEW.value, "pose": "elbow_90"},
    ])
    assert row["comparability"] == Comparability.MATCHED_COMPARABLE.value
    assert row["certifiable"] is None
    assert "camera" in row["why"]


def test_an_undeclared_pose_is_refused_rather_than_assumed_rest():
    """'An unlabelled number is not a rest number by default.'"""
    row = dh.row_comparability([
        {"leg": Leg.NEW.value, "pose": "   "},
        {"leg": Leg.REJECTED.value, "pose": "elbow_90"},
    ])
    assert row["comparability"] == Comparability.POSE_CONFOUNDED.value
    assert row["pairs"][0]["verdict"] == "POSE_UNKNOWN"


def test_the_original_is_refused_a_deformation_score(contract):
    """It has no rest/posed pair and never will. UNMEASURABLE, and no
    number is emitted."""
    rest = _sample("rest", wrist_to_shoulder_mm=431.084)
    posed = _sample("elbow_90", wrist_to_shoulder_mm=311.058)

    result = dh.score_pose("elbow_90", rest, posed, contract,
                           leg=Leg.ORIGINAL.value)
    assert result["verdict"] == dh.UNMEASURABLE
    assert result["refusal"] == dh.IMPOSSIBLE_NO_ARMATURE
    assert result["rows"] == []


def test_a_blocked_pose_is_refused_and_cites_its_unblocker(contract):
    """INVERTED 2026-09-04: `pinch` is no longer the blocked pose,
    because `hands.digits[Thumb].opposition_axis` declares its axis.
    `arms_down` still is -- both arm chains carry
    `"abduction_axis": null`, a key that is PRESENT with a declaration
    that is ABSENT -- so the refusal is asserted where it holds."""
    rest = _sample("rest", axilla_gap_mm=90.0)
    posed = _sample("arms_down", axilla_gap_mm=30.0)

    result = dh.score_pose("arms_down", rest, posed, contract)
    assert result["verdict"] == dh.UNMEASURABLE
    assert result["refusal"] == dh.BLOCKED_CONTRACT
    assert "abduction_axis" in result["unblocked_by"]

    # And the pose that used to be refused here now SCORES, and fails
    # on the shipped master's own measured gap rather than falling
    # silent.
    pinch = dh.score_pose(
        "pinch", _sample("rest", thumb_pinch_gap_mm=52.7458),
        _sample("pinch", thumb_pinch_gap_mm=52.7458), contract)
    assert pinch["refusal"] is None
    assert pinch["verdict"] == dh.FAIL


def test_a_rest_equivalent_pose_is_refused_a_deformation_score(contract):
    """Scoring it would certify a rig that deforms nothing: the ratio
    is 1.000 by construction."""
    for pose in ("tpose", "abduction_90", "open_hand"):
        result = dh.score_pose(pose, _sample("rest"), _sample(pose),
                               contract)
        assert result["verdict"] == dh.UNMEASURABLE
        assert result["refusal"] == dh.REST_EQUIVALENT
        assert "1.000 by construction" in result["why"]


def test_a_posed_sample_labelled_with_another_pose_is_refused(contract):
    """A delta taken across two poses measures the pose."""
    rest = _sample("rest", wrist_to_shoulder_mm=431.084)
    posed = _sample("forward_raise", wrist_to_shoulder_mm=311.058)

    result = dh.score_pose("elbow_90", rest, posed, contract)
    assert result["verdict"] == dh.UNMEASURABLE
    assert result["refusal"] == "POSE_MISLABELLED"


# =====================================================================
# Absence must fail, never pass
# =====================================================================

def test_an_uncalibrated_floor_returns_unmeasurable_not_zero(refs):
    """A zero floor passes everything. That is the vacuous pass wearing
    a number."""
    expectation, = dh.expectations_for("forward_raise")
    floor = dh.resolve_floor(expectation, refs)
    assert isinstance(floor, Unmeasurable)
    assert floor.code == "UNCALIBRATED_FLOOR"
    assert floor != 0
    assert floor != 0.0


def test_a_missing_measurement_refuses_rather_than_scoring(contract):
    """The missing-key case that has produced a vacuous PASS here
    before."""
    rest = _sample("rest", wrist_to_shoulder_mm=431.084)
    posed = _sample("elbow_90")                    # no measures at all

    result = dh.score_pose("elbow_90", rest, posed, contract)
    assert result["verdict"] == dh.UNMEASURABLE
    assert result["rows"][0]["verdict"] == dh.UNMEASURABLE


def test_one_unmeasured_row_sinks_the_whole_pose(contract):
    """An unmeasured row is not a passed row, even beside a real
    pass."""
    closed = {"digit_tip_to_palm_mm:Thumb": 60.0,
              "digit_tip_to_palm_mm:Middle": 70.0,
              "digit_tip_to_palm_mm:Little": 60.0,
              "digit_tip_to_palm_mm:Index": 55.0}
    rest = _sample("rest", **closed)
    posed_measures = {"digit_tip_to_palm_mm:Thumb": 20.0,
                      "digit_tip_to_palm_mm:Middle": 25.0,
                      "digit_tip_to_palm_mm:Little": 20.0}
    # Index missing entirely from the posed sample.
    result = dh.score_pose("point", rest, _sample("point",
                                                  **posed_measures),
                           contract)
    assert result["verdict"] == dh.UNMEASURABLE
    assert any(r["verdict"] == dh.PASS for r in result["rows"])


def test_unmeasurable_never_serialises_as_a_number(refs):
    """It must survive to the report as a reason, not a zero."""
    expectation, = dh.expectations_for("forward_raise")
    floor = dh.resolve_floor(expectation, refs)
    assert json.loads(json.dumps({"floor": str(floor)}))["floor"]
    assert "UNCALIBRATED_FLOOR" in str(floor)


def test_a_contract_with_no_arm_chain_cannot_scale_an_arm_floor():
    """Anatomy comes from the contract. With no chain there is no
    length, and the floor refuses instead of scaling by zero."""
    refs = dh.reference_lengths({"arm_chains": [], "hands": {}})
    expectation, = dh.expectations_for("elbow_90")
    floor = dh.resolve_floor(expectation, refs)
    assert isinstance(floor, Unmeasurable)
    assert floor.code == "NO_ARM_CHAIN"


# =====================================================================
# The document, and the conflict it has to surface
# =====================================================================

def test_the_document_is_json_serialisable():
    """The Lead consumes it as a file."""
    text = json.dumps(dh.harness_document(), default=str)
    assert json.loads(text)["schema_version"] == dh.SCHEMA_VERSION


def test_the_document_states_the_opposition_conflict():
    """Gary's ruling REQUIRES thumb opposition; the contract measured
    that it does not oppose and carries a four-digit-paw exception.
    Both are true, and the gap costs two of his ten poses."""
    conflict = dh.harness_document()["opposition_conflict"]
    assert "REQUIRED" in conflict["ruling"]
    assert "four-digit-paw" in conflict["contract"]
    assert "opposition_axis" in conflict["unblocked_by"]
    assert "does not own contracts/" in conflict["owner"]


def test_the_document_approves_nothing():
    """Gary is the visual gate."""
    doc = dh.harness_document()
    assert "Nothing" in doc["approves"]
    assert "visual gate" in doc["approves"]


def test_the_module_never_claims_to_replace_the_neighbouring_checks():
    """Deformation is one of Gary's three acceptance terms, not all
    three."""
    doc = dh.harness_document()
    assert "deform_checks" in doc["purpose"]
    assert "poseproof" in doc["purpose"]
    assert set(doc["refuses"]) == {
        "cross_pose_comparison", "original_deformation_score",
        "uncalibrated_floor", "rest_equivalent_scored"}
