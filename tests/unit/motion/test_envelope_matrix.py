"""The commercial envelope, and the compensating-proportions detector.

THE WORKED EXAMPLE, reproduced by measurement rather than quoted:
Lord Zyvrax's lateral reach clears its requirement by 0.44% on
shoulders 25% wider than the body it is matched to, while forward,
overhead and cross-body all fail by 40mm. One pooled reach score reads
green. That is the defect this whole module exists to name, and the
test at the bottom of this file is what proves it is named.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.motion import contracts as contracts_mod
from factory.motion import envelope, ik_matrix
from factory.motion.gates import (
    FAIL, GATE_LIBRARY, GateSet, OWNER_REFERENCE_GATES, PASS,
    ThresholdError,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN = (REPO_ROOT / "tests" / "fixtures" / "motion"
          / "zyvrax-gate-verdicts.json")


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def profiles():
    return envelope.load_all(REPO_ROOT)


# --------------------------------------------------------------------
# Retiring one person's body as the release requirement
# --------------------------------------------------------------------

def test_no_gate_may_require_one_persons_tape_measurements():
    """`reach_ratio` scored a commercial avatar against Gary's body.
    It stays in the library for diagnosis and is refused as a release
    requirement -- deleting it would erase the record of why the
    envelope exists, and leaving it selectable would let the
    retirement be undone by editing a JSON file."""
    assert "reach_ratio" in GATE_LIBRARY
    assert "reach_ratio" in OWNER_REFERENCE_GATES
    with pytest.raises(ThresholdError) as caught:
        GateSet.from_contract({
            "contract_id": "private-body", "version": "1.0.0",
            "required_gates": ["reach_ratio"]})
    assert "ONE PERSON'S BODY" in str(caught.value)


def test_the_gary_body_measurements_file_is_no_longer_required():
    """`c8_reach.py:59` refuses to run without it. That refusal was
    right for a forensic wave and is not a release dependency: the
    file has never existed and the envelope certifies without it."""
    assert not (REPO_ROOT / "measurements" / "gary-body.json").exists()
    _, motion = contracts_mod.load_pair(REPO_ROOT, "lord-zyvrax")
    assert "reach_ratio" not in motion.required_gates
    assert motion.compatibility_profiles


def test_an_owner_reference_profile_is_not_a_release_requirement(
        tmp_path):
    """Gary's body may explain his headset report. It may not be what
    strangers have to fit."""
    root = _profile_root(tmp_path, {
        "schema": "af-body-profile/1",
        "profile_id": "owner-gary", "version": "1.0.0",
        "source": "owner_reference", "owner_reference": True,
        "citation": "One person's tape measurements, recorded for "
                    "diagnosis and for explaining a headset report.",
        "ratios": {}, "directions": {}})
    chosen = envelope.release_profiles(root, ["owner-gary"])
    assert chosen["profiles"] == {}
    assert chosen["refused_owner_reference"][0]["profile"] == \
        "owner-gary"

    # ...unless the manifest says the avatar was commissioned FOR them.
    commissioned = envelope.release_profiles(
        root, ["owner-gary"], manifest={"commission": {"for": "Gary"}})
    assert "owner-gary" in commissioned["profiles"]


def _profile_root(tmp_path, profile):
    (tmp_path / "schema").mkdir()
    (tmp_path / "schema" / envelope.BODY_SCHEMA).write_text(
        (REPO_ROOT / "schema" / envelope.BODY_SCHEMA)
        .read_text(encoding="utf-8"), encoding="utf-8")
    directory = tmp_path / "contracts" / "bodies"
    directory.mkdir(parents=True)
    (directory / f"{profile['profile_id']}.json").write_text(
        json.dumps(profile), encoding="utf-8")
    return tmp_path


# --------------------------------------------------------------------
# The two conventions, and their disagreement
# --------------------------------------------------------------------

#: The two CONVENTION profiles whose disagreement IS the envelope. Named
#: rather than counted: `contracts/bodies/` is a directory anything may be
#: added to, and this test is about these two.
CONVENTIONS = ("arm-span-convention", "segment-sum-convention")


def test_both_conventions_are_authored_and_cited(profiles):
    """WAS an exact-set equality, and that made it a test about the
    directory's contents rather than about the two conventions it names.

    `schema/af-body-profile-1.schema.json` declares four other `source`
    values -- `anthropometric_survey`, `percentile`, `synthetic`,
    `owner_reference` -- so the schema has always described an OPEN set,
    while this assertion described a closed one. The first profile to use a
    declared-but-unused source (`hand-proportion-survey`) turned it red
    without anything being wrong with either convention.

    The properties this test exists to hold are asserted on the two named
    conventions, which is what its name promises. `test_no_percentile_
    profile_was_invented` below still guards the thing the exact set was
    doing by accident: that nobody invents a percentile table.
    """
    assert set(profiles) >= set(CONVENTIONS), (
        f"a convention profile went missing: {sorted(profiles)}")
    for name in CONVENTIONS:
        profile = profiles[name]
        assert profile.source == "convention"
        assert "c8_reach" in profile.data["citation"]
        assert not profile.provisional


def test_a_non_convention_profile_is_provisional_and_says_where_it_came_from(
        profiles):
    """The guard that replaces what the exact set was providing.

    Anything in `contracts/bodies/` that is NOT one of the two conventions
    is a profile nobody derived from `c8_reach`'s recorded arithmetic, so it
    must declare itself provisional and cite something. Without this, the
    relaxation above would let an uncited profile in unnoticed.
    """
    for name, profile in sorted(profiles.items()):
        if name in CONVENTIONS:
            continue
        assert profile.provisional, (
            f"{name} is not a convention and is not marked provisional; a "
            f"cell scored against it would be counted as a pass")
        assert len(profile.data["citation"]) >= 40, name


def test_the_two_conventions_disagree_by_the_recorded_amount(profiles):
    """76mm about this one rig, which is more than half the deficit
    being argued about. Representing the disagreement is the point;
    resolving it by fiat is what the envelope refuses to do."""
    span = profiles["arm-span-convention"]
    segment = profiles["segment-sum-convention"]
    eye_m = 1.6127
    span_mm = span.band(
        "shoulder_to_wrist_over_eye_height")["target"] * eye_m * 1000
    segment_mm = segment.band(
        "shoulder_to_wrist_over_eye_height")["target"] * eye_m * 1000
    assert span_mm == pytest.approx(496.2, abs=0.5)
    assert segment_mm == pytest.approx(572.1, abs=0.5)
    assert segment_mm - span_mm == pytest.approx(75.9, abs=1.0)


def test_no_percentile_profile_was_invented(profiles):
    """Authoring one honestly needs an anthropometric table this
    repository does not have. Writing plausible ratios and labelling
    them `percentile` would be inventing the exact thing `c8_reach`
    refused to invent, one layer further from anyone who could check
    it."""
    assert not any(profile.source == "percentile"
                   for profile in profiles.values())
    for profile in profiles.values():
        for band in (profile.data.get("ratios") or {}).values():
            assert len(band["derivation"]) >= 20


def test_every_ratio_carries_arithmetic_a_reader_can_redo(profiles):
    span = profiles["arm-span-convention"]
    band = span.band("shoulder_width_over_stature")
    # 513.620 / 1.25 = 410.9mm, and 410.9 / 1723.0 = 0.23849.
    assert band["target"] == pytest.approx(410.9 / 1723.0, abs=1e-4)
    assert "513.620" in band["derivation"]


# --------------------------------------------------------------------
# The avatar's own ratios
# --------------------------------------------------------------------

def test_ratios_are_normalised_against_eye_height(golden):
    """VRChat scales a wearer from the VIEWPOINT, not from skeleton
    height."""
    ratios = envelope.avatar_ratios(
        golden["facts"]["pc_repaired"]["arms"])
    assert ratios["shoulder_to_wrist_over_eye_height"] == \
        pytest.approx(0.26731, abs=1e-5)
    assert "eye height" in ratios["_normalisation"]


def test_both_sides_are_visible(golden):
    """A report showing only ratios cannot be checked against a tape
    measure; one showing only millimetres cannot be compared to a
    body."""
    ratios = envelope.avatar_ratios(
        golden["facts"]["pc_repaired"]["arms"])
    assert ratios["_absolute_mm"]["biacromial_mm"] == 513.621
    assert ratios["shoulder_width_over_eye_height"] == \
        pytest.approx(0.31849, abs=1e-4)


# --------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------

def _reach(shoulder_to_wrist_m, lateral_from_centre_m,
           to_chest_m=0.0812, eye_m=1.6127):
    return {
        "lateral": {
            "from_centre_over_eye_height": lateral_from_centre_m / eye_m,
            "over_eye_height": shoulder_to_wrist_m / eye_m},
        "forward": {"over_eye_height": shoulder_to_wrist_m / eye_m},
        "overhead": {"over_eye_height": shoulder_to_wrist_m / eye_m},
        "cross_body": {"over_eye_height": shoulder_to_wrist_m / eye_m},
        "to_chest": {"over_eye_height": to_chest_m / eye_m},
    }


def test_the_datum_is_matched_and_never_converted(profiles):
    """Lateral reach is measured from the MIDLINE and forward reach
    from the SHOULDER. Handing one to the other silently adds half a
    shoulder width."""
    span = profiles["arm-span-convention"]
    assert span.direction("lateral")["datum"] == "centre"
    assert span.direction("forward")["datum"] == "shoulder"

    # A sweep that measured only from the shoulder cannot answer a
    # midline requirement, and the cell says UNMEASURED rather than
    # quietly using the shoulder number.
    shoulder_only = {"lateral": {"over_eye_height": 0.42}}
    row = ik_matrix.score_profile(span, {}, shoulder_only)
    assert row["cells"]["lateral"]["verdict"] == ik_matrix.UNMEASURED


def test_a_minimum_reach_direction_is_scored_the_other_way_round(
        profiles):
    """`to_chest` is a CEILING: the wrist must come WITHIN it. Scoring
    it like the others would reward an arm that cannot bend."""
    span = profiles["arm-span-convention"]
    assert span.direction("to_chest")["inverted"] is True

    close = ik_matrix.score_direction(span, "to_chest", 0.02)
    assert close["verdict"] == ik_matrix.PASS
    far = ik_matrix.score_direction(span, "to_chest", 0.05035)
    assert far["verdict"] == ik_matrix.FAIL


def test_a_narrow_pass_is_marginal_and_never_rounded_up(profiles):
    """0.44% of the requirement. Calling that a clean pass is how the
    whole defect stayed invisible."""
    span = profiles["arm-span-convention"]
    cell = ik_matrix.score_direction(span, "lateral", 0.42065)
    assert cell["verdict"] == ik_matrix.MARGINAL
    assert cell["margin_fraction"] < 0.02
    generous = ik_matrix.score_direction(span, "lateral", 0.50)
    assert generous["verdict"] == ik_matrix.PASS


def test_a_row_passes_only_if_every_direction_passes(profiles):
    """Not an average, not a majority, and not 'the ones we
    measured'."""
    span = profiles["arm-span-convention"]
    ratios = {"shoulder_to_wrist_over_eye_height": 0.31,
              "shoulder_width_over_eye_height": 0.255}
    row = ik_matrix.score_profile(
        span, ratios, _reach(0.4962, 0.6754, to_chest_m=0.03))
    assert row["verdict"] == ik_matrix.PASS

    one_short = ik_matrix.score_profile(
        span, ratios, _reach(0.4962, 0.6754, to_chest_m=0.12))
    assert one_short["verdict"] == ik_matrix.FAIL
    assert one_short["failed_directions"] == ["to_chest"]


def test_an_unmeasured_direction_fails_the_row(profiles):
    """Missing evidence is never a pass."""
    span = profiles["arm-span-convention"]
    partial = _reach(0.4962, 0.6754, to_chest_m=0.03)
    del partial["overhead"]
    row = ik_matrix.score_profile(span, {}, partial)
    assert row["verdict"] == ik_matrix.FAIL
    assert row["unmeasured_directions"] == ["overhead"]


def test_the_ratio_bands_are_diagnostic_and_say_so(profiles):
    """An avatar is allowed to be shaped unlike a person, and reach is
    what is gated rather than shape."""
    span = profiles["arm-span-convention"]
    row = ik_matrix.score_profile(
        span, {"eye_height_over_stature": 0.84865},
        _reach(0.4962, 0.6754, to_chest_m=0.03))
    assert row["ratios"]["eye_height_over_stature"]["verdict"] == \
        "BELOW"
    # ...and the row still passes, because reach is what is gated.
    assert row["verdict"] == ik_matrix.PASS
    assert "NOT gates" in row["ratios_are_diagnostic"]


def test_an_out_of_band_ratio_may_be_a_wrong_denominator(profiles):
    """The trap this avatar walked into.

    0.84865 on eye-height-over-stature looked like the obvious
    consequence of being a feline with a tall crown. It was not: it
    was 158.9mm of EARS in the denominator. Measured to the crown the
    figure is 0.9261 -- very nearly the human 0.936, and inside a band
    the ear reading missed by a mile.

    A ratio out of band because the denominator is wrong looks exactly
    like one out of band because the avatar is unusual, and only the
    contract's `stature` block tells them apart.
    """
    span = profiles["arm-span-convention"]
    ears = span.within("eye_height_over_stature", 1.6127 / 1.90031)
    crown = span.within("eye_height_over_stature", 1.6127 / 1.74138)
    assert ears["measured"] == pytest.approx(0.84865, abs=1e-4)
    assert crown["measured"] == pytest.approx(0.9261, abs=1e-4)
    assert ears["verdict"] == "BELOW"
    # Still just under the band, but by 0.004 rather than by 0.09.
    assert abs(crown["measured"] - crown["low"]) < 0.005


# --------------------------------------------------------------------
# THE COMPENSATING-PROPORTIONS DETECTOR
# --------------------------------------------------------------------

def test_wide_shoulders_alone_are_not_a_finding(profiles):
    """A wide-shouldered character is a legitimate design. What is a
    defect is a reach check that reads green because of it."""
    span = profiles["arm-span-convention"]
    row = ik_matrix.score_profile(
        span,
        {"shoulder_width_over_eye_height": 0.31849,
         "shoulder_to_wrist_over_eye_height": 0.31},
        _reach(0.4962, 0.6754, to_chest_m=0.03))
    assert row["compensating_proportions"]["compensating"] is False


def test_a_short_arm_alone_is_not_reported_as_compensation(profiles):
    """It is reported as a failing reach, which is a different
    sentence and a different repair."""
    span = profiles["arm-span-convention"]
    row = ik_matrix.score_profile(
        span,
        {"shoulder_width_over_eye_height": 0.255,
         "shoulder_to_wrist_over_eye_height": 0.26731},
        _reach(0.431084, 0.55, to_chest_m=0.03))
    assert row["compensating_proportions"]["compensating"] is False
    assert "lateral" in row["failed_directions"]


def test_the_worked_example_is_detected(golden, profiles):
    """THE CASE THE WHOLE MODULE EXISTS FOR.

    Lateral clears by 0.44% on shoulders 25% wider than the body it is
    matched to; forward, overhead and cross-body all fail by 40mm. A
    pooled reach score reads green.
    """
    span = profiles["arm-span-convention"]
    ratios = envelope.avatar_ratios(
        golden["facts"]["pc_repaired"]["arms"])
    row = ik_matrix.score_profile(
        span, ratios, _reach(0.431084, 0.67838))

    assert row["cells"]["lateral"]["verdict"] == ik_matrix.MARGINAL
    assert row["failed_directions"] == [
        "cross_body", "forward", "overhead", "to_chest"]

    finding = row["compensating_proportions"]["findings"][0]
    assert finding["direction"] == "lateral"
    assert finding["subsidised_by"] == "shoulder_width_over_eye_height"
    assert finding["at_the_expense_of"] == \
        "shoulder_to_wrist_over_eye_height"
    assert "not the defect" in finding["why"]


def test_the_whole_matrix_against_the_current_master(golden):
    """Both profiles, and the gate facts the certificate reads."""
    _, motion = contracts_mod.load_pair(REPO_ROOT, "lord-zyvrax")
    chosen = envelope.release_profiles(
        REPO_ROOT, motion.compatibility_profiles)
    assert chosen["missing"] == []

    ratios = envelope.avatar_ratios(
        golden["facts"]["pc_repaired"]["arms"])
    matrix = ik_matrix.build(
        chosen["profiles"], ratios, _reach(0.431084, 0.67838),
        motion.marginal_fraction)

    assert matrix["all_rows_pass"] is False
    assert len(matrix["failed_cells"]) == 9
    assert matrix["marginal_cells"] == ["arm-span-convention/lateral"]
    assert matrix["compensating_cells"] == [
        "arm-span-convention/lateral"]

    facts = {"ik": {
        "failed_cell_count": len(matrix["failed_cells"]),
        "compensating_cell_count": len(matrix["compensating_cells"]),
        "missing_profile_count": len(matrix["missing_profiles"])}}
    assert GATE_LIBRARY["directional_reach"].evaluate(
        facts)["status"] == FAIL
    assert GATE_LIBRARY["compensating_proportions"].evaluate(
        facts)["status"] == FAIL
    assert GATE_LIBRARY["ik_matrix_complete"].evaluate(
        facts)["status"] == PASS


def test_a_profile_named_but_not_authored_refuses(tmp_path):
    """Certifying against a shorter list than was asked for is
    certifying against a different requirement."""
    chosen = envelope.release_profiles(
        REPO_ROOT, ["arm-span-convention", "adult-p50-mixed"])
    assert chosen["missing"] == ["adult-p50-mixed"]
    matrix = ik_matrix.build(
        chosen["profiles"], {}, {},
        missing_profiles=chosen["missing"])
    assert matrix["complete"] is False
    assert matrix["all_rows_pass"] is False
    assert GATE_LIBRARY["ik_matrix_complete"].evaluate(
        {"ik": {"missing_profile_count": 1}})["status"] == FAIL


def test_the_human_matrix_names_the_subsidised_cell(golden, profiles):
    ratios = envelope.avatar_ratios(
        golden["facts"]["pc_repaired"]["arms"])
    matrix = ik_matrix.build(profiles, ratios,
                             _reach(0.431084, 0.67838))
    text = "\n".join(ik_matrix.human(matrix))
    assert "COMPENSATING PROPORTIONS" in text
    assert "arm-span-convention/lateral" in text
    assert "MARGINAL" in text


# --------------------------------------------------------------------
# The midline datum, measured rather than assumed
# --------------------------------------------------------------------

def test_lateral_reach_is_measured_from_the_avatars_own_midline():
    """Not an assumed x = 0: a rig authored off origin would read as
    reaching further on one side, and the asymmetry would be entirely
    in the datum."""
    from factory.motion import sweep

    samples = [
        {"pose": "arm.lateral", "side": "Left",
         "shoulder": [5.25, 0, 1.4], "wrist": [5.7, 0, 1.4]},
        {"pose": "arm.lateral", "side": "Right",
         "shoulder": [4.75, 0, 1.4], "wrist": [4.3, 0, 1.4]},
    ]
    reach = sweep.directional_reach(samples, eye_height_m=1.6127)
    # The midline is 5.0, so both wrists are 0.7 out, not 5.7 and 4.3.
    assert reach["lateral"]["from_centre_m"] == pytest.approx(0.7)
    assert reach["lateral"]["datum_shoulder_m"] == pytest.approx(0.45)
