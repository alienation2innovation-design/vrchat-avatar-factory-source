"""Lord Zyvrax's thumb: which archetype certifies him, and the controls.

Two halves, and they fail for different reasons.

THE ARCHETYPE. `contracts/anatomy/lord-zyvrax.json` binds
`vrchat-humanoid-paw-4`, whose ENTIRE argument for waiving
`thumb_opposition` is a retracted measurement: q10_hand_forensics
recorded Thumb 49.34 = Little 49.34 mm, "so the four digits lie
parallel; it is a paw". The rig measures Thumb 111.9999 mm against a
Little of 57.2321 mm -- the thumb is the LONGEST digit, 1.957x the
shortest. Meanwhile `contracts/avatar-parity/lord-zyvrax.json` binds
`vrchat-humanoid-hand-4` and `contracts/hands/lord-zyvrax.json`
demands `status_must_not_be: NOT_APPLICABLE`. Three files, three
answers, and NOTHING IN THIS REPOSITORY COMPARES THEM.

THE CONTROLS. A gate that cannot fail proves nothing. Every control
here is driven through the real `factory/motion/hand.py` path --
`measure_opposition()` then `professional_hand_certificate()` -- not
asserted as a constant. Three of them are new, and each closes a hole
the existing suite left open:

  MARGIN_FROM_SPLAY_NOISE      only O2 refuses; the thumb is untouched
  NEAR_ORTHOGONAL              O1-O4 all PASS; only O5 refuses
  BONE_ARITHMETIC_ONLY         all five PASS; the SURFACE refuses

That last one replays generation 9fae9b36c7b0, promoted and rolled
back 62 minutes later as visibly deformed. Without it this suite would
certify the exact hand the campaign exists to prevent.

Pure host-side. No Blender: Z3 holds the capacity-1 lease.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

from factory.motion import hand as hand_mod

REPO = Path(__file__).resolve().parents[3]

THUMB_CONTRACT = REPO / "contracts" / "thumb" / "lord-zyvrax-thumb.json"
HANDS_CONTRACT = REPO / "contracts" / "hands" / "lord-zyvrax.json"
ANATOMY_CONTRACT = REPO / "contracts" / "anatomy" / "lord-zyvrax.json"
PARITY_CONTRACT = REPO / "contracts" / "avatar-parity" / "lord-zyvrax.json"
MOTION_DIR = REPO / "contracts" / "motion"

RULED_ARCHETYPE = "vrchat-humanoid-hand-4"
WAIVED_ARCHETYPE = "vrchat-humanoid-paw-4"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def thumb_contract():
    return _load(THUMB_CONTRACT)


@pytest.fixture(scope="module")
def hands_contract():
    return _load(HANDS_CONTRACT)


@pytest.fixture(scope="module")
def hands_fixtures():
    """Reuse the existing synthetic hands rather than re-inventing them.

    `tests/unit/motion/test_hand_system.py` already builds a paw, a
    rotated-finger fake and a real opposed thumb in a palm-local frame.
    Rebuilding them here would be a second geometry to keep in step.
    It is loaded by path because sibling test modules are not a package.
    """
    path = REPO / "tests" / "unit" / "motion" / "test_hand_system.py"
    spec = importlib.util.spec_from_file_location(
        "_z_thumb_hand_fixtures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Surface facts for a hand whose mesh is clean. `self_intersections`
# is 21 rather than 0 on purpose: the 0.9.0 repaired master -- the
# build this lineage treats as clean -- makes 21 crossings at a full
# fist, because linear blend skinning creases a CORRECT hand into
# itself at 195 degrees of curl. The release rule is the distal
# cross-digit count above it.
CLEAN_SURFACE = {
    "distal_cross_digit_self_intersections": 0,
    "self_intersections": 21,
    "max_cross_digit_weight": 0.01,
    "palm_area_fraction": 0.92,
    "thumb_web_worst_edge_stretch": 1.2,
}


def _certify(hand, contract, **extra):
    """Drive the REAL measurement and certificate path."""
    facts = hand_mod.measure_opposition(hand["bones"])
    facts.update(CLEAN_SURFACE)
    facts.update(extra)
    return facts, hand_mod.professional_hand_certificate(facts, contract)


# ---------------------------------------------------------------------
# The archetype determination
# ---------------------------------------------------------------------

def test_the_waived_archetype_is_refused_by_the_repositorys_own_lint():
    """paw-4 is illegal TODAY under factory/motion/hand.py's own rule.

    Not a new rule and not this lane's opinion: `applies_to` is
    `humanoid_derived`, `thumb_opposition` sits in `not_applicable`,
    and no `limited_non_humanoid` declaration with an approver and a
    date exists. The lint written to stop exactly this returns a
    refusal.
    """
    paw = _load(MOTION_DIR / f"{WAIVED_ARCHETYPE}.json")
    problems = hand_mod.lint_humanoid_thumb_waiver(paw)

    assert problems, (
        "vrchat-humanoid-paw-4 waives thumb_opposition on a humanoid "
        "contract with no limited_non_humanoid declaration; the lint "
        "must refuse it")
    assert any("thumb_opposition" in p for p in problems)
    assert paw.get("limited_non_humanoid") is not True
    assert not paw.get("limited_non_humanoid_approved_by")


def test_the_ruled_archetype_is_lint_clean_and_requires_the_gate():
    """hand-4 is the archetype that certifies an opposable thumb."""
    hand4 = _load(MOTION_DIR / f"{RULED_ARCHETYPE}.json")

    assert hand_mod.lint_humanoid_thumb_waiver(hand4) == []
    assert hand4["not_applicable"] == []
    assert "thumb_opposition" in hand4["required_gates"]
    # Zyvrax is humanoid_derived; the switch needs no schema change.
    assert "humanoid_derived" in hand4["applies_to"]


def test_the_two_archetypes_differ_by_exactly_the_thumb_gate():
    """The migration moves ONE gate, so its blast radius is knowable.

    hand-4's own notes claim it is paw-4's gate list unchanged with
    `thumb_opposition` moved from `not_applicable` into
    `required_gates`. That claim is asserted here rather than trusted,
    because it is the whole reason the switch is safe to reason about.
    """
    paw = _load(MOTION_DIR / f"{WAIVED_ARCHETYPE}.json")
    hand4 = _load(MOTION_DIR / f"{RULED_ARCHETYPE}.json")

    added = set(hand4["required_gates"]) - set(paw["required_gates"])
    removed = set(paw["required_gates"]) - set(hand4["required_gates"])

    assert added == {"thumb_opposition"}
    assert removed == set()
    assert paw["required_sweeps"] == hand4["required_sweeps"]
    waived_paw = {row["gate"] for row in paw["not_applicable"]}
    assert waived_paw == {"thumb_opposition"}


def test_lord_zyvrax_is_the_only_consumer_of_the_paw_archetype():
    """The stated reason for leaving the waiver in force is FALSE.

    The waiver says it stays because the archetype "is shared with
    gumbo-gator and kairo, so a removal changes three characters'
    verdicts". Both of those characters bind hand-4 and name paw-4
    only in prose, to refuse it. Retiring the waiver moves exactly one
    verdict.
    """
    bound = {}
    for path in sorted((REPO / "contracts" / "anatomy").glob("*.json")):
        data = _load(path)
        archetype = data.get("motion_archetype")
        if archetype:
            bound.setdefault(archetype, []).append(data["avatar_id"])

    # THE CLAIM SURVIVED THE MIGRATION AND IS NOW PROVEN BY IT.
    #
    # This asserted `bound[paw-4] == ["lord-zyvrax"]` -- that the
    # waiver's stated reason for staying, "it is shared with
    # gumbo-gator and kairo, so a removal changes three characters'
    # verdicts", was false and the blast radius was one character.
    #
    # Gary ruled on 2026-09-04 and Zyvrax was repointed to hand-4. The
    # radius really was one: paw-4 now has NO consumer at all, and the
    # other two characters are untouched because they never bound it.
    # The assertion moves from "exactly Zyvrax" to "nobody", which is
    # the same claim one step later.
    assert bound.get(WAIVED_ARCHETYPE) in (None, []), (
        "paw-4 has a consumer again; its blast radius was one character "
        f"and that character was repointed. Anatomy bindings are {bound}")
    for every in ("lord-zyvrax", "gumbo-gator", "kairo"):
        assert every in bound.get(RULED_ARCHETYPE, []), (
            f"{every} is expected to bind {RULED_ARCHETYPE}")


def test_the_archetype_conflict_is_declared_rather_than_silent(
        thumb_contract):
    """Three files, three answers -- so the divergence must be named.

    This test passes both BEFORE and AFTER the migration. What it
    refuses is a state where the anatomy and parity contracts disagree
    and NOTHING records it. That silence is the actual defect: the
    disagreement has existed for as long as all three files have, and
    no instrument compares them.
    """
    anatomy = _load(ANATOMY_CONTRACT)["motion_archetype"]
    parity = _load(PARITY_CONTRACT)["motion_archetype"]

    if anatomy == parity:
        assert anatomy == RULED_ARCHETYPE, (
            "if the two ever agree, they must agree on the ruled "
            f"archetype, not on {anatomy}")
        return

    determination = thumb_contract["archetype_determination"]
    assert determination["ruling"] == RULED_ARCHETYPE
    changes = {row["file"]: row for row in
               determination["what_must_change_in_each_file"]}
    assert "contracts/anatomy/lord-zyvrax.json" in changes
    load_bearing = [f for f, row in changes.items() if row["load_bearing"]]
    assert load_bearing == ["contracts/anatomy/lord-zyvrax.json"], (
        "the anatomy contract is the only file whose edit moves a "
        "verdict -- load_pair() resolves the archetype from it")


def test_the_hands_contract_still_demands_a_live_failing_gate(
        hands_contract):
    """The Zyvrax-scoped contract has always required the opposite."""
    regression = hands_contract["permanent_regression"]
    assert regression["status_must_not_be"] == "NOT_APPLICABLE"
    assert "thumb_opposition" in regression["required_failed_must_name"]
    assert regression["parallel_pseudo_thumb_must_refuse"] is True
    assert hands_contract["thumb"]["opposable"] is True


def test_the_retracted_length_equality_is_not_load_bearing_anywhere(
        hands_contract):
    """Thumb 49.34 = Little 49.34 was the whole argument. It is false.

    The thumb is the LONGEST digit at 111.9999 mm. Anything that still
    rests on the equality is unsound, so the hands contract must carry
    the measured lengths and an explicit retraction.
    """
    preserve = hands_contract["anatomy_targets"]["preserve"]
    measured = hands_contract["anatomy_targets"]["thumb_measured_mm"]

    assert preserve["finger_lengths_mm"] == {
        "Index": 49.5331, "Middle": 67.1665, "Little": 57.2321}
    assert measured["three_bone_total_mm"] == 111.9999
    assert "retracts" in measured

    thumb_mm = measured["three_bone_total_mm"]
    little_mm = preserve["finger_lengths_mm"]["Little"]
    assert thumb_mm > little_mm
    assert round(thumb_mm / little_mm, 3) == 1.957


# ---------------------------------------------------------------------
# Known-good control -- without one, a suite of refusals proves nothing
# ---------------------------------------------------------------------

def test_control_known_good_real_opposed_thumb_is_certified(
        hands_fixtures, hands_contract):
    facts, cert = _certify(
        hands_fixtures.real_thumb_hand(), hands_contract,
        thumb_pinch_gap_mm=3.2)

    assert cert["status"] == hand_mod.CERTIFIED
    assert cert["required_failed"] == []
    assert cert["required_unmeasured"] == []
    assert facts["thumb_opposition_deg"] >= 30.0
    assert facts["thumb_base_proximal_fraction"] <= -0.25
    assert facts["thumb_flexion_plane_deg"] >= 45.0


# ---------------------------------------------------------------------
# Known-bad controls
# ---------------------------------------------------------------------

def test_control_todays_paw_is_refused_by_every_opposition_gate(
        hands_fixtures, hands_contract):
    """The parallel four-digit paw. All five refuse."""
    facts, cert = _certify(
        hands_fixtures.paw_hand(), hands_contract,
        thumb_pinch_gap_mm=52.7458)

    assert cert["status"] == hand_mod.REFUSED
    assert set(cert["required_failed"]) == set(hand_mod.REQUIRED_OPPOSITION)
    # The surviving negative control is the near-parallel bend axis --
    # a measured FRAME property that does not depend on the retracted
    # length equality.
    assert facts["thumb_flexion_plane_deg"] < 1.0


def test_control_rotated_finger_fake_is_refused_by_base_and_plane(
        hands_fixtures, hands_contract):
    """O1 and O2 go GREEN on a rotated finger. O3 is what refuses it.

    Rotating a bone does not move its head, which is the whole reason
    thumb_base_proximal exists.
    """
    facts, cert = _certify(
        hands_fixtures.rotated_finger_fake(), hands_contract,
        thumb_pinch_gap_mm=52.7458)

    assert cert["status"] == hand_mod.REFUSED
    assert facts["thumb_opposition_deg"] >= 30.0        # O1 fooled
    assert facts["thumb_base_proximal_fraction"] > -0.25  # O3 refuses
    assert facts["thumb_flexion_plane_deg"] < 45.0       # O4 refuses
    for gate in ("thumb_base_proximal", "thumb_flexion_plane"):
        assert gate in cert["required_failed"]


def test_control_margin_cannot_be_manufactured_from_finger_splay(
        hands_fixtures, hands_contract):
    """NEW CONTROL. Only O2 refuses, and the thumb is untouched.

    A badly-fitted palm plane manufactures a passing opposition angle
    out of finger splay. O1 still reads ~48 degrees and passes. This
    is the first control proving thumb_opposition_margin is
    load-bearing rather than decorative.
    """
    hand = hands_fixtures.real_thumb_hand()
    bones = hand["bones"]
    tilt = math.radians(20.0)
    # Tilt Index and Little out of the palm plane in OPPOSITE
    # directions so their normal components cancel: F stays put, and
    # each finger's own out-of-plane deviation is what grows.
    bones["IndexProximal"]["direction"] = hand_mod._unit(
        (0.08, math.cos(tilt), math.sin(tilt)))
    bones["LittleProximal"]["direction"] = hand_mod._unit(
        (-0.07, math.cos(tilt), -math.sin(tilt)))
    bones["MiddleProximal"]["direction"] = hand_mod._unit((0.0, 1.0, 0.0))

    facts, cert = _certify(hand, hands_contract, thumb_pinch_gap_mm=3.2)

    assert facts["worst_finger_out_of_plane_deg"] > 15.0
    assert facts["thumb_opposition_deg"] >= 30.0          # O1 fooled
    assert facts["thumb_opposition_margin_ratio"] < 4.0   # O2 refuses
    assert cert["status"] == hand_mod.REFUSED
    assert cert["required_failed"] == ["thumb_opposition_margin"], (
        "O2 must be the ONLY refusal here; if another gate also "
        "fires, this control no longer isolates the margin")


def test_control_near_orthogonal_thumb_is_caught_only_by_the_pinch(
        hands_fixtures, hands_contract):
    """NEW CONTROL. All four REST gates pass; only O5 refuses.

    contracts/hands/lord-zyvrax.json states O4's blind spot in as many
    words -- "near-orthogonal O4 satisfies 'not parallel' while the
    driven tip can still sweep away from the fingers" -- and claims it
    is `covered_by: thumb_pinch_gap_mm`. That claim had never been
    demonstrated. This is the demonstration, and it is what makes O5
    irreplaceable rather than redundant with O1-O4.

    The 72.187 mm gap is the measured one a prior near-orthogonal
    thumb left; it is not invented for this test.
    """
    hand = hands_fixtures.real_thumb_hand()
    bones = hand["bones"]
    theta = math.radians(82.0)
    direction = hand_mod._unit((0.25, math.cos(theta), math.sin(theta)))
    bend = hand_mod._unit((0.0, -math.sin(theta), math.cos(theta)))
    for name in ("ThumbProximal", "ThumbIntermediate", "ThumbDistal"):
        bones[name]["direction"] = list(direction)
        bones[name]["bend_axis"] = list(bend)

    facts, cert = _certify(hand, hands_contract, thumb_pinch_gap_mm=72.187)

    # Every rest-pose gate is satisfied.
    assert facts["thumb_opposition_deg"] >= 30.0
    assert facts["thumb_opposition_margin_ratio"] >= 4.0
    assert facts["thumb_base_proximal_fraction"] <= -0.25
    assert facts["thumb_flexion_plane_deg"] >= 45.0
    assert facts["thumb_flexion_plane_deg"] > 80.0

    assert cert["status"] == hand_mod.REFUSED
    assert cert["required_failed"] == ["thumb_pinch_gap"], (
        "a near-orthogonal thumb that never reaches a finger must be "
        "refused by the pinch and by nothing else -- that is the "
        "entire justification for keeping O4 lower-bound-only")


def test_control_every_opposition_gate_green_still_refuses_a_folded_hand(
        hands_fixtures, hands_contract):
    """NEW CONTROL, AND THE MOST IMPORTANT ONE. Replays 9fae9b36c7b0.

    That generation was promoted with thumb_opposition PASS 31.99994,
    thumb_flexion_plane PASS 82.645679 and thumb_base_proximal PASS
    -0.282 on both hands, and was rolled back 62 minutes later because
    at the pinch pose the digits were inside one another. No vertex
    was consulted by any of those numbers.

    Every one of the five opposition gates is GREEN here. The
    certificate must still refuse, on the surface.
    """
    facts, cert = _certify(
        hands_fixtures.real_thumb_hand(), hands_contract,
        thumb_pinch_gap_mm=1.2773,
        distal_cross_digit_self_intersections=2,
        worst_distal_cross_digit_overlap_mm=2.79941,
        self_intersections=111)

    for gate in hand_mod.REQUIRED_OPPOSITION:
        assert cert["gates"][gate]["status"] == hand_mod.PASS, (
            f"{gate} is expected GREEN -- the point of this control is "
            f"that bone arithmetic alone certifies a broken hand")

    assert cert["status"] == hand_mod.REFUSED
    assert cert["required_failed"] == ["no_digit_interpenetration"]
    assert cert["gates"]["no_digit_interpenetration"]["measured"] == 2
    assert cert["gates"]["no_digit_interpenetration"][
        "overlap_mm"] == 2.79941


def test_control_a_rest_only_survey_is_refused_because_unmeasured(
        hands_fixtures, hands_contract):
    """UNMEASURED is never PASS.

    Four green rest gates and no pinch evidence is not a hand that
    grips; it is a hand nobody asked to grip.
    """
    facts, cert = _certify(
        hands_fixtures.real_thumb_hand(), hands_contract)

    assert "thumb_pinch_gap_mm" not in facts
    assert cert["status"] == hand_mod.REFUSED
    assert "thumb_pinch_gap" in cert["required_unmeasured"]
    assert "thumb_pinch_gap" in cert["required_failed"]


def test_the_certificate_refuses_a_declared_limited_non_humanoid(
        hands_fixtures, hands_contract):
    """The honest paw route is a REFUSAL too, not a quiet pass.

    If Gary ever rules that Zyvrax IS a paw, the legal way to say so
    is `limited_non_humanoid` with an approver and a date -- and that
    still does not yield a professional-hand certificate. There is no
    configuration of this file that turns a paw into a certified hand.
    """
    declared = dict(hands_contract)
    declared["limited_non_humanoid"] = True

    facts, cert = _certify(
        hands_fixtures.real_thumb_hand(), declared,
        thumb_pinch_gap_mm=3.2)

    assert cert["status"] == hand_mod.REFUSED
    assert "declared exception, not a pass" in cert["why"]


# ---------------------------------------------------------------------
# The contract this lane authored
# ---------------------------------------------------------------------

def test_thumb_contract_authors_no_new_threshold(thumb_contract):
    """Every limit must be one factory/motion/hand.py already holds.

    A lane that invents a threshold to make its own gate sequence look
    complete has tuned the instrument.
    """
    declared = thumb_contract["gates"]["opposition"]
    defaults = hand_mod.DEFAULT_OPPOSITION_THRESHOLDS

    assert set(declared) == set(defaults)
    for name, spec in declared.items():
        assert spec["fact"] == defaults[name]["fact"]
        assert spec["kind"] == defaults[name]["kind"]
        assert spec["limit"] == defaults[name]["limit"], (
            f"{name} declares {spec['limit']} but hand.py holds "
            f"{defaults[name]['limit']}; this lane pins no new number")


def test_thumb_contract_sequences_the_thumb_after_its_referents(
        thumb_contract):
    """Palm, fingers, scale and spread come before any thumb mm.

    O1, O2, O3 and O5 are all measured relative to the palm frame or
    the finger row, so a thumb authored first is a thumb measured
    against something that then moves.
    """
    stages = thumb_contract["authoring_sequence"]["stages"]
    order = [s["name"] for s in sorted(stages, key=lambda s: s["stage"])]

    assert order[:4] == [
        "PALM GEOMETRY FINAL",
        "THE THREE FINGERS FINAL",
        "HAND SCALE FINAL",
        "HAND SPREAD FINAL",
    ]
    authored = next(s for s in stages if s["name"] == "THUMB AUTHORED")
    assert authored["stage"] == 4
    posed = next(s for s in stages if s["name"] == "POSED GATES MEASURED")
    assert posed["stage"] > authored["stage"]
    assert posed["requires_blender"] is True


def test_thumb_contract_declares_a_catcher_for_every_known_bad(
        thumb_contract):
    """A control with no gate that catches it is a wish, not a control."""
    controls = thumb_contract["controls"]
    assert controls["known_good"], "a suite of refusals proves nothing"

    for row in controls["known_bad"]:
        assert row["must_be_caught_by"], (
            f"{row['id']} names no gate that refuses it")
        assert row["expect"].startswith("REFUSED") or \
            row["expect"] == "HAND_REFUSED"

    ids = {row["id"] for row in controls["known_bad"]}
    # The three holes this lane closed.
    assert {"MARGIN_FROM_SPLAY_NOISE",
            "NEAR_ORTHOGONAL_NON_CONVERGING",
            "BONE_ARITHMETIC_ONLY"} <= ids


def test_thumb_contract_never_cites_the_withdrawn_build_as_a_pass(
        thumb_contract):
    """Sourced but withdrawn is worse than unsourced: it looks like
    evidence.

    9fae9b36c7b0's numbers may be control inputs and diagnostics. They
    may never be a demonstration that a working hand was achieved.
    """
    withdrawn = thumb_contract["withdrawn_evidence"]

    assert withdrawn["generation"] == "9fae9b36c7b0"
    assert "ROLLED BACK" in withdrawn["status"]
    assert withdrawn["not_a_matched_pair"]
    assert "NEVER" in withdrawn["rule"]
    # The one place the build's numbers are legitimately used.
    replay = next(row for row in thumb_contract["controls"]["known_bad"]
                  if row["id"] == "BONE_ARITHMETIC_ONLY")
    assert replay["expect"] == "HAND_REFUSED"


def test_thumb_contract_solves_no_thumb_millimetre(thumb_contract):
    """The brief forbids it; the sequence explains why.

    Guards against a later edit quietly promoting this from a gate
    specification into an authoring spec.
    """
    not_done = " ".join(thumb_contract["deliberately_not_done"]).lower()
    assert "no thumb millimetres solved" in not_done

    blob = json.dumps(thumb_contract["authoring_sequence"])
    for banned in ("ThumbProximal_mm", "ThumbIntermediate_mm",
                   "ThumbDistal_mm"):
        assert f'"{banned}":' not in blob, (
            f"{banned} is authored upstream in contracts/hands/ and is "
            f"not this contract's to pin")
