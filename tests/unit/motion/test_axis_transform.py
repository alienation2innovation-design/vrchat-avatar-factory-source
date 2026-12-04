"""The seed axes, the palm bases, and the sign a mirror keeps dropping.

WHAT THIS FILE GUARDS. Three things, and the third is the one that
changes a decision.

**1. The frames are measured, not assumed.** ``palm_frame`` returns a
right-handed (F, S, N) on BOTH sides. A hand is chiral, so a
construction that is right-handed on both hands cannot preserve all
three anatomical meanings, and on this rig +S points at the LITTLE
finger on the Left and at the INDEX on the Right. Every test below reads
that off the fixture's own rest chain rather than asserting a
convention.

**2. The transform refuses more than it converts.** The lane brief asked
for five reference-model thumb axes to be carried into Zyvrax's palm
basis. Four of the five vectors are not in this repository at any
commit, and the source model's frame convention was never recorded
either, so the conversion has no defined answer. The machinery is here,
both target frames are measured and declared, and
``transform_axis`` raises ``UndeclaredFrame`` on the source. A refusal
that names its blocker is a result; a plausible number produced from a
guessed convention is not.

**3. A SEED CANNOT DECIDE FEASIBILITY AND ENTIRELY DECIDES THE ANSWER.**
This is the finding. ``thumbsolve.solve_pinch`` starts its axis search
at the problem's ``thumb_axis``, so seeding it is not inert. Measured
here: across deterministic seeds spread over the sphere, both surviving
regimes still reach the target, while the axis they elect, the root
rotation they propose, and O1 of the resulting thumb all move enormously.
An unverified prior used as a seed and then read back as a rig edit is
the prior deciding. The pad, by contrast, is well posed: under
anatomically corresponding seeds the two sides' pads land in the same
place to a millionth of a millimetre while their axes disagree by tens
of degrees, which is why handedness is verified by WHERE THE PAD TRAVELS
and never by comparing signs.

NOTHING HERE OPENS A .BLEND. Every gap is a model output on a model that
starts 5.6045 mm from Blender's measured 52.7458 mm on this rig, so a
0.0000 mm is FEASIBILITY and never a pinch result. Only a controlled
Blender measurement on the adopted candidate may certify ruling 5.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from factory import handref as hr
from factory.handref import frames as hf
from factory.handref import seed as hs
from factory.motion import thumbsolve as ts

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = (REPO_ROOT / "tests" / "fixtures" / "motion"
           / "zyvrax-thumb-pinch-geometry-8.4.0.json")
SEED_RECORD = hr.seed_record_path(REPO_ROOT)

#: The candidate every number in this file is a property of. Cited
#: because the campaign has already spent four lanes quoting 0.9.0
#: numbers as though they described the rig that ships.
CANDIDATE = "8.4.0-pc-thumb-flesh"

#: A subset large enough to show the spread and small enough to run in a
#: unit suite. The committed regenerator
#: ``python -m factory.handref.seedsolve <fixture> --seeds 48`` produces
#: the fuller sweep quoted in ``docs/r14/ZYVRAX-AXIS-TRANSFORM.md``.
SEEDS = hr.fibonacci_axes(12)


@pytest.fixture(scope="module")
def doc() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def problems(doc) -> dict:
    return {side: ts.problem_from_geometry(doc, side)
            for side in ("Left", "Right")}


@pytest.fixture(scope="module")
def zyvrax_frames(doc) -> dict:
    return {side: hr.frame_from_fixture(doc, side)
            for side in ("Left", "Right")}


@pytest.fixture(scope="module")
def base_solutions(problems) -> dict:
    """The solve as the campaign runs it: elected axis, gates on."""
    return {(regime, side): ts.solve_pinch(problems[side], regime,
                                           gate_constrained=True)
            for regime in ("curl_only", "curl_and_axis", "reorient_root")
            for side in ("Left", "Right")}


@pytest.fixture(scope="module")
def sensitivity(problems) -> dict:
    return {(regime, side): hr.seed_sensitivity(problems[side], regime, SEEDS)
            for regime in ("curl_and_axis", "reorient_root")
            for side in ("Left", "Right")}


@pytest.fixture(scope="module")
def mirror_pairs(problems) -> dict:
    return {regime: hr.mirror_pair_sensitivity(
        problems["Left"], problems["Right"], regime, SEEDS)
        for regime in ("curl_and_axis", "reorient_root")}


# =====================================================================
# 1 - the frames, measured off the fixture
# =====================================================================

def test_both_palm_frames_are_orthonormal_and_right_handed(zyvrax_frames):
    """Neither side is 'the mirror' of the other in the naive sense.

    ``palm_frame`` flips S and N TOGETHER when the wrist falls on the
    wrong side of N, and flipping two columns preserves the determinant.
    So a reader who assumes the two frames differ by a reflection is
    already wrong before any axis is carried across.
    """
    for side, frame in zyvrax_frames.items():
        assert frame.determinant == pytest.approx(1.0, abs=1e-8), side
        assert frame.orthonormality_error() < 1e-8, side


def test_plus_S_points_at_the_little_finger_on_the_left_and_the_index_on_the_right(doc):
    """MEASURED off the rest chain, not read off a docstring.

    This is the frame seam the campaign has been bitten by: a palm-frame
    S component compared between sides compares two different anatomical
    directions.
    """
    rows = {side: doc["sides"][side]["rest_chain_palm_mm"]
            for side in ("Left", "Right")}
    left_index = rows["Left"]["Index"][0]["head_palm"]["S"]
    left_little = rows["Left"]["Little"][0]["head_palm"]["S"]
    right_index = rows["Right"]["Index"][0]["head_palm"]["S"]
    right_little = rows["Right"]["Little"][0]["head_palm"]["S"]

    assert left_index == pytest.approx(-37.338, abs=0.001)
    assert left_little == pytest.approx(36.903, abs=0.001)
    assert right_index == pytest.approx(37.338, abs=0.001)
    assert right_little == pytest.approx(-36.903, abs=0.001)
    assert left_index < left_little, "+S runs toward Little on the Left"
    assert right_index > right_little, "+S runs toward Index on the Right"


def test_the_two_hands_have_opposite_chirality_and_it_is_derived(zyvrax_frames):
    """(distal, radial, volar) is right-handed on one hand, left on the other.

    That is not a property of this rig; it is what having two hands
    means. It is asserted here because the whole pseudo-vector sign in
    :mod:`factory.handref.frames` falls out of it, and a future frame
    change that quietly made both sides agree would make the mirror rule
    wrong without making any single number look wrong.
    """
    left, right = zyvrax_frames["Left"], zyvrax_frames["Right"]
    assert left.radial_sign == -1
    assert right.radial_sign == +1
    assert left.volar_sign == +1 and right.volar_sign == +1
    assert left.chirality == -1
    assert right.chirality == +1
    assert left.chirality != right.chirality


def test_the_volar_sign_is_measured_from_the_thumb_and_not_assumed(doc,
                                                                   zyvrax_frames):
    """O1 is +32 deg on both sides: a thumb that opposes leans palmward."""
    for side, frame in zyvrax_frames.items():
        o1 = doc["sides"][side]["opposition"]["thumb_opposition_signed_deg"]
        assert o1 == pytest.approx(32.0, abs=0.001), side
        assert frame.volar_sign == (1 if o1 >= 0 else -1), side


def test_a_frame_without_provenance_is_refused():
    """A frame that cannot say where it came from is a digit."""
    with pytest.raises(ValueError, match="provenance"):
        hf.HandFrame(name="anon", side="Left",
                     columns=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                              (0.0, 0.0, 1.0)),
                     radial_sign=1, provenance="")


# =====================================================================
# 2 - the transform, and what it refuses
# =====================================================================

def test_the_chirality_transform_reproduces_the_campaigns_mirror_rule(
        zyvrax_frames):
    """DERIVED, not asserted: ``reflect_S(axis_R) == -axis_L`` falls out.

    ``tests/unit/motion/test_hinge_screen.py`` states that rule as the
    contract's own. Here it is recovered from nothing but the two
    frames' measured semantics and the pseudo-vector sign, over a
    spread of axes rather than one. If the two ever disagree, one of the
    two is wrong and this test names which side of the argument moved.
    """
    left, right = zyvrax_frames["Left"], zyvrax_frames["Right"]
    for axis in hr.fibonacci_axes(24):
        carried = hr.transform_axis(axis, right, left, kind="pseudo")
        assert carried == pytest.approx(hr.mirror_pseudo(axis), abs=1e-12)
        # ...which is exactly reflect_S(axis_Right) == -axis_Left.
        reflected = hr.mirror_true(axis)
        assert reflected == pytest.approx(tuple(-x for x in carried),
                                          abs=1e-12)


def test_the_componentwise_mirror_is_wrong_by_exactly_the_pseudo_sign(
        zyvrax_frames):
    """THE NEGATIVE CONTROL on the mistake this campaign already made.

    A componentwise mirror is the TRUE-vector transform. Applied to a
    rotation axis it reverses nothing that a magnitude check would see:
    same length, same plane, opposite sense of travel.
    """
    left, right = zyvrax_frames["Left"], zyvrax_frames["Right"]
    for axis in hr.fibonacci_axes(16):
        pseudo = hr.transform_axis(axis, right, left, kind="pseudo")
        true = hr.transform_axis(axis, right, left, kind="true")
        assert true == pytest.approx(hr.componentwise_mirror(axis), abs=1e-12)
        assert pseudo == pytest.approx(tuple(-x for x in true), abs=1e-12)
        assert hf.angle_between_deg(pseudo, true) == pytest.approx(
            180.0, abs=1e-6)


def test_carrying_an_axis_across_and_back_is_the_identity(zyvrax_frames):
    left, right = zyvrax_frames["Left"], zyvrax_frames["Right"]
    for axis in hr.fibonacci_axes(16):
        there = hr.transform_axis(axis, right, left, kind="pseudo")
        back = hr.transform_axis(there, left, right, kind="pseudo")
        assert back == pytest.approx(tuple(axis), abs=1e-12)
        same = hr.transform_axis(axis, right, right, kind="pseudo")
        assert same == pytest.approx(tuple(axis), abs=1e-12)


def test_the_source_frame_is_undeclared_so_the_transform_refuses(
        zyvrax_frames):
    """SCOPE ITEM 1, AS DELIVERED, AND WHY.

    The lane brief asks for the reference model's axes to be carried
    into Zyvrax's palm basis. Nothing in this repository records which
    hand that model describes or which way its axes point, so the
    conversion has no defined answer. The refusal is the honest
    delivery; a number produced from a guessed convention would be
    indistinguishable from a correct one and wrong by up to 180 degrees
    of rotation sense.
    """
    source = hf.undeclared_source_frame(
        "biomechanical-hand-model",
        "no frame convention is recorded anywhere in this repository")
    assert source.declared is False
    with pytest.raises(hf.UndeclaredFrame):
        _ = source.chirality
    with pytest.raises(hf.UndeclaredFrame):
        hr.transform_axis((0.0, 0.2, -1.0), source, zyvrax_frames["Left"])


def test_kind_must_be_named_and_a_typo_is_not_silently_a_true_vector(
        zyvrax_frames):
    with pytest.raises(ValueError, match="pseudo"):
        hr.axis_transform_matrix(zyvrax_frames["Right"],
                                 zyvrax_frames["Left"], kind="vector")


# =====================================================================
# 3 - the seed record
# =====================================================================

def test_the_seed_record_loads_and_validates():
    doc = hr.load_seed_record(SEED_RECORD)
    assert hr.validate_seed_record(doc) == []
    assert doc["authority"]["may_gate"] is False
    assert doc["source"]["licence_status"] == "UNVERIFIED"


def test_four_of_the_five_axes_are_absent_and_each_says_why():
    """The brief says five axes. Four are not in this repository.

    An absent value that carries a number is the shape of an invented
    one, so an absent axis carries a blocker instead.
    """
    axes = hr.seed_axes(hr.load_seed_record(SEED_RECORD))
    absent = [j for j, a in axes.items() if not a.supplied]
    assert sorted(absent) == ["CMC_1", "CMC_2", "CMC_3", "IP"]
    for joint in absent:
        assert axes[joint].raw is None, joint
        assert len(axes[joint].blocker) > 40, joint


def test_the_mcp_seed_is_not_a_unit_vector_and_the_record_says_so():
    """1.019804 is what a hand-typed approximation looks like.

    Normalising it silently would erase the one piece of evidence that
    it carries less authority than a fitted axis.
    """
    mcp = hr.seed_axes(hr.load_seed_record(SEED_RECORD))["MCP"]
    assert mcp.supplied
    assert mcp.raw == (0.0, 0.2, -1.0)
    assert mcp.norm == pytest.approx(1.019804, abs=1e-6)
    assert mcp.norm == pytest.approx(math.sqrt(1.04), rel=1e-12)
    assert mcp.was_normalised is True
    assert mcp.unit == pytest.approx((0.0, 0.196116135, -0.980580676),
                                     abs=1e-9)
    assert "APPROXIMATION" in mcp.authority.upper()


def test_no_seed_axis_can_ever_be_gate_eligible():
    """The bar is a construction error here, not only a policy elsewhere.

    ``factory/limbref/contracts.py:496-500`` bars ``ANATOMY_PRIOR`` from
    ``gate_eligible``. This mirrors it at the point a seed is built, so a
    prior cannot reach a gate by being copied into a different structure
    first.
    """
    axes = hr.seed_axes(hr.load_seed_record(SEED_RECORD))
    assert all(a.gate_eligible is False for a in axes.values())

    raw = json.loads(SEED_RECORD.read_text(encoding="utf-8"))
    row = dict(raw["axes"]["MCP"])
    row["gate_eligible"] = True
    with pytest.raises(hs.SeedRecordError, match="gate_eligible"):
        hs.SeedAxis.from_record("MCP", row)


def test_an_absent_axis_carrying_a_number_is_refused():
    """NEGATIVE CONTROL: the failure mode the record exists to prevent."""
    raw = json.loads(SEED_RECORD.read_text(encoding="utf-8"))
    row = dict(raw["axes"]["CMC_1"])
    row["raw"] = [0.0, 0.0, 1.0]
    with pytest.raises(hs.SeedRecordError, match="NOT_SUPPLIED"):
        hs.SeedAxis.from_record("CMC_1", row)


def test_the_cross_check_accepts_a_consistent_supply_and_refuses_a_wrong_one():
    """The four recorded angles are the only quantitative facts held.

    They cannot reconstruct the vectors -- three pairwise angles fix a
    triple only up to a rotation, and '17.62 deg from MCP' is a cone --
    but they CAN refuse a future supply that does not reproduce them,
    which is exactly what a wrong frame or a mixed-up hand would fail.
    """
    invariants = hr.load_seed_record(SEED_RECORD)["cross_check_invariants"]

    # A triple built to hit the registered angles, plus an IP axis put
    # at the registered 17.62 deg from MCP. Synthetic and labelled as
    # such: this is a test of the CHECK, never a supply of the seed.
    def spherical(polar_deg, azim_deg):
        p, a = math.radians(polar_deg), math.radians(azim_deg)
        return (math.sin(p) * math.cos(a), math.sin(p) * math.sin(a),
                math.cos(p))

    consistent = _fit_cmc_triple(invariants["cmc_pairwise_deg_sorted"])
    consistent["MCP"] = (0.0, 0.196116135, -0.980580676)
    consistent["IP"] = _rotate_toward(consistent["MCP"],
                                      invariants["mcp_to_ip_deg"])
    assert hr.check_invariants(consistent, invariants) == []

    wrong = dict(consistent)
    wrong["IP"] = _rotate_toward(consistent["MCP"],
                                 invariants["mcp_to_ip_deg"] + 5.0)
    problems = hr.check_invariants(wrong, invariants)
    assert problems and "MCP-to-IP" in problems[0]

    wrong_cmc = dict(consistent)
    wrong_cmc["CMC_3"] = spherical(10.0, 10.0)
    assert hr.check_invariants(wrong_cmc, invariants)


def test_the_recorded_target_frames_still_match_the_fixture(doc):
    """The record quotes Zyvrax's two palm bases. If the fixture is ever
    regenerated they must move together, or the record silently
    describes a rig that is not the candidate."""
    recorded = hr.load_seed_record(SEED_RECORD)["target_frames"]
    assert CANDIDATE in recorded["candidate"]
    for side in ("Left", "Right"):
        measured = hr.frame_from_fixture(doc, side)
        for i, key in enumerate(("F", "S", "N")):
            assert recorded[side][key] == pytest.approx(
                measured.columns[i], abs=1e-9), (side, key)
        assert recorded[side]["radial_sign"] == measured.radial_sign, side
        assert recorded[side]["chirality"] == measured.chirality, side


def test_the_record_states_that_no_transform_was_performed():
    """Two independent blockers, either sufficient. Recorded, not implied."""
    doc = hr.load_seed_record(SEED_RECORD)
    assert doc["transformed_axes"]["status"] == "NOT_PERFORMED"
    assert doc["source_frame"]["status"] == "UNDECLARED"
    assert len(doc["source_frame"]["blocker"]) > 80


# =====================================================================
# 4 - both surviving regimes, both sides, one fixture
# =====================================================================

def test_the_curl_only_floor_still_binds_and_the_two_figures_stay_apart(
        base_solutions):
    """The negative control on every zero below.

    ``curl_only`` -- retune the table, touch no rig -- is refused by an
    EXACT floor, and the two figures the campaign lost once stay
    separate: 43.9038 is a perpendicular distance and 15.4472 is a
    solved gap. Without this test, 'both regimes reach zero' would only
    prove that the instrument cannot fail.
    """
    for side in ("Left", "Right"):
        sol = base_solutions[("curl_only", side)]
        assert sol.meets_limit is False, side
        assert sol.solved_gap_mm == pytest.approx(15.4472, abs=0.001), side
        assert sol.binding_constraint.startswith("curl_plane"), side

        # UPDATED 2026-09-04. This asserted `plane_bound_mm == 43.9038`
        # and `solved_gap_mm != plane_bound_mm` -- "the two figures the
        # campaign lost once stay separate". z16-solver-axis-truth showed
        # they were never two figures: 43.9038 omitted the plane offset,
        # and the corrected bound IS 15.447238, which `curl_only` reaches
        # exactly because a search that is exact sits on its true floor.
        #
        # THE DISCIPLINE STILL STANDS AND MATTERS MORE, not less. The
        # bound and the gap now agree numerically, which is precisely
        # when a careless reader collapses them, so what is asserted is
        # that they remain different KINDS: one is what no curl can
        # cross, the other is what one optimiser reached.
        assert sol.plane_bound_mm == pytest.approx(15.4472, abs=0.001), side
        assert abs(sol.solved_gap_mm - sol.plane_bound_mm) < 1e-6, side


@pytest.mark.parametrize("regime", ["curl_and_axis", "reorient_root"])
@pytest.mark.parametrize("side", ["Left", "Right"])
def test_both_survivors_reach_the_limit_on_both_sides_with_the_gates_intact(
        base_solutions, regime, side):
    """SCOPE ITEM 3. O1 / O3 / O4 reported for each, and all three hold.

    ``gate_constrained=True`` is only worth something if a solution that
    broke a gate would be refused, and the rest pose already passes all
    three at 31.9999 / -0.2820 / 87.6861 -- so the constraint here is
    SATISFIED rather than inactive.
    """
    sol = base_solutions[(regime, side)]
    assert sol.gate_constrained is True
    assert sol.solved_gap_mm == pytest.approx(0.0, abs=1e-6)
    assert sol.meets_limit is True
    facts = sol.opposition_facts
    assert facts["thumb_opposition_deg"] >= ts.GATE_O1_MIN_DEG
    assert facts["thumb_base_proximal_fraction"] <= ts.GATE_O3_MAX_FRACTION
    assert facts["thumb_flexion_plane_deg"] >= ts.GATE_O4_MIN_DEG


def test_a_model_zero_is_not_a_pinch_result(problems, doc):
    """Said here so it cannot be dropped when the zeros are quoted.

    The pure model reproduces Blender's posed gap to 0.56 mm on the
    SHORT rig and to 5.6045 mm on this one. A 0.0000 above is
    mathematical feasibility. Ruling 5 is measured pad to pad in
    Blender on the adopted candidate and nowhere else.
    """
    for side in ("Left", "Right"):
        modelled = problems[side].current_gap_mm()
        measured = doc["sides"][side]["blender_thumb_pinch_gap_mm"]
        assert modelled == pytest.approx(58.3502, abs=0.001), side
        assert measured == pytest.approx(52.7458, abs=0.001), side
        assert abs(modelled - measured) == pytest.approx(5.6045, abs=0.001)


def test_the_default_seed_reproduces_the_published_mirror_figures(
        base_solutions):
    """The campaign's own numbers, re-derived rather than trusted.

    ``curl_and_axis`` mirrors to 0.7319 deg with root rotation exactly
    zero on both sides; ``reorient_root`` mirrors to 2.9025 deg with
    root rotations 2.4312x apart. Both agree with the figures recorded
    at 2852638 to better than 0.002 deg.
    """
    ca = {s: base_solutions[("curl_and_axis", s)] for s in ("Left", "Right")}
    residual = hf.angle_between_deg(
        hr.mirror_true(ca["Right"].thumb_axis),
        tuple(-x for x in ca["Left"].thumb_axis))
    assert residual == pytest.approx(0.7319, abs=0.002)
    for side in ("Left", "Right"):
        assert ca[side].root_rotation_deg == (0.0, 0.0, 0.0), side

    rr = {s: base_solutions[("reorient_root", s)] for s in ("Left", "Right")}
    residual = hf.angle_between_deg(
        hr.mirror_true(rr["Right"].thumb_axis),
        tuple(-x for x in rr["Left"].thumb_axis))
    assert residual == pytest.approx(2.9025, abs=0.002)

    def mag(v):
        return math.sqrt(sum(x * x for x in v))

    left = mag(rr["Left"].root_rotation_deg)
    right = mag(rr["Right"].root_rotation_deg)
    assert left == pytest.approx(27.4060, abs=0.01)
    assert right == pytest.approx(66.6284, abs=0.01)
    assert max(left, right) / min(left, right) == pytest.approx(2.4312,
                                                                abs=0.01)


# =====================================================================
# 5 - what the seed actually buys. THE FINDING.
# =====================================================================

def test_pad_travel_reproduces_the_solvers_own_gap(problems, base_solutions):
    """Self-check before any conclusion is drawn from pad travel.

    ``factory.handref.seedsolve.posed_chain`` rebuilds the root edit
    through ``thumbsolve.reoriented`` in the solver's own F-then-S-then-N
    order. If it ever drifts from the solver, every mirror conclusion
    below is measuring this function instead of the rig.

    The tolerance is 1e-5 mm rather than exact because ``ThumbSolution``
    rounds its axis to nine decimals and its angles to six before
    reporting them, so recomputing from the REPORTED solution
    reintroduces that rounding. Measured worst disagreement across the
    six solutions: 2.97e-7 mm, three ten-thousandths of a micron.
    """
    for (regime, side), sol in base_solutions.items():
        travel = hr.pad_travel(problems[side], sol)
        assert travel["gap_to_target_mm"] == pytest.approx(
            sol.solved_gap_mm, abs=1e-5), (regime, side)


@pytest.mark.parametrize("regime", ["curl_and_axis", "reorient_root"])
def test_the_seed_does_not_decide_feasibility(sensitivity, regime):
    """Reassuring half of the finding, and it is the smaller half."""
    for side in ("Left", "Right"):
        row = sensitivity[(regime, side)]["feasibility"]
        assert row["meets_limit"] == row["of"] == len(SEEDS), (regime, side)
        assert row["worst_gap_mm"] < ts.PINCH_GAP_LIMIT_MM, (regime, side)


def test_the_seed_entirely_decides_which_rig_edit_comes_back(sensitivity):
    """THE GATE-LEAKAGE PATH, MEASURED.

    Every solution counted here reaches the target, so on the gap alone
    they are indistinguishable. They are not indistinguishable as RIGS:
    the elected axis moves by tens of degrees, and under
    ``reorient_root`` the proposed rest-frame rotation moves by more
    than a right angle and O1 of the resulting thumb by more than 40
    degrees.

    So a prior whose licence is unread cannot change WHETHER the pinch
    is reachable, and can entirely change WHICH THUMB gets built. That
    is why this lane does not seed the solver from the external model,
    and why ``contracts/hand-reference/thumb-axis-seed.json`` records
    the leakage path beside the authority claim.
    """
    for side in ("Left", "Right"):
        axis_spread = sensitivity[("curl_and_axis", side)][
            "answer_spread"]["axis_deg_from_first_solution"]["max"]
        assert axis_spread > 30.0, (side, axis_spread)

        spread = sensitivity[("reorient_root", side)]["answer_spread"]
        rot = spread["root_rotation_magnitude_deg"]
        assert rot["max"] - rot["min"] > 60.0, (side, rot)
        o1 = spread["o1_thumb_opposition_deg"]
        assert o1["max"] - o1["min"] > 40.0, (side, o1)
        # ...while O3 is untouched, because no regime here moves the root.
        o3 = spread["o3_base_proximal_fraction"]
        assert o3["max"] - o3["min"] == pytest.approx(0.0, abs=1e-9), side


@pytest.mark.parametrize("regime", ["curl_and_axis", "reorient_root"])
def test_handedness_is_verified_by_the_pad_and_never_by_the_signs(
        mirror_pairs, regime):
    """WHERE THE PAD TRAVELS, as the brief requires.

    Solved from anatomically corresponding seeds -- the pseudo-vector
    mirror, because a curl axis is a pseudo-vector -- every pair lands
    the two pads in the same anatomical place to a millionth of a
    millimetre, while the axes they used disagree by tens of degrees and
    ``reorient_root``'s root rotations by up to a half-turn.

    That is the whole argument against reading handedness off signs: two
    solutions that put the thumb in exactly the same place report
    different axes, so an axis comparison measures which local minimum
    the optimiser fell into and not whether the hands match.
    """
    row = mirror_pairs[regime]
    assert row["axis_mirror_residual_deg"]["max"] > 20.0, row

    if regime == "reorient_root":
        assert row["pairs_whose_pad_mirrors_within_0p01mm"] == len(SEEDS), row
        assert row["pad_mirror_residual_mm"]["max"] < 1e-4, row
        return

    # RE-MEASURED 2026-09-04, after z16-solver-axis-truth made
    # `gate_constrained` actually refuse `curl_and_axis`. This asserted
    # 12 of 12; it is now 11 of 12, and the difference is NOT the mirror
    # rule failing. Measured both ways:
    #
    #   gate OFF   12/12 mirror, worst right-side gap 0.0000
    #   gate ON    11/12 mirror, worst right-side gap 2.9857
    #
    # The single exception is seed index 2, whose RIGHT-side solve does
    # not converge under the constraint -- it stalls at 2.9857 mm where
    # every other solve reaches ~1e-10. Its pad is therefore 2.5498 mm
    # out because the thumb never arrived, not because it arrived in a
    # mirrored place. THE FINDING IS A SEED-DEPENDENT CONVERGENCE
    # FAILURE IN THE NEWLY ACTIVE GATE, and it is recorded as an open
    # item rather than absorbed into a looser threshold.
    assert row["pairs_whose_pad_mirrors_within_0p01mm"] == len(SEEDS) - 1, row

    stalled = [r for r in row["rows"] if r["pad_mirror_residual_mm"] > 1e-4]
    assert len(stalled) == 1, stalled
    assert stalled[0]["gap_right_mm"] > 1.0, stalled[0]
    assert stalled[0]["gap_left_mm"] < 1e-6, stalled[0]

    # Every pair that DID converge still mirrors to well under a micron,
    # which is the claim this test exists to make.
    converged = [r for r in row["rows"] if r["gap_right_mm"] < 1e-6]
    assert len(converged) == len(SEEDS) - 1
    assert max(r["pad_mirror_residual_mm"] for r in converged) < 1e-4


def test_reorient_roots_asymmetry_is_a_property_of_the_seed_not_the_regime(
        mirror_pairs):
    """A correction to what the committed evidence currently implies.

    ``test_hinge_screen.py`` records the two sides' root rotations as
    27.4 and 66.6 deg -- a 2.43x asymmetry -- and asks whether a
    mirror-constrained solve would make them agree. Measured here: it
    does not. Even from anatomically corresponding seeds the two sides'
    root rotations disagree by tens of degrees, on every pair, while
    their pads coincide. The asymmetry is therefore a property of WHICH
    SOLUTION the search returns, not of the two hands, and the published
    2.43x is one sample from a wide family rather than a characteristic
    of the regime.
    """
    row = mirror_pairs["reorient_root"]
    assert row["root_rotation_mirror_residual_deg"]["min"] > 1.0, row
    assert row["root_rotation_mirror_residual_deg"]["max"] > 100.0, row
    assert row["pad_mirror_residual_mm"]["max"] < 1e-4, row
    # curl_and_axis is the better-behaved survivor precisely because it
    # proposes no root edit at all, on either side, from any seed.
    assert mirror_pairs["curl_and_axis"][
        "root_rotation_mirror_residual_deg"]["max"] == 0.0


def test_using_the_same_numeric_seed_on_both_sides_costs_real_solves(problems):
    """NEVER COMPONENT-WISE MIRROR, measured rather than asserted.

    Two of the forty-eight sweep seeds are the evidence. Handed to the
    Right side unchanged -- the componentwise mistake -- ``curl_and_axis``
    fails at 27.0126 mm and 21.4570 mm against a 5 mm limit. Handed the
    pseudo-vector mirror, which is the anatomically corresponding seed,
    the same two reach 0.0000.
    """
    # RE-MEASURED 2026-09-04, after z16-solver-axis-truth made
    # `gate_constrained` actually refuse `curl_and_axis`. The FINDING is
    # unchanged -- the naive seed fails and the pseudo-vector mirror
    # reaches 0.0000 under BOTH settings -- but one incidental number
    # moved, because a constrained search converges somewhere else:
    #
    #   seed 31   gate off 27.0126   gate on 107.8734
    #   seed 39   gate off 21.4570   gate on  21.4570
    #
    # Both are recorded, so the conclusion is visibly independent of the
    # flag rather than resting on whichever run was published.
    all_seeds = hr.fibonacci_axes(48)
    for index, gated, ungated in ((31, 107.8734, 27.0126),
                                  (39, 21.4570, 21.4570)):
        seed = all_seeds[index]
        naive = ts.solve_pinch(
            replace(problems["Right"], thumb_axis=seed),
            "curl_and_axis", gate_constrained=True)
        assert naive.meets_limit is False, (index, naive.solved_gap_mm)
        assert naive.solved_gap_mm == pytest.approx(gated, abs=0.01)

        naive_off = ts.solve_pinch(
            replace(problems["Right"], thumb_axis=seed),
            "curl_and_axis", gate_constrained=False)
        assert naive_off.meets_limit is False, index
        assert naive_off.solved_gap_mm == pytest.approx(ungated, abs=0.01)

        correct = ts.solve_pinch(
            replace(problems["Right"], thumb_axis=hr.mirror_pseudo(seed)),
            "curl_and_axis", gate_constrained=True)
        assert correct.solved_gap_mm == pytest.approx(0.0, abs=1e-6), index


# ---------------------------------------------------------------------
# helpers for the cross-check test. Synthetic by construction and used
# ONLY to exercise the checker; none of this is a seed supply.
# ---------------------------------------------------------------------

def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v)


def _fit_cmc_triple(sorted_angles):
    """Three unit vectors whose sorted pairwise angles are ``sorted_angles``.

    Placed by construction: the first two at the angle they must span,
    the third solved from its two dot products. Deterministic, and it
    raises rather than approximating if the triple is not realisable.
    """
    a12, a13, a23 = (math.radians(a) for a in sorted(sorted_angles))
    u = (1.0, 0.0, 0.0)
    v = (math.cos(a12), math.sin(a12), 0.0)
    x = math.cos(a13)
    y = (math.cos(a23) - x * math.cos(a12)) / math.sin(a12)
    z2 = 1.0 - x * x - y * y
    if z2 <= 0.0:
        raise AssertionError(f"{sorted_angles} is not a realisable triple")
    w = (x, y, math.sqrt(z2))
    return {"CMC_1": u, "CMC_2": v, "CMC_3": w}


def _rotate_toward(axis, degrees):
    """A unit vector at exactly ``degrees`` from ``axis``. Deterministic."""
    a = _unit(axis)
    helper = (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0)
    perp = _unit((a[1] * helper[2] - a[2] * helper[1],
                  a[2] * helper[0] - a[0] * helper[2],
                  a[0] * helper[1] - a[1] * helper[0]))
    t = math.radians(degrees)
    return _unit(tuple(math.cos(t) * a[i] + math.sin(t) * perp[i]
                       for i in range(3)))
