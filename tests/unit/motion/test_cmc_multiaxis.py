"""The disposable multi-axis thumb-CMC fixture, driven to failure.

Every claim `docs/r14/ZYVRAX-CMC-MULTIAXIS.md` makes has a test here,
and every gate has a NEGATIVE control beside it -- a case that must
fail, run so that a gate which has never failed cannot be mistaken for
a gate that works.
"""

import json
import math
from pathlib import Path

import pytest

from factory.motion import cmcfixture as cf
from factory.motion import thumbsolve as ts

FIXTURE = (Path(__file__).resolve().parents[3] / "tests" / "fixtures"
           / "motion" / "zyvrax-thumb-pinch-geometry-8.4.0.json")


@pytest.fixture(scope="module")
def doc():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def recommended(doc):
    return {side: cf.recommended_configuration(doc, side)
            for side in ("Left", "Right")}


# ---------------------------------------------------------------------
# The fixture generalises the shipped model rather than replacing it
# ---------------------------------------------------------------------

def test_one_shared_axis_reproduces_thumbsolve_exactly(doc):
    """POSITIVE CONTROL. Give every joint the SAME axis and the same
    cumulative angles and this fixture must reproduce
    `thumbsolve.posed_joints` bit for bit. If it does not, the extra
    freedom is not an extension of the shipped model, it is a different
    model, and nothing it says about the shipped one would transfer."""
    problem = cf.problem_from_fixture(doc, "Left")
    axis = problem.contract_hinge
    angles = (12.0, 19.0, 27.0)
    want = ts.posed_joints(problem.thumb, axis, angles)
    config = cf.CmcConfig(
        side="Left",
        cmc=(cf.Hinge("shared", axis, angles[0]),),
        mcp=cf.Hinge("shared", cf.mat_vec(
            cf.mat_t(cf.rotation_matrix(axis, angles[0])), axis), angles[1]),
        ip=cf.Hinge("shared", cf.mat_vec(cf.mat_t(cf.mat_mul(
            cf.rotation_matrix(axis, angles[0]),
            cf.rotation_matrix(axis, angles[1]))), axis), angles[2]))
    got = cf.pose_thumb(problem.thumb, config).joints
    for a, b in zip(want, got):
        assert ts._norm(ts._sub(a, b)) < 1e-9, (a, b)


def test_the_fixture_models_a_three_joint_thumb_and_says_so(doc):
    problem = cf.problem_from_fixture(doc, "Left")
    stub = ts.RestChain(digit="Thumb", root=(0.0, 0.0, 0.0),
                        segments=((10.0, 0.0, 0.0),), joints=("Proximal",))
    config = cf.recommended_configuration(doc, "Left")["config"]
    with pytest.raises(ValueError, match="three-joint thumb"):
        cf.pose_thumb(stub, config)
    assert len(problem.thumb.segments) == 3


# ---------------------------------------------------------------------
# The two hinge references come from this repo's own elector
# ---------------------------------------------------------------------

def test_the_contract_hinge_reproduces_the_published_axis(doc):
    """The declared thumb hinge, re-derived through
    `digit_axis.elect_closing_axis`, must equal the palm-frame axis
    `ZYVRAX-HINGE-CANDIDATE.md` publishes at identity, to 9 dp."""
    want = (0.321635329, 0.452553228, -0.831712866)
    got = cf.contract_derived_thumb_hinge(doc, "Left")
    for a, b in zip(want, got):
        assert abs(a - b) < 5e-9, (want, got)


def test_o4_of_the_contract_hinge_reproduces_63_093999(doc):
    """z15-hinge-writer measured the fingers' meaned palm-plane flexion
    reference at 63.093999 degrees. Reproducing it from the fixture,
    through the repo's own elector, is what makes this module's O4
    comparable to that lane's."""
    for side in ("Left", "Right"):
        problem = cf.problem_from_fixture(doc, side)
        o4 = cf.o4_repaired_deg(problem.contract_hinge,
                                problem.mean_finger_hinge)
        assert abs(o4 - 63.093999) < 1e-5, (side, o4)


def test_the_mean_finger_hinge_must_be_meaned_as_axes_not_as_arrows(doc):
    """NEGATIVE CONTROL on the pseudo-vector rule. `elect_closing_axis`
    orients each finger's hinge toward its own closing direction, and on
    this rig the three fingers straddle the palm centre, so a plain
    vector sum -- the shape `hand.measure_opposition` uses -- tilts the
    mean and moves O4. Measure the damage rather than assert it is
    absent."""
    problem = cf.problem_from_fixture(doc, "Left")
    hinges = cf.finger_flexion_hinges(doc, "Left")
    naive = ts._unit(tuple(sum(hinges[f][i] for f in cf.FINGERS)
                           for i in range(3)))
    tilt = cf.fold_axial_deg(cf.axis_angle_deg(naive,
                                               problem.mean_finger_hinge))
    naive_o4 = cf.o4_repaired_deg(problem.contract_hinge, naive)
    axial_o4 = cf.o4_repaired_deg(problem.contract_hinge,
                                  problem.mean_finger_hinge)
    assert tilt > 2.0, tilt
    assert abs(naive_o4 - axial_o4) > 0.5, (naive_o4, axial_o4)
    assert abs(axial_o4 - 63.093999) < 1e-5
    assert abs(naive_o4 - 63.093999) > 0.5


# ---------------------------------------------------------------------
# The single-hinge impossibility must not quietly disappear
# ---------------------------------------------------------------------

def test_the_derivable_hinge_is_still_one_great_circle(doc):
    """REGRESSION. `elect_closing_axis` builds the thumb hinge as
    `unit(cross(reach, toward))`, so every hinge any rest pose can
    derive is perpendicular to `toward` -- a circle, not a sphere.
    z15-hinge-writer measured the worst deviation over 360 degrees of
    re-placement at 4e-06 degrees."""
    for side in ("Left", "Right"):
        reg = cf.single_hinge_regression(doc, side, samples=180)
        assert reg["worst_deviation_from_the_great_circle_deg"] < 1e-4, reg
        assert reg["quoted_from_z15_hinge_writer"][
            "rotations_passing_both"] == 0


def test_the_shipped_single_hinge_still_fails_the_pinch(doc):
    """REGRESSION. Driven about the contract's own hinge at the shipped
    curl table the pinch is nowhere near 5 mm, and this fixture must not
    be able to hide that by having more freedom available elsewhere."""
    for side in ("Left", "Right"):
        problem = cf.problem_from_fixture(doc, side)
        axis = problem.contract_hinge
        angles = ts.curl_table_angles(problem.thumb,
                                      doc["curl_tables_deg"]["thumb"])
        tip = ts.chain_tip(problem.thumb, axis, angles)
        tail_gap = ts._norm(ts._sub(tip, problem.index_pinch_tip))
        assert tail_gap > 5.0 * 4, (side, tail_gap)
        assert cf.pad_gap_mm(tail_gap, side) > ts.PINCH_GAP_LIMIT_MM


# ---------------------------------------------------------------------
# Every requirement, scored together
# ---------------------------------------------------------------------

def test_the_recommended_configuration_satisfies_everything_at_once(
        recommended):
    for side in ("Left", "Right"):
        rec = recommended[side]
        assert rec["found"], rec
        s = rec["score"]
        assert s["checks"]["pinch_pad_le_5mm"], s
        assert s["checks"]["o1_ge_30deg"], s
        assert s["checks"]["o3_le_minus_0_25"], s
        assert s["checks"]["o4_repaired_ge_45deg"], s
        assert s["checks"]["trajectory_clears_palm"], s
        assert s["checks"]["four_digits_no_ring"], s
        assert s["feasible"], s
        assert rec["rom_violation_deg"] == 0.0, rec


def test_the_recommended_o4_is_exactly_90_by_construction(recommended):
    """The CMC hinge is the palm normal and every finger's flexion hinge
    is built as `direction x palm_normal`, which is perpendicular to the
    normal by construction. So O4 is 90 exactly, not 90-ish, and it is
    45 degrees clear of a 45 degree floor without anything being tuned."""
    for side in ("Left", "Right"):
        s = recommended[side]["score"]
        assert abs(s["o4_repaired_deg"] - 90.0) < 1e-9, s
        axis = recommended[side]["config"].cmc[0].axis_body
        assert abs(abs(axis[2]) - 1.0) < 1e-12, axis
        assert abs(axis[0]) < 1e-12 and abs(axis[1]) < 1e-12, axis


def test_o1_and_o3_are_untouched_because_nothing_is_re_placed(
        doc, recommended):
    """The single-hinge search had to MOVE the thumb's rest pose to close
    the pinch, and moving it is what cost O4. This fixture moves nothing,
    so O1 and O3 must come back as the rig's own committed values."""
    for side in ("Left", "Right"):
        s = recommended[side]["score"]
        assert abs(s["o1_deg"] - 31.999974) < 1e-5, s
        assert abs(s["o3_fraction"] - (-0.281996)) < 1e-5, s
        assert abs(s["o1_deg"]
                   - doc["sides"][side]["opposition"]
                   ["thumb_opposition_deg"]) < 1e-4


def test_the_trajectory_is_measured_not_just_the_endpoint(doc, recommended):
    """An endpoint is not an opposition. The whole path is sampled and
    the worst palm-normal clearance of the tip AND of every joint must
    stay positive."""
    for side in ("Left", "Right"):
        s = recommended[side]["score"]
        assert s["worst_tip_palm_normal_mm"] > 0.0, s
        assert s["worst_joint_palm_normal_mm"] > 0.0, s


@pytest.mark.parametrize("axis,deg", [
    (cf.PALM_F, 200.0), (cf.PALM_F, -120.0), (cf.PALM_S, 150.0)])
def test_a_trajectory_through_the_palm_is_refused(doc, axis, deg):
    """NEGATIVE CONTROL on the trajectory check. Swing the thumb about
    an axis that carries it round the back of the hand and the score
    must refuse the path, whatever it does at the endpoint. Without this
    the clearance test would be a gate that has never failed."""
    problem = cf.problem_from_fixture(doc, "Left")
    dives = cf.CmcConfig(
        side="Left",
        cmc=(cf.Hinge("cmc_opposition", axis, deg),),
        mcp=cf.Hinge("mcp_flexion", cf.PALM_S, 10.0),
        ip=cf.Hinge("ip_flexion", cf.PALM_S, 10.0))
    s = cf.score(problem, dives)
    assert s["worst_tip_palm_normal_mm"] < 0.0, s
    assert not s["checks"]["trajectory_clears_palm"], s
    assert not s["feasible"], s


def test_a_deliberately_bad_configuration_fails_every_way_it_should(doc):
    """NEGATIVE CONTROL on the scorer as a whole. A thumb that barely
    moves must fail the pinch and must NOT accidentally pass by way of
    the gates that do not depend on the pose."""
    problem = cf.problem_from_fixture(doc, "Left")
    lazy = cf.CmcConfig(
        side="Left",
        cmc=(cf.Hinge("cmc_opposition", cf.PALM_N, 1.0),),
        mcp=cf.Hinge("mcp_flexion", cf.PALM_S, 1.0),
        ip=cf.Hinge("ip_flexion", cf.PALM_S, 1.0))
    s = cf.score(problem, lazy)
    assert not s["checks"]["pinch_pad_le_5mm"], s
    assert s["pad_gap_mm_predicted"] > 40.0, s
    assert not s["feasible"], s
    assert s["checks"]["o1_ge_30deg"] and s["checks"]["o3_le_minus_0_25"]


def test_scoring_a_configuration_against_the_other_hand_is_refused(doc):
    problem = cf.problem_from_fixture(doc, "Right")
    left = cf.recommended_configuration(doc, "Left")["config"]
    with pytest.raises(ValueError, match="derive each side independently"):
        cf.score(problem, left)


# ---------------------------------------------------------------------
# The gates may not be tuned
# ---------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"pinch_pad_limit_mm": 5.5},
    {"o1_min_deg": 25.0},
    {"o3_max_fraction": -0.2},
    {"o4_min_deg": 40.0},
    {"palm_clearance_min_mm": -1.0},
])
def test_a_widened_requirement_is_refused(kwargs):
    """ANTI-THRESHOLD-WIDENING CONTROL, one per gate. A lane that can
    buy a pass by moving a number has measured nothing."""
    with pytest.raises(cf.ThresholdWidened):
        cf.Requirements(**kwargs)


def test_a_tightened_requirement_is_allowed_and_still_passes(doc):
    """Tightening is the honest direction: a stricter run that still
    passes is stronger evidence, so it must not be refused."""
    strict = cf.Requirements(pinch_pad_limit_mm=3.0, o4_min_deg=60.0)
    rec = cf.recommended_configuration(doc, "Left")
    problem = cf.problem_from_fixture(doc, "Left")
    assert cf.score(problem, rec["config"], strict)["feasible"]


def test_the_requirements_default_to_their_owners_numbers():
    req = cf.Requirements()
    assert req.pinch_pad_limit_mm == ts.PINCH_GAP_LIMIT_MM == 5.0
    assert req.o1_min_deg == ts.GATE_O1_MIN_DEG == 30.0
    assert req.o3_max_fraction == ts.GATE_O3_MAX_FRACTION == -0.25
    assert req.o4_min_deg == ts.GATE_O4_MIN_DEG == 45.0


# ---------------------------------------------------------------------
# The pinch is pad to pad, and the model measures bone tails
# ---------------------------------------------------------------------

def test_the_pad_allowance_is_the_measured_difference_not_an_invention():
    for side in ("Left", "Right"):
        assert abs(cf.PAD_ALLOWANCE_MM[side]
                   - (cf.COMMITTED_TAIL_GAP_MM[side]
                      - cf.MEASURED_PAD_GAP_MM[side])) < 1e-6


def test_the_pad_allowance_moves_the_gap_in_one_direction_only():
    """A pad gap is never larger than the tail gap it came from, and it
    never goes negative -- the model cannot say how far two surfaces
    interpenetrate, only that they have met."""
    for side in ("Left", "Right"):
        for tail in (0.0, 3.0, 6.0, 12.0, 60.0):
            pad = cf.pad_gap_mm(tail, side)
            assert 0.0 <= pad <= tail


def test_the_committed_59_8452_is_a_tail_gap_and_fails_the_pinch():
    """59.8452 IS A BONE-TAIL DISTANCE AND IS NOT THE PINCH. Corrected
    to pads it is 53.664466 / 53.484538 -- better than recorded, and
    still more than ten times the 5 mm ceiling."""
    for side in ("Left", "Right"):
        pad = cf.pad_gap_mm(cf.COMMITTED_TAIL_GAP_MM[side], side)
        assert abs(pad - cf.MEASURED_PAD_GAP_MM[side]) < 1e-6
        assert pad > 10.0 * ts.PINCH_GAP_LIMIT_MM


def test_the_recommendation_states_whether_the_pads_interpenetrate(
        recommended):
    for side in ("Left", "Right"):
        s = recommended[side]["score"]
        assert s["pads_interpenetrate"] is False, s
        assert s["tail_gap_mm"] > cf.PAD_ALLOWANCE_MM[side]


# ---------------------------------------------------------------------
# Handedness -- checked, never used to construct
# ---------------------------------------------------------------------

def test_left_and_right_agree_under_the_pseudo_vector_rule(recommended):
    """A rotation axis mirrors as reflect_S(axis_Right) == -axis_Left.
    Both hands were derived independently; this is the control on that,
    not a step in it."""
    control = cf.mirror_control(recommended["Left"]["config"],
                               recommended["Right"]["config"])
    assert control["agrees"], control


def test_a_component_wise_mirror_would_have_failed_the_control(
        recommended):
    """NEGATIVE CONTROL on the handedness rule. Mirror the Left hand
    component-wise -- the thing the campaign's pseudo-vector rule
    forbids -- and the control must refuse it."""
    left = recommended["Left"]["config"]
    wrong = cf.CmcConfig(
        side="Right",
        cmc=tuple(cf.Hinge(h.name, cf.reflect_s(h.axis_body), h.angle_deg)
                  for h in left.cmc),
        mcp=cf.Hinge(left.mcp.name, cf.reflect_s(left.mcp.axis_body),
                     left.mcp.angle_deg),
        ip=cf.Hinge(left.ip.name, cf.reflect_s(left.ip.axis_body),
                    left.ip.angle_deg))
    assert not cf.mirror_control(left, wrong)["agrees"]


def test_handedness_is_verified_by_where_the_pad_travels(doc, recommended):
    """Signs can be read wrong twice and agree. Where the pad ends up
    cannot: the two thumbs must travel in OPPOSITE directions along S
    and each must arrive on its own hand's Index side."""
    travel = cf.pad_travel_control(doc, recommended["Left"]["config"],
                                   recommended["Right"]["config"])
    assert travel["opposite_directions"], travel
    for side in ("Left", "Right"):
        assert travel[side]["arrived_on_the_index_side"], travel


# ---------------------------------------------------------------------
# Provenance, authority and the four-digit invariant
# ---------------------------------------------------------------------

def test_the_joint_range_bands_may_not_gate():
    """The bands are ANATOMY_PRIOR and `gate_eligible` refuses them, so
    the bounded run is SUPPORTING evidence and never the verdict."""
    auth = cf.rom_authority()
    assert auth["may_drive_a_gate"] is False, auth
    assert auth["refusals"], auth
    assert cf.ROM_BAND_DEG == (60.0, 60.0, 80.0)


def test_feasibility_does_not_depend_on_the_prior(doc):
    """The primary answer is measured with no joint-range prior applied
    at all; the bounded run only says whether it survives the prior. If
    feasibility needed the prior it would be the prior deciding.

    Demonstrated the only way that can be demonstrated: a configuration
    that BREAKS the bands by 50 degrees is still scored feasible, so
    `score` provably never consults them."""
    problem = cf.problem_from_fixture(doc, "Left")
    configs = cf.solve_mcp_ip(problem, (cf.Hinge("c", cf.PALM_N, -36.5),),
                              cf.PAD_ALLOWANCE_MM["Left"] + 2.0)
    assert len(configs) == 2, configs
    scored = [(cf.score(problem, c)["feasible"], cf.rom_violation_deg(c))
              for c in configs]
    assert all(f for f, _ in scored), scored
    assert max(v for _, v in scored) > 40.0, scored
    assert min(v for _, v in scored) < 1.0, scored


def test_the_external_model_cannot_decide_anything_here(recommended):
    """It could not even if it were allowed to: four of its five thumb
    axes are absent from this repository and the frame convention of the
    fifth was never recorded. Only the frame-free angles survive, and
    they are reported beside the result rather than inside the search."""
    x = cf.biomechanics_cross_check(recommended["Left"]["config"])
    assert x["may_decide"] is False
    assert x["cmc_comparable"] is False, x
    assert x["mcp_to_ip_deg"] < 1.0, x
    from factory.handref import frames, seed
    record = seed.load_seed_record(
        seed.seed_record_path(Path(__file__).resolve().parents[3]))
    assert record["source_frame"]["status"] == "UNDECLARED"
    assert hasattr(frames, "UndeclaredFrame")


def test_four_digits_and_no_ring(doc, recommended):
    assert "Ring" not in cf.DIGITS and "Ring" not in cf.FINGERS
    assert len(cf.DIGITS) == 4
    for side in ("Left", "Right"):
        rows = doc["sides"][side]["rest_chain_palm_mm"]
        assert set(rows) == set(cf.DIGITS), sorted(rows)
        for digit in rows:
            for bone in rows[digit]:
                assert "Ring" not in bone["bone"], bone
        assert recommended[side]["score"]["checks"]["four_digits_no_ring"]


# ---------------------------------------------------------------------
# The shipped O4 is not a function of the candidate
# ---------------------------------------------------------------------

def test_the_shipped_o4_is_reported_as_an_interval_not_a_value(
        recommended):
    """Gary's ruling: the shipped metric derives from `bone.x_axis`, and
    a roll-only edit moves it across its threshold while the pad moves
    0.000012 mm. A configuration therefore cannot be scored by it, and
    this fixture must refuse to pretend otherwise."""
    for side in ("Left", "Right"):
        s = recommended[side]["score"]
        assert s["o4_shipped_deg"] is None, s
        lo, hi = s["o4_shipped_roll_interval_deg"]
        assert lo < ts.GATE_O4_MIN_DEG < hi, s
        assert "SUPERSEDED" in cf.O4_SHIPPED_STANDING
        assert "0.000012" in s["o4_shipped_is"]


# ---------------------------------------------------------------------
# The per-joint rotations the retargeter has to carry
# ---------------------------------------------------------------------

def test_every_joint_carries_exactly_one_rotation(recommended):
    """Exposed for `z20-humanoid-dof-feasibility`, which owns the
    verdict. Unity's Humanoid thumb budget is two muscles on
    ThumbProximal and one each on Intermediate and Distal; the
    recommendation asks for one, one and one."""
    for side in ("Left", "Right"):
        rows = recommended[side]["score"]["joint_rotations_deg"]
        assert [r["bone"] for r in rows] == [
            "{side}ThumbProximal", "{side}ThumbIntermediate",
            "{side}ThumbDistal"]
        for r in rows:
            assert abs(ts._norm(r["axis_palm"]) - 1.0) < 1e-9, r
            assert 0.0 < abs(r["degrees"]) <= 90.0, r


def test_the_recommendation_uses_one_cmc_degree_of_freedom(recommended):
    """The honest answer to `abduction/adduction where required`: this
    requirement set does not require it. More degrees of freedom are
    available in the model and the report says what they would be for."""
    for side in ("Left", "Right"):
        config = recommended[side]["config"]
        assert len(config.cmc) == 1, config
        assert config.dof == 3


def test_the_model_accepts_two_and_three_cmc_hinges(doc):
    """The fixture the brief asked for carries independent opposition,
    flexion/extension and abduction/adduction. The recommendation uses
    one of them; the model must still be able to express all three, or
    the claim that the second and third are unnecessary would be a claim
    about the model rather than about the rig."""
    problem = cf.problem_from_fixture(doc, "Left")
    extra = ((cf.PALM_F, 5.0), (ts._unit((0.3, 0.8, 0.5)), 5.0))
    for k in (1, 2, 3):
        cmc = ((cf.Hinge("cmc_opposition", cf.PALM_N, -32.56),)
               + tuple(cf.Hinge(f"cmc_extra{i}", a, d)
                       for i, (a, d) in enumerate(extra[:k - 1])))
        assert len(cmc) == k
        configs = cf.solve_mcp_ip(problem, cmc,
                                  cf.PAD_ALLOWANCE_MM["Left"] + 2.0)
        assert configs, k
        for c in configs:
            assert c.dof == k + 2
            posed = cf.pose_thumb(problem.thumb, c)
            assert ts._norm(ts._sub(posed.joints[-1],
                                    problem.index_pinch_tip)) > 0.0
    with pytest.raises(ValueError, match="one to three hinges"):
        cf.CmcConfig(side="Left", cmc=(), mcp=cf.Hinge("m", cf.PALM_S, 1.0),
                     ip=cf.Hinge("i", cf.PALM_S, 1.0))


# ---------------------------------------------------------------------
# The closed-form solver, driven to its own limits
# ---------------------------------------------------------------------

def test_the_two_link_solver_lands_where_it_was_aimed(doc):
    """The MCP/IP close is closed form, not a search, so it must land on
    its aim point to machine precision or not report a solution."""
    problem = cf.problem_from_fixture(doc, "Left")
    for stop in (5.0, 8.180704, 20.0, 40.0):
        hinge = cf.Hinge("cmc_opposition", cf.PALM_N, 32.0)
        for config in cf.solve_mcp_ip(problem, (hinge,), stop):
            tip = cf.pose_thumb(problem.thumb, config).joints[-1]
            gap = ts._norm(ts._sub(tip, problem.index_pinch_tip))
            assert abs(gap - stop) < 1e-7, (stop, gap)


def test_the_solver_refuses_a_target_it_cannot_reach(doc):
    """NEGATIVE CONTROL. Outside the two-link annulus there is no
    solution and the solver must return none rather than a nearest
    miss dressed up as a result."""
    problem = cf.problem_from_fixture(doc, "Left")
    hinge = cf.Hinge("cmc_opposition", cf.PALM_N, 32.0)
    rc = cf.rotation_matrix(hinge.axis_body, hinge.angle_deg)
    mcp_head = ts._add(problem.thumb.root,
                       cf.mat_vec(rc, problem.thumb.segments[0]))
    reach = ts._norm(ts._sub(problem.index_pinch_tip, mcp_head))
    l1 = ts._norm(problem.thumb.segments[1])
    l2 = ts._norm(problem.thumb.segments[2])
    # Stopping so far short that the two links cannot fold that tight,
    # and so far past that they cannot stretch that far.
    assert cf.solve_mcp_ip(problem, (hinge,),
                           reach - abs(l1 - l2) * 0.5) == []
    assert cf.solve_mcp_ip(problem, (hinge,),
                           reach - (l1 + l2) * 1.1) == []
    assert cf.solve_mcp_ip(problem, (hinge,), reach - (l1 + l2) * 0.5) != []


def test_the_reachable_hinges_of_a_re_placement_form_a_great_circle(doc):
    """`cmc_hinge_for` relies on the axes of every rotation carrying `a`
    to `b` lying on the great circle perpendicular to `b - a`. Verified
    rather than trusted: an axis off that circle must be refused."""
    problem = cf.problem_from_fixture(doc, "Left")
    a = ts._unit(problem.thumb.segments[0])
    b = cf.mat_vec(cf.rotation_matrix(cf.PALM_N, 32.0), a)
    d = ts._unit(ts._sub(b, a))
    assert cf.cmc_hinge_for(problem, b, cf.PALM_N) is not None
    assert abs(ts._dot(cf.PALM_N, d)) < 1e-12
    off = ts._unit(ts._add(d, ts._scale(cf.PALM_N, 0.1)))
    assert cf.cmc_hinge_for(problem, b, off) is None


def test_axis_angle_normalises_a_pseudo_vector(doc):
    for deg in (17.0, 91.0, 179.0):
        for axis in (cf.PALM_N, ts._unit((0.4, -0.6, 0.7))):
            got_axis, got_deg = cf.axis_angle_of(
                cf.rotation_matrix(axis, -deg))
            assert got_deg >= 0.0
            assert abs(got_deg - deg) < 1e-9
            assert cf.axis_angle_deg(got_axis, ts._scale(axis, -1.0)) < 1e-6
    assert cf.axis_angle_of(cf.IDENTITY)[1] == 0.0


# ---------------------------------------------------------------------
# The prediction, and determinism
# ---------------------------------------------------------------------

def test_the_blender_prediction_is_falsifiable_and_survives_its_band(doc):
    """Every prediction names the outcome that would refute it, and the
    5 mm VERDICT has to hold across the whole pad band -- not only at
    its centre, which is where a prediction quietly stops being one."""
    for side in ("Left", "Right"):
        pred = cf.blender_prediction(doc, side)
        assert pred["predicted"], pred
        rows = {p["quantity"]: p for p in pred["predictions"]}
        assert len(rows) == 7, sorted(rows)
        for p in pred["predictions"]:
            assert p["band"] > 0.0, p
            assert p["refuted_if"] and p["why_this_band"], p
        pad = [p for p in pred["predictions"] if "pad-to-pad" in p["quantity"]][0]
        assert pad["value"] + pad["band"] <= ts.PINCH_GAP_LIMIT_MM, pad
        o4 = [p for p in pred["predictions"] if p["quantity"].startswith("O4")][0]
        assert o4["value"] - o4["band"] >= ts.GATE_O4_MIN_DEG, o4
        assert "f2-tight.blend" in pred["subject"]


def test_the_prediction_names_what_would_make_the_verdict_wrong(doc):
    """The one quantity this fixture cannot measure itself is the pad
    allowance. The prediction has to say how much of it the verdict
    needs, so a reader can see the risk instead of discovering it."""
    for side in ("Left", "Right"):
        pred = cf.blender_prediction(doc, side)
        assert "pad allowance is smaller than" in pred["the_verdict_fails_if"]
        tail = [p for p in pred["predictions"]
                if p["quantity"].startswith("bone_tail_gap_mm,")][0]["value"]
        needed = tail - ts.PINCH_GAP_LIMIT_MM
        assert needed < cf.PAD_ALLOWANCE_MM[side], (needed, side)


def test_the_recommendation_is_deterministic(doc):
    a = cf.recommended_configuration(doc, "Left")
    b = cf.recommended_configuration(doc, "Left")
    assert a["config"] == b["config"]
    assert a["score"] == b["score"]


def test_a_coarse_search_finds_a_feasible_set_not_a_lucky_point(doc):
    """The result is a SET. z15-hinge-writer measured 0 of 1561 for the
    single derivable hinge; a coarse scan of the multi-axis space must
    find many, or 'feasible' would rest on one configuration."""
    out = cf.search(doc, "Left", direction_step_deg=15.0,
                    axis_step_deg=20.0)
    assert out["configurations_that_reach"] > 100, out
    assert out["configurations_feasible"] > 20, out
    assert out["best"]["score"]["feasible"]
    assert out["best"]["score"]["o4_repaired_deg"] >= ts.GATE_O4_MIN_DEG
