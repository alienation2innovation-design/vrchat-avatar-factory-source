"""The thumb-pinch solver, pinned against Blender's own measurement.

WHAT THESE TESTS ARE FOR. Two different jobs, and keeping them apart is
the point:

1. **Pin the defect.** ``thumb_pinch_gap_mm`` is 32.491 mm on the 0.9.0
   repaired master against a 5.0 mm limit. That number is frozen in
   ``tests/fixtures/motion/zyvrax-thumb-pinch-geometry.json`` together
   with the rest geometry it came from, so any change that moves it —
   better OR worse — is visible in a host-only run with no Blender
   lease. Until this file existed, the only way to notice the gap had
   walked from 32.491 to 49.070 mm was to build the whole chain.

2. **Refuse a success nobody achieved.** Every assertion about the
   solver is an assertion about a RESIDUAL. The suite asserts that the
   shipped rig CANNOT pass O5 (``elect_axis`` tops out at 15.048 mm),
   asserts the solver never reports a gap below its own derived floor,
   and asserts that the one regime which does reach 0 mm is flagged as
   a rig edit that no Blender has verified.

NOTHING HERE IS MARKED ``blender``. The whole point of the module under
test is that it needs no lease.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from factory.motion import hand as hand_mod
from factory.motion import thumbsolve as ts

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = (REPO_ROOT / "tests" / "fixtures" / "motion"
           / "zyvrax-thumb-pinch-geometry.json")

#: Blender's own answer on the 0.9.0 repaired master. If this ever needs
#: changing, a NEW probe run is the reason — not a solver edit.
MEASURED_PINCH_GAP_MM = 32.491
#: What the pure model makes of the same geometry.
MODEL_PINCH_GAP_MM = 31.9295
#: The model is a single-axis idealisation of a rig whose real bend axis
#: is a local bone axis a degree or so off the palm normal. This is the
#: size of that disagreement, measured, not assumed.
MODEL_FIDELITY_MM = 1.4


@pytest.fixture(scope="module")
def geometry() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def problem(geometry) -> ts.PinchProblem:
    return ts.problem_from_geometry(geometry, "Left")


# ---------------------------------------------------------------------
# The module must stay pure
# ---------------------------------------------------------------------

def test_module_never_imports_blender():
    """A solver that needs a lease is not a solver anyone can run."""
    src = (REPO_ROOT / "factory" / "motion" / "thumbsolve.py").read_text(
        encoding="utf-8")
    for line in src.splitlines():
        stripped = line.strip()
        assert not stripped.startswith("import bpy")
        assert not stripped.startswith("from bpy")
        assert not stripped.startswith("import mathutils")


def test_the_limit_is_the_contract_limit_not_a_local_constant():
    """The 5 mm requirement is the product's, and moving it is not a fix.

    If somebody ever softens O5 to make the thumb pass, this fails,
    which is the entire reason the constant is asserted against the gate
    table rather than merely defined beside it.
    """
    gate = hand_mod.DEFAULT_OPPOSITION_THRESHOLDS["thumb_pinch_gap"]
    assert gate["fact"] == "thumb_pinch_gap_mm"
    assert gate["kind"] == "le"
    assert ts.PINCH_GAP_LIMIT_MM == gate["limit"] == 5.0

    contract = json.loads(
        (REPO_ROOT / "contracts" / "hands" / "lord-zyvrax.json")
        .read_text(encoding="utf-8"))
    assert (contract["opposition_thresholds"]["thumb_pinch_gap_mm"]["limit"]
            == ts.PINCH_GAP_LIMIT_MM)


def test_four_digit_contract_is_untouched(geometry):
    """Thumb + Index + Middle + Little, never a Ring. Owner-permanent."""
    for side in ("Left", "Right"):
        digits = set(geometry["sides"][side]["rest_chain_palm_mm"])
        assert digits == {"Thumb", "Index", "Middle", "Little"}


# ---------------------------------------------------------------------
# The forward model reproduces Blender
# ---------------------------------------------------------------------

def test_forward_model_reproduces_blenders_posed_tips(geometry):
    """The whole argument rests on this, so it is measured, not asserted.

    A pure model that did not agree with the rig would make every
    residual below it fiction.
    """
    for side in ("Left", "Right"):
        p = ts.problem_from_geometry(geometry, side)
        posed = geometry["sides"][side]["blender_pinch_tip_palm_mm"]
        for digit, chain, axis, curl in (
                ("Thumb", p.thumb, p.thumb_axis, p.thumb_curl_deg),
                ("Index", p.finger, p.finger_axis, p.finger_curl_deg)):
            measured = tuple(float(posed[digit][k]) for k in "FSN")
            modelled = ts.chain_tip(chain, axis, curl)
            err = math.dist(measured, modelled)
            assert err < MODEL_FIDELITY_MM, (
                f"{side} {digit}: model tip {modelled} is {err:.3f} mm from "
                f"Blender's {measured}")


def test_thumb_model_error_is_entirely_out_of_its_curl_plane(problem,
                                                             geometry):
    """WHERE the model disagrees, not just by how much.

    In the plane the thumb actually sweeps, the closed form agrees with
    Blender to 0.05 mm. The whole disagreement is along the elected
    axis, which is exactly what an idealised axis choice predicts — and
    it means the in-plane conclusions (reach, fold, gap along the sweep)
    carry far less model error than the headline figure suggests.
    """
    posed = geometry["sides"]["Left"]["blender_pinch_tip_palm_mm"]["Thumb"]
    measured = tuple(float(posed[k]) for k in "FSN")
    modelled = ts.chain_tip(problem.thumb, problem.thumb_axis,
                            problem.thumb_curl_deg)
    delta = tuple(m - b for m, b in zip(measured, modelled))
    axis = problem.thumb_axis
    along = abs(sum(d * a for d, a in zip(delta, axis)))
    total = math.dist(measured, modelled)
    in_plane = math.sqrt(max(0.0, total ** 2 - along ** 2))
    assert in_plane < 0.05, f"in-plane disagreement {in_plane:.4f} mm"
    assert along > 1.0


# ---------------------------------------------------------------------
# Pin the defect
# ---------------------------------------------------------------------

def test_measured_gap_is_pinned(geometry):
    """32.491 mm. If this moves, a new Blender probe moved it."""
    for side in ("Left", "Right"):
        assert (geometry["sides"][side]["blender_thumb_pinch_gap_mm"]
                == MEASURED_PINCH_GAP_MM)


def test_model_gap_is_pinned_and_agrees_with_the_measurement(problem):
    assert problem.current_gap_mm() == pytest.approx(MODEL_PINCH_GAP_MM,
                                                     abs=1e-3)
    assert abs(problem.current_gap_mm() - MEASURED_PINCH_GAP_MM) < 1.0


def test_the_gap_is_red_and_this_module_says_so(problem):
    """No generation has ever scored thumb_opposition PASS. Not one.

    This test exists so that no refactor can quietly turn the module
    into something that reports a pinch it did not achieve.
    """
    assert problem.current_gap_mm() > ts.PINCH_GAP_LIMIT_MM
    sol = ts.solve_pinch(problem, "curl_only")
    assert sol.meets_limit is False
    assert sol.residual_mm > 0.0


def test_left_and_right_are_mirrors(geometry):
    left = ts.problem_from_geometry(geometry, "Left")
    right = ts.problem_from_geometry(geometry, "Right")
    assert left.current_gap_mm() == pytest.approx(right.current_gap_mm(),
                                                  abs=1e-9)
    assert left.thumb.total_length_mm == pytest.approx(
        right.thumb.total_length_mm, abs=1e-9)


# ---------------------------------------------------------------------
# The mechanism
# ---------------------------------------------------------------------

def test_the_thumb_is_a_straight_rod_parallel_to_the_fingers(problem,
                                                             geometry):
    """The root cause, stated as geometry rather than as prose.

    The thumb's three rest segments are exactly colinear and lie exactly
    along the palm-forward axis. That is why O1 reads 0.000107 deg
    against a 30 deg gate, why there is no rest flexion plane for O4 to
    read, and why the pinch has no in-plane hint to start from.
    """
    assert problem.thumb.straightness_deg() == pytest.approx(0.0, abs=1e-6)
    direction = ts._unit(problem.thumb.segments[0])
    assert abs(direction[0]) == pytest.approx(1.0, abs=1e-6)

    opp = geometry["sides"]["Left"]["opposition"]
    assert opp["thumb_opposition_deg"] < 0.001
    assert opp["thumb_base_proximal_fraction"] > 0.0  # distal of the knuckles


def test_the_curl_plane_is_a_theorem_not_a_search_result(problem):
    """Every posed thumb tip the shipped rig can make lies in ONE plane.

    Sampled over the whole flexion envelope, not at the shipped table:
    the claim is about the rig's entire capability, so the test has to
    quantify over the whole envelope too.
    """
    root = problem.thumb.root
    axis = problem.thumb_axis
    plane_at = sum(r * a for r, a in zip(root, axis))
    for a1 in (0.0, 25.0, 60.0, 140.0):
        for a2 in (0.0, 30.0, 60.0):
            for a3 in (0.0, 45.0, 80.0):
                tip = ts.chain_tip(problem.thumb, axis, (a1, a2, a3))
                assert sum(t * a for t, a in zip(tip, axis)) == pytest.approx(
                    plane_at, abs=1e-9)

    target = problem.finger_tip()
    plane_bound = ts.curl_plane_residual_mm(problem.thumb, axis, target)
    assert plane_bound > ts.PINCH_GAP_LIMIT_MM
    assert plane_bound == pytest.approx(14.026, abs=1e-2)


def test_no_curl_table_whatsoever_can_pass_o5_on_this_rig(problem):
    """The decisive negative result, and the reason the defect is real.

    Retuning ``PROBE_CURL_TABLES['pinch']['thumb']`` is the cheapest
    imaginable fix and it CANNOT work: the target is 14.026 mm off the
    only plane the thumb tip can occupy, which is 2.8x the limit and 9x
    the model's own error.
    """
    sol = ts.solve_pinch(problem, "curl_only")
    assert sol.solved_gap_mm > ts.PINCH_GAP_LIMIT_MM
    assert sol.solved_gap_mm >= sol.plane_bound_mm - 1e-9
    assert "curl_plane" in sol.analytic_floors


def test_re_electing_the_bend_axis_also_cannot_pass(problem):
    """The next-cheapest fix, and it fails too — for the same reason.

    ``measure_bend_toward`` elects from SIX signed axes. All six are
    tried here. The best of them leaves 10.048 mm of residual, so no
    change confined to the driver can close this.
    """
    sol = ts.solve_pinch(problem, "elect_axis")
    assert sol.meets_limit is False
    assert sol.solved_gap_mm == pytest.approx(15.0475, abs=1e-2)
    assert sol.residual_mm == pytest.approx(10.0475, abs=1e-2)


# ---------------------------------------------------------------------
# The solver's improvement, as a number
# ---------------------------------------------------------------------

def test_solver_improves_the_gap_and_the_improvement_is_a_number(problem):
    sol = ts.solve_pinch(problem, "curl_only")
    improvement = sol.start_gap_mm - sol.solved_gap_mm
    assert improvement == pytest.approx(16.882, abs=5e-2)
    assert sol.solved_gap_mm == pytest.approx(15.0475, abs=1e-2)


def test_a_free_bend_axis_reaches_the_limit_but_is_not_free(problem):
    """1.642 mm — but only by re-rolling the bones, which is a rig edit.

    The module must not let this read as "the driver could just pick a
    better axis": the elector's alphabet is six signed axes and the
    solved axis is 31 deg away from the nearest of them.
    """
    sol = ts.solve_pinch(problem, "curl_and_axis")
    assert sol.solved_gap_mm == pytest.approx(1.642, abs=5e-2)
    assert sol.meets_limit is True
    assert any("re-rolling" in n for n in sol.notes)

    nearest = max(
        max(abs(sum(a * b for a, b in zip(sol.thumb_axis, axis)))
            for axis in ts.SIGNED_PALM_AXES.values()), -1.0)
    assert math.degrees(math.acos(min(1.0, nearest))) > 20.0


def test_the_rig_edit_that_closes_it_within_every_opposition_gate(problem):
    """The product answer: 0 mm, with O1/O3/O4 all satisfied.

    UNVERIFIED IN BLENDER. This is a statement about geometry, produced
    by a module that has never opened a .blend. It says a placement
    EXISTS; it does not say the mesh survives being skinned to it, and
    the solution carries that note so no reader can mistake one for the
    other.
    """
    sol = ts.solve_pinch(problem, "reorient_and_move", gate_constrained=True)
    assert sol.solved_gap_mm <= ts.PINCH_GAP_LIMIT_MM
    facts = sol.opposition_facts
    assert facts["thumb_opposition_deg"] >= ts.GATE_O1_MIN_DEG
    assert facts["thumb_base_proximal_fraction"] <= ts.GATE_O3_MAX_FRACTION
    assert facts["thumb_flexion_plane_deg"] >= ts.GATE_O4_MIN_DEG
    assert any("UNVERIFIED" in n for n in sol.notes)


def test_gate_constraint_actually_binds(problem):
    """Without it, the solver buys O5 by destroying O1.

    The unconstrained optimum touches the index with about 7 deg of
    opposition — a thumb lying flat across the palm, not an opposed one.
    A solver that offered that as the answer would be handing back a
    regression dressed as a fix.
    """
    loose = ts.solve_pinch(problem, "reorient_and_move",
                           gate_constrained=False)
    tight = ts.solve_pinch(problem, "reorient_and_move",
                           gate_constrained=True)
    assert loose.opposition_facts["thumb_opposition_deg"] < ts.GATE_O1_MIN_DEG
    assert tight.opposition_facts["thumb_opposition_deg"] >= ts.GATE_O1_MIN_DEG


# ---------------------------------------------------------------------
# The honesty properties
# ---------------------------------------------------------------------

@pytest.mark.parametrize("regime", ts.REGIMES)
def test_solver_never_reports_a_gap_below_its_own_derived_floor(problem,
                                                                regime):
    """The single most important assertion in this file.

    ``analytic_floor_mm`` is derived from the geometry without any
    search. A search result below it is not a better answer, it is a
    bug — and historically the way this project got burned was by
    numbers nothing cross-checked.
    """
    sol = ts.solve_pinch(problem, regime)
    assert sol.solved_gap_mm >= sol.analytic_floor_mm - 1e-6, (
        f"{regime}: reported {sol.solved_gap_mm:.4f} mm below its own "
        f"floor {sol.analytic_floor_mm:.4f} mm")


def test_the_plane_constrained_floor_is_exact_not_merely_a_bound(problem):
    """For ``curl_only`` the derived floor and the search AGREE to 1e-3.

    Two orthogonal floors composed in quadrature, and the optimiser
    lands on the composition. If they had been added linearly the
    "floor" would have been 19.478 mm and would have been a number the
    geometry does not impose.
    """
    sol = ts.solve_pinch(problem, "curl_only")
    assert sol.solved_gap_mm == pytest.approx(sol.analytic_floor_mm, abs=1e-3)
    plane = sol.analytic_floors["curl_plane"]
    fold = sol.analytic_floors["min_fold"]
    assert sol.analytic_floor_mm == pytest.approx(
        math.hypot(plane, fold), abs=1e-6)
    assert sol.analytic_floor_mm < plane + fold  # quadrature, not sum


def test_bone_length_is_not_the_binding_constraint(problem):
    """Stated as a negative because it is the tempting wrong answer.

    The thumb's 49.340 mm of bone comfortably spans the 27.724 mm from
    its root to the pinch target. Lengthening it — which c13 did, and
    which made the gap WORSE by 5.4 mm — cannot help.
    """
    for regime in ts.REGIMES:
        sol = ts.solve_pinch(problem, regime)
        assert "bone_length" not in sol.analytic_floors, (
            f"{regime} blames bone length: {sol.analytic_floors}")
    sol = ts.solve_pinch(problem, "reorient_root")
    assert sol.target_distance_mm < sol.reach_span_mm[1]
    assert problem.thumb.total_length_mm == pytest.approx(49.340, abs=1e-3)


def test_the_residual_that_survives_a_pure_reorientation_is_named(problem):
    """1.640 mm, and it is a FOLD limit, not a length limit.

    With the root left where it is, the thumb cannot fold tighter than
    29.364 mm while the target sits 27.724 mm away. That is under 5 mm,
    so it does not block the product — but it is the true floor and the
    module reports it rather than rounding it to "solved".
    """
    sol = ts.solve_pinch(problem, "reorient_root")
    assert sol.solved_gap_mm == pytest.approx(1.640, abs=5e-2)
    assert "min_fold" in sol.analytic_floors
    assert sol.analytic_floors["min_fold"] == pytest.approx(1.6397, abs=1e-3)
    assert "too LONG" in sol.binding_constraint
    assert sol.reach_span_mm[0] > sol.target_distance_mm


def test_binding_constraint_is_never_silently_empty(problem):
    for regime in ts.REGIMES:
        sol = ts.solve_pinch(problem, regime)
        assert sol.binding_constraint.strip()
        if not sol.meets_limit:
            assert "UNATTRIBUTED" not in sol.binding_constraint, (
                f"{regime} failed the limit without naming a cause: "
                f"{sol.binding_constraint}")


def test_widening_the_flexion_envelope_can_only_help(problem):
    """A monotonicity property, and a trap-detector.

    If a wider joint band ever produced a WORSE solved gap, the search
    is not finding the optimum and every residual it reports is soft.
    """
    wider = ts.JointLimits(bands=((0.0, 80.0), (0.0, 80.0), (0.0, 100.0)),
                           why="deliberately widened, for a monotonicity check")
    import dataclasses
    loose = dataclasses.replace(problem, limits=wider)
    base = ts.solve_pinch(problem, "reorient_root")
    more = ts.solve_pinch(loose, "reorient_root")
    assert more.solved_gap_mm <= base.solved_gap_mm + 1e-3


def test_the_solver_is_deterministic(problem):
    """No random restarts. Two runs, byte-identical dictionaries."""
    a = ts.solve_pinch(problem, "reorient_and_move", gate_constrained=True)
    b = ts.solve_pinch(problem, "reorient_and_move", gate_constrained=True)
    assert a.as_dict() == b.as_dict()


def test_rotating_a_bone_in_place_does_not_move_its_head(problem):
    """The exact defect ``thumb_base_proximal`` exists to defeat.

    The hand contract names it: "THE ROTATED FINGER - rotating a bone
    does not move its head". ``reoriented`` therefore takes the
    translation as a separate, explicit argument, and this pins that it
    is not smuggled in by the rotation.
    """
    turned = ts.reoriented(problem.thumb, ts.PALM_S, 55.0)
    assert turned.root == problem.thumb.root
    facts = ts.opposition_facts(turned, problem.thumb_axis,
                                problem.finger_axis, problem.palm_length_mm)
    before = ts.opposition_facts(problem.thumb, problem.thumb_axis,
                                 problem.finger_axis, problem.palm_length_mm)
    assert facts["thumb_base_proximal_fraction"] == pytest.approx(
        before["thumb_base_proximal_fraction"], abs=1e-12)
    assert facts["thumb_opposition_deg"] > before["thumb_opposition_deg"]

    moved = ts.reoriented(problem.thumb, ts.PALM_S, 55.0, (-40.0, 0.0, 0.0))
    after = ts.opposition_facts(moved, problem.thumb_axis,
                                problem.finger_axis, problem.palm_length_mm)
    assert after["thumb_base_proximal_fraction"] < (
        before["thumb_base_proximal_fraction"])


def test_the_opposition_roll_is_a_no_op_on_this_thumb(problem):
    """A degeneracy worth naming, because it will bite the repair lane.

    Opposition is normally a ROLL of the thumb metacarpal about the
    palm-forward axis. On this rig that rotation does exactly nothing to
    O1, because the metacarpal IS the palm-forward axis: it lies along
    +F to within 1e-6, and rotating a vector about itself is the
    identity. So the one gesture the word "opposition" names is
    unavailable as a first move here, and a correction stage that tries
    it will measure zero change and conclude, wrongly, that opposition
    does not help.

    The move that DOES work is a rotation about S or N first, to get the
    metacarpal off the F axis, and only then a roll. The solver finds
    exactly that: its gate-satisfying solution rotates about all three.
    """
    direction = ts._unit(problem.thumb.segments[0])
    assert abs(direction[0]) == pytest.approx(1.0, abs=1e-6)

    before = ts.opposition_facts(problem.thumb, problem.thumb_axis,
                                 problem.finger_axis, problem.palm_length_mm)
    for roll in (15.0, 55.0, 90.0, 180.0):
        rolled = ts.reoriented(problem.thumb, ts.PALM_F, roll)
        after = ts.opposition_facts(rolled, problem.thumb_axis,
                                    problem.finger_axis,
                                    problem.palm_length_mm)
        assert after["thumb_opposition_deg"] == pytest.approx(
            before["thumb_opposition_deg"], abs=1e-9), (
            f"a {roll} deg roll changed O1, which this rig's geometry "
            f"says it cannot")


def test_reach_span_is_invariant_under_reorientation(problem):
    """Because it is a property of bone lengths and joint limits ONLY.

    This is what makes it safe to quote as a reachability verdict across
    every regime.
    """
    # CORRECTED 2026-09-04. The invariance asserted here was FALSE, and
    # it was only ever true by accident: `reach_span_mm` invented a
    # perpendicular axis, so reorienting the chain moved the axis with
    # it and the span could not change. About a FIXED axis, reorienting
    # changes the chain's obliquity to that axis and the span moves --
    # which is the whole finding of z16-solver-axis-truth.
    #
    # What survives, and is the property the module actually has:
    # rotating the chain about ITS OWN bend axis preserves obliquity, so
    # the span is invariant under that and under nothing else.
    axis = problem.thumb_axis
    base = ts.reach_span_mm(problem.thumb, problem.limits, axis)
    for deg in (73.0, -41.0, 128.0):
        moved = ts.reoriented(problem.thumb, axis, deg)
        span = ts.reach_span_mm(moved, problem.limits, axis)
        assert span[0] == pytest.approx(base[0], abs=1e-6)
        assert span[1] == pytest.approx(base[1], abs=1e-6)

    # THE NEGATIVE CONTROL, and it took a measurement to get right.
    # On this rig the elected axis is PALM_N and the chain's first
    # segment is perpendicular to it, so obliquity is 0. Measured:
    # rotating about PALM_F leaves obliquity at 0 and the span unmoved
    # -- PALM_F is not a discriminating control here, and the first
    # version of this control used it and passed for the wrong reason.
    # PALM_S takes obliquity to 37 deg and the floor from 29.3638 to
    # 37.8372, which is what a span that genuinely depends on the axis
    # must do.
    assert axis == pytest.approx(ts.PALM_N, abs=1e-9)
    tilted = ts.reoriented(problem.thumb, ts.PALM_S, 37.0)
    tilted_span = ts.reach_span_mm(tilted, problem.limits, axis)
    assert base[0] == pytest.approx(29.3638, abs=1e-3), base[0]
    assert tilted_span[0] == pytest.approx(37.8372, abs=1e-3), tilted_span[0]
    assert tilted_span[0] != pytest.approx(base[0], abs=1e-6), (
        "a reorientation that changes the chain's obliquity to a FIXED "
        "axis left the span unchanged; reach_span_mm may be inventing "
        "its axis again")


def test_solve_all_regimes_orders_the_answer_cheapest_first(problem):
    report = ts.solve_all_regimes(problem, gate_constrained=True)
    assert list(report["regimes"]) == list(ts.REGIMES)
    assert report["current_gap_mm"] == pytest.approx(MODEL_PINCH_GAP_MM,
                                                     abs=1e-3)
    first = report["smallest_sufficient_regime"]
    assert first is not None

    # RE-BASELINED 2026-09-04. This asserted that everything cheaper had
    # `meets_limit is False`, which held only while `gate_constrained`
    # was inert. Now that the opposition penalty covers `curl_and_axis`,
    # SUFFICIENT and MEETS-THE-LIMIT have come apart: a regime can close
    # the gap and still be insufficient because it bought the closure by
    # breaking O1/O3. That distinction is the point of the flag.
    for regime in ts.REGIMES[:ts.REGIMES.index(first)]:
        row = report["regimes"][regime]
        assert (row["meets_limit"] is False
                or not row["gates_respected"]), (
            f"{regime} is cheaper than {first}, meets the limit AND "
            "respects the gates -- so it should have been chosen")

    # The chosen regime must itself respect them.
    assert report["regimes"][first]["gates_respected"] is True


def test_unknown_regime_is_a_hard_error(problem):
    with pytest.raises(KeyError):
        ts.solve_pinch(problem, "make_it_pass")


def test_the_plane_verdict_does_not_depend_on_the_joint_limit_assumption(
        problem):
    """The one assumption in this module is the flexion envelope. This
    test says the headline conclusion survives ANY choice of it.

    ``JointLimits`` is not measured off the rig — the rig carries no
    rotation limits, so there is nothing there to measure — and a
    conclusion resting on an unmeasured number is a conclusion waiting
    to be argued away. It does not rest on one. The curl-plane floor is
    a function of the ROOT and the AXIS alone; no angle appears in it.
    So even with a thumb allowed to hinge three full turns at every
    joint, the shipped rig still cannot pass O5, and the residual moves
    by less than a millimetre.
    """
    import dataclasses
    absurd = ts.JointLimits(
        bands=((-1080.0, 1080.0),) * 3,
        why="deliberately absurd; the plane floor must not care")
    unlimited = dataclasses.replace(problem, limits=absurd)
    for regime in ("curl_only", "elect_axis"):
        sol = ts.solve_pinch(unlimited, regime)
        assert sol.meets_limit is False, (
            f"{regime} passed with unbounded joints, which would mean the "
            f"5 mm verdict rested on the joint-limit assumption")
        assert sol.solved_gap_mm >= sol.plane_bound_mm - 1e-6
        assert sol.solved_gap_mm == pytest.approx(14.026, abs=0.5)


# ---------------------------------------------------------------------
# The contract's two targets are not independent
# ---------------------------------------------------------------------

def _contract_targets() -> dict:
    return json.loads(
        (REPO_ROOT / "contracts" / "hands" / "lord-zyvrax.json")
        .read_text(encoding="utf-8"))["anatomy_targets"]


def test_the_solved_offset_lands_on_the_gate_edge_not_the_authoring_target(
        problem):
    """Say which of the contract's two numbers the solver reproduced.

    It reproduces the GATE limit (base_f_fraction <= -0.25, i.e. a root
    37.862 mm proximal of where this thumb's sits) to within 0.08 mm,
    because that is the constraint the penalty pushes against. It does
    NOT reproduce the AUTHORING target of -0.336, which is a further
    8.97 mm proximal and which the solver has no reason to seek. Those
    are different claims and conflating them would be exactly the kind
    of flattering coincidence this project keeps paying for.
    """
    targets = _contract_targets()
    palm = problem.palm_length_mm
    gate_edge_offset = ts.GATE_O3_MAX_FRACTION * palm - problem.thumb.root[0]
    authoring_offset = (targets["base_f_fraction"] * palm
                        - problem.thumb.root[0])
    assert gate_edge_offset == pytest.approx(-37.862, abs=1e-2)
    assert authoring_offset == pytest.approx(-46.828, abs=1e-2)

    sol = ts.solve_pinch(problem, "reorient_and_move", gate_constrained=True)
    assert sol.root_offset_mm[0] == pytest.approx(gate_edge_offset, abs=0.2)
    assert abs(sol.root_offset_mm[0] - authoring_offset) > 5.0


def test_moving_the_thumb_root_alone_makes_the_pinch_UNREACHABLE(problem):
    """The result the repair lane most needs, and the least obvious one.

    ``base_f_fraction`` is a REST fact and ``thumb_pinch_gap_mm`` is a
    POSED one, and they pull in opposite directions: every millimetre
    the root moves proximal to satisfy O3 is a millimetre further the
    tip has to travel to satisfy O5. Move this thumb's root to the
    contract's own -0.336 without touching its bones and the pinch
    target ends up 57.481 mm away from a chain that reaches 49.340 mm.
    The gap becomes 8.141 mm — still FAILING, and now failing for a
    reason the current geometry cannot fix at all, because the binding
    constraint has become bone length.

    So a correction stage that lands O3 and leaves the lengths alone has
    not made partial progress toward O5. It has made O5 unreachable.
    """
    targets = _contract_targets()
    offset = targets["base_f_fraction"] * problem.palm_length_mm \
        - problem.thumb.root[0]
    moved = ts.reoriented(problem.thumb, ts.PALM_F, 0.0, (offset, 0.0, 0.0))
    import dataclasses
    repositioned = dataclasses.replace(problem, thumb=moved)
    sol = ts.solve_pinch(repositioned, "reorient_root", gate_constrained=True)

    assert sol.opposition_facts["thumb_base_proximal_fraction"] == (
        pytest.approx(targets["base_f_fraction"], abs=1e-6))
    assert sol.meets_limit is False
    assert sol.solved_gap_mm == pytest.approx(8.141, abs=5e-2)
    assert "bone_length" in sol.analytic_floors
    assert "too SHORT" in sol.binding_constraint


def test_the_contracts_two_targets_only_work_together(problem):
    """Applied as a pair, the contract's own numbers close the pinch.

    ``anatomy_targets`` names 36.0 / 19.3 / 14.7 mm of thumb — 70.0 mm
    against today's 49.340 — beside the -0.336 placement. At that root
    with those lengths the pinch closes to 0.000 mm with O1, O3 and O4
    all satisfied. The contract is self-consistent; it is PARTIAL
    application that is not.

    UNVERIFIED IN BLENDER. This says a rig with those numbers would
    reach; it says nothing about what the skinned mesh does when it
    gets there.
    """
    targets = _contract_targets()
    lengths = (targets["ThumbProximal_mm"], targets["ThumbIntermediate_mm"],
               targets["ThumbDistal_mm"])
    assert sum(lengths) == pytest.approx(70.0, abs=1e-6)
    assert problem.thumb.total_length_mm == pytest.approx(49.340, abs=1e-3)

    offset = targets["base_f_fraction"] * problem.palm_length_mm \
        - problem.thumb.root[0]
    rebuilt = ts.reoriented(ts.with_lengths(problem.thumb, lengths),
                            ts.PALM_F, 0.0, (offset, 0.0, 0.0))
    import dataclasses
    fixed = dataclasses.replace(problem, thumb=rebuilt)
    sol = ts.solve_pinch(fixed, "reorient_root", gate_constrained=True)

    assert sol.solved_gap_mm <= ts.PINCH_GAP_LIMIT_MM
    facts = sol.opposition_facts
    assert facts["thumb_opposition_deg"] >= ts.GATE_O1_MIN_DEG
    assert facts["thumb_base_proximal_fraction"] <= ts.GATE_O3_MAX_FRACTION
    assert facts["thumb_flexion_plane_deg"] >= ts.GATE_O4_MIN_DEG
    assert sol.analytic_floors == {}


def test_with_lengths_keeps_directions_and_checks_its_arity(problem):
    scaled = ts.with_lengths(problem.thumb, (36.0, 19.3, 14.7))
    assert scaled.root == problem.thumb.root
    assert scaled.total_length_mm == pytest.approx(70.0, abs=1e-9)
    for before, after in zip(problem.thumb.segments, scaled.segments):
        assert ts._unit(before) == pytest.approx(ts._unit(after), abs=1e-12)
    with pytest.raises(ValueError):
        ts.with_lengths(problem.thumb, (10.0, 20.0))


# ---------------------------------------------------------------------
# Which side of the palm is +S? A measured question with a costly answer
# ---------------------------------------------------------------------

#: `c15_hand_opposition.plan_thumb_bones`, transcribed. Not imported,
#: because that module needs Blender and this file must not.
C15_APPROACH_DEG = 25.0
C15_THUMB_BASE_S_MM = 15.0


def _c15_placement(problem: ts.PinchProblem, targets: dict,
                   s_sign: float) -> tuple[ts.RestChain, ts.Vec]:
    """c15's thumb plan, evaluated in the palm frame, as (chain, axis).

    Transcribed from ``plan_thumb_bones``: direction is `theta` out of
    the finger plane toward +N and `approach` in-plane from F toward S;
    the root is `base_f_fraction` of a palm along F and a fixed offset
    along S; the bend axis is cross(direction, in_plane).
    """
    theta = math.radians(targets["opposition_authoring_deg"])
    approach = math.radians(C15_APPROACH_DEG)
    in_plane = ts._unit((math.cos(approach), s_sign * math.sin(approach), 0.0))
    direction = ts._unit((in_plane[0] * math.cos(theta),
                          in_plane[1] * math.cos(theta),
                          math.sin(theta)))
    root = (targets["base_f_fraction"] * problem.palm_length_mm,
            s_sign * C15_THUMB_BASE_S_MM, 0.0)
    lengths = (targets["ThumbProximal_mm"], targets["ThumbIntermediate_mm"],
               targets["ThumbDistal_mm"])
    chain = ts.RestChain("Thumb", root,
                         tuple(ts._scale(direction, L) for L in lengths),
                         problem.thumb.joints)
    return chain, ts._unit(ts._cross(direction, in_plane))


def test_in_this_rigs_palm_frame_plus_S_points_at_the_LITTLE_finger(
        problem, geometry):
    """A measurement, and it contradicts a comment the repair depends on.

    ``palm_frame`` builds S from (Index - Little) and then flips BOTH N
    and S together if the wrist came out on -N. On this rig that flip
    happened, so in the frame every hand fact is expressed in, the Index
    knuckle sits at S = -32.188 and the Little at S = +31.813. +S points
    ULNAR here, not radial.

    ``c15_hand_opposition.plan_thumb_bones`` documents its approach
    angle as "in-plane from F toward the radial (+S) side so the MCP
    lands just proximal of the knuckle row", and offsets the thumb root
    by +S as well. Both statements cannot be true of this rig at once.
    This test pins the measured half so the disagreement stays visible.
    """
    rest = geometry["sides"]["Left"]["rest_chain_palm_mm"]
    index_s = rest["Index"][0]["head_palm"]["S"]
    little_s = rest["Little"][0]["head_palm"]["S"]
    assert index_s == pytest.approx(-32.188, abs=1e-3)
    assert little_s == pytest.approx(+31.813, abs=1e-3)
    assert index_s < 0.0 < little_s

    # And the master's own thumb agrees with the Index, not with c15.
    assert problem.thumb.root[1] == pytest.approx(-54.024, abs=1e-3)
    assert problem.thumb.root[1] < index_s


def test_the_S_sign_of_the_thumb_root_is_worth_a_pass_or_a_fail(problem):
    """What that sign costs, under otherwise identical assumptions.

    c15's formula as written puts the thumb root at S = +15.0 mm — the
    far side of the palm from the Index, and 69 mm from where this
    thumb actually sits. Mirror only that sign, changing nothing else,
    and the best gap an ELECTED axis and a retuned curl can reach moves
    from 10.17 mm (FAILS the 5 mm limit) to 3.63 mm (meets it).

    UNVERIFIED, and the scope matters. This evaluates c15's PLAN
    FORMULA in the palm frame; it has not run c15, has not opened a
    .blend, and does NOT reproduce the 49.070 mm that the correction
    chain measures — the finger geometry here is the master's, not the
    corrected build's. What it establishes is a DIFFERENCE between two
    placements under one set of assumptions, which is a lead for a lane
    holding the Blender lease, not a verdict on c15.
    """
    import dataclasses
    targets = _contract_targets()
    results = {}
    for label, s_sign in (("as_written", +1.0), ("mirrored", -1.0)):
        chain, axis = _c15_placement(problem, targets, s_sign)
        placed = dataclasses.replace(problem, thumb=chain, thumb_axis=axis)
        results[label] = ts.solve_pinch(placed, "elect_axis")
        assert chain.root[1] == pytest.approx(s_sign * 15.0, abs=1e-9)

    assert results["as_written"].solved_gap_mm == pytest.approx(10.166,
                                                                abs=5e-2)
    assert results["as_written"].meets_limit is False
    assert results["mirrored"].solved_gap_mm == pytest.approx(3.625, abs=5e-2)
    assert results["mirrored"].meets_limit is True


def test_c15s_placement_satisfies_O1_and_O3_while_failing_O5(problem):
    """Why a stage can look correct and leave the pinch broken.

    c15's plan hits O1 = 50.00 deg (gate 30) and O3 = -0.336 (gate
    -0.25) exactly, because those are the numbers it is built from. Its
    O4 comes out at 25.00 deg against a 45 deg gate, and its pinch
    fails whichever way the S sign goes at the shipped curl table. Three
    rest facts agreeing with their targets is not evidence about a
    posed one — which is the whole reason O5 exists as a separate gate
    and the whole reason this module is not a rest-pose instrument.
    """
    import dataclasses
    targets = _contract_targets()
    chain, axis = _c15_placement(problem, targets, +1.0)
    placed = dataclasses.replace(problem, thumb=chain, thumb_axis=axis)
    facts = ts.opposition_facts(chain, axis, problem.finger_axis,
                                problem.palm_length_mm)
    assert facts["thumb_opposition_deg"] == pytest.approx(50.0, abs=1e-6)
    assert facts["thumb_base_proximal_fraction"] == pytest.approx(
        targets["base_f_fraction"], abs=1e-9)
    assert facts["thumb_opposition_deg"] >= ts.GATE_O1_MIN_DEG
    assert facts["thumb_base_proximal_fraction"] <= ts.GATE_O3_MAX_FRACTION
    assert facts["thumb_flexion_plane_deg"] < ts.GATE_O4_MIN_DEG
    assert placed.current_gap_mm() > ts.PINCH_GAP_LIMIT_MM
