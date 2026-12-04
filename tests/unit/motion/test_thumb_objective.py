"""The thumb solver's objective, its acceptance, and its known-bad controls.

`z12-thumb-solver` waits on the hand. Its CONTRACT does not, and this
file is that contract in executable form: ruling 5's six steps as a
dependency graph a solver cannot silently walk out of order, one
acceptance per step driven through the real instrument, the pinch
measurement pinned to two named surfaces, and every known-bad control
DRIVEN TO FAILURE rather than asserted.

WHY THE ORDER IS THE SPECIFICATION. Gary's ruling 5 does not list six
tasks, it lists six STAGES, and each one's output is the next one's
input:

    thumb base -> opposition plane -> thumb length -> MCP/IP placement
      -> trajectory -> pinch

Jumping to trajectory and back-filling is how the current thumb came to
sit off its own axis. `plan_violations()` below is the enforcement: a
proposed order is walked, and any step whose `reads` are not yet
produced is a violation. Ruling 5's order has none. Trajectory-first has
one, and it names `opposition_axis`.

That ordering is not merely a policy. It is MEASURED, twice:

  * `thumbsolve` reaches the 5 mm pinch from `curl_and_axis` upward and
    NEVER from `curl_only` or `elect_axis`. The two regimes that change
    only the trajectory floor out at 15.0475 mm against a 14.026 mm
    curl-plane bound -- 3x the limit -- while the first regime that
    revisits the BEND AXIS lands at 1.6421 mm. Step 5 cannot compensate
    for step 2, and the solver says so in its own binding constraint.

  * The thumb's tightest reachable fold is a property of the BONE
    LENGTHS and the flexion envelope alone -- invariant under the axis
    and under re-orienting the whole digit -- so step 3 is answerable
    only once step 1 has placed the root. At the master's root the
    49.34 mm thumb folds to 1.6397 mm past its target; at 111.9997 mm it
    misses by 38.9304 mm.

WHAT THIS FILE DOES NOT DO. It authors no geometry, solves no
trajectory, picks no pinch value and moves no threshold. Every limit it
names is read out of `hand.DEFAULT_OPPOSITION_THRESHOLDS` or Gary's
ruling, and `test_no_threshold_is_touched` asserts that over the live
table.

THE DOCUMENT AND THIS FILE ARE ONE ARTEFACT. `builds/` is gitignored and
invisible to a lane worktree, so `docs/r14/ZYVRAX-THUMB-PREP.md` is the
durable copy; the tests below read the step ids, the control ids and the
pinch surfaces back out of it, so the two cannot drift into disagreeing.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from factory.motion import contracts as contracts_mod
from factory.motion import deformharness as dh
from factory.motion import digit_axis as da
from factory.motion import hand as hand_mod
from factory.motion import poseproof
from factory.motion import thumbsolve as ts
from factory.motion.rigweights import Unmeasurable

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT = REPO_ROOT / "docs" / "r14" / "ZYVRAX-THUMB-PREP.md"
REST_FIXTURE = (REPO_ROOT / "tests" / "fixtures" / "motion"
                / "lord-zyvrax-hand-rest.json")
PINCH_FIXTURE = (REPO_ROOT / "tests" / "fixtures" / "motion"
                 / "zyvrax-thumb-pinch-geometry.json")

SIDES = ("Left", "Right")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: Gary's ruling, unscaleable. Read from the contract rather than typed,
#: and asserted equal to the ruling's figure by `test_the_pinch_limit_*`.
PINCH_LIMIT_MM = 5.0

#: Numerical only, against a fixture that rounds bone positions. Nothing
#: here is a gate, a band or an allowance.
MM_TOL = 5.0e-3
DEG_TOL = 1.0e-3


# =====================================================================
# 1. THE SPECIFICATION AS DATA -- ruling 5's six steps
# =====================================================================

@dataclass(frozen=True)
class Step:
    """One stage of ruling 5, with what it reads and what falsifies it.

    `reads` and `produces` are the whole ordering enforcement. They are
    named quantities, not prose: a solver that claims to have done step
    5 while `opposition_axis` was never produced has an unsatisfied
    read, and `plan_violations` says so by name.
    """

    order: int
    id: str
    name: str
    reads: tuple[str, ...]
    produces: tuple[str, ...]
    instrument: str
    acceptance: str
    falsified_by: tuple[str, ...]


#: What ruling 5 requires to EXIST, FINAL, before step 1 may start:
#: "palm, Index, Middle, Little, hand spread". These are the outputs of
#: `contracts/thumb/lord-zyvrax-thumb.json` stages 0-3, and ruling 5's
#: six steps are the inner sequence of that contract's stage 4.
PRECONDITIONS = (
    "palm_frame",
    "knuckle_row",
    "palm_length_mm",
    "finger_bend_axes",
    "worst_finger_out_of_plane_deg",
    "index_tip_target",
    "index_curl_table",
)

STEPS = (
    Step(
        order=1,
        id="thumb_base",
        name="thumb base",
        reads=("palm_frame", "knuckle_row", "palm_length_mm"),
        produces=("thumb_base_position",),
        instrument="factory.motion.hand.measure_opposition -> "
                   "thumb_base_proximal_fraction",
        acceptance=(
            "O3 thumb_base_proximal_fraction <= -0.25, a fraction of "
            "palm length along F. Negative is PROXIMAL of the knuckle "
            "row. Measured on the 0.9.0 repaired master: +0.113138 -- "
            "the base sits DISTAL of the row, which is the paw "
            "signature, and it FAILS."
        ),
        falsified_by=(
            "thumb_base_proximal_fraction > -0.25.",
            "palm_length_mm changing after this step: it is the "
            "DENOMINATOR of O3, so a palm re-authored later silently "
            "moves a fraction that was already accepted.",
            "The base placed to satisfy O3 alone. O3 is a fraction of "
            "palm length and says nothing about the DISTANCE from the "
            "root to the pinch target, which step 3 depends on.",
        ),
    ),
    Step(
        order=2,
        id="opposition_plane",
        name="opposition plane",
        reads=("thumb_base_position", "index_tip_target"),
        produces=("opposition_axis",),
        instrument="factory.motion.digit_axis.elect_closing_axis("
                   "target='{side}IndexDistal.tail', normal=None), "
                   "resolved by factory.motion.poseproof.resolve_axis",
        acceptance=(
            "The anatomy contract declares hands.digits[].opposition_"
            "axis AND a vector is elected from it whose basis is "
            "'tip-to-target'. Then O1 thumb_opposition_deg >= 30, O2 "
            "thumb_opposition_margin_ratio >= 4.0, O4 thumb_flexion_"
            "plane_deg >= 45. Measured on the master: O1 0.000084 FAIL, "
            "O2 0.000019 FAIL, O4 53.1028 PASS."
        ),
        falsified_by=(
            "ClosingAxis.basis is 'palm-plane-flexion' or "
            "'chain-bend-plane': the aim objective did not apply, so "
            "the axis was produced under the FINGERS' objective.",
            "A literal vector typed into the contract. A rotation axis "
            "is a pseudo-vector: reflect_X(axis_Right) == -axis_Left, "
            "so a componentwise mirror drives one thumb across the palm "
            "and the other away from it.",
            "O4 alone read as progress. O4 is a lower bound only, and "
            "a near-orthogonal thumb passes O1-O4 while sweeping AWAY "
            "from the fingers -- the NEAR_ORTHOGONAL_NON_CONVERGING "
            "control in tests/unit/motion/test_thumb_contract.py.",
        ),
    ),
    Step(
        order=3,
        id="thumb_length",
        name="thumb length",
        reads=("thumb_base_position", "opposition_axis"),
        produces=("thumb_segment_lengths", "thumb_total_length_mm"),
        instrument="factory.motion.thumbsolve.reach_span_mm(chain, "
                   "DEFAULT_THUMB_LIMITS)",
        acceptance=(
            "The chain's TIGHTEST reachable fold must come within the "
            "pinch limit of the target: min(reach_span_mm) - "
            "target_distance_mm <= 5.0. The span is a property of the "
            "BONE LENGTHS and the flexion envelope ALONE -- invariant "
            "under the elected axis and under re-orienting the digit -- "
            "so only step 1 (the root) and this step can move it. "
            "Measured at the master's root: 49.3400 mm exceeds by "
            "1.6397 mm (reachable); 111.9997 mm exceeds by 38.9304 mm "
            "(NOT reachable)."
        ),
        falsified_by=(
            "Sizing the thumb to 111.9999 mm. That is the WITHDRAWN "
            "c15_solved lineage (generation 9fae9b36c7b0, promoted and "
            "rolled back 2026-09-02), and at the master's root it "
            "misses the required pinch by 38.9304 mm.",
            "Sizing the thumb to the contract's 49.34 mm as a TARGET. "
            "That figure is an accurate measurement of the shipped "
            "master, which is the rig ruling 5 replaces.",
            "Lengthening the thumb to 'reach further'. The solver's own "
            "binding constraint says the opposite in as many words: "
            "'The thumb is too LONG for this target ... the remedy is "
            "more distal flexion or a root placed further away, NOT a "
            "longer bone.'",
        ),
    ),
    Step(
        order=4,
        id="mcp_ip_placement",
        name="MCP/IP placement",
        reads=("thumb_segment_lengths", "opposition_axis"),
        produces=("thumb_joint_positions",),
        instrument="factory.motion.thumbsolve.RestChain + "
                   "JointLimits.violation_deg",
        acceptance=(
            "Every joint lies inside DEFAULT_THUMB_LIMITS -- CMC "
            "(0,60), MCP (0,60), IP (0,80) -- and the target distance "
            "lies inside reach_span_mm. The bands are HUMAN-TYPICAL and "
            "are NOT measured on this rig; widening them can only "
            "improve a reported gap, so every residual is an UPPER "
            "bound on what a real thumb could do."
        ),
        falsified_by=(
            "A placement that buys the pinch by folding a joint past "
            "its band. violation_deg > 0 is a refusal, not a warning.",
            "Widening a band to make a placement fit. That is tuning "
            "the instrument.",
            "A placement measured before step 3 fixed the lengths: "
            "reach_span_mm is a function of those lengths.",
        ),
    ),
    Step(
        order=5,
        id="trajectory",
        name="trajectory",
        reads=("thumb_joint_positions", "opposition_axis"),
        produces=("thumb_curl_table",),
        instrument="factory.motion.thumbsolve.solve_pinch / "
                   "curl_plane_residual_mm",
        acceptance=(
            "The elected curl table lies inside the flexion envelope "
            "AND curl_plane_residual_mm <= 5.0. NO REFERENCE AUTHORITY "
            "EXISTS for thumb_trajectory -- ruling 6 names it a "
            "declared gap -- so the trajectory is solved from ANATOMY "
            "AND FUNCTION and this deliverable says so rather than "
            "implying a reference blessed it. Measured on the master: "
            "the residual is 14.026 mm, 2.8x the limit, and it is "
            "STEP 2's failure surfacing here."
        ),
        falsified_by=(
            "Retuning the curl table while curl_plane_residual_mm "
            "exceeds the limit. That is the back-fill ruling 5 forbids: "
            "every posed tip lies in one plane through the root, and no "
            "curl table can cross it.",
            "Claiming a reference blessed the trajectory. There is no "
            "such reference in the tree.",
            "Reporting a regime of 'curl_only' or 'elect_axis' as "
            "sufficient. Measured, both floor out at 15.0475 mm.",
        ),
    ),
    Step(
        order=6,
        id="pinch",
        name="pinch",
        reads=("thumb_curl_table", "index_curl_table"),
        produces=("thumb_pinch_gap_mm",),
        instrument="TO BE BUILT -- no pad-surface instrument exists in "
                   "the tree. Today's fact is a BONE TAIL distance: "
                   "blender_scripts/authoring/lb_correct/"
                   "c17_pinch_sweep.py:tip_world",
        acceptance=(
            "<= 5.0 mm between the THUMB PAD SURFACE and the INDEX PAD "
            "SURFACE at the driven pinch pose, with "
            "distal_cross_digit_self_intersections == 0 in that same "
            "pose. NO WAIVER. See section 5 of the report for the full "
            "surface definition; the limit is Gary's ruling and this "
            "lane may not scale it."
        ),
        falsified_by=(
            "Measuring bone tails and calling it a pinch. Generation "
            "9fae9b36c7b0 scored thumb_pinch_gap_mm 1.2773 PASS and was "
            "rolled back 62 minutes later as visibly deformed, because "
            "no vertex was consulted by any of those numbers.",
            "A pass with any distal cross-digit intersection. Pads that "
            "pass THROUGH each other measure a small gap.",
            "A gap measured in a pose other than the driven pinch. O5 "
            "is a POSED fact; O1-O4 are REST facts and they are not "
            "interchangeable.",
        ),
    ),
)

STEP_IDS = tuple(s.id for s in STEPS)
STEPS_BY_ID = {s.id: s for s in STEPS}

#: Ruling 5, verbatim from docs/r14/ZYVRAX-RULINGS-BUILD-MODE.md.
RULING_5_ORDER = ("thumb base", "opposition plane", "thumb length",
                  "MCP/IP placement", "trajectory", "pinch")


#: What a finished thumb must have produced. Ordering alone cannot say
#: this: an EMPTY plan walks in perfect order and delivers nothing.
REQUIRED_OUTPUT = "thumb_pinch_gap_mm"


def plan_violations(proposed_order):
    """Every step whose `reads` are unproduced when it is reached.

    THIS IS THE ORDERING ENFORCEMENT. It is deliberately not a
    comparison against a hard-coded list: a solver could satisfy a list
    while producing nothing, and a list cannot say WHICH quantity is
    missing. Walking the plan and carrying the produced set names the
    missing input, which is the sentence a solver has to answer.
    """
    available = set(PRECONDITIONS)
    violations = []
    for step_id in proposed_order:
        step = STEPS_BY_ID[step_id]
        missing = [name for name in step.reads if name not in available]
        if missing:
            violations.append({"step": step_id, "missing": sorted(missing)})
        available.update(step.produces)
    return violations


def plan_refusals(proposed_order):
    """Ordering AND completeness, because ordering alone is vacuous.

    An empty plan has no unsatisfied read -- it reaches no step -- so a
    checker that only walked dependencies would accept a solver that did
    nothing at all. That is the vacuous pass in its purest form, and
    this repository has paid for it before. Completeness is therefore
    checked separately and reported beside the ordering.
    """
    refusals = [dict(v, kind="UNSATISFIED_READ")
                for v in plan_violations(proposed_order)]
    produced = set(PRECONDITIONS)
    for step_id in proposed_order:
        produced.update(STEPS_BY_ID[step_id].produces)
    if REQUIRED_OUTPUT not in produced:
        refusals.append({"kind": "INCOMPLETE", "step": None,
                         "missing": [REQUIRED_OUTPUT]})
    return refusals


# =====================================================================
# 2. Rest geometry, from the committed fixtures
# =====================================================================

@pytest.fixture(scope="module")
def rest_states():
    return json.loads(REST_FIXTURE.read_text(encoding="utf-8"))["states"]


@pytest.fixture(scope="module")
def anatomy():
    return contracts_mod.load_anatomy(str(REPO_ROOT), "lord-zyvrax")


@pytest.fixture(scope="module")
def declaration(anatomy):
    for digit in anatomy.data["hands"]["digits"]:
        if digit["name"] == "Thumb":
            block = digit.get("opposition_axis")
            assert block is not None, (
                "the anatomy contract carries no opposition_axis; "
                "z11-opposition-axis landed it and this lane builds on it")
            return block
    raise AssertionError("no Thumb digit in the anatomy contract")


@pytest.fixture(scope="module")
def pinch_problem():
    doc = json.loads(PINCH_FIXTURE.read_text(encoding="utf-8"))
    return ts.problem_from_geometry(doc, "Left")


def _bones(state, side):
    """Side-stripped bones in the shape `hand.palm_frame` wants."""
    return {
        name[len(side):]: {
            "head": tuple(bone["head_local"]),
            "tail": tuple(bone["tail_local"]),
            "direction": tuple(bone["direction"]),
        }
        for name, bone in state["bones"].items() if name.startswith(side)
    }


def _digit_chain(bones, side, name):
    chain = []
    for joint in JOINTS:
        bone = bones[name + joint]
        direction = da.unit(da.sub(bone["tail"], bone["head"]))
        chain.append(da.BoneRest(name=side + name + joint,
                                 head=bone["head"], tail=bone["tail"],
                                 frame=da.roll_reference_frame(direction)))
    return da.DigitRest(name=name, bones=tuple(chain))


def _elected(state, side, declaration):
    """The thumb axis, elected from the contract's declared target.

    Nothing is asserted as a constant here: the target TEMPLATE is read
    out of the live contract and resolved against the fixture's bones,
    so a contract that renamed its target would break this rather than
    be silently ignored.
    """
    bones = _bones(state, side)
    point = declaration["target"]["point"]
    assert point.startswith("{side}") and point.endswith(".tail"), point
    target = bones[point[len("{side}"):-len(".tail")]]["tail"]
    return bones, da.elect_closing_axis(_digit_chain(bones, side, "Thumb"),
                                        target, normal=None), target


def _with_bend_axes(bones, side, declaration):
    """Bones carrying elected bend axes, so O4 is measurable.

    O4 needs a bend axis on every Proximal. The FINGERS get the
    palm-plane-flexion objective and the THUMB gets the aim objective,
    which is the whole distinction the declaration exists to make.
    """
    frame = hand_mod.palm_frame(bones)
    point = declaration["target"]["point"]
    target = bones[point[len("{side}"):-len(".tail")]]["tail"]
    bones["ThumbProximal"]["bend_axis"] = da.elect_closing_axis(
        _digit_chain(bones, side, "Thumb"), target, normal=None).axis
    for finger in ("Index", "Middle", "Little"):
        bones[finger + "Proximal"]["bend_axis"] = da.elect_closing_axis(
            _digit_chain(bones, side, finger),
            tuple(frame["knuckle_centroid"]),
            normal=tuple(frame["N"])).axis
    return bones, frame


# =====================================================================
# 3. THE ORDER IS THE SPECIFICATION
# =====================================================================

def test_the_six_steps_are_ruling_fives_steps_in_ruling_fives_order():
    assert tuple(s.order for s in STEPS) == (1, 2, 3, 4, 5, 6)
    assert tuple(s.name for s in STEPS) == RULING_5_ORDER


def test_rulings_order_has_no_unsatisfied_read():
    """The whole point: ruling 5's order is EXECUTABLE, not merely
    stated. Every step's inputs exist by the time it is reached."""
    assert plan_violations(STEP_IDS) == []


def test_every_step_reads_only_what_something_earlier_produced():
    produced = set(PRECONDITIONS)
    for step in STEPS:
        assert set(step.reads) <= produced, (
            f"{step.id} reads {sorted(set(step.reads) - produced)} which "
            f"nothing before it produces")
        produced.update(step.produces)


def test_every_step_produces_something_a_later_step_or_a_gate_needs():
    """A step that produces nothing anybody reads is not a stage."""
    consumed = set()
    for step in STEPS:
        consumed.update(step.reads)
    terminal = set(STEPS[-1].produces)
    for step in STEPS:
        assert set(step.produces) & (consumed | terminal), (
            f"{step.id} produces {step.produces}, which nothing reads")


# --- CONTROL: TRAJECTORY_BEFORE_PLANE, driven to failure -------------

def test_control_trajectory_before_the_plane_is_refused_by_name():
    """THE CONTROL FOR THE ORDERING. Jumping to trajectory and
    back-filling is how the current thumb came to sit off its own axis,
    and the refusal must name the missing quantity rather than merely
    saying 'wrong order'."""
    reordered = ("thumb_base", "trajectory", "opposition_plane",
                 "thumb_length", "mcp_ip_placement", "pinch")
    violations = plan_violations(reordered)
    assert violations, "a trajectory-first plan must be refused"
    assert violations[0]["step"] == "trajectory"
    assert "opposition_axis" in violations[0]["missing"]
    assert "thumb_joint_positions" in violations[0]["missing"]


def test_every_step_after_the_plane_depends_on_the_axis():
    """WHY THE AXIS CANNOT BE BACK-FILLED, structurally.

    Found by mutating the graph: no ordering exists in which any later
    step runs before step 2, because `opposition_axis` is a transitive
    input to every one of steps 3, 4, 5 and 6. The axis is not one item
    on a checklist -- it is the input the rest of the sequence is
    written in terms of.
    """
    reachable = {"opposition_axis"}
    depends = []
    for step in STEPS:
        if step.id == "opposition_plane":
            continue
        if set(step.reads) & reachable:
            depends.append(step.id)
            reachable.update(step.produces)
    assert depends == ["thumb_length", "mcp_ip_placement", "trajectory",
                       "pinch"]


def test_control_pinch_first_is_refused():
    violations = plan_violations(("pinch",) + STEP_IDS[:-1])
    assert violations and violations[0]["step"] == "pinch"
    assert violations[0]["missing"] == ["thumb_curl_table"]


def test_control_skipping_the_base_is_refused():
    violations = plan_violations(
        tuple(s for s in STEP_IDS if s != "thumb_base"))
    assert violations and violations[0]["step"] == "opposition_plane"
    assert violations[0]["missing"] == ["thumb_base_position"]


def test_control_a_plan_that_does_nothing_passes_the_ordering_check():
    """THE VACUOUS CASE, shown rather than assumed away. An empty plan
    walks in perfect order because it reaches no step, so the ordering
    check ALONE would accept a solver that did nothing at all."""
    assert plan_violations(()) == []


def test_but_completeness_refuses_it_by_name():
    """Which is why `plan_refusals` checks both."""
    refusals = plan_refusals(())
    assert refusals == [{"kind": "INCOMPLETE", "step": None,
                         "missing": ["thumb_pinch_gap_mm"]}]


def test_a_plan_that_stops_before_the_pinch_is_incomplete():
    """Stopping after step 5 is the realistic version of the same
    failure: everything ran, in order, and the ruling's one required
    number was never produced."""
    refusals = plan_refusals(STEP_IDS[:-1])
    assert [r["kind"] for r in refusals] == ["INCOMPLETE"]
    assert refusals[0]["missing"] == ["thumb_pinch_gap_mm"]


def test_rulings_order_is_both_ordered_and_complete():
    assert plan_refusals(STEP_IDS) == []


# =====================================================================
# 4. THE ORDER IS ALSO MEASURED -- step 5 cannot repair step 2
# =====================================================================

def test_trajectory_only_regimes_provably_cannot_reach_the_pinch(
        pinch_problem):
    """MEASURED, not argued. `curl_only` and `elect_axis` change only
    the trajectory and the six-way axis election; neither touches the
    bend axis, which is step 2. Both floor out well above the limit,
    and the first regime that DOES revisit the axis clears it."""
    report = ts.solve_all_regimes(pinch_problem, gate_constrained=True)
    trajectory_only = ("curl_only", "elect_axis")
    for name in trajectory_only:
        row = report["regimes"][name]
        assert row["meets_limit"] is False
        assert row["solved_gap_mm"] > PINCH_LIMIT_MM
        assert "curl_plane" in row["binding_constraint"]
    axis_revisited = report["regimes"]["curl_and_axis"]
    assert axis_revisited["meets_limit"] is True
    assert axis_revisited["solved_gap_mm"] <= PINCH_LIMIT_MM

    # RE-BASELINED 2026-09-04. This asserted `curl_and_axis`, and under
    # gate_constrained=True it is now `reorient_and_move` -- because the
    # opposition penalty finally covers `curl_and_axis`, which on this
    # rig reaches the gap by BREAKING O1 and O3. The old answer was not
    # a smaller repair; it was the same repair with the gate switched
    # off, and the flag was measured bit-identical on and off before
    # z16-solver-axis-truth made it refuse.
    assert report["smallest_sufficient_regime"] == "reorient_and_move"

    # And the reason is the gate, not the geometry: without the
    # constraint the cheaper regime is still sufficient.
    unconstrained = ts.solve_all_regimes(pinch_problem,
                                         gate_constrained=False)
    assert unconstrained["smallest_sufficient_regime"] == "curl_and_axis"


def test_the_curl_plane_bound_is_a_property_of_the_axis_not_the_table(
        pinch_problem):
    """Why step 5 cannot repair step 2, in one number. Every posed tip
    lies in ONE plane through the thumb root; the target lies off it,
    and no curl table can cross a plane."""
    residual = ts.curl_plane_residual_mm(
        pinch_problem.thumb, pinch_problem.thumb_axis,
        pinch_problem.finger_tip())
    assert residual > PINCH_LIMIT_MM
    assert residual == pytest.approx(14.026, abs=1e-2)


def test_the_reach_span_is_invariant_under_the_elected_axis(pinch_problem):
    """Why step 3 is answerable before step 5 but not before step 1.
    Rotating every segment about a common perpendicular axis leaves the
    chain planar, so root-to-tip distance depends on the ANGLES alone."""
    limits = ts.DEFAULT_THUMB_LIMITS
    axis = pinch_problem.thumb_axis
    # The invariance holds about the ELECTED axis and only about it:
    # rotating the chain around its own bend axis preserves the chain's
    # obliquity to that axis, so the span cannot move. `reach_span_mm`
    # now takes the axis rather than inventing a perpendicular, and this
    # test's own docstring already stated the condition it depends on.
    first = ts.reach_span_mm(pinch_problem.thumb, limits, axis)
    reoriented = ts.reoriented(pinch_problem.thumb, axis, 37.0)
    second = ts.reach_span_mm(reoriented, limits, axis)
    assert first[0] == pytest.approx(second[0], abs=MM_TOL)
    assert first[1] == pytest.approx(second[1], abs=MM_TOL)


# =====================================================================
# 5. STEP 2 -- the axis, through the REAL resolver
# =====================================================================

def _resolve(spec, declaration=None, vector=None, side="Left"):
    kwargs = {}
    if declaration is not None:
        kwargs["opposition_axes"] = {"digit:Thumb": declaration}
    if vector is not None:
        kwargs["digit_axes"] = {"digit:Thumb": vector}
    return poseproof.resolve_spec(
        spec, side, digits=("Thumb", "Index", "Middle", "Little"),
        closed=("Index",), **kwargs)


def _thumb_refusal(resolution):
    for entry in resolution.get("unresolved") or []:
        if entry.get("role") == "digit:Thumb":
            return entry
    return None


def test_control_a_declaration_with_no_elected_vector_is_refused(
        declaration):
    """CONTROL 1. The declaration says WHAT the thumb aims at; the
    vector is elected FROM it. Neither substitutes for the other, and
    the refusal must name the call that produces the missing half."""
    refusal = _thumb_refusal(
        _resolve(poseproof.POSE_SPECS["pinch"], declaration=declaration))
    assert refusal is not None, "a declaration alone must not resolve"
    assert "none was elected" in refusal["why"]
    assert "elect_closing_axis" in refusal["why"]
    assert declaration["target"]["point"] in refusal["why"]
    assert "normal=None" in refusal["why"]


def test_control_an_elected_vector_with_the_wrong_basis_is_refused(
        declaration):
    """CONTROL 2. THE BASIS IS AN ASSERTION, NOT A HOPE. An axis
    produced under the FINGERS' objective is not an opposition axis,
    however clean the vector looks."""
    for wrong in ("palm-plane-flexion", "chain-bend-plane"):
        refusal = _thumb_refusal(_resolve(
            poseproof.POSE_SPECS["pinch"], declaration=declaration,
            vector={"basis": wrong, "axis": (0.0, 0.0, -1.0)}))
        assert refusal is not None, f"basis {wrong!r} must be refused"
        assert wrong in refusal["why"]
        assert "tip-to-target" in refusal["why"]


def test_control_a_vector_with_no_declaration_is_refused():
    """CONTROL 3. A vector with no declaration is precisely the failure
    the contract key exists to prevent: an axis authored by whoever
    typed the table."""
    refusal = _thumb_refusal(_resolve(
        poseproof.POSE_SPECS["pinch"],
        vector={"basis": "tip-to-target", "axis": (0.0, 0.0, -1.0)}))
    assert refusal is not None
    assert "no opposition axis is declared" in refusal["why"]


def test_the_pinch_spec_really_drives_an_oppose_channel_on_the_thumb():
    """Guards every `_thumb_refusal(...) is None` below. If the spec
    stopped driving the thumb, that assertion would pass for the worst
    possible reason."""
    channels = poseproof.POSE_SPECS["pinch"].channels
    oppose = [c for c in channels
              if c.role == "digit:Thumb" and c.axis == "OPPOSE"]
    assert len(oppose) == 1
    assert oppose[0].degrees == 45.0
    assert poseproof.CONTRACT_AXES["OPPOSE"]["cite"] == (
        "hands.digits[].opposition_axis")


def test_the_declared_axis_and_a_tip_to_target_vector_resolve_the_thumb(
        declaration):
    """THE KNOWN-GOOD. Both halves present and the OPPOSE channel
    resolves. Without this the three refusals above prove only that the
    resolver refuses everything."""
    resolution = _resolve(
        poseproof.POSE_SPECS["pinch"], declaration=declaration,
        vector={"basis": "tip-to-target", "axis": (0.0, 0.0, -1.0)})
    assert _thumb_refusal(resolution) is None
    roles = {c["role"] for c in resolution["channels"]}
    assert "digit:Thumb" in roles


def test_the_whole_pinch_pose_resolves_with_real_elected_axes(
        rest_states, declaration):
    """End to end on the committed master rest state, with BOTH digits'
    axes elected by the real elector under their own objectives."""
    bones, thumb_axis, _ = _elected(rest_states["master"], "Left",
                                    declaration)
    frame = hand_mod.palm_frame(bones)
    index_axis = da.elect_closing_axis(
        _digit_chain(bones, "Left", "Index"),
        tuple(frame["knuckle_centroid"]), normal=tuple(frame["N"]))
    contract = contracts_mod.load_anatomy(REPO_ROOT, "lord-zyvrax")
    # ONE SHAPE FOR BOTH CHANNELS since lane z14: the Index's CURL
    # resolves through hands.digits[].curl_axis and asserts the basis
    # it was elected under, exactly as the Thumb's OPPOSE already did.
    resolution = poseproof.resolve_spec(
        poseproof.POSE_SPECS["pinch"], "Left",
        digits=("Thumb", "Index", "Middle", "Little"), closed=("Index",),
        curl_axes={"digit:Index": contract.digit_spec("Index")["curl_axis"]},
        digit_axes={"digit:Thumb": {"basis": thumb_axis.basis,
                                    "axis": thumb_axis.axis},
                    "digit:Index": {"basis": index_axis.basis,
                                    "axis": index_axis.axis}},
        opposition_axes={"digit:Thumb": declaration})
    assert resolution["unresolved"] == []
    assert resolution["applicable"] is True
    assert resolution["refused"] is False


def test_control_a_declared_axis_is_not_a_working_thumb(
        rest_states, declaration):
    """z11's control, re-driven here because this lane's acceptance
    depends on it. The derivation is WELL DEFINED on the very hand the
    contract says cannot oppose: a clean `tip-to-target` axis with no
    fallback, on a thumb lying in the finger plane to eight
    ten-thousandths of a degree."""
    for side in SIDES:
        bones, axis, _ = _elected(rest_states["master"], side, declaration)
        assert axis.basis == "tip-to-target"
        assert da.length(axis.axis) == pytest.approx(1.0, abs=1e-9)
        bones, _ = _with_bend_axes(bones, side, declaration)
        facts = hand_mod.measure_opposition(bones)
        assert facts["thumb_opposition_deg"] < 1e-3
        assert facts["thumb_base_proximal_fraction"] > 0.0


def test_the_axis_is_a_pseudovector_so_a_componentwise_mirror_is_wrong(
        rest_states, declaration):
    """Why step 2 declares a TARGET and never a vector. Mirroring the
    right axis in X gives the NEGATED left axis, so a vector typed once
    and mirrored drives one thumb across the palm and the other away."""
    _, left, _ = _elected(rest_states["master"], "Left", declaration)
    _, right, _ = _elected(rest_states["master"], "Right", declaration)
    mirrored = (-right.axis[0], right.axis[1], right.axis[2])
    negated_left = tuple(-v for v in left.axis)
    for got, want in zip(mirrored, negated_left):
        assert got == pytest.approx(want, abs=2.0e-5)
    assert any(abs(a - b) > 2.0e-5 for a, b in zip(mirrored, left.axis))


# =====================================================================
# 6. STEP 3 -- the length, and the two figures that must not be targets
# =====================================================================

def _scaled_span(problem, total_mm):
    """Span at a hypothetical chain length, ABOUT THE RIG'S OWN AXIS.

    Scaling the segments does not change the chain's direction, so the
    elected axis stays the right one to curl about; passing it is what
    keeps these length comparisons on the same instrument the rest of
    the campaign now uses.
    """
    segments = [ts._norm(s) for s in problem.thumb.segments]
    factor = total_mm / sum(segments)
    chain = ts.with_lengths(problem.thumb, [s * factor for s in segments])
    return ts.reach_span_mm(chain, ts.DEFAULT_THUMB_LIMITS,
                            problem.thumb_axis)


def _target_distance(problem):
    return ts._norm(ts._sub(problem.finger_tip(), problem.thumb.root))


def test_the_master_thumb_and_little_are_equal_and_the_contract_is_right(
        rest_states):
    """CORRECTION TO THE BRIEF, measured on the committed fixture.

    The brief's stale list calls the contract's 49.34 mm 'a pre-c13
    number' and quotes 'measured: thumb 111.9999 mm, little 57.2321 mm,
    ratio 1.957'. Both figures are real, and neither is the master:
    they are the `c15_solved` state -- the WITHDRAWN 1.7.0-pc-wave3
    lineage. On the shipped master the contract's arithmetic is exact.
    """
    lengths = {}
    for state in ("master", "c15_solved"):
        bones = _bones(rest_states[state], "Left")
        lengths[state] = {
            digit: sum(math.dist(bones[digit + j]["head"],
                                 bones[digit + j]["tail"])
                       for j in JOINTS) * 1000.0
            for digit in ("Thumb", "Index", "Middle", "Little")
        }
    master = lengths["master"]
    assert master["Thumb"] == pytest.approx(49.34, abs=1e-2)
    assert master["Little"] == pytest.approx(49.34, abs=1e-2)
    assert master["Thumb"] / master["Little"] == pytest.approx(1.0, abs=1e-3)

    withdrawn = lengths["c15_solved"]
    assert withdrawn["Thumb"] == pytest.approx(111.9997, abs=1e-2)
    assert withdrawn["Little"] == pytest.approx(57.2321, abs=1e-2)
    assert (withdrawn["Thumb"] / withdrawn["Little"]
            == pytest.approx(1.957, abs=1e-3))


def test_control_the_withdrawn_length_makes_the_required_pinch_unreachable(
        pinch_problem):
    """THE CONTROL FOR STEP 3, and the reason the brief's figure may not
    become a target. At the master's root placement a 111.9997 mm thumb
    cannot fold to within 5 mm of the Index tip by 38.93 mm -- nearly
    eight times the entire limit."""
    target = _target_distance(pinch_problem)
    tightest, _ = _scaled_span(pinch_problem, 111.9997)
    excess = tightest - target
    assert excess > PINCH_LIMIT_MM
    assert excess == pytest.approx(38.9304, abs=1e-2)


def test_the_masters_own_length_is_reachable_at_its_own_root(
        pinch_problem):
    """The counterpart, so the control above is not merely 'every
    length fails'. 49.34 mm clears, by 1.6397 mm."""
    target = _target_distance(pinch_problem)
    tightest, _ = _scaled_span(pinch_problem, 49.34)
    excess = tightest - target
    assert 0.0 < excess <= PINCH_LIMIT_MM
    assert excess == pytest.approx(1.6397, abs=1e-2)


def test_a_longer_thumb_is_monotonically_worse_at_a_fixed_root(
        pinch_problem):
    """Why the solver's own words -- 'the remedy is ... NOT a longer
    bone' -- are the acceptance and not a preference."""
    target = _target_distance(pinch_problem)
    excesses = [
        _scaled_span(pinch_problem, length)[0] - target
        for length in (49.34, 57.2321, 111.9997)
    ]
    assert excesses == sorted(excesses)
    assert excesses[0] <= PINCH_LIMIT_MM < excesses[1]


def test_step_three_depends_on_step_one_and_the_dependency_is_numeric(
        pinch_problem):
    """A 111.9997 mm thumb is not forbidden -- it requires the ROOT to
    move, which is step 1. This states by how much, so the ordering is
    a number rather than a rule."""
    target = _target_distance(pinch_problem)
    tightest, _ = _scaled_span(pinch_problem, 111.9997)
    required_extra_mm = (tightest - PINCH_LIMIT_MM) - target
    assert required_extra_mm == pytest.approx(33.9304, abs=1e-2)
    assert "thumb_base_position" in STEPS_BY_ID["thumb_length"].reads


# =====================================================================
# 7. THE KNOWN-BAD THAT MATTERS -- bones move, skin does not
# =====================================================================

#: The skin rows this lane declares for the thumb. Constructed from the
#: REAL `DeformExpectation`, so its own `__post_init__` refusals apply.
#:
#: `thumb_web_travel_mm` carries NO FLOOR ON PURPOSE. A floor here would
#: have to be a fraction of the web's attachment along the proximal
#: phalanx, and nothing in the tree measures that. Inventing one would
#: be calibrating against a guess, so it resolves `Unmeasurable` --
#: which is never a pass, and which sinks the pose beside a real one.
THUMB_SKIN_EXPECTATIONS = (
    dh.DeformExpectation(
        measure="thumb_tip_to_palm_mm",
        direction=dh.DECREASE,
        reference="digit_length_mm:Thumb",
        floor_ratio=0.35,
        why=(
            "measured between the THUMB TIP region's mesh centroid and "
            "the PALM region's mesh centroid, never between bone heads. "
            "Scaled by the thumb's OWN measured length, so the floor is "
            "RE-DERIVED after step 3 re-authors that length -- which is "
            "why acceptance cannot be frozen before the ordering runs. "
            "An unbound thumb measures 0.0 here while every "
            "deform_checks ceiling reads a perfect 1.0."
        ),
        cite=("contracts/anatomy/lord-zyvrax.json: hands.digits[]."
              "opposability_evidence.lengths_mm"),
    ),
    dh.DeformExpectation(
        measure="thumb_web_travel_mm",
        direction=dh.INCREASE,
        reference=None,
        floor_ratio=None,
        why=(
            "the first interdigital web must stretch when the thumb "
            "opposes, and a thumb whose bone sweeps a perfect arc while "
            "the web stays put is the failure this row exists for. NO "
            "FLOOR IS DERIVABLE: the floor would be a fraction of the "
            "web's attachment along the proximal phalanx, and nothing "
            "in this tree measures that. It waits on one measured run."
        ),
        cite="docs/r14/ZYVRAX-THUMB-PREP.md",
    ),
)


def _posed_sample(bone, head, tail, quaternion):
    return {"bone": bone, "head": head, "tail": tail,
            "quaternion": quaternion, "source": poseproof.SOURCE_POSED,
            "evaluation": poseproof.REQUIRED_EVALUATION}


def _perfect_arc_frames(degrees=60.0):
    """A thumb whose bones rotate through a geometrically perfect arc.

    Nothing is wrong with this armature. That is the entire point: the
    rig is correct and the skin is not bound to it.
    """
    half = math.radians(degrees) / 2.0
    quat = (math.cos(half), 0.0, 0.0, math.sin(half))
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    rest = poseproof.baseline([
        _posed_sample("LeftThumbProximal", (0.0, 0.0, 0.0),
                      (0.0, 0.02, 0.0), (1.0, 0.0, 0.0, 0.0)),
        _posed_sample("LeftThumbDistal", (0.0, 0.02, 0.0),
                      (0.0, 0.04, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ])
    posed = poseproof.baseline([
        _posed_sample("LeftThumbProximal", (0.0, 0.0, 0.0),
                      (0.02 * s, 0.02 * c, 0.0), quat),
        _posed_sample("LeftThumbDistal", (0.02 * s, 0.02 * c, 0.0),
                      (0.04 * s, 0.04 * c, 0.0), quat),
    ])
    return rest, posed


def test_control_an_unbound_thumb_is_pristine_on_every_deform_check():
    """Half one of the vacuous pass. EVERY threshold in `deform_checks`
    is a CEILING ON BADNESS -- there is no floor anywhere in the table
    -- so a mesh that deforms not at all scores a perfect card."""
    scripts = str(REPO_ROOT / "blender_scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from builder.v2 import deform_checks

    for metric in ("max_edge_stretch", "min_edge_compression",
                   "min_face_area_ratio"):
        assert deform_checks.classify_value(metric, 1.0) == "PASS", (
            f"{metric} must pass on an undeformed mesh; if it does not, "
            f"the vacuous-pass argument below needs re-deriving")


def test_control_an_unbound_thumb_reports_APPLIED_to_poseproof():
    """Half two. `poseproof` samples `pose.bones[].head` and a
    quaternion -- never a vertex -- so a rig whose bones rotate
    correctly is APPLIED and LABELLABLE with zero skin movement."""
    rest, posed = _perfect_arc_frames()
    proof = poseproof.frame_proof(
        poseproof.POSE_SPECS["opposition"], rest, posed,
        driven_bones=("LeftThumbProximal",),
        witness_bones=("LeftThumbDistal",))
    assert proof["verdict"] == poseproof.APPLIED
    assert proof["labellable"] is True
    assert proof["proves_posing"] is True


def test_the_unbound_thumb_is_caught_only_by_the_skin_expectation(
        anatomy):
    """THE CONTROL THAT MATTERS, driven to failure and shown.

    Bones rotate a perfect arc (APPLIED), the mesh is pristine on every
    deform_checks ceiling (PASS/PASS/PASS), and the ONLY instrument that
    refuses is a `DeformExpectation` with a required DIRECTION and a
    floor that is a ratio of a NAMED reference length.
    """
    refs = dh.reference_lengths(anatomy.data)
    tip = THUMB_SKIN_EXPECTATIONS[0]
    floor = dh.resolve_floor(tip, refs)
    assert not isinstance(floor, Unmeasurable)
    assert floor == pytest.approx(0.35 * 49.34, abs=1e-6)

    rest = {"pose": "rest",
            "measures": {"thumb_tip_to_palm_mm": 60.0,
                         "thumb_web_travel_mm": 0.0}}
    unbound = {"pose": "opposition",
               "measures": {"thumb_tip_to_palm_mm": 60.0,
                            "thumb_web_travel_mm": 0.0}}
    change = dh.measure(rest, unbound, "thumb_tip_to_palm_mm")
    assert change == 0.0
    assert not change <= -floor, (
        "an unbound thumb must FAIL the skin expectation")

    bound = {"pose": "opposition",
             "measures": {"thumb_tip_to_palm_mm": 38.0,
                          "thumb_web_travel_mm": 4.0}}
    moved = dh.measure(rest, bound, "thumb_tip_to_palm_mm")
    assert moved <= -floor, (
        "a thumb whose skin follows must PASS, or the floor is a wall "
        "rather than a floor")


def test_the_web_row_is_unmeasurable_and_that_is_never_a_pass(anatomy):
    """`Unmeasurable` where no floor derives, exactly as briefed. It is
    a `str` subclass, so it is not `None` -- which `Gate.evaluate` would
    classify UNMEASURED and stop -- and it compares unequal to 0."""
    refs = dh.reference_lengths(anatomy.data)
    web = THUMB_SKIN_EXPECTATIONS[1]
    floor = dh.resolve_floor(web, refs)
    assert isinstance(floor, Unmeasurable)
    assert floor != 0.0
    assert floor is not None
    assert "UNCALIBRATED_FLOOR" in str(floor)


def test_every_declared_skin_row_names_a_direction_and_justifies_itself():
    for expectation in THUMB_SKIN_EXPECTATIONS:
        assert expectation.direction in (dh.INCREASE, dh.DECREASE, dh.HOLD)
        assert len(expectation.why) > 80
        assert expectation.cite
        if expectation.floor_ratio is None and not expectation.absolute:
            assert "NO FLOOR IS DERIVABLE" in expectation.why


def test_an_absolute_floor_must_say_why_it_is_absolute():
    """The real class refuses an absolute floor with no justification,
    so the pinch row below cannot be smuggled in as a bare number."""
    with pytest.raises(ValueError):
        dh.DeformExpectation(
            measure="thumb_to_index_pad_mm", direction=dh.DECREASE,
            reference=None, floor_ratio=None, why="because",
            absolute=True, absolute_mm=PINCH_LIMIT_MM)


def test_the_skin_floor_moves_when_the_thumb_is_re_authored(anatomy):
    """Acceptance cannot be frozen before the ordering runs: the floor
    is a ratio of the thumb's OWN length, so step 3 moves it. This is a
    property of the design, and it is asserted so a later lane cannot
    freeze the floor at the master's value by accident."""
    refs = dict(dh.reference_lengths(anatomy.data))
    tip = THUMB_SKIN_EXPECTATIONS[0]
    at_master = dh.resolve_floor(tip, refs)
    refs["digit_length_mm:Thumb"] = 62.0
    re_authored = dh.resolve_floor(tip, refs)
    assert re_authored > at_master
    assert re_authored == pytest.approx(0.35 * 62.0, abs=1e-6)


# =====================================================================
# 8. THE PINCH MEASUREMENT -- what two surfaces, how, in which pose
# =====================================================================

#: The two surfaces, named. Read back out of the report by
#: `test_the_report_pins_the_pinch_surfaces`, so the definition cannot
#: live in only one of the two files.
PINCH_SURFACES = ("thumb_distal_pad", "index_distal_pad")
PINCH_POSE = "pinch"
PINCH_METHOD = "minimum vertex-to-surface distance"


def test_the_pinch_limit_is_gary_s_ruling_and_is_not_touched():
    table = hand_mod.DEFAULT_OPPOSITION_THRESHOLDS
    assert table["thumb_pinch_gap"]["limit"] == PINCH_LIMIT_MM
    assert table["thumb_pinch_gap"]["kind"] == "le"
    assert table["thumb_pinch_gap"]["fact"] == "thumb_pinch_gap_mm"


def test_no_threshold_is_touched_by_this_lane():
    """Every limit this lane cites is the live one. A lane that
    reproduced a threshold as a literal could drift away from the gate
    it claims to describe, so they are compared."""
    table = hand_mod.DEFAULT_OPPOSITION_THRESHOLDS
    expected = {
        "thumb_opposition": ("ge", 30.0),
        "thumb_opposition_margin": ("ge", 4.0),
        "thumb_base_proximal": ("le", -0.25),
        "thumb_flexion_plane": ("ge", 45.0),
        "thumb_pinch_gap": ("le", 5.0),
    }
    assert set(table) == set(expected)
    for gate, (kind, limit) in expected.items():
        assert table[gate]["kind"] == kind
        assert table[gate]["limit"] == limit
    assert set(hand_mod.REQUIRED_OPPOSITION) == set(expected)


#: The three functions that constitute the whole shipped pinch
#: measurement path, from the posed rig to the number `hand.py` gates.
PINCH_PATH_FUNCTIONS = ("tip_world", "tip_bone", "gap_mm")


def test_todays_pinch_fact_is_a_bone_tail_distance_not_a_surface():
    """THE FINDING BEHIND THE DEFINITION. The number that carries Gary's
    <= 5 mm ruling into O5 is the distance between two BONE TAILS. No
    vertex is consulted, which is exactly how generation 9fae9b36c7b0
    scored 1.2773 mm PASS and was rolled back as visibly deformed.

    Parsed rather than string-sliced: the three functions that make up
    the measurement path are extracted from the AST and searched for any
    mesh access at all. A slice over the file would go stale the moment
    somebody inserted a line.
    """
    import ast

    path = (REPO_ROOT / "blender_scripts" / "authoring" / "lb_correct"
            / "c17_pinch_sweep.py")
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    bodies = {node.name: ast.get_source_segment(source, node)
              for node in tree.body
              if isinstance(node, ast.FunctionDef)}

    for name in PINCH_PATH_FUNCTIONS:
        assert name in bodies, f"{path.name} no longer defines {name}"

    path_source = "\n".join(bodies[n] for n in PINCH_PATH_FUNCTIONS).lower()
    assert "bone.tail" in path_source, (
        "the pinch path no longer reads a bone tail; re-derive this "
        "finding before trusting section 5 of the report")
    for mesh_access in ("vertex", "vertices", "bvh", ".data.vertices",
                        "evaluated_get", "co_world", "polygons"):
        assert mesh_access not in path_source, (
            f"the pinch path now touches {mesh_access!r}: the "
            f"bone-tail finding is stale and must be re-measured")

    assert '"thumb_pinch_gap_mm": primary' in source, (
        "this is the value hand.py's O5 consumes")


def test_the_pinch_definition_is_pinned_to_two_surfaces_and_one_pose():
    step = STEPS_BY_ID["pinch"]
    assert "PAD SURFACE" in step.acceptance
    assert "driven pinch pose" in step.acceptance
    assert "distal_cross_digit_self_intersections == 0" in step.acceptance
    assert "NO WAIVER" in step.acceptance


def test_the_pinch_step_records_that_its_instrument_does_not_exist_yet():
    """An honest gap beats a plausible instrument. Nothing in the tree
    measures pad-surface separation, and the deliverable says so."""
    step = STEPS_BY_ID["pinch"]
    assert step.instrument.startswith("TO BE BUILT")
    assert "BONE TAIL" in step.instrument


def test_trajectory_declares_its_reference_gap_rather_than_implying_one():
    """Ruling 6: `thumb_trajectory` has NO reference authority in
    existence. The acceptance must say the trajectory is solved from
    anatomy and function."""
    step = STEPS_BY_ID["trajectory"]
    assert "NO REFERENCE AUTHORITY EXISTS" in step.acceptance
    assert "ANATOMY" in step.acceptance and "FUNCTION" in step.acceptance


# =====================================================================
# 9. THE MEASUREMENT OF WHAT WAS THERE MUST SURVIVE
# =====================================================================

def test_the_masters_opposability_evidence_is_untouched(anatomy):
    """`opposable: false` is a MEASUREMENT of the shipped rig, not a
    verdict on the ruling. This lane specifies what to build; it does
    not edit the record of what was there."""
    thumb = next(d for d in anatomy.data["hands"]["digits"]
                 if d["name"] == "Thumb")
    evidence = thumb["opposability_evidence"]
    assert evidence["opposable"] is False
    assert evidence["angle_deg"] is None
    assert evidence["lengths_mm"] == {
        "Thumb": 49.34, "Index": 42.7, "Middle": 57.9, "Little": 49.34}


def test_the_declaration_and_the_measurement_coexist(declaration, anatomy):
    """Both keys live on the same digit and neither was written by
    deleting the other."""
    thumb = next(d for d in anatomy.data["hands"]["digits"]
                 if d["name"] == "Thumb")
    assert "opposition_axis" in thumb
    assert "opposability_evidence" in thumb
    assert declaration["kind"] == "derived"
    assert declaration["derivation"]["required_basis"] == "tip-to-target"


# =====================================================================
# 10. BLOCKER FOR THE LEAD -- the required pinch row cannot fire
# =====================================================================

def test_the_pinch_acceptance_row_is_reached_and_fails(anatomy):
    """INVERTED 2026-09-04 by `z12-pinch-enforcement`, exactly as the
    version of this test it replaces instructed.

    `deformharness.reachability` used to decide BLOCKED_CONTRACT from
    the channel's AXIS NAME -- membership of the literal tuple
    ("ABDUCTION", "OPPOSE") -- and never asked the contract, so `pinch`
    stayed refused after `hands.digits[].opposition_axis` landed. It
    now follows `poseproof.CONTRACT_AXES[...]["cite"]` into the
    contract, so the row is REACHED.

    Reached, and RED: `thumb_pinch_gap_mm` on the promoted master's own
    sha256 7fb2dbdb... is 52.7458 mm against a 5.0 mm ceiling. A
    refusal is silence; this is a verdict.
    """
    rest = {"pose": "rest", "measures": {"thumb_pinch_gap_mm": 52.7458}}
    posed = {"pose": "pinch", "measures": {"thumb_pinch_gap_mm": 52.7458}}
    scored = dh.score_pose("pinch", rest, posed, anatomy.data)

    assert scored["refusal"] is None
    assert scored["verdict"] == dh.FAIL
    assert scored["rows"], "the row must be REACHED, not skipped"
    ceiling = next(row for row in scored["rows"]
                   if row["measure"] == "thumb_pinch_gap_mm<=ceiling")
    assert ceiling["verdict"] == dh.FAIL
    assert ceiling["ceiling_mm"] == 5.0
    assert ceiling["posed_mm"] == 52.7458
    assert ceiling["unwaivable"] is True

    declared = [e.measure for e in dh.expectations_for("pinch")]
    assert "thumb_pinch_gap_mm" in declared, (
        "the row must be keyed to the fact an instrument actually "
        "produces: `thumb_to_index_tip_mm` had no producer anywhere in "
        "the tree, so it could only ever have read MISSING_MEASURE")


def test_the_refusal_reason_that_was_false_is_gone(
        anatomy, declaration, rest_states):
    """INVERTED 2026-09-04. The harness used to refuse `opposition`
    citing a contract key BY NAME while the contract carried exactly
    that key. It now reads the key, finds the declaration, and stops
    refusing -- and the false sentence is gone from the output."""
    scored = dh.score_pose(
        "opposition", {"pose": "rest", "measures": {}},
        {"pose": "opposition", "measures": {}}, anatomy.data)
    assert scored["refusal"] is None
    assert "no contract declares that axis" not in scored["why"]

    reach = dh.reachability("opposition", contract=anatomy.data)
    assert reach["state"] == dh.STRIKEABLE
    assert reach["axes"]["OPPOSE"]["verdict"] == dh.AXIS_DECLARED
    assert reach["axes"]["OPPOSE"]["cite"] == \
        "hands.digits[].opposition_axis"

    # The key the refusal names is present, and it is a real
    # declaration rather than a placeholder.
    assert declaration["status"] == "DECLARED_TARGET_GEOMETRY_UNAUTHORED"
    assert declaration["target"]["point"] == "{side}IndexDistal.tail"

    # And the pose the harness calls unrenderable resolves end to end.
    bones, thumb_axis, _ = _elected(rest_states["master"], "Left",
                                    declaration)
    resolution = poseproof.resolve_spec(
        poseproof.POSE_SPECS["opposition"], "Left",
        digits=("Thumb", "Index", "Middle", "Little"),
        digit_axes={"digit:Thumb": {"basis": thumb_axis.basis,
                                    "axis": thumb_axis.axis}},
        opposition_axes={"digit:Thumb": declaration})
    assert resolution["unresolved"] == []
    assert resolution["refused"] is False


# =====================================================================
# 11. The document and this file are one artefact
# =====================================================================

@pytest.fixture(scope="module")
def report_text():
    assert REPORT.exists(), f"the lane's report is missing: {REPORT}"
    return REPORT.read_text(encoding="utf-8")


def test_the_report_carries_every_step_in_rulings_order(report_text):
    positions = []
    for step in STEPS:
        marker = f"### Step {step.order} — {step.name}"
        assert marker in report_text, f"the report omits {marker!r}"
        positions.append(report_text.index(marker))
    assert positions == sorted(positions), (
        "the report presents the steps out of ruling 5's order")


def test_the_report_carries_every_control(report_text):
    for control in ("TRAJECTORY_BEFORE_PLANE", "AXIS_NOT_ELECTED",
                    "AXIS_WRONG_BASIS", "VECTOR_WITHOUT_DECLARATION",
                    "WITHDRAWN_LENGTH_TARGET", "WEB_UNMOVED",
                    "BONE_TAIL_PINCH"):
        assert control in report_text, f"the report omits control {control}"


def test_the_report_pins_the_pinch_surfaces(report_text):
    for surface in PINCH_SURFACES:
        assert surface in report_text
    assert PINCH_METHOD in report_text


def test_the_report_states_the_brief_correction(report_text):
    """The brief's stale list is half wrong and the report must say so
    where a reader will find it, not only in this file."""
    assert "111.9997" in report_text or "111.9999" in report_text
    assert "c15_solved" in report_text
    assert "38.9304" in report_text


def test_the_report_names_the_blocker(report_text):
    assert "BLOCKED_CONTRACT" in report_text
    assert "reachability" in report_text
