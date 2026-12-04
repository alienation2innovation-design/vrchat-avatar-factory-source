# -*- coding: utf-8 -*-
"""Why lane z15-hinge-writer authored no hinge candidate, pinned.

PURE PYTHON, NO BLENDER, NO FIXTURE OF ITS OWN. Everything re-derives from
`tests/fixtures/motion/zyvrax-thumb-pinch-geometry-8.4.0.json`, which is
committed, and from the source of the modules under test. The lane's
Blender evidence lives under `builds/`, which is gitignored and therefore
cannot be a test input -- so the facts that must survive are re-derived
here and quoted in `docs/r14/ZYVRAX-HINGE-CANDIDATE.md`, which is
committed, and this module asserts the two agree.

THE FOUR CLAIMS.

1. THE HINGE IS NOT CHOOSABLE. `contracts/anatomy/lord-zyvrax.json`
   declares the thumb's hinge as `objective: "tip-to-target"` and
   `digit_axis.elect_closing_axis` derives it as
   `unit(cross(reach, toward))`. That is a cross product WITH `toward`,
   so every hinge any rest pose of this thumb can produce is
   PERPENDICULAR to `toward`. The reachable set is one great circle.

2. THE PUBLISHED TARGET IS OFF THAT CIRCLE. `ZYVRAX-AXIS-OBJECTIVE.md`
   recommends aiming at the "best opposition among free-table gaps <= 5
   mm" axis. It sits 25.35 degrees off the circle, so no rest pose of
   this thumb derives it. The brief that asked for it was written before
   the driver reconciliation made the hinge contract-derived.

3. ON THE CIRCLE, THE TWO REQUIREMENTS DO NOT OVERLAP. Where the free
   curl table brings the pinch under 5 mm, the honest O4 is below its 45
   degree floor, and where O4 clears, the best pinch is 9.699 mm.

4. A RE-ROLL CANNOT MOVE THE HINGE, BUT IT MOVES WHAT O4 READS. The
   derived hinge is built from heads, tails and the target and is
   invariant under any bone-frame change. `hand.measure_opposition` gates
   O4 on `bones[...]["bend_axis"]`, which `c15_hand_opposition._bone_record`
   fills with the bone's local X -- a pure function of roll. So O4's
   reading can be driven while the thumb's motion does not change. That
   is a false green available today and this module pins it so it cannot
   be closed silently or exploited quietly.

NOTHING HERE WIDENS, RETUNES OR DELETES A GATE. The 5.0 mm ceiling and
the O1/O3/O4 floors are read from the modules that own them.
"""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import pytest

from factory.motion import digit_axis as da
from factory.motion import thumbsolve as ts

REPO = Path(__file__).resolve().parents[3]
FIXTURE = REPO / "tests/fixtures/motion/zyvrax-thumb-pinch-geometry-8.4.0.json"
REPORT = REPO / "docs/r14/ZYVRAX-HINGE-CANDIDATE.md"
HAND_PY = REPO / "factory/motion/hand.py"
C15_PY = REPO / "blender_scripts/authoring/lb_correct/c15_hand_opposition.py"

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")
_I3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

#: The axis `ZYVRAX-AXIS-OBJECTIVE.md` recommends aiming at, palm (F,S,N).
#: Quoted from that document so this module tests the published
#: recommendation and not a paraphrase of it.
PARETO_PALM = {
    "Left": (-0.297474604, 0.215855436, -0.930008221),
    "Right": (0.297474604, 0.215855436, 0.930008221),
}

#: Same grid `tests/unit/motion/test_axis_objective.py` uses, so a gap
#: here and a gap there are the same instrument.
TABLE_GRID = 13


def _doc():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _pt(d):
    return (float(d["F"]), float(d["S"]), float(d["N"]))


def _fold(deg):
    return 180.0 - deg if deg > 90.0 else deg


def _ang(a, b):
    c = max(-1.0, min(1.0, ts._dot(ts._unit(a), ts._unit(b))))
    return _fold(math.degrees(math.acos(c)))


def _rest_target(doc, side):
    return _pt(doc["sides"][side]["rest_chain_palm_mm"]["Index"][-1]["tail_palm"])


def _mean_finger_bend_axis(doc, side):
    rows = doc["sides"][side]["rest_chain_palm_mm"]
    bends = []
    for f in FINGERS:
        row = rows[f][0]
        d = ts._unit(ts._sub(_pt(row["tail_palm"]), _pt(row["head_palm"])))
        bends.append(ts._unit(ts._cross(d, ts.PALM_N)))
    return ts._unit(tuple(sum(b[i] for b in bends) for i in range(3)))


def _chain_to_digit(chain, frame=_I3):
    """A `DigitRest` from a `RestChain`, with a chosen bone frame.

    The frame is a parameter precisely so a test can change it and show
    that the derived hinge does not care.
    """
    head = chain.root
    bones = []
    for name, seg in zip(chain.joints, chain.segments):
        tail = ts._add(head, seg)
        bones.append(da.BoneRest(name=f"Thumb{name}", head=head, tail=tail,
                                 frame=frame))
        head = tail
    return da.DigitRest("Thumb", tuple(bones))


def _derived_hinge(chain, target, frame=_I3):
    return da.elect_closing_axis(_chain_to_digit(chain, frame), target).axis


def _free_table_gap_mm(problem, chain, axis, grid=TABLE_GRID):
    """Best gap any table inside DEFAULT_THUMB_LIMITS reaches about `axis`.

    The bands are `thumbsolve.DEFAULT_THUMB_LIMITS` unchanged. Grid then
    Nelder-Mead, the same procedure `test_axis_objective.py` uses.
    """
    limits = problem.limits
    steps = [[lo + (hi - lo) * i / (grid - 1) for i in range(grid)]
             for lo, hi in limits.bands]
    best = math.inf
    best_x = None
    for a in steps[0]:
        for b in steps[1]:
            for c in steps[2]:
                g = problem.gap_mm((a, b, c), thumb=chain, axis=axis)
                if g < best:
                    best, best_x = g, (a, b, c)

    def objective(v):
        return (problem.gap_mm(limits.clamp(v), thumb=chain, axis=axis)
                + limits.violation_deg(v) * 10.0)

    x, _ = ts._nelder_mead(objective, list(best_x), [3.0] * 3,
                           max_iter=3000, tol=1e-12)
    return min(best, problem.gap_mm(limits.clamp(x), thumb=chain, axis=axis))


def _row(doc, side, deg):
    """One reachable rig edit: rotate the thumb chain about `toward`.

    `toward` runs from the thumb root to the Index pad, and both ends are
    held, so the root does not move -- which is why O3 and the bone
    lengths cannot drift as a side effect.
    """
    problem = ts.problem_from_geometry(doc, side)
    target = _rest_target(doc, side)
    toward = ts._unit(ts._sub(target, problem.thumb.root))
    chain = ts.reoriented(problem.thumb, toward, deg)
    axis = _derived_hinge(chain, target)
    facts = ts.opposition_facts(chain, axis, _mean_finger_bend_axis(doc, side),
                               problem.palm_length_mm)
    return {
        "axis": axis,
        "toward": toward,
        "free_mm": _free_table_gap_mm(problem, chain, axis),
        "o1": facts["thumb_opposition_deg"],
        "o3": facts["thumb_base_proximal_fraction"],
        "o4": facts["thumb_flexion_plane_deg"],
    }


# ---------------------------------------------------------------------
# 1. The hinge is not choosable: the reachable set is ONE great circle
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side", SIDES)
def test_every_derivable_hinge_is_perpendicular_to_the_aim_direction(side):
    """The reachable hinge set is a great circle, not the sphere.

    Swept rather than argued: 36 different rest poses of the thumb, each
    a real rigid re-placement, all derived through the same
    `elect_closing_axis` the driver calls.
    """
    doc = _doc()
    problem = ts.problem_from_geometry(doc, side)
    target = _rest_target(doc, side)
    toward = ts._unit(ts._sub(target, problem.thumb.root))

    worst = 0.0
    for deg in range(0, 360, 10):
        chain = ts.reoriented(problem.thumb, toward, float(deg))
        axis = _derived_hinge(chain, target)
        worst = max(worst, abs(ts._dot(ts._unit(axis), toward)))

    assert worst < 1.0e-9, (
        f"{side}: a derived hinge left the plane perpendicular to the aim "
        f"direction by {math.degrees(math.asin(worst)):.9f} deg. The whole "
        f"reachability finding rests on this being identically zero, "
        f"because the hinge is a cross product WITH that direction.")


@pytest.mark.parametrize("side", SIDES)
def test_the_published_pareto_target_axis_is_UNREACHABLE(side):
    """The axis the brief aims at is off the circle, so no rest pose
    derives it. This is why the lane authored no candidate for it."""
    doc = _doc()
    problem = ts.problem_from_geometry(doc, side)
    target = _rest_target(doc, side)
    toward = ts._unit(ts._sub(target, problem.thumb.root))

    off_plane = abs(math.degrees(math.asin(
        max(-1.0, min(1.0, ts._dot(ts._unit(PARETO_PALM[side]), toward))))))
    assert off_plane > 25.0, (
        f"{side}: the published Pareto target sits only {off_plane:.6f} deg "
        f"off the reachable circle. If this has become small, the axis may "
        f"now be authorable and this lane's refusal needs revisiting.")

    nearest = min(
        _ang(_derived_hinge(ts.reoriented(problem.thumb, toward, float(d)),
                            target), PARETO_PALM[side])
        for d in range(0, 360, 5))
    assert nearest > 20.0, (
        f"{side}: some rest pose derives a hinge only {nearest:.6f} deg from "
        f"the Pareto target; it may be reachable after all.")


def test_the_declared_axis_IS_on_the_circle_NEGATIVE_CONTROL():
    """The control for the two tests above.

    If perpendicularity were an artefact of how this module builds a
    chain rather than a property of the derivation, the declared axis --
    which the rig really does carry -- would fail it too. It does not,
    and it reproduces the published components.
    """
    doc = _doc()
    for side in SIDES:
        problem = ts.problem_from_geometry(doc, side)
        target = _rest_target(doc, side)
        toward = ts._unit(ts._sub(target, problem.thumb.root))
        axis = _derived_hinge(problem.thumb, target)
        assert abs(ts._dot(axis, toward)) < 1.0e-9, side
        published = {
            "Left": (0.321635329, 0.452553228, -0.831712866),
            "Right": (-0.321635329, 0.452553228, 0.831712866),
        }[side]
        assert _ang(axis, published) < 1.0e-4, (
            f"{side}: the re-derived declared axis {axis} no longer matches "
            f"the components ZYVRAX-AXIS-OBJECTIVE.md publishes")


# ---------------------------------------------------------------------
# 2. On the circle, the pinch and the gates do not overlap
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side", SIDES)
def test_no_reachable_rig_edit_passes_the_pinch_AND_the_gates(side):
    """The lane's central verdict.

    Coarse on purpose -- the fine 0.05 deg sweep is in the lane's
    evidence -- but coarse in the direction that would EXPOSE a feasible
    corner rather than hide one: every 2 degrees over the whole circle.
    """
    doc = _doc()
    both = []
    for deg in range(0, 360, 2):
        r = _row(doc, side, float(deg))
        if (r["free_mm"] <= ts.PINCH_GAP_LIMIT_MM
                and r["o1"] >= ts.GATE_O1_MIN_DEG
                and r["o3"] <= ts.GATE_O3_MAX_FRACTION
                and r["o4"] >= ts.GATE_O4_MIN_DEG):
            both.append((deg, r))

    assert not both, (
        f"{side}: a reachable rig edit passes BOTH the {ts.PINCH_GAP_LIMIT_MM} "
        f"mm pinch and O1/O3/O4 at rotation(s) "
        f"{[d for d, _ in both]}. That would overturn this lane's refusal to "
        f"author, and the candidate should be written.")


@pytest.mark.parametrize("side", SIDES)
def test_the_two_windows_are_separated_and_the_size_is_pinned(side):
    """How far apart they are, so a silent improvement fails loudly."""
    doc = _doc()
    rows = [(float(d), _row(doc, side, float(d)))
            for d in range(60, 130)]

    pinching = [r for _, r in rows if r["free_mm"] <= ts.PINCH_GAP_LIMIT_MM]
    gated = [r for _, r in rows
             if r["o1"] >= ts.GATE_O1_MIN_DEG
             and r["o3"] <= ts.GATE_O3_MAX_FRACTION
             and r["o4"] >= ts.GATE_O4_MIN_DEG]
    assert pinching and gated, f"{side}: expected both windows to be non-empty"

    best_o4_while_pinching = max(r["o4"] for r in pinching)
    best_pinch_while_gated = min(r["free_mm"] for r in gated)

    assert best_o4_while_pinching < ts.GATE_O4_MIN_DEG, (
        f"{side}: O4 reaches {best_o4_while_pinching:.6f} while the pinch "
        f"passes, which clears the {ts.GATE_O4_MIN_DEG} floor")
    assert best_pinch_while_gated > ts.PINCH_GAP_LIMIT_MM, (
        f"{side}: the pinch reaches {best_pinch_while_gated:.6f} mm while the "
        f"gates pass, which clears the {ts.PINCH_GAP_LIMIT_MM} mm ceiling")

    # Sizes, pinned to the fine sweep's answer with room for the 1 deg
    # step used here. Both hands give the same physical numbers.
    assert 4.0 < ts.GATE_O4_MIN_DEG - best_o4_while_pinching < 5.0
    assert 4.0 < best_pinch_while_gated - ts.PINCH_GAP_LIMIT_MM < 5.5


@pytest.mark.parametrize("side", SIDES)
def test_O3_and_the_chain_length_are_invariant_under_the_rig_edit(side):
    """The edit this lane screened holds the root and every bone length,
    so it cannot buy a pinch by moving the thumb base or stretching it --
    the two defects `thumb_base_proximal` and the 112 mm ruling exist to
    catch. Asserted so a future edit that DOES move them is not quietly
    compared against these numbers."""
    doc = _doc()
    problem = ts.problem_from_geometry(doc, side)
    target = _rest_target(doc, side)
    toward = ts._unit(ts._sub(target, problem.thumb.root))
    base_lengths = problem.thumb.lengths_mm

    for deg in range(0, 360, 15):
        chain = ts.reoriented(problem.thumb, toward, float(deg))
        assert chain.root == problem.thumb.root, f"{side}@{deg}: root moved"
        for a, b in zip(chain.lengths_mm, base_lengths):
            assert abs(a - b) < 1.0e-9, f"{side}@{deg}: a bone length changed"


# ---------------------------------------------------------------------
# 3. A re-roll cannot move the hinge -- so `curl_and_axis` is falsified
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side", SIDES)
def test_a_reroll_cannot_move_the_derived_hinge(side):
    """`thumbsolve.REGIMES` calls `curl_and_axis` "a free axis, i.e.
    re-roll the bones". Against the reconciled driver that is inert: the
    hinge is built from heads, tails and the target, so ANY bone frame
    gives the same answer. Driven with frames rolled a full turn."""
    doc = _doc()
    problem = ts.problem_from_geometry(doc, side)
    target = _rest_target(doc, side)
    base = _derived_hinge(problem.thumb, target)

    for deg in (0, 15, 30, 90, 179, 270, 359):
        rot = ts.rodrigues((0.0, 1.0, 0.0), float(deg))
        frame = tuple(rot(col) for col in _I3)
        rolled = _derived_hinge(problem.thumb, target, frame=frame)
        assert _ang(base, rolled) < 1.0e-9, (
            f"{side}: a {deg} deg frame change moved the derived hinge by "
            f"{_ang(base, rolled):.9f} deg. If this is real, `curl_and_axis` "
            f"is NOT falsified and a re-roll candidate must be authored.")


def test_the_regime_table_still_describes_curl_and_axis_as_a_reroll():
    """The falsification above is only interesting while the repo still
    claims a re-roll frees the axis. If that wording is corrected, this
    fails and points at the test that should be retired with it."""
    src = (REPO / "factory/motion/thumbsolve.py").read_text(encoding="utf-8")
    assert re.search(r"curl_and_axis.*re-roll the bones", src), (
        "thumbsolve no longer describes `curl_and_axis` as re-rolling the "
        "bones. If the regime table has been corrected, this lane's "
        "falsification finding has been absorbed and this test should go "
        "with it.")


# ---------------------------------------------------------------------
# 4. O4 gates on local X, which a roll DOES move -- the false green
# ---------------------------------------------------------------------

def test_O4_is_gated_on_a_bone_frame_axis_and_not_on_the_driven_hinge():
    """The instrument finding, asserted against SOURCE rather than prose.

    `measure_opposition` reads `bend_axis`; `_bone_record` fills it from
    `bone.x_axis`. Local X is a pure function of roll, and the previous
    test shows the driven hinge is not. So the gate and the motion are
    decoupled, and O4's reading can be moved by an edit that changes
    nothing the thumb does.
    """
    hand_src = HAND_PY.read_text(encoding="utf-8")
    assert 'get("bend_axis")' in hand_src, (
        "factory/motion/hand.py no longer reads `bend_axis` for O4; the "
        "instrument may have been repaired, in which case this lane's "
        "SHARED_DEFECT finding is closed and this test should be retired.")

    tree = ast.parse(C15_PY.read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "_bone_record")
    body = ast.dump(fn)
    assert "x_axis" in body, (
        "_bone_record no longer sources `bend_axis` from the bone's local "
        "X. If it now records the driven hinge, O4 measures the right "
        "vector and this lane's finding is closed.")
    # `ast.unparse` normalises string quotes, so this asks for the name
    # rather than a spelling of the literal.
    assert "bend_axis" in ast.unparse(fn), (
        "_bone_record no longer writes a `bend_axis` key")


def test_the_o4_gate_would_accept_a_roll_that_changes_no_motion():
    """Sizes the false green, in the same closed form the gate uses.

    Local X turns with the roll, so the angle it makes with the fingers'
    meaned bend axis sweeps a wide range -- while the hinge the thumb is
    actually driven about is provably unmoved. Measured on the real rig
    the reading spans 33.589 to 88.146 degrees against a 45 degree floor.

    THIS IS NOT A RECIPE. It is pinned so that a lane which "fixes" O4
    by rolling a bone is doing something this repository has already
    written down and refused.
    """
    doc = _doc()
    side = "Left"
    mean_finger = _mean_finger_bend_axis(doc, side)
    problem = ts.problem_from_geometry(doc, side)
    bone_dir = ts._unit(ts._sub(problem.thumb.rest_tip, problem.thumb.root))

    # A roll turns local X about the bone's own length; sweep that turn.
    start = ts._unit(ts._cross(bone_dir, ts.PALM_N))
    readings = []
    for deg in range(0, 360, 5):
        x = ts.rodrigues(bone_dir, float(deg))(start)
        readings.append(_ang(x, mean_finger))

    assert min(readings) < ts.GATE_O4_MIN_DEG < max(readings), (
        f"a roll sweeps O4's reading over [{min(readings):.3f}, "
        f"{max(readings):.3f}], which does not straddle the "
        f"{ts.GATE_O4_MIN_DEG} floor; the false green may be closed")
    passing = sum(1 for r in readings if r >= ts.GATE_O4_MIN_DEG)
    assert passing / len(readings) > 0.4, (
        "fewer than 40% of rolls clear O4; the size of the false green has "
        "changed and the report's figure needs re-measuring")


# ---------------------------------------------------------------------
# 5. The committed report may not drift from the producer
# ---------------------------------------------------------------------

def test_the_report_exists_and_states_the_refusal_and_the_numbers():
    """`builds/` is gitignored, so the report is the only evidence of
    this lane that survives commit. It has to carry the figures, and it
    has to say what was NOT done."""
    assert REPORT.is_file(), f"{REPORT} is missing"
    text = REPORT.read_text(encoding="utf-8")

    for needle in (
            "25.350",            # the Pareto target's distance off the circle
            "9.699",             # best pinch while the gates pass
            "40.599",            # best O4 while the pinch passes
            "53.664",            # real pad-to-pad pinch, Left
            "53.484",            # real pad-to-pad pinch, Right
            "59.845",            # the committed bone-tail figure, reproduced
            "34.683",            # local X vs the driven hinge
            "87.686",            # O4 as the gate reads it
            "61.927",            # O4 against the driven hinge
            "6071c3ee54837bc4c3b43c78d696280b20041b594b7884215dd66841a7b6bec1",
    ):
        assert needle in text, (
            f"docs/r14/ZYVRAX-HINGE-CANDIDATE.md no longer carries {needle!r}; "
            f"the report has drifted from the producer that measured it")

    assert "NO CANDIDATE" in text.upper(), (
        "the report must state plainly that no candidate was authored")


def test_the_report_never_claims_a_pinch_that_was_not_measured():
    """43.4472 is not a measurement, and a model 0.0000 is not a pinch
    result. Both are refused unless the sentence carrying them says so."""
    text = REPORT.read_text(encoding="utf-8")
    for line in text.splitlines():
        if "43.4472" in line:
            assert "not a measurement" in line.lower(), (
                f"43.4472 appears without being named as not a measurement: "
                f"{line!r}")
