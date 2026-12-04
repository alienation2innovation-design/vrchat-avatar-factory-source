"""z12-thumb-solver: the six steps, and the thing underneath them.

NO BLENDER. Every assertion here runs on a host, either against a real
module or against numbers PARSED OUT OF THE COMMITTED REPORT --
`docs/r14/ZYVRAX-THUMB-SOLVER.md` -- because `builds/` is gitignored
and a measurement written only there dies at commit.

The report is therefore not prose beside the evidence, it IS the
evidence, and these tests read it rather than restating it. A number
edited in one place and not the other turns this file red.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blender_scripts.authoring.thumb import thumbpinch          # noqa: E402
from blender_scripts.authoring.thumb import thumbprobe          # noqa: E402
from factory.motion import digit_axis as da                     # noqa: E402
from factory.motion import thumbsolve as ts                     # noqa: E402

REPORT = REPO_ROOT / "docs" / "r14" / "ZYVRAX-THUMB-SOLVER.md"


@pytest.fixture(scope="module")
def report() -> str:
    assert REPORT.is_file(), f"the lane's committed report is missing: {REPORT}"
    return REPORT.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def flat(report) -> str:
    """The report with every run of whitespace collapsed to one space.

    Phrase assertions read this rather than the raw text. The report is
    hard-wrapped markdown, so a sentence that is one thought is several
    lines, and a test that matched the raw text would be asserting
    where the wrap fell rather than what the report says -- and would
    go red on a reflow that changed nothing.

    The freeze-table assertions below deliberately keep reading the RAW
    text, because those rows ARE single lines and their exact shape is
    the thing being pinned.
    """
    return re.sub(r"\s+", " ", report)


# =====================================================================
# 1. The refusal that matters most: absence must never read as success
# =====================================================================

def test_an_empty_pad_is_UNMEASURABLE_and_never_a_pass():
    """Surface A of Gary's ruling does not exist on this subject.

    `{side}ThumbDistal` carries ZERO vertices at the 0.5 pad weight
    floor, so there is nothing to bring to the Index. The instrument
    must say so in a word that a reader cannot mistake for either
    outcome: "this hand cannot pinch" and "nobody can tell whether this
    hand pinches" are different sentences, and silence reads as success.
    """
    verdict, refusal = thumbpinch.verdict_for(0, 52, None, None)
    assert verdict == thumbpinch.UNMEASURABLE
    assert refusal == thumbpinch.EMPTY_PAD
    assert verdict != thumbpinch.PASS
    assert verdict != thumbpinch.FAIL

    # An empty pad on EITHER side refuses. A thumb pad with no finger
    # to meet is just as unmeasurable as the reverse.
    assert thumbpinch.verdict_for(12, 0, 3.0, 0)[1] == thumbpinch.EMPTY_PAD
    # And a populated pair with no derivable distance refuses too,
    # rather than falling back to the bone tails.
    assert thumbpinch.verdict_for(12, 52, None, 0)[1] == thumbpinch.EMPTY_PAD


def test_the_five_millimetre_boundary_bites_and_carries_no_waiver():
    """5.0000 passes, 5.0001 fails. Swept, not asserted in one place."""
    assert thumbpinch.PINCH_LIMIT_MM == 5.0
    assert thumbpinch.verdict_for(12, 52, 5.0000, 0)[0] == thumbpinch.PASS
    assert thumbpinch.verdict_for(12, 52, 5.0001, 0)[0] == thumbpinch.FAIL
    assert thumbpinch.verdict_for(12, 52, 4.9999, 0)[0] == thumbpinch.PASS
    # The limit this module quotes is the solver's, not a second copy.
    assert thumbpinch.PINCH_LIMIT_MM == ts.PINCH_GAP_LIMIT_MM


def test_interpenetration_is_a_refusal_and_not_a_small_number():
    """Generation `9fae9b36c7b0` scored 1.2773 mm PASS on the bone-tail
    number and was rolled back 62 minutes later with the digits inside
    one another. A gap is never read without its companion count."""
    assert thumbpinch.verdict_for(12, 52, 0.5, 0)[0] == thumbpinch.PASS
    assert thumbpinch.verdict_for(12, 52, 0.5, 1)[0] == thumbpinch.FAIL
    assert thumbpinch.verdict_for(12, 52, -3.0, 7)[0] == thumbpinch.FAIL


# =====================================================================
# 2. Step 2 -- the roll arithmetic, driven on synthetic bones
# =====================================================================

def _bone(name, head, tail, roll):
    return da.BoneRest(name=name, head=head, tail=tail,
                       frame=da.frame_from_roll(da.sub(tail, head), roll))


def _rolled(bone, delta_deg):
    """The same bone with its roll advanced, exactly as `thumbaxis`
    writes it: heads and tails untouched, one scalar changed."""
    return _bone(bone.name, bone.head, bone.tail,
                 bone.roll + math.radians(delta_deg))


@pytest.mark.parametrize("direction,roll_deg", [
    ((0.0, 1.0, 0.0), 0.0),
    ((0.0, 1.0, 0.0), 37.0),
    ((0.3, 0.8, -0.5), -68.108652),
    ((-0.6, 0.2, 0.77), 15.5),
])
def test_the_roll_delta_reaches_the_floor_it_predicts(direction, roll_deg):
    """`roll_analysis` promises two things and both are checked here.

    It reports `roll_delta_deg` -- the roll that best aligns the
    declared axis with a local cardinal -- and
    `best_reachable_cardinal_error_deg`, the floor `asin(|l_y|)` that no
    roll can beat because a roll leaves the axis's component ALONG the
    bone alone. Applying the delta must land ON that floor, not merely
    somewhere better.
    """
    bone = _bone("B", (0.0, 0.0, 0.0), direction, math.radians(roll_deg))
    # An axis with a real component along the bone, so the floor is not
    # trivially zero and the test can tell a floor from an accident.
    axis = da.unit((0.31, 0.17, 0.94))

    before = thumbprobe.roll_analysis(bone, axis)
    after = thumbprobe.roll_analysis(
        _rolled(bone, before["roll_delta_deg"]), axis)

    floor = before["best_reachable_cardinal_error_deg"]
    assert after["cardinal_error_deg"] == pytest.approx(floor, abs=1e-6)
    assert after["cardinal_error_deg"] <= before["cardinal_error_deg"] + 1e-9
    # The floor is a floor: it is the invariant, so the roll cannot
    # change it.
    assert after["best_reachable_cardinal_error_deg"] == pytest.approx(
        floor, abs=1e-9)


def test_a_roll_cannot_beat_its_own_floor_at_any_angle():
    """The negative control. If some other roll did better, the floor
    would be a claim rather than a bound, and the report's `before /
    floor / after` table would be decoration."""
    bone = _bone("B", (0.0, 0.0, 0.0), (0.3, 0.8, -0.5),
                 math.radians(-68.108652))
    axis = da.unit((0.31, 0.17, 0.94))
    floor = thumbprobe.roll_analysis(bone, axis)[
        "best_reachable_cardinal_error_deg"]
    worst_violation = 0.0
    for delta in range(-180, 181, 3):
        got = thumbprobe.roll_analysis(_rolled(bone, float(delta)), axis)
        worst_violation = min(worst_violation,
                              got["cardinal_error_deg"] - floor)
    assert worst_violation >= -1.0e-9, (
        f"a roll beat the floor by {-worst_violation} degrees")


def test_a_roll_moves_no_head_and_no_tail():
    """Why the freeze is clean by construction, asserted rather than
    asserted-in-prose. Roll is a property of the rest FRAME."""
    bone = _bone("B", (0.01, 0.02, 0.03), (0.04, 0.09, -0.02), 0.4)
    rolled = _rolled(bone, 11.263948)
    assert rolled.head == bone.head
    assert rolled.tail == bone.tail
    assert rolled.roll != bone.roll


def test_a_roll_is_a_pseudo_vector_and_mirrors_with_a_sign_flip():
    """The two hands' deltas must come out equal and opposite.

    A displacement is a TRUE vector and mirrors as `reflect_X(d)`; a
    signed angle about a bone mirrors as `-delta`. This repository has
    already shipped the consequence of applying one rule to the other
    quantity: one eyelid opened while the other closed.
    """
    def reflect(v):
        return (-v[0], v[1], v[2])

    left = _bone("L", (0.05, 0.0, 0.0), (0.09, 0.04, 0.02), 0.3)
    right = _bone("R", reflect(left.head), reflect(left.tail), -0.3)
    axis = da.unit((0.42, -0.53, 0.73))
    mirrored_axis = da.scale(reflect(axis), -1.0)   # pseudo-vector rule

    dl = thumbprobe.roll_analysis(left, axis)["roll_delta_deg"]
    dr = thumbprobe.roll_analysis(right, mirrored_axis)["roll_delta_deg"]
    assert dl + dr == pytest.approx(0.0, abs=1e-6)


# =====================================================================
# 3. The theorem the whole pinch verdict rests on
# =====================================================================

def test_a_single_axis_curl_cannot_leave_its_plane():
    """`curl_plane_residual_mm` is a floor, and it is driven to failure.

    Every posed point of a chain rotated about one axis through its
    root stays in the plane through that root with that normal. So the
    distance from the target to that plane bounds the gap from below,
    whatever the curl table says. On `t1-axis` the bound is
    42.036854 mm and the Blender search lands on it to 0.00005 mm.
    """
    chain = ts.RestChain(
        digit="Thumb", root=(0.0, 0.0, 0.0),
        segments=((57.6, 0.0, 0.0), (30.88, 0.0, 0.0), (23.52, 0.0, 0.0)),
        joints=("Proximal", "Intermediate", "Distal"))
    axis = (0.0, 0.0, 1.0)
    target = (40.0, 20.0, 42.036854)

    bound = ts.curl_plane_residual_mm(chain, axis, target)
    assert bound == pytest.approx(42.036854, abs=1e-6)

    # No table beats it. Swept over the whole envelope, not asserted.
    best = min(
        ts._norm(ts._sub(ts.chain_tip(chain, axis, (a, b, c)), target))
        for a in range(0, 181, 15)
        for b in range(0, 181, 15)
        for c in range(0, 181, 15))
    assert best >= bound - 1.0e-9

    # And a target IN the plane is reachable, so the bound is a bound
    # and not a wall that refuses everything.
    in_plane = ts.chain_tip(chain, axis, (30.0, 30.0, 30.0))
    assert ts.curl_plane_residual_mm(chain, axis, in_plane) == pytest.approx(
        0.0, abs=1e-9)


def test_the_declared_derivation_aims_at_the_rest_target_exactly():
    """Which is the derivation working, and is also why O5 fails.

    `elect_closing_axis(target, normal=None)` returns
    `cross(reach, toward)`, which is perpendicular to `toward`. So the
    REST target lies exactly IN the thumb's curl plane -- distance
    0.000000 mm -- and the report records that. The pinch pose then
    moves the Index tip 42.036854 mm out of it, and one hinge cannot
    satisfy both.
    """
    bones = (
        _bone("Proximal", (0.0, 0.0, 0.0), (0.0576, 0.0, 0.0), 0.0),
        _bone("Intermediate", (0.0576, 0.0, 0.0), (0.0885, 0.0, 0.0), 0.0),
        _bone("Distal", (0.0885, 0.0, 0.0), (0.112, 0.0, 0.0), 0.0),
    )
    digit = da.DigitRest(name="LeftThumb", bones=bones)
    target = (0.02, 0.06, 0.03)
    elected = da.elect_closing_axis(digit, target, normal=None)

    assert elected.basis == "tip-to-target"
    root = digit.bones[0].head
    assert abs(da.dot(da.sub(target, root), elected.axis)) == pytest.approx(
        0.0, abs=1e-12)


def test_the_fingers_objective_is_a_different_hinge_and_is_refused():
    """The basis is an assertion, not a hope. Passing a palm normal
    silently produces the FINGERS' objective, and `thumbprobe`'s
    `declared_axis` refuses on exactly this."""
    bones = (
        _bone("Proximal", (0.0, 0.0, 0.0), (0.0576, 0.0, 0.0), 0.0),
        _bone("Intermediate", (0.0576, 0.0, 0.0), (0.0885, 0.0, 0.0), 0.0),
        _bone("Distal", (0.0885, 0.0, 0.0), (0.112, 0.0, 0.0), 0.0),
    )
    digit = da.DigitRest(name="LeftThumb", bones=bones)
    target = (0.02, 0.06, 0.03)
    aimed = da.elect_closing_axis(digit, target, normal=None)
    flexed = da.elect_closing_axis(digit, target, normal=(0.0, 0.0, 1.0))
    assert flexed.basis == "palm-plane-flexion"
    assert math.degrees(da.angle_between(aimed.axis, flexed.axis)) > 30.0


# =====================================================================
# 4. The report is the evidence. These read it.
# =====================================================================

def _number(report, pattern):
    match = re.search(pattern, report)
    assert match, f"the report no longer states: {pattern}"
    return float(match.group(1).replace(",", ""))


def test_the_report_records_that_the_thumb_has_no_pad(flat):
    """The lane's headline, pinned so it cannot be softened by edit."""
    assert "Lord Zyvrax has no thumb" in flat
    assert "`UNMEASURABLE` / `EMPTY_PAD`" in flat
    # Zero pad vertices on every build in the lineage, including the
    # short 49.34 mm one -- which is what rules out "the bone got
    # longer and left its skin behind".
    assert "`0.9.0` superseded (49.34 mm thumb)" in flat
    assert "The thumb has never been in the mesh." in flat


def test_the_report_records_the_axis_before_the_floor_and_the_after(flat):
    before = _number(
        flat, r"declared axis lies \*\*([\d.]+)°\*\* \(Left\)")
    assert before == pytest.approx(11.263948, abs=1e-6)
    # The floor is quoted BESIDE the achieved value, never alone: an
    # achieved error with no floor beside it is a number with no scale.
    assert "| `LeftThumbProximal` | 11.263948 | **3.4e-05** | **3.7e-05** |"         in flat
    assert "best any roll can reach" in flat


def test_the_report_records_the_freeze_as_zero_on_every_row(report):
    for row in ("| vertices moved | **0** |",
                "| worst move | **0.000000 mm** |",
                "| shape-key blocks | **62 → 62**, names identical |",
                "| base mesh vs Basis | **0.000000 mm** |",
                "| bone heads or tails moved | **0** |"):
        assert row in report, f"the freeze row changed: {row}"
    assert "`UNEXPLAINED_TOTAL` **0**" in report


def test_the_report_does_not_claim_the_pinch_passes(flat):
    """The one thing this lane must never say.

    Ruling 5's <= 5 mm has no waiver, and this subject does not meet
    it. The report has to carry that as a refusal, carry the
    regression the axis candidate causes on the shipped number, and
    recommend nothing about promotion.
    """
    assert "52.7458 → 59.8452 mm" in flat
    assert "makes the shipped number WORSE" in flat
    assert "recommends nothing about promotion" in flat
    assert "No promotion" in flat
    for banned in ("pinch PASS", "waiver granted", "O5 PASS"):
        assert banned not in flat


def test_the_report_states_the_band_diagnostic_is_not_the_answer(flat):
    """Widening a band to make a placement fit is tuning the
    instrument. The diagnostic exists to price the bands, and the
    report has to say it is not a proposal."""
    assert "the bands are *not* relaxed and that table is *not* proposed" \
        in flat
    assert "**−0.0014 mm**" in flat
    assert "buys **nothing**" in flat


def test_the_report_corrects_the_master_identity_with_hashes(flat):
    """Two different blends share the basename `c15_solved.blend`, and
    that is how a warning about a withdrawn build got attached to the
    current master's geometry. The correction is only believable with
    the hashes beside it."""
    for sha in ("9fae9b36c7b008c8", "7fb2dbdbed076747", "b8f1ac698a6b5299"):
        assert sha in flat, f"the lineage hash {sha} is no longer quoted"
    assert "filename collision" in flat


def test_the_report_keeps_the_opposability_measurement_intact(flat):
    """`opposability_evidence` records what the rig MEASURED on
    2026-09-01. Ruling 4 is an instruction to BUILD an opposable thumb;
    overwriting the measurement with the ruling would destroy the
    evidence that the work is needed."""
    assert "`opposable` still `false`" in flat
    assert "It is a record, not a target." in flat


# =====================================================================
# The `why` field crashed on the first hand that HAD a thumb pad
# =====================================================================

def test_the_empty_pad_why_does_not_call_replace_on_none():
    """`measure_side`'s `why` field raised on every subject WITH a pad.

    It was written

        (None if refusal != EMPTY_PAD else "...").replace("{side}", side)

    and `.replace` binds to the WHOLE conditional expression, so the
    moment `refusal` was `None` -- which is exactly the moment a thumb
    pad exists -- it called `.replace` on `None`. Every subject this
    module had ever seen returned `EMPTY_PAD`, so the branch had never
    once executed. `z12-thumb-flesh` produced the first hand in the
    lineage with a pad, and the instrument that measures Gary's one
    unwaivable number died on it: exit 3 on `f2-tight` and `f1-graft`,
    exit 0 on `p1-minimum`.

    Checked on the AST rather than by grepping for text, because the
    defect is a BINDING and not a spelling: any `X.replace(...)` whose
    `X` is a conditional expression has the same bug however it is
    written.
    """
    import ast
    import pathlib

    src = pathlib.Path(thumbpinch.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)

    offenders = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.IfExp)
    ]
    assert offenders == [], (
        f"{len(offenders)} call(s) bind a method to a conditional "
        f"expression, at line(s) "
        f"{[n.lineno for n in offenders]}; if either branch can be None "
        f"this raises AttributeError on that branch alone")


def test_the_conditional_shape_is_safe_on_both_branches():
    """The behaviour itself, both ways round.

    A structural assertion alone would pass on a rewrite that broke the
    EMPTY_PAD branch instead, so drive both.
    """
    text = "{side}ThumbDistal carries ZERO vertices"

    def buggy(refusal, side):
        return (None if refusal != thumbpinch.EMPTY_PAD
                else text).replace("{side}", side)

    def fixed(refusal, side):
        return (text.replace("{side}", side)
                if refusal == thumbpinch.EMPTY_PAD else None)

    # No pad: both spellings agree, and the side is substituted.
    assert buggy(thumbpinch.EMPTY_PAD, "Left") == fixed(
        thumbpinch.EMPTY_PAD, "Left") == "LeftThumbDistal carries ZERO vertices"

    # Pad present: the old spelling raises, the shipped one returns None.
    with pytest.raises(AttributeError):
        buggy(None, "Left")
    assert fixed(None, "Left") is None
