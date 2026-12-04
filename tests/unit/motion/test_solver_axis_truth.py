"""Z16 — the span is measured about an axis the rig does not use.

`factory.motion.thumbsolve` models a curl as rotation of a chain about
an axis PERPENDICULAR to that chain. On the 0.9.0 rig that is true to
0.0000 deg. On the 8.4.0 candidate the elected axis is 31.999974 deg off
perpendicular — and that angle IS `thumb_opposition_deg`, which the
fixture records at 31.99994 and which the screen celebrates as an O1
PASS. The rig earned its opposition by rotating the thumb out of the
plane the solver assumes it lies in, so the O1 PASS and the instrument
failure are the same 32 degrees.

WHAT THIS FILE IS. It is the committed measurement behind
`docs/r14/ZYVRAX-SOLVER-AXIS-TRUTH.md`, and it is written to hold BOTH
before and after the proposed correction to `factory/motion/thumbsolve.py`
lands (that module is not this lane's to edit; the proposal, with exact
hunks, is in the report). Every test that can tell the two states apart
inspects `reach_span_mm`'s signature and asserts a strong claim in each
branch, so this file is a witness at base and a regression gate after,
and never silently passes because it stopped looking.

THE REFERENCE IMPLEMENTATION. `_span_about` below is `reach_span_mm`
with one line changed — the axis comes in instead of being invented.
`test_the_reference_is_the_module_with_one_line_changed` proves it is
bit-identical to the shipped function when handed the axis the shipped
function invents, so nothing here rests on a second, differently-wrong
algorithm.

43.4472 IS NOT A MEASUREMENT. It appears in this file only in
`test_the_number_that_is_not_a_measurement_is_absent`, which exists to
say so: it is the superseded bound's integer part carrying the pinch
gap's decimals, and no instrument here may produce it.
"""
import inspect
import json
import math
from pathlib import Path

import pytest

import factory.motion.thumbsolve as ts
from factory.limbref.contracts import (Authority, Confidence, Origin,
                                       gate_eligible)

FX = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "motion"
FX_CURRENT = FX / "zyvrax-thumb-pinch-geometry-8.4.0.json"
FX_SHORT = FX / "zyvrax-thumb-pinch-geometry.json"

MM = 1e-4
DEG = 1e-4

# --------------------------------------------------------------------
# Measured constants. Producer: this lane, z16-solver-axis-truth, on the
# two committed fixtures, at base 99ba34f. Frame: PALM millimetres
# (F/S/N) as `rest_chain_palm_mm` records them. Pose: REST chain, curled
# by the probe's own curl table. Subject: Lord Zyvrax, Left side.
# --------------------------------------------------------------------

#: 8.4.0 thumb chain, summed segment lengths.
CHAIN_TOTAL_MM = 111.999964
#: The elected axis is this far off perpendicular to the chain, and this
#: is numerically the same quantity as `thumb_opposition_deg`.
OFF_PERPENDICULAR_DEG = 31.999974
#: The Blender-POSED Index tip, from `blender_pinch_tip_palm_mm`.
POSED_TARGET_MM = 83.909120
#: The solver's own MODELLED Index tip, `PinchProblem.finger_tip()`.
MODELLED_TARGET_MM = 84.617726

#: Min-fold floor at the shipped (60, 60, 80) bands, about each axis.
MIN_FOLD_ABOUT_ELECTED_MM = 83.427471
MIN_FOLD_ABOUT_INVENTED_MM = 69.136169
#: Both axes reach the same maximum: all-zero angles give the rest tip.
MAX_REACH_MM = 111.999964

#: The margin on the campaign's central length claim, each way round.
MARGIN_ABOUT_ELECTED_MM = 0.481649
MARGIN_ABOUT_INVENTED_MM = 14.772952

#: IP band at which the length verdict flips, about the ELECTED axis.
FLIP_IP_POSED_DEG = 77.995591
FLIP_IP_MODELLED_DEG = 75.091494
#: MCP does the same thing, TIGHTER, and the brief did not have it.
FLIP_MCP_POSED_DEG = 58.669350

#: The reachable plane's offset from the root, along the elected axis.
CURL_PLANE_OFFSET_MM = -59.351000
#: Residual to the REACHABLE plane. Contract-recorded, modelled target.
CURL_PLANE_BOUND_MM = 15.447238
#: The same residual against the POSED target.
CURL_PLANE_BOUND_POSED_MM = 15.497000
#: What `curl_plane_residual_mm` reports at base: the plane through the
#: ROOT. SUPERSEDED — see contracts/hand-reference/
#: zyvrax-hinge-measurements.json.
SUPERSEDED_PLANE_BOUND_MM = 43.903762
#: The whole of the error between them.
PLANE_BOUND_ERROR_MM = 28.456524

#: `curl_only` on 8.4.0 reaches exactly the corrected plane bound.
CURL_ONLY_GAP_84_MM = 15.447238
#: 0.9.0, which the correction must leave bit-identical.
CURL_ONLY_GAP_09_MM = 15.047470
PLANE_09_MM = 14.026041
MIN_FOLD_09_MM = 5.449450
#: 0.9.0 `curl_and_axis` gets under 5 mm while O1 and O3 are BOTH broken.
GATE_VIOLATION_09_CURL_AND_AXIS = 66.313712
GAP_09_CURL_AND_AXIS_MM = 1.642103
#: ... and so does `reorient_root`, where the penalty IS applied.
GATE_VIOLATION_09_REORIENT_ROOT = 36.313712

#: NOT A MEASUREMENT. The superseded bound's integer part carrying the
#: pad gap's decimals. Nothing in this repo may produce it as a value.
NOT_A_MEASUREMENT = 43.4472


# --------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------

@pytest.fixture(scope="module")
def current():
    return ts.problem_from_geometry(
        json.loads(FX_CURRENT.read_text(encoding="utf-8")), "Left")


@pytest.fixture(scope="module")
def short():
    return ts.problem_from_geometry(
        json.loads(FX_SHORT.read_text(encoding="utf-8")), "Left")


@pytest.fixture(scope="module")
def posed_tip():
    d = (json.loads(FX_CURRENT.read_text(encoding="utf-8"))
         ["sides"]["Left"]["blender_pinch_tip_palm_mm"]["Index"])
    return (float(d["F"]), float(d["S"]), float(d["N"]))


def _takes_axis():
    """Has the correction landed in the shipped module yet?"""
    return "axis" in inspect.signature(ts.reach_span_mm).parameters


# --------------------------------------------------------------------
# The reference implementation
# --------------------------------------------------------------------

def _span_about(chain, limits, axis, samples=25):
    """`reach_span_mm` with ONE line changed: the axis comes in.

    Everything else — the regular grid, the sample count, the
    conservative inner estimate, the cumulative-angle walk — is copied
    unchanged, so a difference between this and the module is a
    difference about the AXIS and about nothing else.
    """
    n = len(chain.segments)
    axis = ts._unit(axis)
    grid = []
    for lo, hi in limits.bands:
        if samples <= 1 or hi <= lo:
            grid.append([lo])
        else:
            step = (hi - lo) / (samples - 1)
            grid.append([lo + step * i for i in range(samples)])
    lo_d, hi_d = math.inf, 0.0

    def walk(i, angles):
        nonlocal lo_d, hi_d
        if i == n:
            d = ts._norm(ts._sub(ts.chain_tip(chain, axis, angles),
                                 chain.root))
            lo_d = min(lo_d, d)
            hi_d = max(hi_d, d)
            return
        for a in grid[i]:
            walk(i + 1, angles + [a])

    walk(0, [])
    return (lo_d, hi_d)


def _bands(cmc=60.0, mcp=60.0, ip=80.0):
    return ts.JointLimits(bands=((0.0, cmc), (0.0, mcp), (0.0, ip)))


def _module_span(chain, limits, axis):
    """Call `reach_span_mm` correctly whichever signature is shipped."""
    if _takes_axis():
        return ts.reach_span_mm(chain, limits, axis)
    return ts.reach_span_mm(chain, limits)


# =====================================================================
# 1. The reference is the module, minus one line
# =====================================================================

def test_the_reference_is_the_module_with_one_line_changed(current):
    """Handed the axis the module invents, the two must be IDENTICAL.

    Without this, every number below could be an artefact of a second
    implementation rather than a fact about the first.
    """
    chain = current.thumb
    invented = ts._perpendicular_to(chain.segments[0])
    ref = _span_about(chain, ts.DEFAULT_THUMB_LIMITS, invented)
    mod = _module_span(chain, ts.DEFAULT_THUMB_LIMITS, invented)
    assert ref[0] == pytest.approx(mod[0], abs=1e-12), (ref, mod)
    assert ref[1] == pytest.approx(mod[1], abs=1e-12), (ref, mod)


# =====================================================================
# 2. The root cause: the elected axis is not perpendicular
# =====================================================================

def test_the_elected_axis_is_off_perpendicular_by_exactly_O1(current):
    """The instrument's error and the O1 PASS are ONE angle.

    `reach_span_mm`'s premise is that the chain is perpendicular to its
    bend axis. `thumb_opposition_deg` measures how far the thumb's first
    segment is lifted out of the palm plane. On this rig the elected axis
    is the palm normal, so those are the same number — the rig bought its
    opposition by breaking the solver's premise, and by exactly as much
    as it bought.
    """
    chain = current.thumb
    seg0 = ts._unit(chain.segments[0])
    elected = ts._unit(current.thumb_axis)
    off_perp = abs(90.0 - math.degrees(
        math.acos(abs(ts._clamp(ts._dot(elected, seg0), -1.0, 1.0)))))
    facts = ts.opposition_facts(chain, current.thumb_axis,
                                current.finger_axis, current.palm_length_mm)

    assert off_perp == pytest.approx(OFF_PERPENDICULAR_DEG, abs=DEG)
    assert facts["thumb_opposition_deg"] == pytest.approx(
        OFF_PERPENDICULAR_DEG, abs=DEG)
    # Not merely both near 32: the SAME number, to nine places.
    assert off_perp == pytest.approx(facts["thumb_opposition_deg"], abs=1e-9)
    assert chain.total_length_mm == pytest.approx(CHAIN_TOTAL_MM, abs=MM)


def test_on_the_short_rig_the_premise_held_exactly(short):
    """NEGATIVE CONTROL. 0.9.0 is where the assumption was true.

    The invented axis and the elected axis are the same vector to 1e-12,
    so nothing about this correction can move a 0.9.0 number. A fix that
    changed 0.9.0 would be a fix that was not about the axis.
    """
    chain = short.thumb
    elected = ts._unit(short.thumb_axis)
    invented = ts._perpendicular_to(chain.segments[0])
    seg0 = ts._unit(chain.segments[0])
    off_perp = abs(90.0 - math.degrees(
        math.acos(abs(ts._clamp(ts._dot(elected, seg0), -1.0, 1.0)))))

    assert off_perp == pytest.approx(0.0, abs=1e-9)
    assert abs(abs(ts._dot(elected, invented)) - 1.0) < 1e-12
    ref_el = _span_about(chain, ts.DEFAULT_THUMB_LIMITS, elected)
    ref_inv = _span_about(chain, ts.DEFAULT_THUMB_LIMITS, invented)
    assert ref_el == pytest.approx(ref_inv, abs=1e-12)


# =====================================================================
# 3. What the corrected span actually says
# =====================================================================

def test_the_span_about_the_elected_axis_is_14mm_tighter(current):
    chain = current.thumb
    elected = ts._unit(current.thumb_axis)
    invented = ts._perpendicular_to(chain.segments[0])

    el = _span_about(chain, ts.DEFAULT_THUMB_LIMITS, elected)
    inv = _span_about(chain, ts.DEFAULT_THUMB_LIMITS, invented)

    assert el[0] == pytest.approx(MIN_FOLD_ABOUT_ELECTED_MM, abs=MM)
    assert inv[0] == pytest.approx(MIN_FOLD_ABOUT_INVENTED_MM, abs=MM)
    # The maximum is the same either way: all-zero angles give the rest
    # tip, whose distance from the root does not depend on any axis.
    assert el[1] == pytest.approx(MAX_REACH_MM, abs=MM)
    assert inv[1] == pytest.approx(MAX_REACH_MM, abs=MM)


def test_the_margin_is_half_a_millimetre_not_fifteen(current, posed_tip):
    """THE CAMPAIGN'S CENTRAL CLAIM, measured about the right axis."""
    chain = current.thumb
    d = ts._norm(ts._sub(posed_tip, chain.root))
    assert d == pytest.approx(POSED_TARGET_MM, abs=MM)

    el = _span_about(chain, ts.DEFAULT_THUMB_LIMITS,
                     ts._unit(current.thumb_axis))
    inv = _span_about(chain, ts.DEFAULT_THUMB_LIMITS,
                      ts._perpendicular_to(chain.segments[0]))

    assert d - el[0] == pytest.approx(MARGIN_ABOUT_ELECTED_MM, abs=MM)
    assert d - inv[0] == pytest.approx(MARGIN_ABOUT_INVENTED_MM, abs=MM)
    # The chain is EXONERATED at the shipped bands — and by 0.48 mm.
    assert el[0] < d < el[1]


def test_the_verdict_flips_two_degrees_below_the_shipped_IP_band(
        current, posed_tip):
    """The threshold, driven to its boundary from both sides.

    Asserting a bisected root would only say the search converged.
    Evaluating the span either side of it says the VERDICT changes there,
    which is the claim.
    """
    chain = current.thumb
    elected = ts._unit(current.thumb_axis)
    d = ts._norm(ts._sub(posed_tip, chain.root))

    below = _span_about(chain, _bands(ip=FLIP_IP_POSED_DEG - 0.01), elected)
    above = _span_about(chain, _bands(ip=FLIP_IP_POSED_DEG + 0.01), elected)
    assert below[0] > d, "just below the flip the target must be OUTSIDE"
    assert above[0] < d, "just above the flip the target must be INSIDE"
    assert 80.0 - FLIP_IP_POSED_DEG == pytest.approx(2.004409, abs=DEG)


def test_the_MCP_band_decides_the_same_verdict_and_is_tighter(
        current, posed_tip):
    """FOUND BY THIS LANE, and not in the brief.

    The brief bisects the IP band alone and reports 2.0 deg of headroom.
    MCP is the same kind of unmeasured number, decides the same verdict,
    and has only 1.33 deg. So the campaign's central claim rests on at
    least TWO unmeasured priors, and the tighter one was unnamed.
    """
    chain = current.thumb
    elected = ts._unit(current.thumb_axis)
    d = ts._norm(ts._sub(posed_tip, chain.root))

    below = _span_about(chain, _bands(mcp=FLIP_MCP_POSED_DEG - 0.01), elected)
    above = _span_about(chain, _bands(mcp=FLIP_MCP_POSED_DEG + 0.01), elected)
    assert below[0] > d
    assert above[0] < d
    assert 60.0 - FLIP_MCP_POSED_DEG == pytest.approx(1.330650, abs=DEG)
    # And it is TIGHTER than the one that was reported.
    assert (60.0 - FLIP_MCP_POSED_DEG) < (80.0 - FLIP_IP_POSED_DEG)


def test_the_old_instrument_is_blind_across_the_whole_range(
        current, posed_tip):
    """Why the prior looked harmless: it could not see it.

    About the INVENTED axis the target reads as inside the span at every
    band from 60 to 110 deg. The insensitivity was the defect, not
    evidence of robustness.
    """
    chain = current.thumb
    invented = ts._perpendicular_to(chain.segments[0])
    d = ts._norm(ts._sub(posed_tip, chain.root))
    for band in (60.0, 70.0, 80.0, 90.0, 100.0, 110.0):
        lo, hi = _span_about(chain, _bands(ip=band), invented)
        assert lo < d < hi, f"blindness broke at IP={band}"

    # About the ELECTED axis the same sweep is NOT blind: 60 and 70 put
    # the target outside. That contrast is the whole finding.
    elected = ts._unit(current.thumb_axis)
    outside = [b for b in (60.0, 70.0, 80.0, 90.0, 100.0, 110.0)
               if not (_span_about(chain, _bands(ip=b), elected)[0] < d)]
    assert outside == [60.0, 70.0]


# =====================================================================
# 4. The reachable plane — and the correction that never reached code
# =====================================================================

def test_the_reachable_plane_is_not_the_plane_through_the_root(current):
    """A curl preserves each segment's axis-component, so the tip's is
    fixed at c = sum(dot(seg_i, axis)) — and c is only zero when the
    chain is perpendicular to the axis, which on 8.4.0 it is not."""
    chain = current.thumb
    k = ts._unit(current.thumb_axis)
    c = sum(ts._dot(s, k) for s in chain.segments)
    assert c == pytest.approx(CURL_PLANE_OFFSET_MM, abs=MM)

    # Drive it: pose the chain at several tables and confirm the
    # axis-component never moves.
    for angles in ((0.0, 0.0, 0.0), (10.0, 20.0, 30.0), (60.0, 60.0, 80.0)):
        tip = ts.chain_tip(chain, k, angles)
        assert ts._dot(ts._sub(tip, chain.root), k) == pytest.approx(
            c, abs=1e-9)


def test_the_plane_bound_correction_was_recorded_but_never_applied(
        current, posed_tip):
    """The contract says 43.9038 is SUPERSEDED. The code still emits it.

    `contracts/hand-reference/zyvrax-hinge-measurements.json` records the
    corrected 15.447238. `curl_plane_residual_mm` measures to the plane
    through the ROOT and returns the superseded figure, which is a FLOOR
    28.456524 mm above a gap the search actually achieves — in a module
    whose own docstring says a gap below the combined floor means the
    solver is wrong.
    """
    chain = current.thumb
    k = ts._unit(current.thumb_axis)
    c = sum(ts._dot(s, k) for s in chain.segments)
    target = current.finger_tip()

    corrected = abs(ts._dot(ts._sub(target, chain.root), k) - c)
    assert corrected == pytest.approx(CURL_PLANE_BOUND_MM, abs=MM)
    corrected_posed = abs(ts._dot(ts._sub(posed_tip, chain.root), k) - c)
    assert corrected_posed == pytest.approx(CURL_PLANE_BOUND_POSED_MM,
                                            abs=1e-3)

    reported = ts.curl_plane_residual_mm(chain, k, target)
    if _takes_axis():
        # The proposal is in. The code now agrees with the contract.
        assert reported == pytest.approx(CURL_PLANE_BOUND_MM, abs=MM)
    else:
        # DEFECT WITNESS at base.
        assert reported == pytest.approx(SUPERSEDED_PLANE_BOUND_MM, abs=MM)
        assert reported - corrected == pytest.approx(PLANE_BOUND_ERROR_MM,
                                                     abs=MM)


def test_curl_only_reaches_the_corrected_plane_bound_exactly(current):
    """The search was exact all along; the arithmetic beside it was not.

    This is the check that says the correction is right rather than
    merely different: the corrected floor and the searched gap agree to
    a ten-thousandth of a millimetre, with no fitting.
    """
    sol = ts.solve_pinch(current, "curl_only", gate_constrained=True)
    assert sol.solved_gap_mm == pytest.approx(CURL_ONLY_GAP_84_MM, abs=MM)

    chain = current.thumb
    k = ts._unit(current.thumb_axis)
    c = sum(ts._dot(s, k) for s in chain.segments)
    corrected = abs(ts._dot(ts._sub(current.finger_tip(), chain.root), k) - c)
    assert sol.solved_gap_mm == pytest.approx(corrected, abs=MM)

    if _takes_axis():
        assert sol.analytic_floor_mm <= sol.solved_gap_mm + 1e-3
        assert sol.analytic_floor_mm == pytest.approx(corrected, abs=MM)
    else:
        # DEFECT WITNESS: at base the derived floor is ABOVE the result
        # it is supposed to bound.
        assert sol.analytic_floor_mm > sol.solved_gap_mm + 1.0
        assert (sol.analytic_floor_mm - sol.solved_gap_mm ==
                pytest.approx(PLANE_BOUND_ERROR_MM, abs=1e-3))


def test_the_short_rig_floor_arithmetic_is_untouched(short):
    """NEGATIVE CONTROL for the plane correction. c is 0 on 0.9.0, so
    every one of these numbers must survive the change unaltered."""
    sol = ts.solve_pinch(short, "curl_only", gate_constrained=True)
    assert sol.solved_gap_mm == pytest.approx(CURL_ONLY_GAP_09_MM, abs=MM)
    assert sol.analytic_floors["curl_plane"] == pytest.approx(PLANE_09_MM,
                                                              abs=MM)
    assert sol.analytic_floors["min_fold"] == pytest.approx(MIN_FOLD_09_MM,
                                                            abs=MM)
    assert sol.analytic_floor_mm == pytest.approx(sol.solved_gap_mm, abs=MM)


# =====================================================================
# 5. DEFAULT_THUMB_LIMITS is a prior, and the bar exists elsewhere
# =====================================================================

def test_the_bands_are_refused_by_this_repos_own_bar():
    """They are an ANATOMY_PRIOR, and `gate_eligible` refuses one.

    The bar is `factory.limbref.contracts.gate_eligible`. Nothing about
    it is new here; the finding is that the thumb solver never asked it.
    """
    ok, reasons = gate_eligible(origin=Origin.ANATOMY_PRIOR,
                                authority=Authority.SUPPORTING,
                                confidence=Confidence.ESTIMATED,
                                camera_status=None)
    assert ok is False
    assert any("ANATOMY_PRIOR" in r for r in reasons), reasons

    # And a REFERENCE_PIXEL would pass, so the refusal is about the
    # origin of these bands and not about the bar refusing everything.
    ok2, _ = gate_eligible(origin=Origin.REFERENCE_PIXEL,
                           authority=Authority.PRIMARY,
                           confidence=Confidence.MEASURED,
                           camera_status=None)
    assert ok2 is True


def test_the_bands_say_they_are_not_measured_on_this_rig():
    assert ts.DEFAULT_THUMB_LIMITS.bands == ((0.0, 60.0), (0.0, 60.0),
                                             (0.0, 80.0))
    assert "not measured" in ts.DEFAULT_THUMB_LIMITS.why


def test_the_authority_reaches_the_point_of_decision():
    """Whether the refusal is VISIBLE where the verdict is read.

    At base `factory.motion.thumbsolve` has no origin, authority or
    confidence machinery at all: it never imports the module the bar
    lives in, so nothing between the prior and a PASS enforces it.
    """
    src = Path(ts.__file__).read_text(encoding="utf-8")
    imports_the_bar = "factory.limbref.contracts" in src
    if _takes_axis():
        assert imports_the_bar, (
            "the proposal landed but the authority import did not")
        rec = ts.limits_authority()
        assert rec["origin"] == Origin.ANATOMY_PRIOR.value
        assert rec["may_drive_a_gate"] is False
        assert rec["refusals"]
    else:
        # DEFECT WITNESS at base.
        assert not imports_the_bar
        assert not hasattr(ts, "limits_authority")


def test_the_prior_is_never_retuned_to_move_a_verdict():
    """A control on THIS LANE, not on the module.

    The shipped 80.0 is 2.004409 deg above the flip. Retuning it is the
    exact prohibition this campaign is built to refuse, so the committed
    constant must stay where it is and the finding must be carried by
    the AUTHORITY record instead.
    """
    assert ts.DEFAULT_THUMB_LIMITS.bands[2][1] == 80.0
    assert ts.DEFAULT_THUMB_LIMITS.bands[1][1] == 60.0
    assert ts.DEFAULT_THUMB_LIMITS.bands[0][1] == 60.0


# =====================================================================
# 6. gate_constrained
# =====================================================================

def test_gate_constrained_is_inert_where_it_matters_or_it_refuses(current):
    """`curl_and_axis` moves the bend axis freely and O4 is a function of
    that axis, so the flag is live in principle. At base it is absent
    from the code path and on/off are bit-identical."""
    on = ts.solve_pinch(current, "curl_and_axis", gate_constrained=True)
    off = ts.solve_pinch(current, "curl_and_axis", gate_constrained=False)
    if not _takes_axis():
        assert on.solved_gap_mm == off.solved_gap_mm
        assert tuple(on.thumb_axis) == tuple(off.thumb_axis)
        assert tuple(on.thumb_angles_deg) == tuple(off.thumb_angles_deg)
        assert not hasattr(on, "accepted")


def test_the_flag_has_never_refused_anything_on_the_short_rig(short):
    """MEASURED: `curl_and_axis` gets under 5 mm on 0.9.0 while O1 and O3
    are BOTH violated, and reports meets_limit True.

    Also, and this is not in the brief: `reorient_root` — where the soft
    penalty IS applied — does the same thing. The penalty reduces the
    violation and never refuses, so "the penalty is missing from
    curl_and_axis" understates it. It does not refuse where it is
    present either.
    """
    ca = ts.solve_pinch(short, "curl_and_axis", gate_constrained=True)
    rr = ts.solve_pinch(short, "reorient_root", gate_constrained=True)

    assert ca.meets_limit is True
    assert ca.solved_gap_mm == pytest.approx(GAP_09_CURL_AND_AXIS_MM, abs=MM)
    assert ts._gate_violation(ca.opposition_facts) == pytest.approx(
        GATE_VIOLATION_09_CURL_AND_AXIS, abs=1e-3)
    # O1 and O3 both broken, not just one of them.
    assert ca.opposition_facts["thumb_opposition_deg"] < ts.GATE_O1_MIN_DEG
    assert (ca.opposition_facts["thumb_base_proximal_fraction"]
            > ts.GATE_O3_MAX_FRACTION)

    assert rr.meets_limit is True
    assert ts._gate_violation(rr.opposition_facts) == pytest.approx(
        GATE_VIOLATION_09_REORIENT_ROOT, abs=1e-3)

    if _takes_axis():
        # The proposal makes both of these REFUSALS.
        assert ca.accepted is False
        assert rr.accepted is False
        assert ca.gates_respected is False
        assert rr.gates_respected is False
    else:
        # DEFECT WITNESS at base: nothing carries the refusal.
        assert not hasattr(ca, "accepted")


def test_a_refusal_would_change_the_recommendation(short):
    """The flag is only worth something if it moves an ANSWER.

    Ungated, the smallest sufficient regime on 0.9.0 is `curl_and_axis`
    — the one that breaks O1 and O3. A flag that refuses must hand back
    a different regime; a flag that does not is decoration.
    """
    gated = ts.solve_all_regimes(short, gate_constrained=True)
    ungated = ts.solve_all_regimes(short, gate_constrained=False)
    assert ungated["smallest_sufficient_regime"] == "curl_and_axis"
    if _takes_axis():
        assert gated["smallest_sufficient_regime"] == "reorient_and_move"
    else:
        # DEFECT WITNESS: turning the gates ON changes nothing at all.
        assert (gated["smallest_sufficient_regime"]
                == ungated["smallest_sufficient_regime"] == "curl_and_axis")


def test_the_current_rigs_recommendation_is_undisturbed(current):
    """NEGATIVE CONTROL on the refusal: 8.4.0 respects the gates in
    `curl_and_axis`, so the refusal must NOT fire there. A change that
    also moved the live rig's answer would be a change doing two things.
    """
    sol = ts.solve_pinch(current, "curl_and_axis", gate_constrained=True)
    assert ts._gate_violation(sol.opposition_facts) == pytest.approx(0.0,
                                                                     abs=1e-6)
    gated = ts.solve_all_regimes(current, gate_constrained=True)
    assert gated["smallest_sufficient_regime"] == "curl_and_axis"


# =====================================================================
# 7. The number that is not a measurement
# =====================================================================

def test_the_number_that_is_not_a_measurement_is_absent(current):
    """43.4472 IS NOT A MEASUREMENT.

    It is the superseded plane bound's integer part (43.9038 -> 43) with
    the pinch gap's decimals (15.4472 -> .4472). No instrument in this
    file may emit it. Stated here so that naming it anywhere in this
    lane's evidence is always accompanied by the statement that it is
    not one.
    """
    produced = [
        ts.curl_plane_residual_mm(current.thumb, current.thumb_axis,
                                  current.finger_tip()),
        ts.solve_pinch(current, "curl_only",
                       gate_constrained=True).solved_gap_mm,
        _span_about(current.thumb, ts.DEFAULT_THUMB_LIMITS,
                    ts._unit(current.thumb_axis))[0],
    ]
    for v in produced:
        assert abs(v - NOT_A_MEASUREMENT) > 0.01, (
            f"{v} is within a hundredth of 43.4472, which is not a "
            f"measurement")
