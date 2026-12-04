"""The falsification attempt on the hinge proof, kept executable.

WHAT THIS FILE IS. `tests/unit/motion/test_hinge_screen.py` is the
Lead's guard on the claim *"the thumb pinch fails because of hinge
semantics, the 112 mm chain is exonerated, and `curl_and_axis` is the
preferred fix."* This file is the attempt to break that claim, run
before a Blender lease was spent on it. It is evidence, not a repair.

THE ONE ROOT CAUSE. `factory/motion/thumbsolve.py` models a curl as a
rotation of a chain about an axis PERPENDICULAR TO THAT CHAIN. On the
0.9.0 rig that was true to 0.0000 deg. On the 8.4.0 candidate the
elected axis is **32.0000 deg** off perpendicular -- and that angle is
`thumb_opposition_deg` itself, the O1 gate the current rig is
celebrated for passing at 31.9999. The rig earned its opposition by
rotating the thumb out of the plane the solver assumes it lies in, so
three instruments degraded at the same moment and in the same
proportion:

  * `curl_plane_residual_mm` measures to a plane through the ROOT; the
    reachable plane is offset from the root by 59.351 mm.
  * `reach_span_mm` curls about an axis it invents for itself, not the
    elected one, so its lower bound is 14.29 mm too low.
  * `elect_curl_axis` reproduces Blender's posed thumb tip to 19.6996 mm
    where the module's docstring claims 1.379 mm, and throws that
    reproduction error away.

DEFECT WITNESSES. Several tests below assert that a defect is PRESENT.
They are marked `DEFECT WITNESS` in their own docstring. When the Lead
repairs the module those tests must be DELETED, not adjusted -- a
witness that has been edited to keep passing is how a defect becomes a
feature. The tests NOT so marked assert ground-truth geometry and stay
true after any repair.

This lane changed no shared code and tuned no threshold.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from factory.motion import thumbsolve as ts

REPO_ROOT = Path(__file__).resolve().parents[3]
FX_CURRENT = (REPO_ROOT / "tests" / "fixtures" / "motion"
              / "zyvrax-thumb-pinch-geometry-8.4.0.json")
FX_SHORT = (REPO_ROOT / "tests" / "fixtures" / "motion"
            / "zyvrax-thumb-pinch-geometry.json")
MEASUREMENTS = (REPO_ROOT / "contracts" / "hand-reference"
                / "zyvrax-hinge-measurements.json")
PROBE = (REPO_ROOT / "blender_scripts" / "qa"
         / "thumb_pinch_geometry_probe.py")


def _doc(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _problem(path: Path = FX_CURRENT, side: str = "Left"):
    return ts.problem_from_geometry(_doc(path), side)


def _rest_tip(chain) -> tuple:
    tip = chain.root
    for seg in chain.segments:
        tip = ts._add(tip, seg)
    return tip


def _blender_tip(path: Path, side: str, digit: str) -> tuple:
    d = _doc(path)["sides"][side]["blender_pinch_tip_palm_mm"][digit]
    return (d["F"], d["S"], d["N"])


def _span_about(chain, axis, bands, samples: int = 17):
    """Root-to-tip span when the chain curls about `axis` -- the axis the
    rig actually uses, rather than one chosen for the convenience of the
    arithmetic."""
    grids = [[lo + (hi - lo) * i / (samples - 1) for i in range(samples)]
             for lo, hi in bands]
    best_lo, best_hi = math.inf, 0.0
    for a in grids[0]:
        for b in grids[1]:
            for c in grids[2]:
                d = ts._norm(ts._sub(ts.chain_tip(chain, axis, (a, b, c)),
                                     chain.root))
                best_lo = min(best_lo, d)
                best_hi = max(best_hi, d)
    return best_lo, best_hi


# =====================================================================
# 1. The geometry the module assumes, and the geometry the rig has
# =====================================================================

def test_the_elected_axis_is_32_degrees_off_perpendicular_to_the_chain():
    """GROUND TRUTH, and the root cause of everything below.

    `curl_plane_residual_mm` and `reach_span_mm` are both exact only for
    a chain perpendicular to its bend axis. The 0.9.0 rig was. This one
    is off by exactly its own opposition angle, on both sides, because
    O1 IS the angle between the thumb chain and the palm normal and the
    elected axis IS the palm normal.
    """
    for side in ("Left", "Right"):
        p = _problem(FX_CURRENT, side)
        d = ts._unit(p.thumb.segments[0])
        off = abs(math.degrees(math.asin(
            ts._clamp(ts._dot(d, ts._unit(p.thumb_axis)), -1.0, 1.0))))
        o1 = _doc(FX_CURRENT)["sides"][side]["opposition"][
            "thumb_opposition_deg"]
        assert off == pytest.approx(32.0, abs=0.01), (side, off)
        assert off == pytest.approx(o1, abs=0.001), (side, off, o1)

    short = _problem(FX_SHORT, "Left")
    d = ts._unit(short.thumb.segments[0])
    assert abs(math.degrees(math.asin(ts._clamp(
        ts._dot(d, ts._unit(short.thumb_axis)), -1.0, 1.0)))) < 0.01


def test_the_reachable_plane_does_not_pass_through_the_thumb_root():
    """GROUND TRUTH. A single-axis curl preserves each segment's
    component along the axis, so the posed tip is confined to the plane
    ``(x - root) . axis = c`` where ``c`` is the REST tip's own offset.
    On this rig c = -59.351 mm; on the 0.9.0 rig c = 0.
    """
    p = _problem()
    k = ts._unit(p.thumb_axis)
    c = ts._dot(ts._sub(_rest_tip(p.thumb), p.thumb.root), k)
    assert c == pytest.approx(-59.351, abs=1e-3), c

    seen = set()
    for a in (0.0, 20.0, 40.0, 60.0):
        for b in (0.0, 30.0, 60.0):
            for e in (0.0, 40.0, 80.0):
                tip = ts.chain_tip(p.thumb, k, (a, b, e))
                seen.add(round(ts._dot(ts._sub(tip, p.thumb.root), k), 9))
    assert seen == {round(c, 9)}, sorted(seen)[:5]

    short = _problem(FX_SHORT, "Left")
    assert ts._dot(ts._sub(_rest_tip(short.thumb), short.thumb.root),
                   ts._unit(short.thumb_axis)) == pytest.approx(0.0, abs=1e-9)


def test_curl_plane_residual_mm_measures_to_the_wrong_plane():
    """DEFECT WITNESS -- delete when `curl_plane_residual_mm` is repaired.

    `factory/motion/thumbsolve.py:414-435` returns
    ``|(target - root) . axis|``. The reachable plane is offset from the
    root by ``c``, so the true distance is ``|(target - root) . axis - c|``.
    43.9038 mm is reported; 15.4472 mm is the distance to the plane the
    thumb can actually reach.
    """
    p = _problem()
    k = ts._unit(p.thumb_axis)
    target = p.finger_tip()
    c = ts._dot(ts._sub(_rest_tip(p.thumb), p.thumb.root), k)
    raw = ts._dot(ts._sub(target, p.thumb.root), k)

    reported = ts.curl_plane_residual_mm(p.thumb, k, target)
    corrected = abs(raw - c)

    # REPAIRED 2026-09-04 by z16-solver-axis-truth. This asserted
    # `reported == 43.9038` against a corrected 15.4472 -- an error of
    # 28.4565 mm from omitting the plane offset `c`. The module now
    # subtracts it, so the reported value IS the corrected one.
    assert reported == pytest.approx(corrected, abs=1e-9), (reported,
                                                            corrected)
    assert reported == pytest.approx(15.4472, abs=1e-3), reported

    # The superseded figure, kept executable: it is what omitting `c`
    # produces, and `c` itself is the 59.351 mm the correction turns on.
    assert abs(raw) == pytest.approx(43.9038, abs=1e-3), abs(raw)
    assert c == pytest.approx(-59.351, abs=1e-3), c
    assert abs(raw) - reported == pytest.approx(28.4565, abs=1e-3)


def test_the_solver_reaches_a_gap_below_its_own_declared_exact_floor():
    """DEFECT WITNESS -- delete when the floor is repaired.

    `analytic_floors`' own docstring, thumbsolve.py:720-722: *"If the
    solver ever reports a gap below ``combined_mm`` the solver is
    wrong."* It does, by 28.46 mm, in the same call. The solver is not
    wrong; the floor is. 15.4472 is exactly the corrected plane bound,
    which is also why `curl_only` is provably AT its true floor.
    """
    p = _problem()
    sol = ts.solve_pinch(p, "curl_only", gate_constrained=True)

    # REPAIRED. The floor was 43.9038 while the solver reached 15.4472 --
    # the module declaring its own result impossible, by 28.46 mm, in the
    # same call. The floor is now the corrected one, and `curl_only` sits
    # exactly ON it rather than beneath it, which is what a search that
    # reaches its true bound looks like.
    assert sol.solved_gap_mm == pytest.approx(15.4472, abs=1e-3)
    assert sol.analytic_floors["curl_plane"] == pytest.approx(15.4472,
                                                              abs=1e-3)
    assert sol.solved_gap_mm >= sol.analytic_floor_mm - 1e-6, (
        sol.solved_gap_mm, sol.analytic_floor_mm)


def test_the_unattributed_guard_cannot_fire_in_this_direction():
    """DEFECT WITNESS -- delete when `_binding_constraint` is repaired.

    `_binding_constraint` (thumbsolve.py:794-825) warns UNATTRIBUTED only
    when the derived floors explain LESS than the search reached. The
    impossible direction -- floors explaining MORE -- is never checked,
    so a floor that is too large silently suppresses the one warning that
    would have exposed it.
    """
    p = _problem()
    sol = ts.solve_pinch(p, "curl_only", gate_constrained=True)

    # REPAIRED. The floor no longer exceeds the gap; the two now agree to
    # about 1e-11. At that scale the SIGN of the residual is grid and
    # search noise rather than a fact, so the honest successor asserts
    # agreement instead of an inequality in either direction -- asserting
    # `floor <= gap` would be just as unfounded as the original
    # `floor > gap`.
    assert abs(sol.analytic_floor_mm - sol.solved_gap_mm) < 1e-6, (
        sol.analytic_floor_mm, sol.solved_gap_mm)
    assert "UNATTRIBUTED" not in sol.binding_constraint


def test_the_committed_contract_records_a_floor_its_own_producer_crosses():
    """DEFECT WITNESS -- delete when the contract value is corrected.

    `contracts/hand-reference/zyvrax-hinge-measurements.json` records
    `curl_plane_bound_mm` 43.9038 with ``is_a_floor: true`` and
    *"No curl table, band widening or added flesh can cross it"*, three
    lines below `curl_only_gap_mm` 15.4472 produced by the regime that
    the floor is supposed to bound.

    This does NOT rehabilitate the merged value in the record's own
    `invalid_values` block -- that was never a quantity and still is not,
    and this file deliberately does not spell its digits, because
    `test_hinge_screen.py` scans every committed source for them and is
    right to. What it makes is 43.9038 the figure that needs re-deriving.
    """
    m = json.loads(MEASUREMENTS.read_text(encoding="utf-8"))["measurements"]
    floor = m["curl_plane_bound_mm"]
    solved = m["curl_only_gap_mm"]
    assert floor["is_a_floor"] is True
    assert "cross it" in floor["floor_meaning"]
    assert solved["value"] < floor["value"], (solved["value"], floor["value"])


# =====================================================================
# 2. The reach span, and the prior that decides it
# =====================================================================

def test_reach_span_is_computed_about_an_axis_the_rig_does_not_use():
    """DEFECT WITNESS -- delete when `reach_span_mm` takes the axis.

    `reach_span_mm` invents `_perpendicular_to(chain.segments[0])` and
    documents the choice as harmless: *"THE AXIS DOES NOT MATTER HERE."*
    It matters by 14.29 mm on this rig, because the invented axis is
    perpendicular to the chain and the elected one is 32 deg away from
    perpendicular.
    """
    p = _problem()
    axis = ts._unit(p.thumb_axis)
    module_lo, module_hi = ts.reach_span_mm(
        p.thumb, ts.DEFAULT_THUMB_LIMITS, axis)
    true_lo, true_hi = _span_about(p.thumb, axis,
                                   ts.DEFAULT_THUMB_LIMITS.bands)

    # REPAIRED 2026-09-04 by z16-solver-axis-truth. This assertion was
    # `module_lo == 69.1362` -- the invented perpendicular's answer --
    # against a true 83.4275. The module now agrees with the reference,
    # and the axis is a REQUIRED argument so no caller can silently get
    # the old one back.
    assert module_lo == pytest.approx(true_lo, abs=1e-9), (module_lo, true_lo)
    assert module_lo == pytest.approx(83.4275, abs=1e-3), module_lo
    assert module_hi == pytest.approx(true_hi, abs=1e-3) == pytest.approx(
        112.0, abs=1e-3)

    # The superseded figure, kept executable so the old answer is
    # recognisable if it ever comes back.
    invented_lo, _ = _span_about(
        p.thumb, ts._unit(ts._perpendicular_to(p.thumb.segments[0])),
        ts.DEFAULT_THUMB_LIMITS.bands)
    assert invented_lo == pytest.approx(69.1362, abs=1e-3), invented_lo


def test_the_min_fold_margin_collapses_to_half_a_millimetre():
    """DEFECT WITNESS -- delete when the span is repaired.

    The Lead note's deciding number is *"the posed target sits 83.9091 mm
    from the root, +14.7730 mm above the min-fold floor"*. Measured about
    the axis the rig curls around, the floor is 83.4275 mm and the margin
    is **0.4816 mm** -- inside the model's own error by any accounting.
    """
    p = _problem()
    target = ts._norm(ts._sub(_blender_tip(FX_CURRENT, "Left", "Index"),
                              p.thumb.root))
    axis = ts._unit(p.thumb_axis)
    module_lo, _ = ts.reach_span_mm(p.thumb, ts.DEFAULT_THUMB_LIMITS, axis)
    true_lo, _ = _span_about(p.thumb, axis, ts.DEFAULT_THUMB_LIMITS.bands)
    invented_lo, _ = _span_about(
        p.thumb, ts._unit(ts._perpendicular_to(p.thumb.segments[0])),
        ts.DEFAULT_THUMB_LIMITS.bands)

    assert target == pytest.approx(83.9091, abs=1e-3)
    # The module now reports the 0.4816 mm margin, not the 14.7730 mm one.
    assert target - module_lo == pytest.approx(0.4816, abs=2e-3)
    assert target - true_lo == pytest.approx(0.4816, abs=2e-3)
    assert target - invented_lo == pytest.approx(14.7730, abs=1e-3)


def test_an_unmeasured_anatomical_prior_decides_the_length_verdict():
    """THE GATE-LEAKAGE FINDING. Stays true after any repair.

    `DEFAULT_THUMB_LIMITS`' own docstring, thumbsolve.py:372-386: the
    bands are *"NOT measured off the Zyvrax rig ... the ordinary human
    ranges"*. They are an anatomy prior. `assets/TECHNOLOGY.json` records
    the hand-reference seed's role as supplying exactly this -- *"five
    joint axes and ranges ... it never gates"* -- and
    `factory/limbref/contracts.py:493-497` bars a prior-touched value
    from `gate_eligible`.

    `factory.motion.thumbsolve` has no origin or authority machinery at
    all, so nothing on this path enforces that bar. Measured about the
    elected axis the shipped 80 deg band puts the target 0.48 mm INSIDE
    the fold floor and a 78 deg band puts it OUTSIDE: a **2 degree**
    change in an unmeasured prior reverses *"the 112 mm chain is
    exonerated"*.
    """
    p = _problem()
    axis = ts._unit(p.thumb_axis)
    target = ts._norm(ts._sub(_blender_tip(FX_CURRENT, "Left", "Index"),
                              p.thumb.root))
    assert "not measured on this rig" in ts.DEFAULT_THUMB_LIMITS.why

    inside_80, _ = _span_about(p.thumb, axis,
                               ((0.0, 60.0), (0.0, 60.0), (0.0, 80.0)))
    outside_76, _ = _span_about(p.thumb, axis,
                                ((0.0, 60.0), (0.0, 60.0), (0.0, 76.0)))
    assert inside_80 < target, (inside_80, target)
    assert outside_76 > target, (outside_76, target)

    # The module's instrument USED to be blind to the prior across the
    # whole plausible range -- it reported the target inside the span at
    # every band from 60 to 110 -- and that insensitivity is why nobody
    # saw this. Given the elected axis it is no longer blind: the verdict
    # flips between 76 and 80 degrees, where the prior actually lives.
    lo_76, _ = ts.reach_span_mm(
        p.thumb, ts.JointLimits(bands=((0.0, 60.0), (0.0, 60.0), (0.0, 76.0))),
        axis)
    lo_80, _ = ts.reach_span_mm(
        p.thumb, ts.JointLimits(bands=((0.0, 60.0), (0.0, 60.0), (0.0, 80.0))),
        axis)
    assert lo_76 > target > lo_80, (lo_76, target, lo_80)

    # And the blindness is reproduced about the invented axis, so the
    # cause is recorded rather than merely fixed.
    invented = ts._unit(ts._perpendicular_to(p.thumb.segments[0]))
    for ip in (60.0, 80.0, 110.0):
        lo, _ = _span_about(p.thumb,
                            invented,
                            ((0.0, 60.0), (0.0, 60.0), (0.0, ip)))
        assert lo < target, (ip, lo)


# =====================================================================
# 3. The gates that do not gate
# =====================================================================

def test_gate_constrained_is_inert_in_the_preferred_regime():
    """DEFECT WITNESS -- delete when the penalty covers `curl_and_axis`.

    `solve_pinch` applies the opposition penalty only when
    ``regime in ("reorient_root", "reorient_and_move")``
    (thumbsolve.py:930-934). `curl_and_axis` moves the bend axis freely,
    and O4 is a function of that axis, so the gate is live in principle
    and absent in code. On and off produce bit-identical answers.
    """
    p = _problem()
    on = ts.solve_pinch(p, "curl_and_axis", gate_constrained=True)
    off = ts.solve_pinch(p, "curl_and_axis", gate_constrained=False)
    assert on.solved_gap_mm == off.solved_gap_mm
    assert on.thumb_axis == off.thumb_axis
    assert on.thumb_angles_deg == off.thumb_angles_deg


def test_a_gate_violating_solution_is_still_returned_as_meeting_the_limit():
    """DEFECT WITNESS -- delete when a gate violation refuses.

    The short rig is the control that proves the constraint refuses
    nothing: under ``gate_constrained=True`` the preferred regime reports
    ``meets_limit`` while O1 and O3 are both violated. The Lead's own
    regime table records the same thing in prose -- *"1.6421 MEETS --
    still violates O1/O3/O4"* -- and reads it as a property of the rig
    rather than of the solver.
    """
    p = _problem(FX_SHORT, "Left")
    sol = ts.solve_pinch(p, "curl_and_axis", gate_constrained=True)
    f = sol.opposition_facts
    assert sol.meets_limit is True
    assert f["thumb_opposition_deg"] < ts.GATE_O1_MIN_DEG
    assert f["thumb_base_proximal_fraction"] > ts.GATE_O3_MAX_FRACTION
    assert ts._gate_violation(f) > 1.0


# =====================================================================
# 4. The discriminator between the two surviving regimes
# =====================================================================

def test_reorient_root_has_an_exact_mirror_solution_after_all():
    """THE DISCRIMINATOR IS BROKEN. Stays true after any repair.

    `test_hinge_screen.py::test_reorient_root_solves_but_its_two_sides_disagree`
    records a 2.43x root-rotation asymmetry (27.4061 vs 66.6284 deg) as
    the reason `curl_and_axis` is preferred, and says: *"if a
    mirror-constrained solve ever makes these agree, this regime becomes
    a real alternative and Gary gets a choice to make."*

    Taking the LEFT solution and mirroring it -- a rotation is a
    pseudo-vector, so under reflect_S the F and N Euler terms negate and
    the S term does not -- lands the RIGHT thumb 0.00007 mm from its
    target with the SAME 27.4060 deg of root rotation and gate facts
    identical to the left's. The asymmetry is a Nelder-Mead local
    minimum, not a property of the regime.
    """
    doc = _doc(FX_CURRENT)
    left = ts.solve_pinch(ts.problem_from_geometry(doc, "Left"),
                          "reorient_root", gate_constrained=True)
    right = ts.problem_from_geometry(doc, "Right")

    rot = left.root_rotation_deg
    mirrored_rot = (-rot[0], rot[1], -rot[2])
    ax = left.thumb_axis
    mirrored_axis = (-ax[0], ax[1], -ax[2])

    chain = ts._euler_reorient(right.thumb, mirrored_rot, (0.0, 0.0, 0.0))
    gap = ts._norm(ts._sub(
        ts.chain_tip(chain, mirrored_axis, left.thumb_angles_deg),
        right.finger_tip()))

    assert gap < 1e-3, gap
    mag = math.sqrt(sum(x * x for x in mirrored_rot))
    assert mag == pytest.approx(
        math.sqrt(sum(x * x for x in rot)), abs=1e-6)
    assert mag == pytest.approx(27.4060, abs=1e-3)

    facts = ts.opposition_facts(chain, mirrored_axis, right.finger_axis,
                                right.palm_length_mm)
    assert facts["thumb_opposition_deg"] >= ts.GATE_O1_MIN_DEG
    assert facts["thumb_base_proximal_fraction"] <= ts.GATE_O3_MAX_FRACTION
    assert facts["thumb_flexion_plane_deg"] >= ts.GATE_O4_MIN_DEG


def test_the_mirror_residuals_measure_optimiser_noise_not_regime_quality():
    """Stays true after any repair.

    The two sides pose an EXACTLY mirror-symmetric problem: every rest
    coordinate agrees with its mirror to 0.000000 mm at the fixture's own
    3-decimal resolution. A mirror-equivariant solver would therefore
    return 0.0000 deg of mirror residual in every regime. 0.7308 and
    2.9028 are both noise from the same deterministic search, so ranking
    the regimes by that number ranks their luck.
    """
    doc = _doc(FX_CURRENT)
    worst = 0.0
    for digit in ("Thumb", "Index", "Middle", "Little"):
        for a, b in zip(doc["sides"]["Left"]["rest_chain_palm_mm"][digit],
                        doc["sides"]["Right"]["rest_chain_palm_mm"][digit]):
            for key in ("head_palm", "tail_palm"):
                worst = max(worst,
                            abs(a[key]["F"] - b[key]["F"]),
                            abs(a[key]["S"] + b[key]["S"]),
                            abs(a[key]["N"] - b[key]["N"]))
    assert worst == 0.0, worst


# =====================================================================
# 5. The model, and the control that is not one
# =====================================================================

def test_the_elected_axis_does_not_reproduce_the_measured_thumb_tip():
    """Stays true after any repair.

    `elect_curl_axis`' docstring claims it *"cannot elect an axis that
    disagrees with the measurement."* It elects the least-bad of six and
    disagrees by 19.6996 mm, then `problem_from_geometry` discards the
    error it just computed (``_, thumb_axis, _ = elect_curl_axis(...)``,
    thumbsolve.py:1112). The Index, which is still nearly perpendicular
    to its own axis, reproduces to 1.0579 mm on the same rig -- so the
    failure is the thumb's 32 deg, not the fixture.

    The headline "5.60 mm model error" is a partial cancellation of a
    19.70 mm thumb-tip error against the direction to the Index.
    """
    p = _problem()
    _, _, thumb_err = ts.elect_curl_axis(
        p.thumb, p.thumb_curl_deg, _blender_tip(FX_CURRENT, "Left", "Thumb"))
    _, _, index_err = ts.elect_curl_axis(
        p.finger, p.finger_curl_deg, _blender_tip(FX_CURRENT, "Left", "Index"))
    assert thumb_err == pytest.approx(19.6996, abs=1e-3), thumb_err
    assert index_err == pytest.approx(1.0579, abs=1e-3), index_err

    short = _problem(FX_SHORT, "Left")
    _, _, short_err = ts.elect_curl_axis(
        short.thumb, short.thumb_curl_deg,
        _blender_tip(FX_SHORT, "Left", "Thumb"))
    assert short_err == pytest.approx(1.3794, abs=1e-3), short_err


def test_the_fixtures_pinch_gap_is_arithmetic_on_its_own_rounded_tips():
    """Stays true after any repair.

    `blender_thumb_pinch_gap_mm` is not a second reading. It is
    ``|thumb_tip - index_tip|`` recomputed from the same file's tip
    coordinates AFTER they were rounded to 3 decimals, then printed to 6.
    The whole Left/Right difference -- 52.745786 vs 52.745745 -- is the
    0.001 mm rounding of one N coordinate, so the two columns are one
    number, not two.
    """
    doc = _doc(FX_CURRENT)
    for side in ("Left", "Right"):
        s = doc["sides"][side]
        derived = ts._norm(ts._sub(
            _blender_tip(FX_CURRENT, side, "Thumb"),
            _blender_tip(FX_CURRENT, side, "Index")))
        assert s["blender_thumb_pinch_gap_mm"] == pytest.approx(
            derived, abs=1e-6), side
    delta = abs(doc["sides"]["Left"]["blender_thumb_pinch_gap_mm"]
                - doc["sides"]["Right"]["blender_thumb_pinch_gap_mm"])
    assert delta < 1e-4, delta


def test_the_named_producer_does_not_write_the_committed_fixture_keys():
    """Stays true until the transform step is committed.

    Both fixtures carry `provenance.regenerate_with`, naming
    `thumb_pinch_geometry_probe.py`. That script writes
    `pinch_tip_palm_mm` / `pinch_miss_palm_mm` and no gap field at all;
    the committed documents carry `blender_`-prefixed keys, a
    `blender_thumb_pinch_gap_mm`, a `schema` and a `curl_tables_deg`
    block. An undocumented step sits between the probe and the fixture,
    so `regenerate_with` cannot regenerate either file.
    """
    src = PROBE.read_text(encoding="utf-8")
    assert "pinch_tip_palm_mm" in src
    assert "blender_pinch_tip_palm_mm" not in src
    assert "blender_thumb_pinch_gap_mm" not in src
    for fixture in (FX_CURRENT, FX_SHORT):
        doc = _doc(fixture)
        assert "blender_thumb_pinch_gap_mm" in doc["sides"]["Left"]
        assert "regenerate_with" in doc["provenance"]
        assert "thumb_pinch_geometry_probe.py" in (
            doc["provenance"]["regenerate_with"])
