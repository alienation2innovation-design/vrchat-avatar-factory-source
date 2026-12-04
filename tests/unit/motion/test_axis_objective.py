"""One declared axis, two different objectives — the 2x2, measured.

WHAT THIS FILE IS. It is both the producer and the gate for lane
``z17-axis-objective``. ``contracts/anatomy/lord-zyvrax.json`` declares
``curl_axis`` (:46) and ``opposition_axis`` (:135) identically and on
purpose. Driving that declaration instead of the brute-probed cardinal
11.26 degrees away moved the Blender pinch gap 52.7458 -> 59.8451 while
the pose got cleaner, and two readings fit that with opposite
consequences. This module builds the 2x2 that separates them:

    {declared opposition_axis, pinch-optimal axis}
        x
    {objective: pinch gap, objective: opposition}

and every number below is REGENERABLE by running this file:

    python tests/unit/motion/test_axis_objective.py

The committed prose is ``docs/r14/ZYVRAX-AXIS-OBJECTIVE.md``. If the two
disagree, this file is the one that was run.

THIS IS A SCREEN AND NEVER A PINCH RESULT. Nothing here opens a .blend.
Every gap is a pure-model output from ``factory.motion.thumbsolve``'s
closed-form planar chain. The model's ABSOLUTE offset from Blender on
this rig is measured below at +0.711 mm (declared axis) and +0.721 mm
(brute cardinal) -- and the DIFFERENCE between the two axes, which is
what every claim in this lane rests on, is reproduced to 0.011 mm
against Blender's own 7.099 mm. A 0.0000 mm here means FEASIBLE IN THE
MODEL. It does not mean the pinch passes, the pinch does not pass, and
this lane moves no threshold.

WHY THE PALM-FRAME RE-DERIVATION IS TRUSTWORTHY. The declared axis is
not copied out of the fixture. It is re-derived in palm millimetres from
the rest chain by ``factory.motion.digit_axis.elect_closing_axis`` --
the function the contract's own ``derivation`` block names -- and then
CHECKED against the fixture's independently measured ``axis_world``
projected through the palm frame. The two agree to 0.00011 degrees
(Left) and 0.00014 degrees (Right).

WHY THE BRUTE CARDINAL IS RECOVERABLE AT ALL. The fixture records the
declared axis in each thumb bone's LOCAL frame -- (-0.195329, ~0,
-0.980738) on the Left -- and records that its nearest cardinal is local
-Z at ``cardinal_error_deg`` 11.263948. A cardinal that is 11.263948
degrees from a known axis, IN THE PLANE PERPENDICULAR TO THE BONE, is
recovered by rotating the declared axis about the bone direction by
exactly that angle. Only one of the two senses lands on -Z, and the
arithmetic picks it: solving ``x' = 0`` for the local components gives
theta = -11.263948 on the Left and +11.263987 on the Right. The recovery
is validated three ways below -- it reproduces Blender's superseded gap
to 0.72 mm, it mirrors ``reflect_S(R) == -L`` exactly although each side
was derived alone, and it sits 32.000 degrees off the palm normal, which
is ``thumb_opposition_deg``.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import pytest

from factory.handref import frames as fr
from factory.handref import seedsolve as ss
from factory.motion import digit_axis as da
from factory.motion import thumbsolve as ts

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (REPO / "tests" / "fixtures" / "motion"
           / "zyvrax-thumb-pinch-geometry-8.4.0.json")
CONTRACT = REPO / "contracts" / "anatomy" / "lord-zyvrax.json"
REPORT_DOC = REPO / "docs" / "r14" / "ZYVRAX-AXIS-OBJECTIVE.md"

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")

#: Identity, used where ``digit_axis`` wants bone rest frames and this
#: module has none: ``elect_closing_axis`` builds its axis from heads,
#: tails and the target only, and touches ``frame`` afterwards solely to
#: report a cardinal this module does not read.
_I3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

#: Resolution of the global axis sweep. Deterministic (Fibonacci), so
#: "the pinch-optimal axis" is a SWEPT GLOBAL optimum and not one
#: seeded local search's answer. Refined afterwards by Nelder-Mead.
SWEEP_AXES = 40000

#: Grid per joint for the free-curl-table minimum, refined by
#: Nelder-Mead from the grid best. 11^3 = 1331 evaluations per axis.
TABLE_GRID = 11

#: Step of the great-circle scan, in degrees.
ARC_STEP_DEG = 2


# ---------------------------------------------------------------------
# Reading the fixture
# ---------------------------------------------------------------------

def _pt(d: dict) -> tuple:
    return (float(d["F"]), float(d["S"]), float(d["N"]))


@lru_cache(maxsize=1)
def _doc() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _fold(deg: float) -> float:
    """Fold an axis angle to [0, 90] the way ``hand.measure_opposition``
    does: a bend axis and its negation name the same plane."""
    return 180.0 - deg if deg > 90.0 else deg


# ---------------------------------------------------------------------
# The three named axes, in palm millimetres
# ---------------------------------------------------------------------

def declared_axis(side: str) -> tuple:
    """``opposition_axis`` / ``curl_axis``, re-derived, not copied.

    The contract declares no components. It declares a TARGET (the
    ``{side}IndexDistal.tail`` in the REST pose) and a DERIVATION
    (``digit_axis.elect_closing_axis`` with ``normal`` omitted). This
    runs that derivation on the fixture's own rest chain.
    """
    rows = _doc()["sides"][side]["rest_chain_palm_mm"]
    bones = tuple(da.BoneRest(name=r["bone"], head=_pt(r["head_palm"]),
                              tail=_pt(r["tail_palm"]), frame=_I3)
                  for r in rows["Thumb"])
    target = _pt(rows["Index"][-1]["tail_palm"])
    return da.elect_closing_axis(da.DigitRest("Thumb", bones), target).axis


def fixture_declared_axis_in_palm(side: str) -> tuple:
    """The same axis as the probe measured it, carried into the palm frame.

    Independent of :func:`declared_axis`: this one comes from Blender's
    armature-space ``axis_world`` projected onto the recorded palm
    frame, so agreement between the two is a real cross-check.
    """
    s = _doc()["sides"][side]
    pf = s["opposition"]["palm_frame"]
    world = s["bend_axes_declared_axis"]["Thumb"]["axis_world"]
    return tuple(sum(a * b for a, b in zip(world, pf[c]))
                 for c in ("F", "S", "N"))


def brute_cardinal_axis(side: str) -> tuple:
    """The hinge the SUPERSEDED driver actually executed.

    See the module docstring for why this is a recovery and not a guess.
    """
    s = _doc()["sides"][side]
    thumb = _thumb_chain(side)
    bone_dir = ts._unit(ts._sub(thumb.rest_tip, thumb.root))
    err = float(s["bend_axes_declared_axis"]["Thumb"]["cardinal_error_deg"])
    sense = -1.0 if side == "Left" else 1.0
    return ts.rodrigues(bone_dir, sense * err)(declared_axis(side))


@lru_cache(maxsize=4)
def _problem(side: str) -> ts.PinchProblem:
    return ts.problem_from_geometry(_doc(), side)


def _thumb_chain(side: str) -> ts.RestChain:
    return _problem(side).thumb


def mean_finger_bend_axis(side: str) -> tuple:
    """The fingers' palm-plane flexion hinge, meaned over the three.

    ``digit_axis.elect_closing_axis`` with ``normal`` supplied is
    ``cross(direction, normal)``; in the palm frame the palm normal is
    N. This is the FINGERS objective the contract names, derived from
    positions only.

    IT IS NOT WHAT THE SHIPPED RIG'S O4 WAS MEASURED AGAINST, and the
    difference is measured in :func:`analyse` rather than hidden: the
    rig's finger ``bend_axis`` values are brute-elected BONE-LOCAL
    cardinals, and this fixture records only their cardinal letter, so
    they cannot be carried into palm coordinates from this document.
    Both references clear the O4 gate for every axis this lane tests;
    they disagree about the margin.
    """
    rows = _doc()["sides"][side]["rest_chain_palm_mm"]
    bends = []
    for f in FINGERS:
        row = rows[f][0]
        d = ts._unit(ts._sub(_pt(row["tail_palm"]), _pt(row["head_palm"])))
        bends.append(ts._unit(ts._cross(d, ts.PALM_N)))
    return ts._unit(tuple(sum(b[i] for b in bends) for i in range(3)))


# ---------------------------------------------------------------------
# The four instruments
# ---------------------------------------------------------------------

def pinch_gap_shipped_table_mm(side: str, axis) -> float:
    """The gap the SHIPPED pinch curl table produces about ``axis``.

    Closed form, no search. This is the driver-faithful instrument and
    the only one directly comparable to Blender's 52.7458 / 59.8451,
    because the probe drives that exact table.
    """
    return _problem(side).gap_mm(axis=axis)


def plane_bound_mm(side: str, axis) -> float:
    """The component of the miss vector that lies ALONG the hinge.

    A rotation about ``k`` preserves the ``k``-component of every
    segment, so the posed tip's ``k``-coordinate is fixed at the REST
    TIP's whatever the curl table does. The irreducible gap is therefore
    ``|(target - rest_tip) . k|``.

    NOTE THE REST TIP, NOT THE ROOT. ``thumbsolve.curl_plane_residual_mm``
    measures the plane through the ROOT and says so in its own docstring;
    that is the same number only when the chain is perpendicular to the
    axis. It is for the declared axis, which is built perpendicular to
    the chain by construction, and it is NOT for the palm cardinal the
    model elects -- there the two differ by the whole 59.351 mm offset,
    and the corrected figure is the settled ``curl_plane_bound_mm``
    15.447238 reproduced in :func:`test_the_settled_curl_plane_bound_is
    _reproduced`.

    This is a FLOOR, not an attainable value: the curl table is
    one-directional (every band starts at 0), so an axis of the wrong
    rotational sense misses it by up to the whole miss vector. That is
    driven to failure as a negative control.
    """
    p = _problem(side)
    delta = ts._sub(p.finger_tip(), p.thumb.rest_tip)
    return abs(ts._dot(delta, ts._unit(axis)))


def pinch_gap_free_table_mm(side: str, axis, grid: int = TABLE_GRID) -> float:
    """The best gap any legal curl table reaches about ``axis``.

    Grid over the flexion bands, then Nelder-Mead from the grid best.
    The bands are ``thumbsolve.DEFAULT_THUMB_LIMITS`` unchanged; this
    lane widens nothing.
    """
    p = _problem(side)
    limits = p.limits
    steps = [[lo + (hi - lo) * i / (grid - 1) for i in range(grid)]
             for lo, hi in limits.bands]
    best = (math.inf, None)
    for a in steps[0]:
        for b in steps[1]:
            for c in steps[2]:
                g = p.gap_mm((a, b, c), axis=axis)
                if g < best[0]:
                    best = (g, (a, b, c))

    def objective(v):
        return (p.gap_mm(limits.clamp(v), axis=axis)
                + limits.violation_deg(v) * 10.0)

    x, _ = ts._nelder_mead(objective, list(best[1]), [3.0] * 3,
                           max_iter=3000, tol=1e-12)
    return min(best[0], p.gap_mm(limits.clamp(x), axis=axis))


def opposition_reach_mm(side: str, axis) -> float:
    """The contract's OWN opposition instrument, in closed form.

    ``opposition_axis``'s fifth ``falsified_by`` clause is: *"A single
    rotation about the declared hinge can no longer bring the thumb tip
    nearer the Index pad than a rotation about the fingers' palm-plane
    hinge can."* That is this quantity -- the minimum, over a single
    rigid rotation of the thumb about ``axis`` through its root, of the
    distance from the thumb tip to the Index pad AT REST.

    Closed form: with ``a = r.k`` and ``b = t.k``, rotating ``r`` about
    ``k`` fixes ``a`` and lets the perpendicular part turn freely, so the
    minimum is ``hypot(a - b, |r_perp| - |t_perp|)``.

    Reported because O1/O3/O4 CANNOT SEE THE AXIS well enough to answer
    this lane's question: O1 and O3 are properties of the rest chain and
    are axis-invariant, and O4 passes for every axis measured here.
    """
    p = _problem(side)
    rows = _doc()["sides"][side]["rest_chain_palm_mm"]
    k = ts._unit(axis)
    r = ts._sub(p.thumb.rest_tip, p.thumb.root)
    t = ts._sub(_pt(rows["Index"][-1]["tail_palm"]), p.thumb.root)
    a, b = ts._dot(r, k), ts._dot(t, k)
    return math.hypot(
        a - b,
        math.sqrt(max(0.0, ts._dot(r, r) - a * a))
        - math.sqrt(max(0.0, ts._dot(t, t) - b * b)))


def o4_deg(side: str, axis) -> float:
    """O4 ``thumb_flexion_plane_deg`` against the derived finger hinge."""
    return _fold(fr.angle_between_deg(axis, mean_finger_bend_axis(side)))


def o1_o3(side: str) -> dict:
    """O1 and O3, which no choice of hinge can move.

    ``hand.measure_opposition`` reads O1 off the thumb metacarpal's
    direction and O3 off its head's position along F. Neither mentions a
    bend axis. Stated as a function so a test can prove the invariance
    rather than assert it.
    """
    p = _problem(side)
    facts = ts.opposition_facts(p.thumb, ts.PALM_N, ts.PALM_S,
                                p.palm_length_mm)
    return {"o1_thumb_opposition_deg": facts["thumb_opposition_deg"],
            "o3_base_proximal_fraction": facts["thumb_base_proximal_fraction"]}


# ---------------------------------------------------------------------
# The pinch-optimal axis: a GLOBAL sweep, not a seeded search
# ---------------------------------------------------------------------

@lru_cache(maxsize=4)
def pinch_optimal_axis_shipped_table(side: str) -> tuple:
    """The global minimiser of the shipped-table gap over the sphere.

    Two degrees of freedom, swept exhaustively at
    ``SWEEP_AXES`` Fibonacci directions and then refined. This is the
    ONE version of "the pinch-optimal axis" that is a single vector, and
    it is single precisely because the curl table is held to the shipped
    one. Free the table and the optimum set opens into an arc -- see
    :func:`great_circle_scan`.
    """
    best = None
    for k in ss.fibonacci_axes(SWEEP_AXES):
        g = pinch_gap_shipped_table_mm(side, k)
        if best is None or g < best[0]:
            best = (g, k)
    th, ph = ts._spherical_from_axis(best[1])
    x, _ = ts._nelder_mead(
        lambda v: pinch_gap_shipped_table_mm(
            side, ts._axis_from_spherical(v[0], v[1])),
        [th, ph], [0.5, 0.5], max_iter=4000, tol=1e-13)
    return ts._unit(ts._axis_from_spherical(x[0], x[1]))


def opposition_pinch_intersection_axis(side: str) -> tuple:
    """Where the two objectives' UNCONSTRAINED optimum sets meet.

    Both optimum sets are great circles, which is why the naive question
    "can one axis serve both?" has a yes on paper:

    * ``pinch_gap_free_table_mm`` is floored by ``|(target - rest_tip).k|``
      and that floor is zero exactly on the circle ``k . Delta = 0``.
    * ``opposition_reach_mm`` expands to
      ``(R - T)^2 + 2(RT - a b - sqrt((R^2-a^2)(T^2-b^2)))`` and reaches
      its minimum ``|R - T|`` exactly when ``a/R == b/T``, i.e. on the
      circle ``k . (r_hat - t_hat) == 0``.

    Two great circles on a sphere always intersect. The intersection is
    computed here so the test can drive it to FAILURE: on this rig it is
    unreachable inside the flexion envelope, so the paper answer does not
    survive the anatomy.
    """
    p = _problem(side)
    rows = _doc()["sides"][side]["rest_chain_palm_mm"]
    delta = ts._unit(ts._sub(p.finger_tip(), p.thumb.rest_tip))
    r = ts._sub(p.thumb.rest_tip, p.thumb.root)
    t = ts._sub(_pt(rows["Index"][-1]["tail_palm"]), p.thumb.root)
    w = ts._sub(ts._unit(r), ts._unit(t))
    return ts._unit(ts._cross(delta, w))


@lru_cache(maxsize=4)
def great_circle_scan(side: str, step_deg: int = ARC_STEP_DEG) -> tuple:
    """Walk the circle of axes whose pinch floor is zero.

    Returns one row per step: the axis, the searched free-table gap, the
    shipped-table gap, O4 and the opposition reach. This is what makes
    "the pinch-optimal axis" honest -- it is an ARC, and every point of
    it buys the same pinch for a different opposition.
    """
    p = _problem(side)
    dhat = ts._unit(ts._sub(p.finger_tip(), p.thumb.rest_tip))
    e1 = ts._unit(ts._cross(dhat, ts.PALM_N))
    e2 = ts._unit(ts._cross(dhat, e1))
    rows = []
    for i in range(0, 360, step_deg):
        a = math.radians(i)
        k = ts._unit(ts._add(ts._scale(e1, math.cos(a)),
                             ts._scale(e2, math.sin(a))))
        rows.append({
            "psi_deg": i,
            "axis": k,
            "pinch_free_mm": pinch_gap_free_table_mm(side, k),
            "pinch_shipped_mm": pinch_gap_shipped_table_mm(side, k),
            "o4_deg": o4_deg(side, k),
            "opposition_reach_mm": opposition_reach_mm(side, k),
        })
    return tuple(rows)


# ---------------------------------------------------------------------
# The whole finding
# ---------------------------------------------------------------------

def _axis_row(side: str, name: str, k) -> dict:
    kd = declared_axis(side)
    return {
        "name": name,
        "axis_palm": [round(v, 9) for v in ts._unit(k)],
        "pinch_shipped_table_mm": round(pinch_gap_shipped_table_mm(side, k), 6),
        "pinch_free_table_mm": round(pinch_gap_free_table_mm(side, k), 6),
        "pinch_plane_floor_mm": round(plane_bound_mm(side, k), 6),
        "o4_deg": round(o4_deg(side, k), 6),
        "opposition_reach_mm": round(opposition_reach_mm(side, k), 6),
        "angle_to_declared_deg": round(fr.angle_between_deg(k, kd), 6),
    }


@lru_cache(maxsize=1)
def analyse() -> dict:
    """The 2x2 and everything needed to read it, for both sides."""
    out = {
        "what_this_is": (
            "A PURE-MODEL SCREEN of the axis-vs-objective question. No "
            "Blender, no geometry, no contract edit. A 0.0000 mm gap here "
            "means feasible IN THE MODEL and is never a pinch result."),
        "fixture": str(FIXTURE.relative_to(REPO)).replace("\\", "/"),
        "fixture_sha256": _sha256(FIXTURE),
        "generation": _doc()["provenance"]["generation"],
        "source_blend_sha256": _doc()["provenance"]["source_blend_sha256"],
        "limit_mm": ts.PINCH_GAP_LIMIT_MM,
        "gates": {"o1_min_deg": ts.GATE_O1_MIN_DEG,
                  "o3_max_fraction": ts.GATE_O3_MAX_FRACTION,
                  "o4_min_deg": ts.GATE_O4_MIN_DEG},
        "flexion_bands_deg": [list(b) for b in ts.DEFAULT_THUMB_LIMITS.bands],
        "sides": {},
    }
    for side in SIDES:
        s = _doc()["sides"][side]
        p = _problem(side)
        kd = declared_axis(side)
        kc = brute_cardinal_axis(side)
        kp = pinch_optimal_axis_shipped_table(side)
        ke = p.thumb_axis
        ki = opposition_pinch_intersection_axis(side)
        scan = great_circle_scan(side)
        feasible = [r for r in scan if r["pinch_free_mm"]
                    <= ts.PINCH_GAP_LIMIT_MM]
        pareto = min(feasible, key=lambda r: r["opposition_reach_mm"])
        blender_declared = float(s["blender_thumb_pinch_gap_mm_declared_axis"])
        blender_super = float(
            s["blender_thumb_pinch_gap_mm_superseded_driver"])
        model_declared = pinch_gap_shipped_table_mm(side, kd)
        model_super = pinch_gap_shipped_table_mm(side, kc)
        out["sides"][side] = {
            "axes": {
                "declared": _axis_row(side, "declared opposition_axis", kd),
                "brute_cardinal": _axis_row(
                    side, "brute-probed cardinal (superseded driver)", kc),
                "pinch_optimal": _axis_row(
                    side, "pinch-optimal, shipped curl table", kp),
                "elected_palm_cardinal": _axis_row(
                    side, "six-way palm cardinal the model elects", ke),
                "unconstrained_intersection": _axis_row(
                    side, "intersection of the two optimum great circles",
                    ki),
                "pareto_best_opposition_under_limit": _axis_row(
                    side, "best opposition among free-table gaps <= limit",
                    pareto["axis"]),
            },
            "axis_invariant_facts": o1_o3(side),
            "angles_deg": {
                "declared_to_pinch_optimal": round(
                    fr.angle_between_deg(kd, kp), 6),
                "cardinal_to_declared": round(
                    fr.angle_between_deg(kc, kd), 6),
                "cardinal_to_pinch_optimal": round(
                    fr.angle_between_deg(kc, kp), 6),
                "cardinal_error_deg_in_fixture": float(
                    s["bend_axes_declared_axis"]["Thumb"]
                    ["cardinal_error_deg"]),
                "declared_to_nearest_feasible_arc_point": round(min(
                    fr.angle_between_deg(kd, r["axis"]) for r in feasible), 6),
                "cardinal_to_nearest_feasible_arc_point": round(min(
                    fr.angle_between_deg(kc, r["axis"]) for r in feasible), 6),
            },
            "blender_comparison_mm": {
                "declared_blender": blender_declared,
                "declared_model": round(model_declared, 6),
                "declared_model_minus_blender": round(
                    model_declared - blender_declared, 6),
                "superseded_blender": blender_super,
                "superseded_model": round(model_super, 6),
                "superseded_model_minus_blender": round(
                    model_super - blender_super, 6),
                "blender_delta": round(blender_declared - blender_super, 6),
                "model_delta": round(model_declared - model_super, 6),
                "delta_disagreement": round(
                    abs((model_declared - model_super)
                        - (blender_declared - blender_super)), 6),
            },
            "feasible_arc": {
                "step_deg": ARC_STEP_DEG,
                "points": len(feasible),
                "of": len(scan),
                "psi_span_deg": [feasible[0]["psi_deg"],
                                 feasible[-1]["psi_deg"]],
                "o4_deg_range": [round(min(r["o4_deg"] for r in feasible), 6),
                                 round(max(r["o4_deg"] for r in feasible), 6)],
                "opposition_reach_mm_range": [
                    round(min(r["opposition_reach_mm"] for r in feasible), 6),
                    round(max(r["opposition_reach_mm"] for r in feasible), 6)],
                "widest_separation_deg": round(max(
                    fr.angle_between_deg(a["axis"], b["axis"])
                    for a in feasible for b in feasible), 6),
            },
            "o4_reference_disagreement": {
                "rig_reported_o4_deg": s["opposition"]["thumb_flexion_plane_deg"],
                "o4_of_brute_cardinal_against_derived_finger_hinge":
                    round(o4_deg(side, kc), 6),
                "why": (
                    "the rig's O4 is measured against the three fingers' "
                    "BRUTE-ELECTED BONE-LOCAL cardinals, which this fixture "
                    "records only as a letter and a sign and which therefore "
                    "cannot be carried into palm coordinates; the derived "
                    "reference here is the fingers' palm-plane flexion hinge, "
                    "which is the objective the contract itself names for a "
                    "finger. BOTH clear the gate for every axis measured, so "
                    "the verdict does not turn on the choice; the MARGIN "
                    "does."),
            },
        }
    return out


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


# =====================================================================
# TESTS
# =====================================================================

# --- the inputs are what this lane thinks they are -------------------

def test_the_contract_really_does_declare_one_axis_twice():
    """The premise of the whole lane, read from the contract."""
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    digits = contract["hands"]["digits"]
    thumb = next(d for d in digits if d["name"] == "Thumb")
    curl, opp = thumb["curl_axis"], thumb["opposition_axis"]
    assert curl["target"]["point"] == opp["target"]["point"]
    assert curl["target"]["digit"] == opp["target"]["digit"] == "Index"
    assert (curl["derivation"]["function"]
            == opp["derivation"]["function"]
            == "factory.motion.digit_axis.elect_closing_axis")
    assert (curl["derivation"]["required_basis"]
            == opp["derivation"]["required_basis"] == "tip-to-target")
    # Neither declares components: that is what makes them re-derivable.
    assert "why_not_a_literal_vector" in curl
    assert "why_not_a_literal_vector" in opp


def test_the_palm_frame_rederivation_reproduces_the_measured_axis():
    """Re-derived from the rest chain vs projected from Blender's world
    axis. Two paths, one answer, so neither is a transcription."""
    for side in SIDES:
        got = declared_axis(side)
        measured = fixture_declared_axis_in_palm(side)
        assert fr.angle_between_deg(got, measured) < 1.0e-3, side


def test_the_brute_cardinal_recovery_is_validated_three_ways():
    left = brute_cardinal_axis("Left")
    right = brute_cardinal_axis("Right")
    for side, k in (("Left", left), ("Right", right)):
        err = float(_doc()["sides"][side]["bend_axes_declared_axis"]["Thumb"]
                    ["cardinal_error_deg"])
        # 1. it is exactly cardinal_error_deg from the declared axis
        assert abs(fr.angle_between_deg(k, declared_axis(side)) - err) < 1e-6
        # 2. it sits 32.000 deg off the palm normal, which is O1
        off_normal = _fold(fr.angle_between_deg(
            k, ts.PALM_N if side == "Right" else
            tuple(-v for v in ts.PALM_N)))
        assert abs(off_normal - 32.0) < 1e-3, (side, off_normal)
    # 3. derived independently per side, it still mirrors exactly
    assert max(abs(a - b) for a, b in
               zip(fr.mirror_pseudo(left), right)) < 1e-6


# --- the screen is validated against Blender before it is believed ---

def test_the_model_reproduces_the_blender_move_it_is_being_asked_about():
    """The one measurement that licenses every other number here.

    The model's ABSOLUTE offset is ~0.72 mm on this rig. What this lane
    reasons from is the DIFFERENCE between two axes, and the model
    reproduces Blender's own 7.099 mm to 0.011 mm on both hands.
    """
    a = analyse()
    for side in SIDES:
        row = a["sides"][side]["blender_comparison_mm"]
        assert 0.0 < row["superseded_model_minus_blender"] < 0.8, side
        assert 0.0 < row["declared_model_minus_blender"] < 0.8, side
        assert row["blender_delta"] > 7.0, side
        assert row["delta_disagreement"] < 0.05, (side, row)


def test_a_quantised_palm_axis_is_where_the_old_model_error_came_from():
    """NEGATIVE CONTROL on the previous instrument.

    ``seedsolve``'s caveat records the model as starting 5.6045 mm from
    Blender's 52.7458. That figure is measured against the SIX-WAY palm
    cardinal ``elect_curl_axis`` elects, not against the hinge Blender
    drove. Use the recovered hinge and the disagreement collapses by an
    order of magnitude. Nothing here is wrong with thumbsolve; the
    quantisation is documented in its own ``SIGNED_PALM_AXES`` note. It
    matters because 5.6045 mm would have swamped the 7.1 mm this lane
    exists to explain.
    """
    for side in SIDES:
        elected = pinch_gap_shipped_table_mm(side, _problem(side).thumb_axis)
        recovered = pinch_gap_shipped_table_mm(side, brute_cardinal_axis(side))
        blender = float(_doc()["sides"][side]
                        ["blender_thumb_pinch_gap_mm_superseded_driver"])
        assert abs(elected - blender) > 5.0, side
        assert abs(recovered - blender) < 0.8, side


# --- question 1: how far apart, and does it mirror -------------------

def test_the_two_axes_are_far_apart_and_identically_so_on_both_hands():
    a = analyse()
    left = a["sides"]["Left"]["angles_deg"]["declared_to_pinch_optimal"]
    right = a["sides"]["Right"]["angles_deg"]["declared_to_pinch_optimal"]
    assert 33.0 < left < 34.5
    assert abs(left - right) < 1e-3


@pytest.mark.parametrize("name", ["declared", "brute_cardinal",
                                  "pinch_optimal"])
def test_every_axis_mirrors_as_a_pseudovector(name):
    a = analyse()
    left = a["sides"]["Left"]["axes"][name]["axis_palm"]
    right = a["sides"]["Right"]["axes"][name]["axis_palm"]
    assert fr.angle_between_deg(fr.mirror_pseudo(left), right) < 1.0e-3, name


@pytest.mark.parametrize("name", ["declared", "brute_cardinal",
                                  "pinch_optimal"])
def test_the_componentwise_mirror_is_driven_to_failure(name):
    """NEGATIVE CONTROL. The mistake this campaign already shipped once
    on eyelids: mirroring a rotation axis as if it were a position. It
    must be wrong by a whole rotation sense, or the mirror test above is
    passing for free."""
    a = analyse()
    left = a["sides"]["Left"]["axes"][name]["axis_palm"]
    right = a["sides"]["Right"]["axes"][name]["axis_palm"]
    wrong = fr.componentwise_mirror(left)
    assert fr.angle_between_deg(wrong, right) > 170.0, name


# --- question 2: what each axis costs the other objective ------------

def test_the_declared_axis_is_the_worst_of_the_three_for_the_pinch():
    a = analyse()
    for side in SIDES:
        ax = a["sides"][side]["axes"]
        assert (ax["declared"]["pinch_shipped_table_mm"]
                > ax["brute_cardinal"]["pinch_shipped_table_mm"]
                > ax["pinch_optimal"]["pinch_shipped_table_mm"]), side
        assert (ax["declared"]["pinch_free_table_mm"]
                > ax["brute_cardinal"]["pinch_free_table_mm"]
                > ax["pinch_optimal"]["pinch_free_table_mm"]), side


def test_the_declared_axis_is_the_global_optimum_for_opposition():
    """It is not merely good at opposition: it attains the closed-form
    minimum ``| |thumb| - |thumb root to Index pad| |`` exactly, which is
    what electing ``cross(reach, toward)`` means."""
    for side in SIDES:
        p = _problem(side)
        rows = _doc()["sides"][side]["rest_chain_palm_mm"]
        r = ts._norm(ts._sub(p.thumb.rest_tip, p.thumb.root))
        t = ts._norm(ts._sub(_pt(rows["Index"][-1]["tail_palm"]),
                             p.thumb.root))
        assert abs(opposition_reach_mm(side, declared_axis(side))
                   - abs(r - t)) < 1e-6, side


def test_the_pinch_optimal_axis_costs_the_opposition_objective_a_lot():
    """And it costs the three DECLARED gates nothing, which is the whole
    trap: the criterion that would have said "splitting is free" cannot
    fail here."""
    a = analyse()
    for side in SIDES:
        ax = a["sides"][side]["axes"]
        assert ax["pinch_optimal"]["opposition_reach_mm"] > 50.0, side
        assert ax["declared"]["opposition_reach_mm"] < 10.0, side
        assert (ax["pinch_optimal"]["opposition_reach_mm"]
                > 5.0 * ax["declared"]["opposition_reach_mm"]), side
        # ... while O4 waves every one of them through
        for row in ax.values():
            assert row["o4_deg"] >= ts.GATE_O4_MIN_DEG, (side, row["name"])


def test_o1_and_o3_cannot_see_the_axis_at_all():
    """Two of the three opposition gates are rest-pose facts. Proven by
    driving four different axes through ``thumbsolve.opposition_facts``
    on one unchanged chain and getting one answer."""
    for side in SIDES:
        p = _problem(side)
        seen = set()
        for k in (declared_axis(side), brute_cardinal_axis(side),
                  pinch_optimal_axis_shipped_table(side), ts.PALM_F):
            f = ts.opposition_facts(p.thumb, k, ts.PALM_S, p.palm_length_mm)
            seen.add((round(f["thumb_opposition_deg"], 9),
                      round(f["thumb_base_proximal_fraction"], 9)))
        assert len(seen) == 1, (side, seen)
        o1, o3 = seen.pop()
        assert o1 >= ts.GATE_O1_MIN_DEG and o3 <= ts.GATE_O3_MAX_FRACTION


def test_the_o4_gate_is_alive_even_though_it_never_fires_here():
    """NEGATIVE CONTROL. If O4 passed for every conceivable axis it would
    be a dead gate and its silence would mean nothing. Aim the thumb's
    hinge straight down the fingers' own hinge and it fails."""
    for side in SIDES:
        dead_on = mean_finger_bend_axis(side)
        assert o4_deg(side, dead_on) < 1e-6, side
        assert o4_deg(side, dead_on) < ts.GATE_O4_MIN_DEG, side


# --- question 3: where the brute cardinal actually sits --------------

def test_the_brute_cardinal_is_nearer_the_declared_axis_than_the_optimum():
    """So the old instrument was NOT accidentally measuring the pinch.

    It was measuring the SAME aim objective as the declared axis, coarsely
    -- 11.26 deg is the six-cardinal quantisation error of that objective.
    Its 52.7458 was neither the declared case nor the best case: it sat
    6.6 mm short of the best axis in the model.
    """
    a = analyse()
    for side in SIDES:
        ang = a["sides"][side]["angles_deg"]
        assert ang["cardinal_to_declared"] < ang["cardinal_to_pinch_optimal"]
        assert abs(ang["cardinal_to_declared"]
                   - ang["cardinal_error_deg_in_fixture"]) < 1e-5
        ax = a["sides"][side]["axes"]
        assert (ax["brute_cardinal"]["pinch_shipped_table_mm"]
                - ax["pinch_optimal"]["pinch_shipped_table_mm"]) > 5.0, side


# --- the seed trap, explained rather than merely reported ------------

def test_the_plane_floor_is_a_floor_and_is_not_attained_everywhere():
    """NEGATIVE CONTROL on the floor. The curl bands all start at 0, so
    the curl is one-directional; reverse the hinge and the floor becomes
    unreachable by most of the miss vector. A floor that were attained
    everywhere would make the great-circle argument below trivially true
    and would be the wrong reason to believe it."""
    side = "Left"
    kp = pinch_optimal_axis_shipped_table(side)
    reversed_axis = tuple(-v for v in kp)
    assert plane_bound_mm(side, reversed_axis) < 1e-3
    assert pinch_gap_free_table_mm(side, reversed_axis) > 50.0
    for k in ss.fibonacci_axes(24):
        assert (pinch_gap_free_table_mm(side, k)
                >= plane_bound_mm(side, k) - 1e-6)


def test_the_settled_curl_plane_bound_is_reproduced_not_rederived():
    """15.447238 is settled and this lane does not relitigate it. It is
    reproduced here to prove the plane instrument is the same one: it is
    the miss vector's component along the six-way palm cardinal the model
    elects, measured from the REST TIP (offset 59.351 mm) and not from
    the root."""
    for side in SIDES:
        elected = _problem(side).thumb_axis
        assert abs(plane_bound_mm(side, elected) - 15.447238) < 1e-4, side

        # UPDATED 2026-09-04. This asserted that the module returned
        # 43.9038 -- the value measured from the ROOT -- and called it
        # "a different quantity", which it was. z16-solver-axis-truth
        # repaired `curl_plane_residual_mm` to subtract the plane offset,
        # so the module now returns the SAME quantity this lane derives.
        # The two instruments agreeing is a stronger statement than the
        # lane could make when it was written.
        module = ts.curl_plane_residual_mm(
            _thumb_chain(side), elected, _problem(side).finger_tip())
        assert abs(module - plane_bound_mm(side, elected)) < 1e-6, side
        assert abs(module - 15.447238) < 1e-4, (side, module)

        # The root-based figure is still recoverable, explicitly, and it
        # is still 43.9038 -- so the superseded number stays identifiable
        # rather than simply vanishing.
        chain = _thumb_chain(side)
        root_based = abs(ts._dot(
            ts._sub(_problem(side).finger_tip(), chain.root),
            ts._unit(elected)))
        assert abs(root_based - 43.9038) < 1e-3, (side, root_based)


def test_every_seeded_solution_lands_on_one_great_circle():
    """WHAT THE PUBLISHED 82.99 DEGREE SEED SPREAD ACTUALLY IS.

    Across 48 deterministic seeds ``curl_and_axis`` elects axes up to
    82.99 deg apart while every one reaches the target. That is not
    solver noise: the pinch floor ``|(target - rest_tip).k|`` is zero on
    a whole great circle, and every solved axis lies on it. A seed is
    therefore not choosing an arbitrary direction -- it is choosing a
    POINT ON A ONE-PARAMETER FAMILY, and by the arc scan below that
    choice is exactly a choice of opposition quality.
    """
    side = "Left"
    p = _problem(side)
    dhat = ts._unit(ts._sub(p.finger_tip(), p.thumb.rest_tip))
    report = ss.seed_sensitivity(p, "curl_and_axis", gate_constrained=True)
    solved = [r for r in report["rows"] if r["meets_limit"]]
    assert len(solved) == 48
    assert report["answer_spread"]["axis_deg_from_first_solution"]["max"] > 80.0
    for row in solved:
        assert abs(ts._dot(dhat, ts._unit(row["thumb_axis"]))) < 2e-3, row


def test_the_pinch_optimal_axis_is_an_arc_and_not_a_vector():
    a = analyse()
    for side in SIDES:
        arc = a["sides"][side]["feasible_arc"]
        assert arc["points"] >= 40
        assert arc["widest_separation_deg"] > 80.0, side
        # every point of it clears the O4 gate ...
        assert arc["o4_deg_range"][0] >= ts.GATE_O4_MIN_DEG, side
        # ... and none of it opposes as well as the declared axis does
        best = arc["opposition_reach_mm_range"][0]
        declared = a["sides"][side]["axes"]["declared"]["opposition_reach_mm"]
        assert best > 2.0 * declared, side


def test_the_two_objectives_optimum_sets_meet_but_not_inside_the_anatomy():
    """The paper answer to "can one axis serve both?" is yes: two great
    circles always intersect. Driven to failure here -- at the
    intersection the pinch FLOOR is zero and the achievable gap is not,
    because the flexion envelope cannot reach the in-plane target."""
    for side in SIDES:
        ki = opposition_pinch_intersection_axis(side)
        assert plane_bound_mm(side, ki) < 1e-6, side
        assert abs(opposition_reach_mm(side, ki)
                   - opposition_reach_mm(side, declared_axis(side))) < 1e-6
        assert pinch_gap_free_table_mm(side, ki) > 20.0, side


# --- the deliverable is bound to the measurement ---------------------

def test_the_committed_report_carries_the_numbers_this_file_measured():
    """A report that drifts from its producer is the false green this
    campaign exists to refuse."""
    assert REPORT_DOC.exists(), REPORT_DOC
    text = REPORT_DOC.read_text(encoding="utf-8")
    a = analyse()["sides"]["Left"]
    required = [
        "%.4f" % a["axes"]["declared"]["pinch_shipped_table_mm"],
        "%.4f" % a["axes"]["brute_cardinal"]["pinch_shipped_table_mm"],
        "%.4f" % a["axes"]["pinch_optimal"]["pinch_shipped_table_mm"],
        "%.4f" % a["axes"]["declared"]["opposition_reach_mm"],
        "%.4f" % a["axes"]["pinch_optimal"]["opposition_reach_mm"],
        "%.3f" % a["angles_deg"]["declared_to_pinch_optimal"],
        "%.4f" % a["blender_comparison_mm"]["delta_disagreement"],
    ]
    missing = [v for v in required if v not in text]
    assert not missing, missing
    for phrase in ("SCREEN", "not a pinch result"):
        assert phrase in text, phrase


if __name__ == "__main__":  # pragma: no cover - the regeneration path
    import sys

    def _plain(o):
        if isinstance(o, dict):
            return {k: _plain(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_plain(v) for v in o]
        return o

    out = _plain(analyse())
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(
            json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    else:
        print(json.dumps(out, indent=1))
