"""The O4 trajectory metric, driven to failure on every claim it makes.

WHAT THIS SUITE IS FOR. `factory/motion/o4traj.py` replaces a gate that
scored its worst case 90.000000 deg -- the maximum the statistic could
return -- so "it works on the good case" is worth almost nothing here.
Every positive assertion below is paired with a negative control that
must FAIL, and each control must fail FOR ITS OWN REASON rather than
incidentally. That is the ruling's wording and it is the difference
between a metric and a coincidence.

HOW THE CONTROLS ARE BUILT, AND WHY THAT SHAPE. Each is the HONEST
TRAJECTORY WITH EXACTLY ONE COMPONENT SUPPRESSED. The planar paw is the
honest motion with its out-of-plane component removed; the pure curl is
the honest motion with its across-palm component removed. Nothing else
changes -- same pad, same frame, same sample count, same target -- so
when exactly one condition flips it is because that condition is
measuring that component and not because two fixtures differ in six
ways. Building them by choosing different hinge axes was tried first
and rejected: it moved three quantities at once and could not show
which one the condition was reading.

THE CONTROLS THE RULING NAMES, and where each lives:

    planar paw            test_a_planar_paw_fails_on_volar_excursion
    pure curl             test_a_pure_curl_fails_on_across_palm_progress
    roll-only edit        test_a_roll_only_edit_changes_nothing_at_all
    wrong handedness      test_a_wrong_side_declaration_fails_handedness
    target-away           test_a_target_behind_the_pad_fails_the_approach
    endpoint teleport     test_an_endpoint_only_motion_is_a_teleport
    discontinuous path    test_a_path_with_one_jump_is_discontinuous
    missing pad           test_an_empty_pad_is_stop_and_never_zero
    missing trajectory    test_a_motion_that_cannot_be_sampled_stops

NO COMPONENT-WISE MIRRORING IS USED ANYWHERE IN THIS FILE, including in
the fixtures -- the interface forbids it there too. The wrong-handedness
control is therefore built by DECLARING the wrong side on honest
geometry, not by negating a coordinate. The synthetic left and right
hands carry different numbers rather than negated ones, so neither can
be read off the other.

TWO GEOMETRIES, AND THE REASON THERE ARE TWO.

  ZYVRAX, quoted out of `tests/fixtures/motion/
  zyvrax-thumb-pinch-geometry-8.4.0.json`. It is the subject, and under
  this contract IT FAILS -- on volar excursion, and on nothing else. Its
  thumb pad starts 59.351 mm volar of the palm plane and DESCENDS to
  meet an index that rises. That is measured twice by two independent
  routes and both are asserted below.

  SYNTHETIC, authored here. A hand whose thumb genuinely opposes, so the
  PASS branch of every condition is exercised by something. It is
  labelled synthetic everywhere it appears and it certifies nothing
  about any avatar.
"""
from __future__ import annotations

import copy
import io
import math
import tokenize

import pytest

from factory.motion import digit_axis as da
from factory.motion import o4traj


CANDIDATE = "a" * 64

#: The palm frame in PALM COORDINATES. Passing the identity frame with a
#: zero origin, and telling the module its points are already in palm
#: millimetres, keeps these tests about the metric rather than about the
#: frame transform. The armature-space path is exercised separately by
#: `test_the_frame_transform_is_the_same_one_o4_uses`.
PALM_IDENTITY = {
    "F": [1.0, 0.0, 0.0],
    "S": [0.0, 1.0, 0.0],
    "N": [0.0, 0.0, 1.0],
    "knuckle_centroid": [0.0, 0.0, 0.0],
    "palm_length_mm": 120.944893,
}

# ---------------------------------------------------------------------
# ZYVRAX. Palm coordinates (F, S, N) in millimetres, quoted from
# `rest_chain_palm_mm` and `blender_pinch_tip_palm_mm` in the 8.4.0
# fixture. Quoted, not mirrored: both sides are read out of the document.
# ---------------------------------------------------------------------

ZYVRAX = {
    "Left": {
        "pivot": (-34.106, 15.0, 0.0),      # LeftThumbProximal.head
        "pad": (44.637, 68.113, 59.351),    # LeftThumbDistal.tail
        "target": (54.760, -35.253, 7.022),  # LeftIndexDistal.tail
        "thumb_tip_at_pinch": (53.095, 4.957, 41.664),
        "index_tip_at_pinch": (17.825, -34.201, 43.854),
    },
    "Right": {
        "pivot": (-34.106, -15.0, 0.0),
        "pad": (44.637, -68.113, 59.351),
        "target": (54.760, 35.253, 7.022),
        "thumb_tip_at_pinch": (53.095, -4.957, 41.665),
        "index_tip_at_pinch": (17.825, 34.201, 43.854),
    },
}

# ---------------------------------------------------------------------
# SYNTHETIC. A hand whose thumb opposes. Authored, not derived, and the
# two sides carry different magnitudes so neither is the other's mirror.
# ---------------------------------------------------------------------

SYNTH = {
    "Left": {
        "pivot": (-25.0, -30.0, 0.0),
        "pad": (5.0, -50.0, -15.0),
        "target": (55.0, -35.0, 40.0),
        "angle_deg": 55.0,
    },
    "Right": {
        "pivot": (-22.0, 27.0, 1.0),
        "pad": (7.0, 46.0, -13.0),
        "target": (52.0, 31.0, 37.0),
        "angle_deg": 51.0,
    },
}


# ---------------------------------------------------------------------
# Fixture construction
# ---------------------------------------------------------------------

def _pad(points, floor=o4traj.CONTRACT_PAD_WEIGHT_FLOOR,
         bone="ThumbDistal"):
    return {
        "vertices": [{"co": list(p), "weight": floor} for p in points],
        "weight_floor": floor,
        "bone": bone,
        "space": "palm_mm",
        "unit": "mm",
    }


def _cloud(tip, radius=4.0):
    """A symmetric pad around the tip, so the centroid IS the tip."""
    out = [tuple(tip)]
    for axis in ((radius, 0.0, 0.0), (0.0, radius, 0.0),
                 (0.0, 0.0, radius)):
        out.append(da.add(tip, axis))
        out.append(da.sub(tip, axis))
    return out


def _target(point, surface=True):
    """The opposition target, with the surface it sits on.

    `endpoint_surface_gap_mm` is a REQUIRED fact and it is a SURFACE
    gap; a point cannot answer it, so the fixtures carry a small patch
    around the index fingertip.
    """
    out = {"point": list(point), "space": "palm_mm", "unit": "mm"}
    if surface:
        out["surface"] = [list(point),
                          list(da.add(point, (3.0, 0.0, 0.0))),
                          list(da.add(point, (0.0, 0.0, 3.0)))]
    return out


def _closing_axis(pivot, pad, target):
    """The contract's opposition hinge, from three points.

    unit((pad - pivot) x (target - pivot)), oriented so a positive
    rotation carries the pad toward the target. This is
    `digit_axis.elect_closing_axis`'s `tip-to-target` basis, which
    `contracts/anatomy/lord-zyvrax.json` declares for both `curl_axis`
    and `opposition_axis`. Positions only: no roll, no bone matrix, no
    `bend_axis`.
    """
    reach = da.sub(pad, pivot)
    toward = da.sub(target, pivot)
    axis = da.unit(da.cross(reach, toward))
    step = da.rotation_about(axis, math.radians(1.0))
    if da.length(da.sub(da.mat_apply(step, reach), toward)) > da.length(
            da.sub(reach, toward)):
        axis = da.scale(axis, -1.0)
    return axis


def _hinge(geometry, side, angle_deg=None, name="contract opposition"):
    return {
        "kind": "hinge",
        "side": side,
        "pivot_palm_mm": list(geometry["pivot"]),
        "axis_palm": list(_closing_axis(
            geometry["pivot"], geometry["pad"], geometry["target"])),
        "angle_deg": float(angle_deg if angle_deg is not None
                           else geometry.get("angle_deg", 45.0)),
        "start_pose": "neutral",
        "end_pose": "opposition",
        "name": f"{name}, neutral -> opposition",
        "source": "tests/unit/motion/test_o4_trajectory.py",
    }


def _measure(geometry, side, motion=None, pads=None, target=None,
             samples=o4traj.DEFAULT_SAMPLES, provenance=...):
    if provenance is ...:
        provenance = {"candidate": CANDIDATE}
    return o4traj.sample_opposition_trajectory(
        pads if pads is not None else _pad(_cloud(geometry["pad"])),
        PALM_IDENTITY,
        motion if motion is not None else _hinge(geometry, side),
        target if target is not None else _target(geometry["target"]),
        samples=samples,
        provenance=provenance,
    )


def _synth(side="Left", **kwargs):
    return _measure(SYNTH[side], side, **kwargs)


def _zyvrax(side="Left", **kwargs):
    return _measure(ZYVRAX[side], side, **kwargs)


def _suppressed_path(geometry, side, keep):
    """The honest hinge with one palm-frame component held constant.

    `keep` is the set of component indices allowed to move: 0 = F,
    1 = across the palm (S), 2 = volar (N). Everything else about the
    control is identical to the honest run -- same pad, same frame, same
    sample count, same target -- so exactly one measured quantity
    changes.
    """
    honest = _measure(geometry, side)
    points = [row["point_palm_mm"] for row in honest["samples"]]
    start = points[0]
    knots = []
    for i, point in enumerate(points):
        translation = [
            (point[k] - start[k]) if k in keep else 0.0
            for k in range(3)]
        knots.append({"t": i / float(len(points) - 1),
                      "translation": translation})
    return {"kind": "path", "side": side, "knots": knots,
            "pivot_palm_mm": list(geometry["pivot"]),
            "start_pose": "neutral", "end_pose": "opposition",
            "name": f"honest trajectory with components {sorted(keep)} "
                    "only",
            "source": "tests/unit/motion/test_o4_trajectory.py"}


def _thresholds(gate_eligible=True, **overrides):
    """A stand-in threshold document.

    NOT a proposal and NOT pre-registered. It exists so this suite can
    exercise the PASS branch of each magnitude comparison. The real one
    is `factory/motion/data/o4_thresholds.json`, which
    `z22-o4-calibration` owns and pre-registers from fixtures without
    looking at the preferred candidate. EVERY NEGATIVE CONTROL BELOW IS
    ASSERTED WITH `thresholds=None`, so nothing in this file can make a
    control fail -- or pass -- by choosing a number.
    """
    raw = {"across_palm_progress_mm": 1.0,
           "volar_excursion_mm": 1.0,
           "target_progress_mm": 1.0,
           "step_ratio_max": 4.0}
    raw.update(overrides)
    return {"schema": "af-o4-thresholds/1",
            "version": "test-stand-in-not-pre-registered",
            "raw_mm": raw,
            "gate_eligible": gate_eligible}


# =====================================================================
# 1. The synthetic positive control: all five conditions can pass
# =====================================================================

@pytest.mark.parametrize("side", ["Left", "Right"])
def test_a_thumb_that_opposes_passes_all_five_conditions(side):
    facts = _synth(side)
    assert facts["stop_reasons"] == [], facts["stop_reasons"]
    assert facts["across_palm_progress_mm"] > 0.0
    assert facts["volar_excursion_mm"] > 0.0
    assert facts["target_progress_mm"] > 0.0
    assert facts["path_length_mm"] > 0.0
    assert facts["sample_count"] == o4traj.DEFAULT_SAMPLES
    assert facts["handedness"]["measured_side"] == side
    assert facts["endpoint_surface_gap_mm"] is not None
    verdict = o4traj.evaluate(facts, _thresholds())
    assert verdict["verdict"] == o4traj.PASS, verdict["conditions"]
    assert verdict["failed"] == [] and verdict["stopped"] == []


def test_the_two_synthetic_sides_are_measured_independently():
    """Neither side's numbers can be read off the other's.

    The synthetic hands carry different magnitudes on purpose, so if any
    part of the module derived one side from the other these would agree
    where they should not.
    """
    left = _synth("Left")
    right = _synth("Right")
    assert left["across_palm_progress_mm"] != right[
        "across_palm_progress_mm"]
    assert (left["handedness"]["across_axis_palm"]
            != right["handedness"]["across_axis_palm"])
    assert left["handedness"]["measured_side"] == "Left"
    assert right["handedness"]["measured_side"] == "Right"


# =====================================================================
# 2. ZYVRAX, measured. It fails, on one condition, and here is which
# =====================================================================

@pytest.mark.parametrize("side", ["Left", "Right"])
def test_zyvrax_crosses_the_palm_and_approaches_the_index(side):
    """The two conditions this rig's thumb DOES satisfy.

    Recorded so the failure below cannot be read as the metric refusing
    everything it is shown.
    """
    facts = _zyvrax(side)
    assert facts["across_palm_progress_mm"] > 0.0
    assert facts["target_progress_mm"] > 0.0
    assert facts["handedness"]["measured_side"] == side


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_zyvrax_fails_on_volar_excursion_and_on_nothing_else(side):
    """THE FINDING. The thumb pad DESCENDS during opposition.

    It starts 59.351 mm volar of the palm plane -- far higher than the
    index it is closing on -- so travelling toward the index carries it
    DOWN. `volar_excursion_mm` is the signed displacement, so it reads
    zero, and condition 2 refuses. Under the superseded axis-angle
    statistic this same rig read 63.093999 deg and PASSED.
    """
    facts = _zyvrax(side)
    assert facts["volar_excursion_mm"] == pytest.approx(0.0, abs=1e-9)
    assert facts["volar_position_mm"]["at_neutral"] == pytest.approx(
        59.351, abs=1e-3)
    assert (facts["volar_position_mm"]["at_end"]
            < facts["volar_position_mm"]["at_neutral"])
    verdict = o4traj.evaluate(facts, _thresholds())
    assert verdict["verdict"] == o4traj.FAIL
    assert verdict["failed"] == ["volar_excursion"], verdict["conditions"]


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_committed_pinch_fixture_agrees_that_the_thumb_descends(side):
    """The same finding by a second, independent route.

    These are Blender's own posed measurements out of the 8.4.0 fixture
    -- not this module's model of the motion. The thumb tip loses 17.687
    mm of volar height while the index gains 36.832 mm. Two routes, one
    conclusion; that is what stops the finding being an artefact of the
    hinge this suite chose.
    """
    rig = ZYVRAX[side]
    thumb_delta = rig["thumb_tip_at_pinch"][2] - rig["pad"][2]
    index_delta = rig["index_tip_at_pinch"][2] - rig["target"][2]
    assert thumb_delta == pytest.approx(-17.687, abs=2e-3)
    assert index_delta == pytest.approx(36.832, abs=1e-3)
    assert thumb_delta < 0.0 < index_delta


def test_the_superseded_statistic_would_have_passed_this_rig():
    """Why the contract needed versioning rather than a new threshold.

    63.093999 deg clears a 45 deg lower bound comfortably, on the rig
    whose pad this suite has just measured descending. The number is
    quoted from the standings table, not recomputed.
    """
    standing = o4traj.CONTRACT_STANDINGS["repaired_axis_angle_o4"]
    assert standing["measured_on_this_rig_deg"] == 63.093999
    assert standing["measured_on_a_planar_paw_deg"] == 90.000000
    assert standing["standing"] == "VALID_DIAGNOSTIC_ONLY / NOT_GATE_ELIGIBLE"


# =====================================================================
# 3. The five conditions, each driven to failure for its own reason
# =====================================================================

def test_a_planar_paw_fails_on_volar_excursion():
    """MOVES ONLY SIDEWAYS IN THE PALM PLANE.

    The honest synthetic trajectory with its out-of-plane component
    suppressed and nothing else touched. This is the hand the superseded
    statistic scored 90.000000 deg -- its best possible score -- and the
    exact failure O4 existed to reject.
    """
    side = "Left"
    motion = _suppressed_path(SYNTH[side], side, keep={0, 1})
    facts = _synth(side, motion=motion)
    assert facts["volar_excursion_mm"] == pytest.approx(0.0, abs=1e-9)
    assert facts["across_palm_progress_mm"] > 0.0
    verdict = o4traj.evaluate(facts, None)
    assert verdict["verdict"] == o4traj.FAIL
    assert verdict["failed"] == ["volar_excursion"], verdict["conditions"]
    assert "planar paw" in verdict["conditions"]["volar_excursion"]["why"]


def test_a_pure_curl_fails_on_across_palm_progress():
    """NO ACROSS-PALM PROGRESS.

    The honest synthetic trajectory with its across-palm component
    suppressed. The pad rises out of the palm plane and closes on the
    target and is still not opposing, because it never leaves its own
    side of the hand.
    """
    side = "Left"
    motion = _suppressed_path(SYNTH[side], side, keep={0, 2})
    facts = _synth(side, motion=motion)
    assert facts["across_palm_progress_mm"] == pytest.approx(0.0,
                                                             abs=1e-9)
    assert facts["volar_excursion_mm"] > 0.0
    verdict = o4traj.evaluate(facts, None)
    assert verdict["verdict"] == o4traj.FAIL
    assert verdict["failed"] == ["across_palm_progress"], verdict[
        "conditions"]


def test_a_target_behind_the_pad_fails_the_approach():
    """VOLAR EXCURSION PRESENT, AND MOVING AWAY.

    The ruling names this one: a thumb travelling volarly but AWAY from
    the target must FAIL. The MOTION is the honest one, unchanged; only
    the thing it is supposed to be approaching has moved, which is what
    isolates condition 3 from conditions 1 and 2.
    """
    side = "Left"
    behind = (-60.0, -35.0, -60.0)
    facts = _synth(side, target=_target(behind))
    assert facts["across_palm_progress_mm"] > 0.0
    assert facts["volar_excursion_mm"] > 0.0
    assert facts["target_progress_mm"] < 0.0
    verdict = o4traj.evaluate(facts, None)
    assert verdict["verdict"] == o4traj.FAIL
    assert verdict["failed"] == ["target_approach"], verdict["conditions"]


def test_a_wrong_side_declaration_fails_handedness_and_only_that():
    """WRONG-SIDE, BUILT WITHOUT MIRRORING ANYTHING.

    The interface forbids component-wise mirroring "anywhere, including
    in a fixture", so this control is an HONEST LEFT HAND with an honest
    left motion, reported as a Right. Every geometric condition still
    passes; only handedness fails, and it fails because the opposition
    target sits at negative S in a right-handed palm frame with F distal
    and N volar, which is a left hand.
    """
    motion = dict(_hinge(SYNTH["Left"], "Left"), side="Right")
    facts = _synth("Left", motion=motion)
    assert facts["handedness"]["declared_side"] == "Right"
    assert facts["handedness"]["measured_side"] == "Left"
    verdict = o4traj.evaluate(facts, _thresholds())
    assert verdict["verdict"] == o4traj.FAIL
    assert verdict["failed"] == ["bilateral_handedness"], verdict[
        "conditions"]


def test_an_endpoint_only_motion_is_a_teleport():
    """ENDPOINT-ONLY TELEPORT.

    A motion that declares two poses and no interior cannot be sampled
    as asked. That is a structural refusal needing no threshold: 129
    points were requested and 2 arrived.
    """
    side = "Left"
    geometry = SYNTH[side]
    pivot = geometry["pivot"]
    axis = _closing_axis(pivot, geometry["pad"], geometry["target"])
    rot = da.rotation_about(axis, math.radians(geometry["angle_deg"]))
    motion = {
        "kind": "endpoint", "side": side,
        "pivot_palm_mm": list(pivot),
        "knots": [
            {"t": 0.0},
            {"t": 1.0, "rotation": [list(c) for c in rot],
             "translation": list(da.sub(pivot,
                                        da.mat_apply(rot, pivot)))},
        ],
        "start_pose": "neutral", "end_pose": "opposition",
    }
    facts = _synth(side, motion=motion)
    assert facts["sample_count"] == 2
    verdict = o4traj.evaluate(facts, None)
    assert verdict["verdict"] == o4traj.FAIL
    assert "executable_trajectory" in verdict["failed"]
    assert "teleport" in verdict["conditions"][
        "executable_trajectory"]["why"]


def test_a_path_with_one_jump_is_discontinuous():
    """DISCONTINUOUS PATH.

    Stationary for most of the path and then one jump. The median step
    is zero while the maximum is not, which is a discontinuity however
    small the jump -- and no threshold is needed to say so.
    """
    side = "Left"
    knots = [{"t": i / 32.0, "translation": [0.0, 0.0, 0.0]}
             for i in range(32)]
    knots.append({"t": 1.0, "translation": [0.0, 30.0, 30.0]})
    motion = {"kind": "path", "side": side, "knots": knots,
              "pivot_palm_mm": list(SYNTH[side]["pivot"]),
              "start_pose": "neutral", "end_pose": "opposition"}
    facts = _synth(side, motion=motion, samples=len(knots))
    assert facts["continuity"]["median_step_mm"] == 0.0
    assert facts["continuity"]["max_step_mm"] > 0.0
    verdict = o4traj.evaluate(facts, None)
    assert verdict["verdict"] == o4traj.FAIL
    assert "executable_trajectory" in verdict["failed"]
    assert "discontinuity" in verdict["conditions"][
        "executable_trajectory"]["why"]


def test_each_control_fails_exactly_one_condition():
    """The suite's own claim, checked in one place.

    "For its own reason rather than incidentally" is only true if the
    controls do not overlap, so this asserts the whole set at once
    rather than trusting five separate assertions to stay disjoint.
    """
    side = "Left"
    controls = {
        "volar_excursion": _synth(
            side, motion=_suppressed_path(SYNTH[side], side,
                                          keep={0, 1})),
        "across_palm_progress": _synth(
            side, motion=_suppressed_path(SYNTH[side], side,
                                          keep={0, 2})),
        "target_approach": _synth(
            side, target=_target((-60.0, -35.0, -60.0))),
        "bilateral_handedness": _synth(
            side, motion=dict(_hinge(SYNTH[side], side), side="Right")),
    }
    for expected, facts in controls.items():
        verdict = o4traj.evaluate(facts, _thresholds())
        assert verdict["failed"] == [expected], (expected,
                                                 verdict["failed"])


# =====================================================================
# 4. STOP is not zero, and STOP is not FAIL
# =====================================================================

def test_an_empty_pad_is_stop_and_never_zero():
    """`pads` EMPTY IS STOP.

    Not hypothetical on this subject. `thumbpinch` measures
    `{side}ThumbDistal` carrying ZERO vertices at the contract floor on
    every build in this lineage, so an empty pad is the CURRENT state of
    the real rig and the metric's answer to it is the whole question.
    """
    facts = _synth("Left", pads=_pad([]))
    assert facts["across_palm_progress_mm"] is None
    assert facts["volar_excursion_mm"] is None
    assert facts["path_length_mm"] is None
    codes = {r["code"] for r in facts["stop_reasons"]}
    assert "EMPTY_PAD" in codes
    verdict = o4traj.evaluate(facts, _thresholds())
    assert verdict["verdict"] == o4traj.STOP
    assert verdict["failed"] == []


def test_a_motion_that_cannot_be_sampled_stops():
    """MISSING TRAJECTORY. A hinge with no axis names no motion."""
    motion = dict(_hinge(SYNTH["Left"], "Left"))
    motion.pop("axis_palm")
    facts = _synth("Left", motion=motion)
    codes = {r["code"] for r in facts["stop_reasons"]}
    assert "INCOMPLETE_MOTION" in codes
    assert o4traj.evaluate(facts, _thresholds())["verdict"] == o4traj.STOP


def test_a_missing_weight_floor_stops_rather_than_being_chosen():
    """A floor this module picked is a floor this module could tune."""
    pads = {"vertices": [{"co": list(p)}
                         for p in _cloud(SYNTH["Left"]["pad"])],
            "space": "palm_mm", "unit": "mm"}
    facts = _synth("Left", pads=pads)
    codes = {r["code"] for r in facts["stop_reasons"]}
    assert "MISSING_WEIGHT_FLOOR" in codes
    assert o4traj.evaluate(facts, _thresholds())["verdict"] == o4traj.STOP


def test_a_weight_floor_below_the_contract_is_refused():
    """A lower floor admits vertices the contract does not call pad."""
    facts = _synth("Left",
                   pads=_pad(_cloud(SYNTH["Left"]["pad"]), floor=0.05))
    codes = {r["code"] for r in facts["stop_reasons"]}
    assert "WEIGHT_FLOOR_BELOW_CONTRACT" in codes


def test_a_missing_opposing_surface_leaves_the_gap_unmeasured():
    """A required fact that is missing is UNMEASURED, never a pass."""
    facts = _synth("Left",
                   target=_target(SYNTH["Left"]["target"], surface=False))
    assert facts["endpoint_surface_gap_mm"] is None
    codes = {r["code"] for r in facts["stop_reasons"]}
    assert "MISSING_OPPOSING_SURFACE" in codes
    verdict = o4traj.evaluate(facts, _thresholds())
    assert verdict["verdict"] == o4traj.STOP
    assert "endpoint_surface_gap_mm" in verdict["provenance_incomplete"]


def test_an_empty_opposing_surface_is_stop_and_not_an_infinite_gap():
    facts = _synth("Left", target={"point": list(SYNTH["Left"]["target"]),
                                   "surface": [], "space": "palm_mm",
                                   "unit": "mm"})
    codes = {r["code"] for r in facts["stop_reasons"]}
    assert "EMPTY_OPPOSING_SURFACE" in codes


def test_a_missing_candidate_is_unmeasured_not_anonymous():
    facts = _synth("Left", provenance={})
    assert facts["candidate"] is None
    codes = {r["code"] for r in facts["stop_reasons"]}
    assert "MISSING_CANDIDATE" in codes
    assert o4traj.evaluate(facts, _thresholds())["verdict"] == o4traj.STOP


def test_a_truncated_candidate_hash_is_refused_by_name():
    """A truncated hash is how a provenance message stops catching."""
    facts = _synth("Left", provenance={"candidate": CANDIDATE[:12]})
    assert facts["candidate"] is None
    codes = {r["code"] for r in facts["stop_reasons"]}
    assert "TRUNCATED_CANDIDATE" in codes


def test_fail_outranks_stop_so_a_measured_failure_is_not_softened():
    """The precedence this lane chose, made explicit and tested.

    A planar paw with no thresholds and no candidate identity has one
    condition definitively failed and several unmeasured. It reads FAIL,
    not STOP: a definite failure is knowledge, and letting an unrelated
    missing threshold soften it into "we could not tell" is the
    false-amber this repository keeps paying for.
    """
    side = "Left"
    facts = _synth(side,
                   motion=_suppressed_path(SYNTH[side], side,
                                           keep={0, 1}),
                   provenance={})
    verdict = o4traj.evaluate(facts, None)
    assert verdict["verdict"] == o4traj.FAIL
    assert verdict["stopped"]
    assert verdict["provenance_incomplete"]


def test_a_pad_on_the_palm_midline_names_no_across_direction():
    """STOP: there is no direction, not a progress of zero."""
    geometry = dict(SYNTH["Left"], pad=(5.0, 0.0, -15.0))
    facts = _measure(geometry, "Left")
    codes = {r["code"] for r in facts["stop_reasons"]}
    assert "NO_ACROSS_PALM_DIRECTION" in codes
    assert facts["across_palm_progress_mm"] is None


def test_a_target_on_the_palm_midline_names_no_side():
    facts = _synth("Left", target=_target((55.0, 0.0, 40.0)))
    codes = {r["code"] for r in facts["stop_reasons"]}
    assert "NO_CHIRALITY_READING" in codes
    verdict = o4traj.evaluate(facts, _thresholds())
    assert verdict["conditions"][
        "bilateral_handedness"]["verdict"] == o4traj.STOP


# =====================================================================
# 5. THE ROLL. This separates an honest metric from one that happens to
#    agree today.
# =====================================================================

_ROLL_NOISE = {
    "roll": 1.2345,
    "x_axis": [0.11, -0.93, 0.35],
    "bend_axis": [-0.7, 0.2, 0.68],
    "matrix": [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    "matrix_local": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    "rest_matrix": [[0.5, 0.5, 0.7], [0.7, -0.7, 0.0], [0.5, 0.5, -0.7]],
}


def _with_roll_noise(document):
    """Add every roll-shaped field this repo has ever read, everywhere."""
    out = copy.deepcopy(document)
    if isinstance(out, dict):
        out.update(copy.deepcopy(_ROLL_NOISE))
        for vertex in out.get("vertices", []) or []:
            if isinstance(vertex, dict):
                vertex.update(copy.deepcopy(_ROLL_NOISE))
    return out


def _measure_with_noise(geometry, side, motion=None):
    return o4traj.sample_opposition_trajectory(
        _with_roll_noise(_pad(_cloud(geometry["pad"]))),
        _with_roll_noise(PALM_IDENTITY),
        _with_roll_noise(motion or _hinge(geometry, side)),
        _with_roll_noise(_target(geometry["target"])),
        samples=o4traj.DEFAULT_SAMPLES,
        provenance={"candidate": CANDIDATE},
    )


def test_a_roll_only_edit_changes_nothing_at_all():
    """UNCHANGED, NOT MERELY STILL-FAILING.

    A roll-only edit moves no pad vertex, so it must move NO NUMBER --
    and not the evidence digest either, which is why the digest hashes
    the measured projection rather than the raw input dicts. The
    comparison is on the WHOLE returned document, not a tolerance on the
    interesting fields.
    """
    clean = _synth("Left")
    dirty = _measure_with_noise(SYNTH["Left"], "Left")
    assert dirty == clean
    assert dirty["evidence_digest"] == clean["evidence_digest"]


def test_a_roll_only_edit_changes_nothing_on_a_failing_case_either():
    """The invariance is not a property of passing.

    A metric that only held its value on the good case would still be
    gameable everywhere it mattered -- and this is the case that
    matters, because it is the real rig.
    """
    clean = _zyvrax("Right")
    dirty = _measure_with_noise(ZYVRAX["Right"], "Right")
    assert dirty == clean
    assert o4traj.evaluate(dirty, None) == o4traj.evaluate(clean, None)


def test_the_module_reads_no_roll_shaped_field_anywhere():
    """The source, not just the behaviour.

    Behavioural invariance can be produced by accident; a module that
    never NAMES a roll field in executable code cannot regress into
    reading one without that showing up here. Strings and comments are
    tokenised out, because the module discusses these names on purpose.
    """
    import inspect

    source = inspect.getsource(o4traj)
    names = set()
    for token in tokenize.generate_tokens(
            io.StringIO(source).readline):
        if token.type == tokenize.NAME:
            names.add(token.string)
    for banned in ("x_axis", "bend_axis", "matrix_local", "rest_matrix",
                   "roll", "roll_of", "frame_from_roll"):
        assert banned not in names, (
            f"{banned!r} appears as an identifier in executable source; "
            "a roll-free metric must not read one")


def test_no_measured_quantity_is_ever_compared_against_45():
    """SUPERSEDED_SEMANTICS: not preserved, not flipped.

    45 must appear as a NUMBER exactly once in the module -- the
    standings table's recorded historical witness -- and nowhere in any
    comparison. Tokenised, so a 45 inside prose does not count and a 45
    inside code cannot hide.
    """
    import inspect

    source = inspect.getsource(o4traj)
    numbers = [t.string for t in tokenize.generate_tokens(
        io.StringIO(source).readline) if t.type == tokenize.NUMBER]
    assert [n for n in numbers if float(n) == 45.0] == ["45.0"], numbers
    standing = o4traj.CONTRACT_STANDINGS["the_45_degree_lower_bound"]
    assert standing["standing"] == "SUPERSEDED_SEMANTICS"
    assert standing["recorded_value_deg"] == 45.0
    assert standing["not_preserved"] is True
    assert standing["not_flipped_into_an_upper_bound"] is True


# =====================================================================
# 6. The contract is versioned rather than edited
# =====================================================================

def test_the_four_standings_are_all_recorded():
    standings = o4traj.CONTRACT_STANDINGS
    assert (standings["legacy_bone_x_axis_o4"]["standing"]
            == "SUPERSEDED_INSTRUMENT / NON_AUTHORITATIVE")
    assert (standings["repaired_axis_angle_o4"]["standing"]
            == "VALID_DIAGNOSTIC_ONLY / NOT_GATE_ELIGIBLE")
    assert (standings["the_45_degree_lower_bound"]["standing"]
            == "SUPERSEDED_SEMANTICS")
    assert (standings["historical_results_and_tests"]["standing"]
            == "NAMED_WITNESSES_NOT_CURRENT_GATES")


def test_the_new_contract_does_not_reuse_the_old_fact_key():
    """Versioning, not silent redefinition.

    If this module gated on `thumb_flexion_plane_deg`, every historical
    result recorded under that name would silently acquire a new
    meaning.
    """
    assert o4traj.FACT_KEY != o4traj.LEGACY_FACT_KEY
    assert o4traj.OPPOSITION_CONTRACT_ID.endswith("/2")
    facts = _synth("Left")
    assert facts["contract"]["supersedes"]["fact_key"] == (
        o4traj.LEGACY_FACT_KEY)
    assert facts["contract"]["supersedes"]["meaning_unchanged"] is True
    assert o4traj.LEGACY_FACT_KEY not in facts


def test_the_repaired_diagnostic_is_untouched_by_this_lane():
    """`factory.motion.o4` keeps working and keeps its standing.

    This contract is a different question, not a replacement of that
    module, and its refusal path is still the one it always had.
    """
    from factory.motion import o4

    report = o4.flexion_plane({}, {"knuckle_centroid": (0.0, 0.0, 0.0),
                                   "F": (1.0, 0.0, 0.0),
                                   "S": (0.0, 1.0, 0.0),
                                   "N": (0.0, 0.0, 1.0)})
    assert report["thumb_flexion_plane_deg"] is None
    assert report["unmeasured_because"]
    assert report["roll_invariant"] is True


def test_the_surviving_gates_are_named_as_unchanged():
    text = " ".join(o4traj.UNCHANGED_BY_THIS_CONTRACT)
    for fragment in ("O1", "O3", "O5", "5.0 mm", "four-digit"):
        assert fragment in text


# =====================================================================
# 7. The single-hinge result is preserved and does NOT transfer
# =====================================================================

def test_the_single_hinge_result_is_preserved_with_its_contract_version():
    record = o4traj.SINGLE_HINGE_RERUN["historical_result"]
    assert record["rotations_measured_per_side"] == 1561
    assert record["rotations_passing_both"] == 0
    assert record["best_pinch_while_the_gates_pass_mm"] == 9.699150
    assert record["best_o4_while_the_pinch_passes_deg"] == 40.599669
    assert record["contract_version"] == "af-opposition-contract/1"
    assert record["standing"] == "PRESERVED / NAMED_WITNESS"


def test_the_single_hinge_result_does_not_transfer_to_this_contract():
    assert o4traj.SINGLE_HINGE_RERUN["transfers_to_this_contract"] is False
    verdict = o4traj.evaluate(_synth("Left"), _thresholds())
    assert verdict["does_not_transfer"]["what"].endswith(
        "af-opposition-contract/1")
    assert "1561" not in str(verdict["conditions"])


def test_the_single_hinge_family_is_left_runnable():
    """1561 rotations, and a motion for each one.

    Reconstructing the GRID is not reconstructing the FINDING. What this
    proves is that the rerun is not blocked: every row has a motion
    ready for `sample_opposition_trajectory`, and the only missing
    ingredient is the pad vertex set, which needs Blender.
    """
    rotations = o4traj.single_hinge_family_rotations()
    assert len(rotations) == 1561
    side = "Left"
    rig = ZYVRAX[side]
    toward = da.sub(rig["target"], rig["pivot"])
    motions = list(o4traj.single_hinge_family_motions(
        rig["pivot"],
        _closing_axis(rig["pivot"], rig["pad"], rig["target"]),
        45.0, side, rotations=rotations[:8], about_palm=toward))
    assert len(motions) == 8
    for deg, motion in motions:
        facts = _measure(rig, side, motion=motion)
        assert facts["stop_reasons"] == [], (deg, facts["stop_reasons"])
        assert facts["path_length_mm"] > 0.0
    # The reachable set really is a circle: the axis stays perpendicular
    # to `toward` across the family, which is the STRUCTURE z15 found
    # and which this module neither re-derives nor contradicts.
    toward_hat = da.unit(toward)
    for _, motion in motions:
        assert abs(da.dot(da.unit(motion["axis_palm"]),
                          toward_hat)) < 1e-9


# =====================================================================
# 8. Sampling, thresholds and gate eligibility
# =====================================================================

def test_the_sample_count_makes_path_length_stable():
    """DEFAULT_SAMPLES is measured, not asserted.

    The sampled polyline underestimates the arc; the question is by how
    much at the default. Measured against a 4097-point reference.
    """
    reference = _synth("Left", samples=4097)["path_length_mm"]
    at_default = _synth("Left")["path_length_mm"]
    coarse = _synth("Left", samples=17)["path_length_mm"]
    assert abs(reference - at_default) < 1.0e-3, (reference, at_default)
    assert abs(reference - coarse) > abs(reference - at_default)
    assert o4traj.DEFAULT_SAMPLES == 129


def test_a_missing_threshold_stops_the_condition_rather_than_defaulting():
    """This module invents no threshold.

    With the direction right and no pre-registered magnitude, the
    condition is STOP -- not a pass on a number this lane chose.
    """
    verdict = o4traj.evaluate(_synth("Left"), None)
    assert verdict["verdict"] == o4traj.STOP
    across = verdict["conditions"]["across_palm_progress"]
    assert across["verdict"] == o4traj.STOP
    assert across["direction"] == o4traj.PASS
    assert across["threshold"] is None


def test_a_threshold_that_is_not_met_fails_rather_than_stopping():
    facts = _synth("Left")
    huge = _thresholds(across_palm_progress_mm=10_000.0)
    verdict = o4traj.evaluate(facts, huge)
    assert verdict["failed"] == ["across_palm_progress"]


def test_a_normalized_threshold_is_scaled_by_a_declared_basis():
    """Raw AND normalized, so a threshold generalises past Zyvrax."""
    facts = _synth("Left")
    thresholds = {
        "schema": "af-o4-thresholds/1", "version": "test-normalized",
        "normalized": {"across_palm_progress_mm": 0.01,
                       "volar_excursion_mm": 0.01,
                       "target_progress_mm": 0.01,
                       "step_ratio_max": 0.05},
        "scale": {"basis": "palm_length_mm",
                  "why": "the palm the thumb has to cross"},
        "gate_eligible": False,
    }
    verdict = o4traj.evaluate(facts, thresholds)
    across = verdict["conditions"]["across_palm_progress"]
    assert across["threshold"] == pytest.approx(
        0.01 * PALM_IDENTITY["palm_length_mm"])
    assert "palm_length_mm" in across["threshold_from"]["from"]


def test_a_normalized_threshold_with_an_unknown_basis_stops():
    thresholds = {"normalized": {"across_palm_progress_mm": 0.01},
                  "scale": {"basis": "shoe_size"}}
    verdict = o4traj.evaluate(_synth("Left"), thresholds)
    assert verdict["conditions"][
        "across_palm_progress"]["verdict"] == o4traj.STOP


def test_gate_eligibility_is_never_granted_by_this_module():
    facts = _synth("Left")
    advisory = o4traj.evaluate(facts, _thresholds(gate_eligible=False))
    assert advisory["gate_eligible"] is False
    assert advisory["authority"] == "ADVISORY_NOT_GATE_ELIGIBLE"
    assert advisory["verdict"] == o4traj.PASS
    assert o4traj.evaluate(facts, None)["gate_eligible"] is False


def test_the_measurement_carries_the_scales_a_threshold_could_use():
    scales = _synth("Left")["anatomical_scales_mm"]
    for key in ("palm_length_mm", "knuckle_row_half_width_mm",
                "pad_to_target_at_neutral_mm", "pad_travel_radius_mm"):
        assert scales[key] is not None, key


# =====================================================================
# 9. The frame, and the interface's own rules
# =====================================================================

def test_the_frame_transform_is_the_same_one_o4_uses():
    """Armature space -> palm millimetres, origin at the knuckle row.

    Same construction as `factory.motion.o4._to_palm`, verified by
    running an armature-space point through both. The 1e-6 tolerance is
    the difference between o4 using the frame vectors as supplied and
    this module re-normalising them; the fixture's vectors are unit to
    nine places, so the gap is 2e-8.
    """
    from factory.motion import o4

    frame = {"F": (0.843754725, -0.409705578, -0.346726554),
             "S": (-0.37392446, -0.9121389, 0.167878305),
             "N": (-0.385043456, -0.011998574, -0.922820444),
             "knuckle_centroid": (0.01, -0.02, 1.3)}
    point = (0.05, -0.07, 1.35)
    expected = o4._to_palm(point, frame)
    got = o4traj._to_palm(point, {"F": da.unit(frame["F"]),
                                  "S": da.unit(frame["S"]),
                                  "N": da.unit(frame["N"]),
                                  "origin": frame["knuckle_centroid"]},
                          "m", "armature")
    assert got == pytest.approx(expected, abs=1e-6)


def test_there_is_no_argument_that_takes_both_sides():
    """A component-wise mirror must not be expressible through this
    interface, and the shape of the interface is what enforces it."""
    import inspect

    signature = inspect.signature(o4traj.sample_opposition_trajectory)
    assert list(signature.parameters) == [
        "pads", "palm_frame", "motion", "target", "samples",
        "provenance"]
    for name in ("sides", "left", "right", "both", "mirror"):
        assert name not in signature.parameters


def test_every_required_fact_is_present_on_every_return():
    """A missing field is UNMEASURED, and a KeyError is not UNMEASURED.

    The eleven the interface names must exist on the STOP path too, or a
    reader cannot tell "not measured" from "not implemented".
    """
    required = ("across_palm_progress_mm", "volar_excursion_mm",
                "target_progress_mm", "path_length_mm", "samples",
                "endpoint_surface_gap_mm", "coordinate_frame", "pose",
                "candidate", "producer", "evidence_digest")
    for facts in (_synth("Left"),
                  _synth("Left", pads=_pad([])),
                  _synth("Left", provenance={}),
                  _zyvrax("Right")):
        for key in required:
            assert key in facts, key


def test_the_coordinate_frame_is_data_and_not_a_name():
    frame = _synth("Left")["coordinate_frame"]
    assert frame["F"] == [1.0, 0.0, 0.0]
    assert frame["S"] == [0.0, 1.0, 0.0]
    assert frame["N"] == [0.0, 0.0, 1.0]
    assert frame["knuckle_centroid"] == [0.0, 0.0, 0.0]
    assert frame["palm_length_mm"] == pytest.approx(
        PALM_IDENTITY["palm_length_mm"])


def test_the_samples_fact_is_the_trajectory_in_the_palm_frame():
    facts = _synth("Left", samples=9)
    assert len(facts["samples"]) == 9
    assert facts["samples"][0]["t"] == 0.0
    assert facts["samples"][-1]["t"] == 1.0
    for row in facts["samples"]:
        assert len(row["point_palm_mm"]) == 3


def test_the_evidence_digest_moves_when_the_geometry_does():
    """A digest is only useful if it is sensitive to what it hashes."""
    base = _synth("Left")
    moved = _synth("Left", pads=_pad(
        [da.add(p, (0.0, 0.0, 0.001))
         for p in _cloud(SYNTH["Left"]["pad"])]))
    assert moved["evidence_digest"] != base["evidence_digest"]


def test_the_producer_names_the_module_and_the_contract():
    producer = _synth("Left")["producer"]
    assert "factory.motion.o4traj" in producer
    assert o4traj.OPPOSITION_CONTRACT_ID in producer
