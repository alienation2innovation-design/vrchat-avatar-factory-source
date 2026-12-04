"""AF-RC1G WAVE F / LANE D — the cranium control.

The headline test is `test_the_identity_value_reproduces_the_champion`:
a control that perturbs the champion at its identity value is not a
control, and this proves it against the champion's own geometry hash
rather than asserting it.

The second headline is `test_the_depth_axis_cannot_be_moved`.
`rear_front_ratio` is C / UNKNOWN and the question is Gary's, so a
cranium control that could move front-to-back depth would move the one
axis nobody has ruled on. That is checked on a real build at the
bound, not argued for from the source.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import textwrap

import pytest

from factory.rc1 import cranium_control as cc
from factory.rc1.contracts import Region

#: The champion. `tests/unit/v2/test_feline_head2_regions.py` pins the
#: same string; it is repeated here rather than imported because a test
#: that derives its expectation from another test's variable is not an
#: independent witness.
CHAMPION_GEOMETRY_HASH = (
    "0023f660397dcf29b2cdb52a0cef26b00c43d91bc6eb4cc0ce64a645fe2f42a0")


@pytest.fixture(scope="session")
def canonical_regions():
    from builder.v2 import feline_anatomy

    return feline_anatomy.CANONICAL_REGION_DIR


# ---------------------------------------------------------------------
# Building a variant. One process per variant, because
# `feline_anatomy.REGION_DIR` resolves at module import.
# ---------------------------------------------------------------------

_PROBE = textwrap.dedent("""
    import hashlib, json, os, sys
    region_dir, out = sys.argv[1], sys.argv[2]
    if region_dir != "CANONICAL":
        os.environ["AF_RC1_FELINE_REGION_DIR"] = region_dir
    else:
        os.environ.pop("AF_RC1_FELINE_REGION_DIR", None)
    sys.path[:0] = json.loads(sys.argv[3])
    from builder.v2 import beeruz_assembly, feline_anatomy, feline_head2
    from factory.rc1 import targets
    avatar = beeruz_assembly.build_beeruz_avatar(head_module=feline_head2)
    payload = {"verts": [[round(c, 9) for c in v] for v in avatar["verts"]],
               "faces": [list(f) for f in avatar["faces"]]}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    observed = {r["name"]: r.get("value")
                for r in targets.observe(avatar)["targets"]}
    extents = {}
    for k, axis in enumerate("xyz"):
        col = [v[k] for v in avatar["verts"]]
        extents[axis] = [min(col), max(col)]
    json.dump({
        "geometry_hash": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
        "region_dir": str(feline_anatomy.REGION_DIR),
        "using_candidate_regions": bool(
            feline_anatomy.USING_CANDIDATE_REGIONS),
        "levels": dict(feline_anatomy.LEVELS),
        "failed_checks": [c for c in feline_anatomy.validate()
                          if not c["ok"]],
        "observed": observed,
        "extents": extents,
        "vert_count": len(avatar["verts"]),
    }, open(out, "w", encoding="utf-8"))
""")


def _build(tmp_path, region_dir, label):
    """Build one avatar in its own process and return its report."""
    script = tmp_path / f"probe-{label}.py"
    script.write_text(_PROBE, encoding="utf-8")
    out = tmp_path / f"probe-{label}.json"
    proc = subprocess.run(
        [sys.executable, str(script), str(region_dir), str(out),
         json.dumps(sys.path)],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"variant {label} failed to build:\n{proc.stdout[-2000:]}\n"
            f"{proc.stderr[-4000:]}")
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def champion(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("champion"), "CANONICAL",
                  "champion")


# =====================================================================
# THE ACCEPTANCE CRITERION — geometry-neutral at the identity value
# =====================================================================


def test_the_identity_value_reproduces_the_champion(
        tmp_path, canonical_regions, champion):
    """The headline. A control that perturbs the champion at its
    identity value is not a control."""
    assert champion["geometry_hash"] == CHAMPION_GEOMETRY_HASH, (
        "the canonical build no longer reproduces the champion; "
        "nothing about this control can be measured against it")

    target = tmp_path / "identity"
    record = cc.apply_cranial_height(canonical_regions, target,
                                     cc.IDENTITY_FRACTION)
    assert record["levels_moved"] == 0
    built = _build(tmp_path, target, "identity")
    assert built["using_candidate_regions"] is True, (
        "the identity build did not actually read the candidate "
        "region set, so it proves nothing")
    assert built["geometry_hash"] == CHAMPION_GEOMETRY_HASH


def test_the_identity_arithmetic_is_exact_for_every_level(
        canonical_regions):
    """Not 'close to' the original double -- the identical one. The
    affine form was chosen over a multiplicative one precisely so this
    holds structurally."""
    import struct

    pivot = cc.pivot_z(canonical_regions)
    levels = json.loads(
        (canonical_regions / f"{cc.REGION_FILE}.json").read_text(
            encoding="utf-8"))["levels"]
    assert levels, "the cranium owns no levels to check"
    for name, z in levels.items():
        got = cc.scaled_level(float(z), pivot, cc.IDENTITY_FRACTION)
        assert struct.pack("d", got) == struct.pack("d", float(z)), name


def test_the_identity_region_set_is_byte_identical(
        tmp_path, canonical_regions):
    """Stronger than the hash: at the identity value the candidate
    region set is the canonical one, byte for byte."""
    target = tmp_path / "identity-bytes"
    cc.apply_cranial_height(canonical_regions, target,
                            cc.IDENTITY_FRACTION)
    for path in sorted(canonical_regions.glob("*.json")):
        assert (target / path.name).read_bytes() == path.read_bytes(), \
            path.name


# =====================================================================
# THE AXIS THE CONTROL MUST NOT MOVE
# =====================================================================


@pytest.mark.parametrize("fraction", [-cc.MAX_FRACTION,
                                      cc.MAX_FRACTION])
def test_the_depth_axis_cannot_be_moved(tmp_path, canonical_regions,
                                        champion, fraction):
    """`rear_front_ratio` is C / UNKNOWN, its bound is KEPT and the
    question is Gary's. This control moves the braincase's height and
    must not touch its depth."""
    target = tmp_path / f"depth{fraction:+.2f}"
    cc.apply_cranial_height(canonical_regions, target, fraction)
    built = _build(tmp_path, target, f"depth{fraction:+.2f}")

    assert built["observed"]["rear_front_ratio"] == \
        champion["observed"]["rear_front_ratio"]
    assert built["extents"]["y"] == champion["extents"]["y"], (
        "the assembled avatar's fore-aft extent moved; this control "
        "is not allowed to be a depth control")


@pytest.mark.parametrize("fraction", [-cc.MAX_FRACTION,
                                      cc.MAX_FRACTION])
def test_no_width_moves(tmp_path, canonical_regions, champion,
                        fraction):
    """`skull_width` is UNKNOWN in all four views, so nothing measures
    a cranium width and nothing may move one."""
    target = tmp_path / f"width{fraction:+.2f}"
    cc.apply_cranial_height(canonical_regions, target, fraction)
    built = _build(tmp_path, target, f"width{fraction:+.2f}")

    for name in ("face_width_mm", "jaw_width_mm", "muzzle_width_mm",
                 "cheek_to_jaw_ratio", "chin_projection_mm"):
        assert built["observed"][name] == champion["observed"][name], \
            name
    assert built["extents"]["x"] == champion["extents"]["x"]


def test_every_measured_invariant_is_actually_invariant(
        tmp_path, canonical_regions, champion):
    """`MEASURED_INVARIANTS` is a claim about builds. Checked against
    one, so the constant cannot drift away from the truth it
    records."""
    target = tmp_path / "invariants"
    cc.apply_cranial_height(canonical_regions, target,
                            -cc.MAX_FRACTION)
    built = _build(tmp_path, target, "invariants")
    for name in cc.MEASURED_INVARIANTS:
        assert name in champion["observed"], name
        assert built["observed"][name] == champion["observed"][name], \
            name


def test_the_control_does_move_the_thing_it_claims_to(
        tmp_path, canonical_regions, champion):
    """The mirror of the invariance tests: a control that changed
    nothing at all would pass every one of them."""
    target = tmp_path / "moves"
    cc.apply_cranial_height(canonical_regions, target,
                            -cc.MAX_FRACTION)
    built = _build(tmp_path, target, "moves")
    assert built["geometry_hash"] != CHAMPION_GEOMETRY_HASH
    assert built["observed"]["head_height_mm"] < \
        champion["observed"]["head_height_mm"]


def test_head_height_sensitivity_matches_the_closed_form(
        tmp_path, canonical_regions, champion):
    """Scaling (crown - pivot) by (1 + f) changes
    head_height = crown - jaw_base by exactly
    f * (crown - pivot) / (crown - jaw_base). Predicted before the
    build, then checked against it."""
    levels = champion["levels"]
    pivot = cc.pivot_z(canonical_regions)
    predicted = ((levels["crown"] - pivot)
                 / (levels["crown"] - levels["jaw_base"]))

    fraction = -cc.MAX_FRACTION
    target = tmp_path / "closed-form"
    cc.apply_cranial_height(canonical_regions, target, fraction)
    built = _build(tmp_path, target, "closed-form")

    base = champion["observed"]["head_height_mm"]
    measured = ((built["observed"]["head_height_mm"] - base)
                / abs(base)) / fraction
    assert measured == pytest.approx(predicted, rel=1e-9)


def test_the_anatomy_self_checks_still_pass_at_both_bounds(
        tmp_path, canonical_regions):
    """`levels_ascend` is one of them, and it is the check a badly
    signed or oversized cranium fraction would break first."""
    for fraction in (-cc.MAX_FRACTION, cc.MAX_FRACTION):
        target = tmp_path / f"checks{fraction:+.2f}"
        cc.apply_cranial_height(canonical_regions, target, fraction)
        built = _build(tmp_path, target, f"checks{fraction:+.2f}")
        assert built["failed_checks"] == []


# =====================================================================
# The pivot, derived rather than assumed
# =====================================================================


def test_the_pivot_is_the_declared_level(canonical_regions):
    assert cc.pivot_level(canonical_regions) == cc.PIVOT_LEVEL


def test_the_pivot_level_is_not_owned_by_the_cranium(
        canonical_regions):
    """If the pivot were a cranium level it would move with the block
    and pivot on itself, which is not a pivot."""
    owned = json.loads(
        (canonical_regions / f"{cc.REGION_FILE}.json").read_text(
            encoding="utf-8"))["levels"]
    assert cc.PIVOT_LEVEL not in owned


def test_the_pivot_level_stays_exactly_where_it_was(
        tmp_path, canonical_regions):
    target = tmp_path / "pivot-fixed"
    cc.apply_cranial_height(canonical_regions, target, 0.13)
    for name in ("orbital", "nose_muzzle", "jaw_chin", "neck",
                 "ears", "common"):
        assert (target / f"{name}.json").read_bytes() == \
            (canonical_regions / f"{name}.json").read_bytes(), name


def test_a_non_contiguous_cranium_block_is_refused(tmp_path,
                                                   canonical_regions):
    """Another region owning a level inside the braincase would be
    moved by a single-pivot scaling, so it is a stop."""
    target = tmp_path / "non-contiguous"
    shutil.copytree(canonical_regions, target)
    common = json.loads((target / "common.json").read_text(
        encoding="utf-8"))
    order = list(common["level_order"])
    # move `eye` up between cranium and crown
    order.remove("eye")
    order.insert(order.index("crown"), "eye")
    common["level_order"] = order
    (target / "common.json").write_text(json.dumps(common),
                                        encoding="utf-8")
    with pytest.raises(cc.CraniumControlError, match="contiguous"):
        cc.pivot_level(target)


def test_a_cranium_that_is_not_the_top_of_the_head_is_refused(
        tmp_path, canonical_regions):
    target = tmp_path / "not-top"
    shutil.copytree(canonical_regions, target)
    common = json.loads((target / "common.json").read_text(
        encoding="utf-8"))
    common["level_order"] = list(common["level_order"]) + ["antenna"]
    (target / "common.json").write_text(json.dumps(common),
                                        encoding="utf-8")
    with pytest.raises(cc.CraniumControlError, match="topmost"):
        cc.pivot_level(target)


# =====================================================================
# Refusals — what this control is NOT
# =====================================================================


@pytest.mark.parametrize("dimension", sorted(cc.REFUSED_DIMENSIONS))
def test_a_refused_dimension_raises_rather_than_obliging(dimension):
    with pytest.raises(cc.CraniumControlError) as excinfo:
        cc.refuse_dimension(dimension)
    assert dimension in str(excinfo.value)
    assert cc.REFUSED_DIMENSIONS[dimension] in str(excinfo.value)


def test_the_depth_question_is_recorded_as_gary_s():
    reason = cc.REFUSED_DIMENSIONS["rear_front_ratio"]
    assert "OCCLUDED in all four views" in reason
    assert "Gary" in reason
    assert "EAR" in reason


def test_the_ear_inclusive_envelope_may_not_stand_in_for_a_width():
    reason = cc.REFUSED_DIMENSIONS[
        "envelope_width_incl_ears_over_head_height"]
    assert "INCLUDES THE EARS" in reason


def test_an_unrecorded_dimension_is_not_silently_refused():
    with pytest.raises(cc.CraniumControlError, match="not addressed"):
        cc.refuse_dimension("ear_h_over_w")


# =====================================================================
# Applying — refusals that protect the canonical set
# =====================================================================


def test_writing_into_the_source_is_refused(canonical_regions):
    with pytest.raises(cc.CraniumControlError, match="own copy"):
        cc.apply_cranial_height(canonical_regions, canonical_regions,
                                0.1)


def test_writing_into_the_canonical_set_is_refused(tmp_path,
                                                  canonical_regions):
    """`canonical_write` is false for this lane, and the refusal holds
    even when the canonical set is reached by a different path
    spelling."""
    source = tmp_path / "source"
    shutil.copytree(canonical_regions, source)
    disguised = canonical_regions.parent / ".." / \
        canonical_regions.parent.name / canonical_regions.name
    with pytest.raises(cc.CraniumControlError, match="CANONICAL"):
        cc.apply_cranial_height(source, disguised, 0.1)
    assert (canonical_regions / "cranium.json").read_bytes() == \
        (source / "cranium.json").read_bytes()


def test_a_missing_source_is_refused(tmp_path):
    with pytest.raises(cc.CraniumControlError, match="does not exist"):
        cc.apply_cranial_height(tmp_path / "nope", tmp_path / "out",
                                0.1)


@pytest.mark.parametrize("fraction", [-1.0, -1.5, float("nan")])
def test_an_undefined_fraction_is_refused(fraction):
    with pytest.raises(cc.CraniumControlError):
        cc.check_fraction(fraction)


def test_only_the_cranium_file_is_written(tmp_path,
                                          canonical_regions):
    target = tmp_path / "one-file"
    record = cc.apply_cranial_height(canonical_regions, target, -0.1)
    assert record["files_changed"] == ["cranium.json"]
    changed = [path.name for path in sorted(target.glob("*.json"))
               if path.read_bytes()
               != (canonical_regions / path.name).read_bytes()]
    assert changed == ["cranium.json"]


def test_the_cross_sections_are_never_touched(tmp_path,
                                              canonical_regions):
    """The whole reason the depth axis is safe: this knob writes
    `levels` and only `levels`."""
    target = tmp_path / "sections"
    cc.apply_cranial_height(canonical_regions, target, cc.MAX_FRACTION)
    before = json.loads(
        (canonical_regions / "cranium.json").read_text(
            encoding="utf-8"))
    after = json.loads(
        (target / "cranium.json").read_text(encoding="utf-8"))
    assert after["sections"] == before["sections"]
    assert after["targets"] == before["targets"]
    assert after["landmarks"] == before["landmarks"]
    assert sorted(after["levels"]) == sorted(before["levels"])
    assert after["levels"] != before["levels"]


def test_the_applied_record_digests_itself(tmp_path,
                                           canonical_regions):
    target = tmp_path / "digest"
    record = cc.apply_cranial_height(canonical_regions, target, 0.05)
    from factory.rc1.contracts import digest

    assert record["digest"] == digest(
        {k: v for k, v in record.items() if k != "digest"})
    assert record["canonical_untouched"] is True
    assert record["moves_axis"] == "z only"


def test_the_scaling_is_affine_about_the_pivot(canonical_regions):
    pivot = cc.pivot_z(canonical_regions)
    planned = cc.planned_levels(canonical_regions, 0.25)
    levels = json.loads(
        (canonical_regions / "cranium.json").read_text(
            encoding="utf-8"))["levels"]
    for name, z in levels.items():
        assert planned[name] - pivot == pytest.approx(
            (z - pivot) * 1.25, rel=1e-12)


def test_the_levels_keep_their_order_at_both_bounds(
        canonical_regions):
    for fraction in (-cc.MAX_FRACTION, cc.MAX_FRACTION):
        planned = cc.planned_levels(canonical_regions, fraction)
        ordered = [planned[name] for name in cc.CRANIUM_LEVELS]
        assert ordered == sorted(ordered), fraction
        assert min(ordered) > cc.pivot_z(canonical_regions)


# =====================================================================
# The definition it moves — consumed, never restated
# =====================================================================


def test_the_target_is_the_frozen_gate_eligible_ratio_name():
    """Keyed by the RC1G RATIO, never by a LOW_CONFIDENCE millimetre.
    Every mm in this milestone is Origin.DERIVED and gate-ineligible."""
    from factory.rc1g import refmetrics

    assert cc.TARGET in refmetrics.RATIO_DEFINITIONS
    assert not cc.TARGET.endswith("_mm")


def test_the_frozen_definition_is_still_a_vertical_one():
    """Wave E's root cause was a knob wired to a quantity perpendicular
    to the one its name claimed. This control measures from vertical
    extrema only, so if the frozen definition ever stops being
    y-over-y it must stop rather than quietly measure something
    else."""
    spec = cc.frozen_ratio_definition()
    assert spec["numerator"][0] == "y"
    assert spec["denominator"][0] == "y"
    assert spec["region"] is Region.CRANIUM


def test_the_knob_is_not_named_after_its_target():
    """A knob is not a quantity. `ear_base_width` was wired to
    `ear_h_over_w` because the names lined up, and the quantities did
    not."""
    assert cc.KNOB != cc.TARGET
    assert cc.KNOB not in cc.frozen_ratio_definition()


def test_the_ratio_matches_the_frozen_comparator_on_the_same_points():
    """`ratio_from_y` evaluates a y-over-y span ratio in the fit frame
    rather than in (u, v). That is only legitimate because the two
    frames differ by ONE positive scalar on both axes. Proved against
    `refmetrics.ratio_values` instead of assumed."""
    from factory.rc1g import refcamera, refmetrics
    from factory.rc1g.contracts import ViewId

    view = ViewId.SHEET_FRONT
    frame = refcamera.view_frame(view)
    spec = cc.frozen_ratio_definition()
    fit_y = {"crown.C": 0.41, "nose_root.C": 0.66,
             "chin_bottom.C": 0.88}
    mine = cc.ratio_from_y(fit_y, spec)

    records = [
        refmetrics.candidate_point(
            name, view, u=0.5,
            v=refcamera.to_crop_normalised(frame, 0.5, y)[1],
            method="synthetic fixture for a frame-equivalence proof")
        for name, y in fit_y.items()]
    theirs = refmetrics.ratio_values(
        records, view, definitions={cc.TARGET: spec}
    )["values"][cc.TARGET]
    assert mine == pytest.approx(theirs, rel=1e-12)


def test_a_missing_landmark_yields_no_ratio_rather_than_a_guess():
    spec = cc.frozen_ratio_definition()
    assert cc.ratio_from_y(
        {"crown.C": None, "nose_root.C": 0.6,
         "chin_bottom.C": 0.9}, spec) is None


def test_a_zero_denominator_is_refused():
    spec = cc.frozen_ratio_definition()
    with pytest.raises(cc.CraniumControlError, match="denominator"):
        cc.ratio_from_y({"crown.C": 0.5, "nose_root.C": 0.6,
                         "chin_bottom.C": 0.5}, spec)


# =====================================================================
# Sensitivity, sign, and the test Wave E's freeze says was missing
# =====================================================================


def test_sensitivity_carries_its_sign():
    assert cc.sensitivity(0.5, 0.55, 0.20) == pytest.approx(0.5)
    assert cc.sensitivity(0.5, 0.45, 0.20) == pytest.approx(-0.5)
    assert cc.sensitivity(0.5, 0.45, -0.20) == pytest.approx(0.5)


def test_sensitivity_refuses_an_undefined_baseline():
    with pytest.raises(cc.CraniumControlError):
        cc.sensitivity(0.5, 0.6, 0.0)
    with pytest.raises(cc.CraniumControlError):
        cc.sensitivity(0.0, 0.6, 0.1)


def test_a_planned_correction_moves_its_target_toward_its_band():
    """THE TEST WAVE E SAID THE SUITE OWED. A green suite did not catch
    a sign inversion because nothing asserted this."""
    for view, record in cc.MEASURED_SENSITIVITY.items():
        if record["baseline"] is None:
            continue
        observed = record["baseline"]
        assert record["verdict"] == "ABOVE_BAND", view
        assert observed > cc.REFERENCE_BAND[1], view
        # above band -> the correction is NEGATIVE
        assert cc.moves_toward(observed, cc.REFERENCE_BAND,
                               -cc.MAX_FRACTION,
                               record["sensitivity"]), view


def test_the_wrong_sign_would_be_caught():
    """The same assertion, run against an inverted sensitivity. If this
    passed, the test above would be proving nothing."""
    record = cc.MEASURED_SENSITIVITY["sheet_front"]
    assert not cc.moves_toward(
        record["baseline"], cc.REFERENCE_BAND, cc.MAX_FRACTION,
        record["sensitivity"])


def test_an_in_band_observation_needs_no_move():
    assert cc.moves_toward(0.45, cc.REFERENCE_BAND, -0.1, 0.29)


def test_an_inverted_band_is_refused():
    with pytest.raises(cc.CraniumControlError, match="inverted"):
        cc.moves_toward(0.5, (0.9, 0.1), -0.1, 0.29)


def test_the_measured_sign_is_positive_in_every_measurable_view():
    measured = [r for r in cc.MEASURED_SENSITIVITY.values()
                if r["sensitivity"] is not None]
    assert measured
    assert all(r["sensitivity"] > 0 for r in measured)
    assert all(r["range"][0] > 0 and r["range"][1] > 0
               for r in measured)


def test_the_restricted_view_is_marked_and_carries_no_authority():
    """`sheet_three_quarter` is RESTRICTED_DIAGNOSTIC: reported in
    full, authoritative over nothing, never in a band."""
    record = cc.MEASURED_SENSITIVITY["sheet_three_quarter"]
    assert record["authority"] == "RESTRICTED_DIAGNOSTIC"
    assert "authoritative over nothing" in record["note"]


def test_the_band_is_the_range_the_views_span_not_a_midpoint():
    """Never midpoint a CONFLICT, and never midpoint a CONSENSUS
    either: a midpoint is a number no view measured."""
    from pathlib import Path

    from factory.rc1g import pixel_targets as pt

    low, high = cc.REFERENCE_BAND
    assert low < high
    path = Path(pt.__file__).resolve().parent / "data" \
        / "pixel_targets.json"
    frozen = json.loads(path.read_text(encoding="utf-8"))
    entry = next(c for c in frozen["cross_view"]
                 if c["quantity"] == cc.TARGET)
    assert entry["consensus"] == "CONSENSUS"
    assert entry["agreed_range"] == [low, high]
    assert entry["restricted_views_excluded_from_consensus"] == [
        "sheet_three_quarter"]
    assert entry["per_view"]["sheet_profile"] is None


def test_the_profile_view_stays_unknown():
    """Absence of evidence is not success. `crown.C` is not usable in
    the profile, so the ratio has no value there and none is
    invented."""
    record = cc.MEASURED_SENSITIVITY["sheet_profile"]
    assert record["baseline"] is None
    assert record["sensitivity"] is None
    assert record["verdict"] == "UNKNOWN"


# =====================================================================
# The circularity caveat, and why the DERIVATIVE survives it
# =====================================================================


def test_the_anchor_and_target_classes_come_from_posecamera():
    """This module must not invent its own opinion of which landmarks
    steer the camera."""
    from factory.rc1g import posecamera

    assert cc.LANDMARK_CLASS["nose_root.C"] == "POSE_ANCHOR"
    assert "nose_root.C" in posecamera.POSE_ANCHORS
    for name in ("crown.C", "chin_bottom.C"):
        assert cc.LANDMARK_CLASS[name] == "MORPHOLOGY_TARGET"
        assert name in posecamera.MORPHOLOGY_TARGETS


def test_the_anchor_caveat_is_stated_not_buried():
    assert "POSE_ANCHOR" in cc.ANCHOR_CAVEAT
    assert "DERIVATIVE" in cc.ANCHOR_CAVEAT


def test_the_pose_anchor_does_not_move_under_this_knob(
        canonical_regions):
    """The reason the derivative is clean even though the level is
    not: `nose_root` sits BELOW the pivot, so the knob cannot move it.
    Checked against the level table rather than asserted."""
    from builder.v2 import feline_anatomy

    pivot = cc.pivot_z(canonical_regions)
    assert feline_anatomy.LEVELS["nose_root"] < pivot
    assert feline_anatomy.LEVELS["chin"] < pivot
    for name in cc.CRANIUM_LEVELS:
        assert feline_anatomy.LEVELS[name] > pivot


# =====================================================================
# The bounds entry — emitted as data, because it belongs to a
# concurrent lane's file
# =====================================================================


def test_the_bounds_entry_has_the_shape_correction_bounds_expects():
    from factory.rc1 import corrections

    emitted = cc.correction_bounds_entry()
    entry = emitted["entry"]
    # UPDATED AT WAVE-F INTEGRATION. Lane B re-keyed CORRECTION_BOUNDS
    # by (MeasurementSystem, target) while this lane ran beside it, and
    # enriched the entry shape. The emitted entry carries the same five
    # fields it always did; the extra fields Lane B added are supplied
    # by the Lead from this lane's OWN measurements, which live in the
    # sibling keys of `emitted`. So the emitted entry is a SUBSET of the
    # wired one, not equal to it.
    sample = corrections.CORRECTION_BOUNDS[
        (corrections.MeasurementSystem.RC1G_PIXEL,
         "ear_height_over_skull")]
    assert set(entry) <= set(sample), set(entry) - set(sample)
    assert entry["region"] is Region.CRANIUM
    assert entry["file"] == cc.REGION_FILE
    assert entry["knob"] == cc.KNOB
    assert entry["max_fraction"] == cc.MAX_FRACTION
    assert isinstance(entry["what"], str) and entry["what"]


def test_the_bounds_entry_is_keyed_by_the_gate_eligible_ratio():
    emitted = cc.correction_bounds_entry()
    assert emitted["target"] == cc.TARGET
    assert emitted["target"].endswith("_over_head_height")


def test_the_bounds_entry_states_the_definition_it_moves():
    """Wave E's second finding: `CORRECTION_BOUNDS` is keyed by target
    name, and a name is not a quantity."""
    emitted = cc.correction_bounds_entry()
    assert "crown.C" in emitted["moves_definition"]
    assert "nose_root.C" in emitted["moves_definition"]
    assert "chin_bottom.C" in emitted["moves_definition"]
    assert "RATIO_DEFINITIONS" in emitted["moves_definition"]


def test_the_bounds_entry_states_its_measured_sign_and_direction():
    emitted = cc.correction_bounds_entry()
    assert "POSITIVE" in emitted["sign"]
    assert "MEASURED" in emitted["sign"]
    assert "NEGATIVE" in emitted["direction_needed"]
    assert emitted["positive_direction_caveat"]


def test_the_bounds_entry_does_not_disturb_the_depth_slot():
    """`rear_front_ratio` already occupies a CORRECTION_BOUNDS slot for
    the same region file. Its bound is KEPT and the question is
    Gary's, so this entry is additive."""
    from factory.rc1 import corrections

    existing = corrections.CORRECTION_BOUNDS[
        (corrections.MeasurementSystem.RC1_PRIOR, "rear_front_ratio")]
    assert existing["max_fraction"] == 0.25
    assert existing["knob"] == "rear_depth"
    emitted = cc.correction_bounds_entry()
    assert emitted["entry"]["knob"] != existing["knob"]
    assert emitted["target"] != "rear_front_ratio"
    assert "KEPT" in emitted["note"]
    # And it is still true after the Lead wired this lane's entry in:
    # the two knobs share a region file and move perpendicular axes.
    wired = corrections.CORRECTION_BOUNDS[
        (corrections.MeasurementSystem.RC1G_PIXEL, cc.TARGET)]
    assert wired["file"] == existing["file"] == "cranium"
    assert wired["knob"] != existing["knob"]
    assert existing["max_fraction"] == 0.25, "rear_depth bound is KEPT"


def test_the_lead_wired_this_lane_s_entry_faithfully():
    """WAS `test_this_lane_did_not_edit_the_concurrent_lane_s_file`,
    which asserted the key was ABSENT — the correct assertion while
    Lane B was still running and this lane was forbidden its file.

    That assertion has done its job and is now false by design: the
    Lead wired the entry at Wave-F integration. What is worth asserting
    afterwards is that the wiring MATCHES what this lane emitted, so a
    hand-typed drift between the two shows up here.
    """
    from factory.rc1 import corrections

    emitted = cc.correction_bounds_entry()["entry"]
    wired = corrections.CORRECTION_BOUNDS[
        (corrections.MeasurementSystem.RC1G_PIXEL, cc.TARGET)]
    for field in ("region", "file", "knob", "max_fraction"):
        assert wired[field] == emitted[field], field
    assert wired["knob"] == cc.KNOB
    assert wired["max_fraction"] == cc.MAX_FRACTION
    # exactly one knob in the table moves this control
    assert sum(spec["knob"] == cc.KNOB for spec
               in corrections.CORRECTION_BOUNDS.values()) == 1


def test_the_two_cranium_knobs_could_not_be_combined_silently():
    """`corrections.combine` refuses two corrections that touch the
    same region file, which is exactly the right answer for a height
    knob and a depth knob that both live in cranium.json."""
    from factory.rc1 import corrections

    with pytest.raises(corrections.CorrectionError,
                       match="same region file"):
        corrections.combine(
            "unused", "unused",
            [{"region_file": "cranium", "knob": "rear_depth"},
             {"region_file": "cranium", "knob": cc.KNOB}])


# =====================================================================
# Housekeeping
# =====================================================================


def test_the_version_is_semver_shaped():
    assert cc.CRANIUM_CONTROL_VERSION.startswith("rc1-cranium-control-")


def test_the_module_records_what_it_deliberately_will_not_do():
    assert set(cc.REFUSED_DIMENSIONS) == {
        "rear_front_ratio", "skull_width",
        "envelope_width_incl_ears_over_head_height"}


def test_the_coupling_is_recorded_with_its_definitional_caveat():
    """`ear_height_over_skull` is the one non-cranium number that moves
    materially, and it moves because its DENOMINATOR is the skull
    height this knob changes. Saying so is the difference between a
    coupling and a side effect."""
    value, why = cc.MEASURED_COUPLING["ear_height_over_skull"]
    assert abs(value) > 0.04
    assert "DEFINITIONAL" in why
    for name, (magnitude, _why) in cc.MEASURED_COUPLING.items():
        if name == "ear_height_over_skull":
            continue
        assert abs(magnitude) < 0.01, name


def test_no_output_claims_an_approval():
    """`feline-head-2.0.0` is an unapproved WIP and Gary is the visual
    gate. Nothing this module emits may imply otherwise.

    Checked as AFFIRMATIVE phrasings rather than as bare keywords: the
    module's own disclaimer necessarily contains the words 'promote'
    and 'approved', and a test that banned those would be measuring
    the disclaimer instead of the claim."""
    text = " ".join(str(v) for v in (
        cc.__doc__, cc.correction_bounds_entry(), cc.ANCHOR_CAVEAT,
        cc.POSITIVE_DIRECTION_CAVEAT, cc.SENSITIVITY_NOTE)).lower()
    for claim in ("is approved", "has been approved", "approve the",
                  "ready to promote", "safe to promote",
                  "gate passed", "looks right", "the head is correct"):
        assert claim not in text, claim
    assert "unapproved work in progress" in cc.__doc__.lower()
    assert "nothing here promotes anything" in cc.__doc__.lower()


def test_the_module_hashes_reproducibly():
    """A digest over the emitted bounds entry, so the Lead can quote
    one string at integration and know it is the entry this lane
    tested."""
    entry = cc.correction_bounds_entry()
    payload = json.loads(json.dumps(entry, default=str))
    assert _digest(payload) == _digest(
        json.loads(json.dumps(cc.correction_bounds_entry(),
                              default=str)))


def _digest(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")).hexdigest()
