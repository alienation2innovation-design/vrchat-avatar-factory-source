"""A correction must be bounded, region-owned, incapable of writing
into the canonical region set — and it must MOVE ITS TARGET TOWARD ITS
BAND. These tests are what keeps an autonomous corrector from quietly
rewriting the anatomy contract, and, since AF-RC1G Wave F, from
confidently walking the wrong way.

The suite was 747 tests green while `ear_base_width` was wired to push
`ear_h_over_w` FURTHER out of band, because nothing here asked whether
a plan pointed the right way. `test_every_wired_knob_moves_its_target_
toward_its_band` is that question, asked of every entry in the table.
"""

from __future__ import annotations

import json

import pytest

from factory.rc1 import contracts as C
from factory.rc1 import corrections as X

PRIOR = X.MeasurementSystem.RC1_PRIOR
PIXEL = X.MeasurementSystem.RC1G_PIXEL


@pytest.fixture(scope="module")
def canonical_regions():
    from builder.v2 import feline_anatomy
    return feline_anatomy.CANONICAL_REGION_DIR


def verdicts(system=PRIOR, **targets) -> dict:
    """A band-verdict report with the given out-of-band targets."""
    entries, outside = {}, []
    for name, (observed, low, high, direction) in targets.items():
        band_error = (
            (low - observed) / (high - low) if observed < low
            else (observed - high) / (high - low) if observed > high
            else 0.0)
        spec = X.CORRECTION_BOUNDS.get((system, name))
        entries[name] = {
            "region": spec["region"].value if spec else "cranium",
            "observed": observed, "low": low, "high": high,
            "band_error": band_error, "direction": direction,
            "verdict": ("BELOW" if observed < low
                        else "ABOVE" if observed > high else "WITHIN"),
        }
        if band_error:
            outside.append(name)
    return {"targets": entries, "outside_band": sorted(outside)}


def _planned(name, observed, low, high, direction, system=PRIOR):
    report = verdicts(system, **{name: (observed, low, high, direction)})
    return X.plan(X.propose(report, system=system)[0][0])


# ---------------------------------------------------------------------
# THE TEST THAT WAS MISSING
# ---------------------------------------------------------------------


def _band_around(observed, *, side):
    """A band the observation is plainly outside of, on `side`."""
    magnitude = abs(observed) or 1.0
    if side == "BELOW":                     # observation below band
        low = observed + 0.10 * magnitude
        return low, low + 0.20 * magnitude, C.Direction.INCREASE.value
    high = observed - 0.10 * magnitude      # observation above band
    return high - 0.20 * magnitude, high, C.Direction.DECREASE.value


@pytest.mark.parametrize("key", sorted(X.CORRECTION_BOUNDS,
                                       key=lambda k: (k[0].value, k[1])))
@pytest.mark.parametrize("side", ["BELOW", "ABOVE"])
def test_every_wired_knob_moves_its_target_toward_its_band(key, side):
    """The test whose absence let a sign inversion ship.

    For every wired knob, in both directions: either the plan moves the
    observation toward its band, or the knob is REFUSED for a measured
    reason. What may never happen is a plan that is issued and walks
    away from the band.
    """
    system, name = key
    spec = X.CORRECTION_BOUNDS[key]
    observed = -0.2139 if name.startswith("chin_projection_over") else 8.0
    low, high, direction = _band_around(observed, side=side)
    planned = _planned(name, observed, low, high, direction,
                       system=system)
    verdict = X.moves_toward_band(planned)

    if planned["saturated_branch"]:
        assert planned["stop_reason"] == C.StopReason.NO_PROGRESS.value
        assert planned["one_sided"] == spec["measured"]["one_sided"]
        return

    assert verdict["ok"], (
        f"{system.value}/{name} via {spec['knob']}: planned "
        f"{planned['applied_fraction']:+.4f} against a measured "
        f"sensitivity of {planned['sensitivity']:+.4f} and moved the "
        f"observation from {verdict['distance_before']:.5f} to "
        f"{verdict['distance_after']:.5f} from its band")
    assert verdict["distance_after"] < verdict["distance_before"]


def test_the_ear_base_width_sign_inversion_stays_fixed():
    """The Wave E defect, pinned as a regression.

    `ear_h_over_w` (the PRIOR's) is above its band and its knob has a
    NEGATIVE measured sensitivity, so the knob must be widened. The old
    code returned a negative fraction and narrowed the blade, taking
    the observation further above the band it was meant to enter.
    """
    planned = _planned("ear_h_over_w", 3.8, 1.7, 3.0,
                       C.Direction.DECREASE.value)
    assert planned["knob"] == "ear_base_width"
    assert planned["sensitivity"] < 0.0
    assert planned["applied_fraction"] > 0.0, (
        "a negative sensitivity must flip the knob's sign; this is the "
        "exact inversion Wave E measured")
    assert X.moves_toward_band(planned)["ok"]


def test_the_chin_projection_inversion_is_gone():
    """`apply_correction` no longer negates the chin fraction.

    -y is forward, so projecting FURTHER means multiplying by
    (1 + fraction). The module used to negate first, which retracted
    the chin while its own comment described the opposite.
    """
    import inspect
    source = inspect.getsource(X.apply_correction)
    chin = source.split('elif knob == "chin_projection":')[1]
    assert "-fraction" not in chin.split("else:")[0]


def test_the_chin_correction_reaches_geometry_the_right_way(
        canonical_regions, rc1_tmp):
    planned = _planned("chin_projection_over_lower_face_height",
                       -0.2139, -0.18, -0.16, C.Direction.INCREASE.value,
                       system=PIXEL)
    assert planned["applied_fraction"] > 0.0
    target = rc1_tmp / "chin"
    X.apply_correction(canonical_regions, target, planned)
    before = json.loads((canonical_regions / "jaw_chin.json")
                        .read_text(encoding="utf-8"))
    after = json.loads((target / "jaw_chin.json")
                       .read_text(encoding="utf-8"))
    # -y is forward: a forward correction makes the chin stations MORE
    # negative, i.e. smaller, not larger
    assert (after["sections"]["chin"][X._MIDLINE][1]
            < before["sections"]["chin"][X._MIDLINE][1])


# ---------------------------------------------------------------------
# A name is not a quantity
# ---------------------------------------------------------------------


def test_the_table_is_keyed_by_system_and_name_never_by_name_alone():
    for key in list(X.CORRECTION_BOUNDS) + list(X.UNADDRESSABLE) \
            + list(X.BLOCKED):
        assert isinstance(key, tuple) and len(key) == 2
        assert isinstance(key[0], X.MeasurementSystem)


def test_one_name_two_systems_two_different_quantities():
    """`ear_h_over_w` is in both tables and means different things.

    The prior's is the ear blade's long axis over its broad axis; the
    RC1G one divides ear length by the ear ROOT'S FORE-AFT FOOTPRINT.
    They must never resolve to the same entry.
    """
    assert (PRIOR, "ear_h_over_w") in X.CORRECTION_BOUNDS
    assert (PIXEL, "ear_h_over_w") not in X.CORRECTION_BOUNDS
    assert (PIXEL, "ear_h_over_w") in X.UNADDRESSABLE


def test_every_entry_states_the_definition_it_moves():
    for table in (X.CORRECTION_BOUNDS, X.UNADDRESSABLE, X.BLOCKED):
        for key, entry in table.items():
            assert entry.get("measures"), key


def test_rc1g_entries_still_match_the_measuring_instrument():
    """A `measures` string that drifts from `pixel_targets` is the
    Wave E defect coming back."""
    assert X.check_definitions() == []


def test_every_wired_entry_carries_a_measured_sensitivity():
    for key, entry in X.CORRECTION_BOUNDS.items():
        measured = entry["measured"]
        assert isinstance(measured["planning"], float), key
        assert measured["planning"] != 0.0, key
        assert entry["bound_reason"], key


def test_non_restricted_views_never_disagree_in_sign():
    """`sheet_three_quarter` is RESTRICTED_DIAGNOSTIC and contributes
    to nothing; the views that do contribute must agree on which way
    the knob moves the quantity."""
    for key, entry in X.CORRECTION_BOUNDS.items():
        per_view = {view: value for view, value
                    in entry["measured"]["per_view"].items()
                    if view != "sheet_three_quarter"}
        signs = {value > 0 for value in per_view.values()}
        assert len(signs) <= 1, key


def test_the_planning_sensitivity_is_the_conservative_one():
    """Smallest magnitude among the non-restricted views: a plan built
    on it undershoots rather than overshooting."""
    for key, entry in X.CORRECTION_BOUNDS.items():
        per_view = [value for view, value
                    in entry["measured"]["per_view"].items()
                    if view != "sheet_three_quarter"]
        if not per_view:
            continue
        assert abs(entry["measured"]["planning"]) == pytest.approx(
            min(abs(v) for v in per_view)), key


# ---------------------------------------------------------------------
# Unaddressable is a RESULT, not a gap
# ---------------------------------------------------------------------


def test_an_unaddressable_target_is_refused_with_its_measurement():
    report = verdicts(PIXEL, ear_h_over_w=(9.09, 2.09, 2.35,
                                           C.Direction.DECREASE.value))
    proposals, unaddressable = X.propose(report, system=PIXEL)
    assert not proposals
    assert unaddressable[0]["status"] == \
        X.KnobStatus.UNADDRESSABLE.value
    assert "no knob reaches it honestly" in unaddressable[0]["why"]


def test_the_ears_root_footprint_has_no_continuous_parameter():
    entry = X.UNADDRESSABLE[(PIXEL, "ear_h_over_w")]
    measured = entry["candidates_measured"]
    assert "ear_base_width" in measured
    assert "rear_depth (cranium)" in measured
    assert any("NON-MONOTONE" in value for value in measured.values())


def test_the_muzzle_knob_is_refused_for_a_measured_zero():
    entry = X.UNADDRESSABLE[(PIXEL, "muzzle_width_over_head_height")]
    assert "EXACTLY ZERO" in entry["why"]
    assert "whisker_pad" in entry["root_cause"]


def test_a_blocked_target_is_refused_as_blocked_not_as_missing():
    report = verdicts(
        PIXEL, eye_width_over_head_height_l=(
            0.1957, 0.30, 0.40, C.Direction.INCREASE.value))
    proposals, unaddressable = X.propose(report, system=PIXEL)
    assert not proposals
    assert unaddressable[0]["status"] == X.KnobStatus.BLOCKED.value
    assert "CIRCULAR" in unaddressable[0]["why"]


def test_the_circular_eye_target_names_the_lane_that_owns_it():
    entry = X.BLOCKED[(PIXEL, "eye_width_over_head_height_l")]
    assert "POSE_ANCHORS" in entry["why"]
    assert "rc1g-orbital-residual" in entry["owner"]


def test_no_millimetre_target_is_marked_gate_eligible():
    """Every world quantity is Origin.DERIVED behind four
    LOW_CONFIDENCE cameras. None of them may be promoted here."""
    for (system, name) in X.CORRECTION_BOUNDS:
        if name.endswith("_mm"):
            assert system is PRIOR, name


# ---------------------------------------------------------------------
# The moving denominator
# ---------------------------------------------------------------------


def test_the_chin_ratio_declares_its_moving_denominator():
    entry = X.CORRECTION_BOUNDS[
        (PIXEL, "chin_projection_over_lower_face_height")]
    assert entry["denominator_moves"] is True
    assert "chin_bottom.C" in entry["denominator_note"]


def test_a_negative_quantity_plans_up_the_number_line():
    """`chin_projection_over_lower_face_height` is NEGATIVE — the chin
    recedes behind the nose tip. Dividing by a SIGNED observation
    would flip the meaning of the whole plan for exactly the
    quantities whose sign is the finding."""
    planned = _planned("chin_projection_over_lower_face_height",
                       -0.2139, -0.18, -0.16,
                       C.Direction.INCREASE.value, system=PIXEL)
    assert planned["observed"] < 0.0
    assert planned["needed_ratio_fraction"] > 0.0
    assert planned["applied_fraction"] > 0.0
    assert X.predicted_observation(planned) > planned["observed"]


def test_a_one_sided_knob_refuses_its_saturated_branch():
    """`chin_projection` only moves its target forward: pulled back,
    `chin_front.C` is re-selected onto a vertex the knob never touched
    and the measurement reads the baseline."""
    planned = _planned("chin_projection_over_lower_face_height",
                       -0.10, -0.30, -0.20,
                       C.Direction.DECREASE.value, system=PIXEL)
    assert planned["applied_fraction"] < 0.0
    assert planned["saturated_branch"] == "FORWARD"
    assert planned["stop_reason"] == C.StopReason.NO_PROGRESS.value


# ---------------------------------------------------------------------
# Proposing
# ---------------------------------------------------------------------


def test_an_out_of_band_target_becomes_a_proposal():
    report = verdicts(PRIOR, rear_front_ratio=(
        0.52, 0.70, 1.20, C.Direction.INCREASE.value))
    proposals, unaddressable = X.propose(report)
    assert [p["target"] for p in proposals] == ["rear_front_ratio"]
    assert proposals[0]["region"] == C.Region.CRANIUM.value
    assert proposals[0]["region_file"] == "cranium"
    assert proposals[0]["measurement_system"] == PRIOR.value
    assert not unaddressable


def test_a_target_with_no_knob_is_reported_not_dropped():
    """An engine that quietly ignores a failure it cannot fix is worse
    than one that says so."""
    report = verdicts(PRIOR, head_height_mm=(
        150.0, 200.0, 300.0, C.Direction.INCREASE.value))
    proposals, unaddressable = X.propose(report)
    assert not proposals
    assert unaddressable[0]["target"] == "head_height_mm"
    assert "no bounded knob" in unaddressable[0]["why"]


def test_a_prior_name_does_not_resolve_in_the_pixel_system():
    report = verdicts(PRIOR, muzzle_width_mm=(
        0.30, 0.34, 0.56, C.Direction.INCREASE.value))
    proposals, unaddressable = X.propose(report, system=PIXEL)
    assert not proposals
    assert "no bounded knob" in unaddressable[0]["why"]


def test_an_ineligible_region_is_reported_not_dropped():
    report = verdicts(PRIOR, rear_front_ratio=(
        0.52, 0.70, 1.20, C.Direction.INCREASE.value))
    proposals, unaddressable = X.propose(report, regions=["ears"])
    assert not proposals
    assert "not eligible" in unaddressable[0]["why"]


def test_proposals_are_ordered_worst_first():
    report = verdicts(
        PRIOR,
        rear_front_ratio=(0.52, 0.70, 1.20,
                          C.Direction.INCREASE.value),
        eye_aperture_width_mm=(37.0, 38.0, 56.0,
                               C.Direction.INCREASE.value))
    proposals, _ = X.propose(report)
    assert [p["target"] for p in proposals] == [
        "rear_front_ratio", "eye_aperture_width_mm"]


def test_a_within_band_target_produces_no_proposal():
    report = verdicts(PRIOR, rear_front_ratio=(
        0.9, 0.70, 1.20, C.Direction.NONE.value))
    proposals, unaddressable = X.propose(report)
    assert not proposals and not unaddressable


# ---------------------------------------------------------------------
# Bounding
# ---------------------------------------------------------------------


def test_a_small_correction_is_applied_in_full():
    report = verdicts(PRIOR, eye_aperture_width_mm=(
        37.0, 38.0, 56.0, C.Direction.INCREASE.value))
    planned = X.plan(X.propose(report)[0][0])
    assert not planned["clamped"]
    assert planned["stop_reason"] is None
    assert 0.0 < planned["applied_fraction"] < 0.17


def test_a_large_correction_is_clamped_and_says_so():
    """A correction that cannot reach the band in one step must report
    ARCHITECTURE_LIMIT, not silently exceed its bound."""
    report = verdicts(PRIOR, rear_front_ratio=(
        0.52, 0.70, 1.20, C.Direction.INCREASE.value))
    planned = X.plan(X.propose(report)[0][0])
    assert planned["clamped"] is True
    assert planned["stop_reason"] == \
        C.StopReason.ARCHITECTURE_LIMIT.value
    assert abs(planned["applied_fraction"]) == pytest.approx(
        planned["max_fraction"])
    assert abs(planned["needed_fraction"]) > planned["max_fraction"]


def test_a_correction_never_exceeds_its_bound():
    for (system, name), spec in X.CORRECTION_BOUNDS.items():
        observed = -1.0 if spec["measured"]["planning"] < 0 else 1.0
        report = verdicts(system, **{name: (
            observed, 100.0, 200.0, C.Direction.INCREASE.value)})
        planned = X.plan(X.propose(report, system=system)[0][0])
        assert abs(planned["applied_fraction"]) <= spec["max_fraction"]


def test_a_bound_is_the_largest_step_the_anatomy_contract_allows():
    """Every bound names the self-check that sets it, so a reader can
    see it is measured rather than chosen."""
    tightened = {
        (PRIOR, "eye_aperture_width_mm"): 0.17,
        (PRIOR, "chin_projection_mm"): 0.04,
        (PIXEL, "chin_projection_over_lower_face_height"): 0.04,
    }
    for key, bound in tightened.items():
        assert X.CORRECTION_BOUNDS[key]["max_fraction"] == bound
        assert "validate" in X.CORRECTION_BOUNDS[key]["bound_reason"]


def test_the_direction_decides_the_sign_through_the_measurement():
    below = _planned("eye_aperture_width_mm", 37.0, 38.0, 56.0,
                     C.Direction.INCREASE.value)
    above = _planned("eye_aperture_width_mm", 60.0, 38.0, 56.0,
                     C.Direction.DECREASE.value)
    assert below["sensitivity"] > 0.0
    assert below["applied_fraction"] > 0.0
    assert above["applied_fraction"] < 0.0


def test_a_zero_sensitivity_may_not_be_planned_against():
    proposal = dict(
        X.propose(verdicts(PRIOR, eye_aperture_width_mm=(
            37.0, 38.0, 56.0, C.Direction.INCREASE.value)))[0][0])
    proposal["sensitivity"] = 0.0
    with pytest.raises(X.CorrectionError, match="sensitivity of zero"):
        X.plan(proposal)


# ---------------------------------------------------------------------
# Applying — never to the canonical set
# ---------------------------------------------------------------------


def test_a_correction_writes_a_complete_candidate_set(
        canonical_regions, rc1_tmp):
    planned = _planned("eye_aperture_width_mm", 37.0, 38.0, 56.0,
                       C.Direction.INCREASE.value)
    target = rc1_tmp / "candidate"
    X.apply_correction(canonical_regions, target, planned)
    canonical_files = {p.name for p in canonical_regions.glob("*.json")}
    assert {p.name for p in target.glob("*.json")} == canonical_files


def test_a_correction_changes_only_its_own_region_file(
        canonical_regions, rc1_tmp):
    planned = _planned("eye_aperture_width_mm", 37.0, 38.0, 56.0,
                       C.Direction.INCREASE.value)
    target = rc1_tmp / "candidate"
    record = X.apply_correction(canonical_regions, target, planned)
    assert record["files_changed"] == ["orbital.json"]
    for path in canonical_regions.glob("*.json"):
        if path.name == "orbital.json":
            continue
        assert path.read_bytes() == (target / path.name).read_bytes(), \
            path.name


def test_a_correction_actually_moves_the_value(canonical_regions,
                                               rc1_tmp):
    planned = _planned("eye_aperture_width_mm", 37.0, 38.0, 56.0,
                       C.Direction.INCREASE.value)
    target = rc1_tmp / "candidate"
    X.apply_correction(canonical_regions, target, planned)
    before = json.loads((canonical_regions / "orbital.json")
                        .read_text(encoding="utf-8"))
    after = json.loads((target / "orbital.json")
                       .read_text(encoding="utf-8"))
    assert (after["landmarks"]["EYE"]["aperture_width"]
            > before["landmarks"]["EYE"]["aperture_width"])


def test_an_applied_record_carries_its_toward_band_verdict(
        canonical_regions, rc1_tmp):
    planned = _planned("eye_aperture_width_mm", 37.0, 38.0, 56.0,
                       C.Direction.INCREASE.value)
    record = X.apply_correction(canonical_regions, rc1_tmp / "c",
                                planned)
    assert record["toward_band"]["ok"] is True
    assert record["toward_band"]["distance_after"] < \
        record["toward_band"]["distance_before"]


def test_the_canonical_region_set_is_never_written(canonical_regions,
                                                   rc1_tmp):
    before = {p.name: p.read_bytes()
              for p in canonical_regions.glob("*.json")}
    for system, name, args in (
            (PRIOR, "eye_aperture_width_mm", (37.0, 38.0, 56.0)),
            (PRIOR, "rear_front_ratio", (0.52, 0.70, 1.20)),
            (PRIOR, "ear_h_over_w", (3.8, 1.7, 3.0)),
            (PIXEL, "chin_projection_over_lower_face_height",
             (-0.2139, -0.18, -0.16))):
        direction = (C.Direction.DECREASE.value
                     if args[0] > args[2] else
                     C.Direction.INCREASE.value)
        planned = _planned(name, *args, direction, system=system)
        X.apply_correction(canonical_regions, rc1_tmp / name, planned)
    after = {p.name: p.read_bytes()
             for p in canonical_regions.glob("*.json")}
    assert before == after


def test_writing_into_the_source_set_is_refused(canonical_regions):
    planned = _planned("eye_aperture_width_mm", 37.0, 38.0, 56.0,
                       C.Direction.INCREASE.value)
    with pytest.raises(X.CorrectionError, match="canonical"):
        X.apply_correction(canonical_regions, canonical_regions,
                           planned)


def test_a_correction_that_moves_nothing_is_an_error(canonical_regions,
                                                     rc1_tmp):
    planned = _planned("eye_aperture_width_mm", 37.0, 38.0, 56.0,
                       C.Direction.INCREASE.value)
    planned["knob"] = "not_a_real_knob"
    with pytest.raises(X.CorrectionError, match="unknown knob"):
        X.apply_correction(canonical_regions, rc1_tmp / "x", planned)


def test_the_record_digests_deterministically(canonical_regions,
                                              rc1_tmp):
    planned = _planned("eye_aperture_width_mm", 37.0, 38.0, 56.0,
                       C.Direction.INCREASE.value)
    a = X.apply_correction(canonical_regions, rc1_tmp / "a", planned)
    b = X.apply_correction(canonical_regions, rc1_tmp / "b", planned)
    assert a["digest"] != b["digest"]      # they record their paths
    assert (C.digest({k: v for k, v in a.items()
                      if k not in ("digest", "region_set")})
            == C.digest({k: v for k, v in b.items()
                         if k not in ("digest", "region_set")}))


# ---------------------------------------------------------------------
# Combining
# ---------------------------------------------------------------------


def test_two_corrections_on_different_files_combine(canonical_regions,
                                                    rc1_tmp):
    plans = [
        _planned("eye_aperture_width_mm", 37.0, 38.0, 56.0,
                 C.Direction.INCREASE.value),
        _planned("rear_front_ratio", 0.52, 0.70, 1.20,
                 C.Direction.INCREASE.value),
    ]
    combined = X.combine(canonical_regions, rc1_tmp / "combined", plans)
    assert combined["files_changed"] == ["cranium.json",
                                         "orbital.json"]
    assert combined["must_be_remeasured"] is True


def test_two_corrections_on_the_same_file_are_refused(
        canonical_regions, rc1_tmp):
    """Two edits to one file are not independent; stacking them would
    silently compound."""
    plans = [
        _planned("eye_aperture_width_mm", 37.0, 38.0, 56.0,
                 C.Direction.INCREASE.value),
        _planned("eye_aperture_height_mm", 15.0, 18.0, 34.0,
                 C.Direction.INCREASE.value),
    ]
    with pytest.raises(X.CorrectionError, match="same region file"):
        X.combine(canonical_regions, rc1_tmp / "combined", plans)


def test_a_combination_needs_at_least_two(canonical_regions, rc1_tmp):
    plans = [_planned("rear_front_ratio", 0.52, 0.70, 1.20,
                      C.Direction.INCREASE.value)]
    with pytest.raises(X.CorrectionError, match="at least two"):
        X.combine(canonical_regions, rc1_tmp / "combined", plans)


def test_a_combination_carries_both_changes(canonical_regions,
                                            rc1_tmp):
    plans = [
        _planned("eye_aperture_width_mm", 37.0, 38.0, 56.0,
                 C.Direction.INCREASE.value),
        _planned("rear_front_ratio", 0.52, 0.70, 1.20,
                 C.Direction.INCREASE.value),
    ]
    target = rc1_tmp / "combined"
    X.combine(canonical_regions, target, plans)
    orbital_before = json.loads((canonical_regions / "orbital.json")
                                .read_text(encoding="utf-8"))
    orbital_after = json.loads((target / "orbital.json")
                               .read_text(encoding="utf-8"))
    cranium_before = json.loads((canonical_regions / "cranium.json")
                                .read_text(encoding="utf-8"))
    cranium_after = json.loads((target / "cranium.json")
                               .read_text(encoding="utf-8"))
    assert (orbital_after["landmarks"]["EYE"]["aperture_width"]
            > orbital_before["landmarks"]["EYE"]["aperture_width"])
    assert (cranium_after["sections"]["cranium"][9][1]
            > cranium_before["sections"]["cranium"][9][1])


def test_a_combination_leaves_untouched_files_identical(
        canonical_regions, rc1_tmp):
    plans = [
        _planned("eye_aperture_width_mm", 37.0, 38.0, 56.0,
                 C.Direction.INCREASE.value),
        _planned("rear_front_ratio", 0.52, 0.70, 1.20,
                 C.Direction.INCREASE.value),
    ]
    target = rc1_tmp / "combined"
    X.combine(canonical_regions, target, plans)
    for path in canonical_regions.glob("*.json"):
        if path.name in ("orbital.json", "cranium.json"):
            continue
        assert path.read_bytes() == (target / path.name).read_bytes()


# ---------------------------------------------------------------------
# The candidate region set actually builds
# ---------------------------------------------------------------------


def test_a_candidate_region_set_builds_a_different_head(
        canonical_regions, rc1_tmp):
    """The whole point: a correction must reach the geometry. Built in
    a subprocess because feline_anatomy reads its region files at
    import time."""
    import subprocess
    import sys

    from builder.v2 import feline_anatomy

    planned = _planned("rear_front_ratio", 0.52, 0.70, 1.20,
                       C.Direction.INCREASE.value)
    target = rc1_tmp / "candidate"
    X.apply_correction(canonical_regions, target, planned)

    repo = canonical_regions.parents[4]
    script = (
        "import sys, json, hashlib\n"
        f"sys.path.insert(0, {str(repo / 'blender_scripts')!r})\n"
        f"sys.path.insert(0, {str(repo)!r})\n"
        "from builder.v2 import beeruz_assembly as B, feline_head2 as H\n"
        "from builder.v2 import feline_anatomy as fa\n"
        "a = B.build_beeruz_avatar(head_module=H, with_weights=False)\n"
        "p = json.dumps([[round(c, 9) for c in v] for v in a['verts']],"
        " separators=(',', ':'))\n"
        "q = json.dumps({'verts': [[round(c, 9) for c in v]"
        " for v in a['verts']], 'faces': [list(f) for f in a['faces']]},"
        " sort_keys=True, separators=(',', ':'))\n"
        "print(json.dumps({'hash': hashlib.sha256(p.encode())"
        ".hexdigest(), 'assembly': hashlib.sha256(q.encode())"
        ".hexdigest(), 'candidate': fa.USING_CANDIDATE_REGIONS,"
        " 'failed': sum(1 for c in fa.validate() if not c['ok'])}))\n")

    import os
    base_env = dict(os.environ)
    base_env.pop(feline_anatomy.REGION_DIR_ENV, None)
    canonical_run = subprocess.run(
        [sys.executable, "-c", script], cwd=repo, env=base_env,
        capture_output=True, text=True, check=True)
    candidate_env = dict(base_env)
    candidate_env[feline_anatomy.REGION_DIR_ENV] = str(target)
    candidate_run = subprocess.run(
        [sys.executable, "-c", script], cwd=repo, env=candidate_env,
        capture_output=True, text=True, check=True)

    base = json.loads(canonical_run.stdout.strip().splitlines()[-1])
    cand = json.loads(candidate_run.stdout.strip().splitlines()[-1])
    assert base["candidate"] is False
    assert cand["candidate"] is True
    assert cand["hash"] != base["hash"], (
        "the correction did not reach the geometry")
    assert cand["failed"] == 0, (
        "the corrected region set breaks the anatomy contract's own "
        "self-checks")
    assert base["assembly"] == \
        X.MEASUREMENT_METHOD["base_geometry_hash"], (
            "the sensitivity table was measured against a different "
            "head, so every number in it is about some other candidate")


def test_every_bound_keeps_the_anatomy_contract_green(
        canonical_regions, rc1_tmp):
    """A bound that lets a challenger break `feline_anatomy.validate`
    is not a bound. Each entry's `max_fraction` is applied at full
    magnitude, in the direction its knob is measured to move, and the
    self-checks must all still pass."""
    import os
    import subprocess
    import sys

    from builder.v2 import feline_anatomy

    repo = canonical_regions.parents[4]
    script = (
        "import sys, json\n"
        f"sys.path.insert(0, {str(repo / 'blender_scripts')!r})\n"
        f"sys.path.insert(0, {str(repo)!r})\n"
        "from builder.v2 import feline_anatomy as fa\n"
        "print(json.dumps([c['name'] for c in fa.validate()"
        " if not c['ok']]))\n")

    for (system, name), spec in sorted(
            X.CORRECTION_BOUNDS.items(),
            key=lambda kv: (kv[0][0].value, kv[0][1])):
        bound = spec["max_fraction"]
        for fraction in (bound, -bound):
            planned = {
                "target": name, "measurement_system": system.value,
                "region": spec["region"].value,
                "region_file": spec["file"], "knob": spec["knob"],
                "applied_fraction": fraction, "observed": 1.0,
                "band": [2.0, 3.0],
                "sensitivity": spec["measured"]["planning"],
            }
            target = rc1_tmp / f"bound-{spec['knob']}{fraction:+.2f}"
            X.apply_correction(canonical_regions, target, planned)
            env = dict(os.environ)
            env[feline_anatomy.REGION_DIR_ENV] = str(target)
            run = subprocess.run([sys.executable, "-c", script],
                                 cwd=repo, env=env, capture_output=True,
                                 text=True, check=True)
            failed = json.loads(run.stdout.strip().splitlines()[-1])
            assert not failed, (
                f"{spec['knob']} at its {fraction:+.2f} bound breaks "
                f"{failed}")
