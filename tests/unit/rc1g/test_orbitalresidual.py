"""AF-RC1G WAVE F / LANE C — the tests that make the immunity a FACT.

The lane's whole claim is that four of the six fitted camera
parameters cannot move a ratio of Euclidean image spans, so the
circularity between the orbital anchors and the camera they fitted is
two-dimensional rather than six-dimensional and can be scanned.

Two tests carry that claim and the rest exist to stop them passing for
the wrong reason:

  * `test_similarity_immune_quantities_do_not_move` -- every quantity
    is unchanged to 1e-9 under gross roll, scale and centre probes, on
    all four REAL frozen cameras.
  * `test_axis_aligned_control_does_move` -- the frozen
    `refmetrics` definition of the SAME eye, built from axis-aligned
    extents instead of Euclidean ones, moves a long way under the same
    probe. Without this, a bug that returned a constant would pass the
    first test perfectly.

The other load-bearing group is the floor. `refcamera`'s
`MIN_CORRESPONDENCE_WEIGHT` is read and never written, the `eyes`
group refuses in every view, and a test asserts the refusal is a
refusal rather than a lowered threshold.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from factory.rc1.camera import project
from factory.rc1g import orbitalresidual as orb
from factory.rc1g import pixel_targets as pt
from factory.rc1g import posecamera as pc
from factory.rc1g import refcamera as rc
from factory.rc1g.contracts import VIEW_ORDER, ViewId

#: A tiny box. The production scan is 85 deg at 1 deg; a test that
#: reproduced it would spend the suite's budget re-measuring what
#: `result.json` already records.
SMALL = {"half": 4.0, "step": 1.0}

#: A reduced descent, matching `test_posecamera.FAST`. Any camera
#: fitted with it carries `production_schedule: false` upstream, so it
#: can never be mistaken for a frozen one.
FAST = {"landmark_sweeps": 8, "landmark_line_steps": 14}

FRONT = ViewId.SHEET_FRONT
CLOSEUP = ViewId.SHEET_CLOSEUP
PROFILE = ViewId.SHEET_PROFILE


@pytest.fixture(scope="module")
def mesh():
    return rc.candidate_mesh()


@pytest.fixture(scope="module")
def world(mesh):
    return pc.anchor_world_points(mesh)


@pytest.fixture(scope="module")
def cameras():
    return pc.load_pose_cameras()


@pytest.fixture(scope="module")
def landmark_data():
    return rc.load_reference_landmarks()


def _camera(cameras, view):
    return cameras["views"][ViewId(view).value]["camera"]


# ---------------------------------------------------------------------
# 1 — THE IMMUNITY. The two tests the lane rests on.
# ---------------------------------------------------------------------


@pytest.mark.parametrize("view", [v.value for v in VIEW_ORDER])
def test_similarity_immune_quantities_do_not_move(cameras, world, view):
    """Roll, scale and centre cannot touch a Euclidean-span ratio.

    Not to first order and not approximately: the four parameters act
    on the projected points as an exact 2-D similarity, so this is an
    algebraic identity and 1e-9 is generous.
    """
    cam = _camera(cameras, view)
    names = sorted({n for q in orb.QUANTITIES
                    for n in orb.quantity_landmarks(q)})
    base = orb.candidate_points(cam, names, world=world)
    immune = [n for n, spec in orb.QUANTITIES.items()
              if spec["immunity"] == orb.Immunity.SIMILARITY_IMMUNE.value]
    assert immune, "the lane has no immune quantity left to test"
    for label, trial in orb.similarity_probe_cameras(cam).items():
        moved = orb.candidate_points(trial, names, world=world)
        for name in immune:
            assert abs(orb.evaluate(name, moved)
                       - orb.evaluate(name, base)) < 1e-9, (
                f"{name} moved under {label}; the immunity argument "
                f"this lane rests on would be false")


@pytest.mark.parametrize("view", [v.value for v in VIEW_ORDER])
def test_axis_aligned_control_does_move(cameras, world, view):
    """The control MUST move, or the immunity test proves nothing.

    `refmetrics.RATIO_DEFINITIONS["eye_height_over_eye_width_l"]` is a
    y-extent over an x-extent on the same two landmark pairs this lane
    restates as Euclidean spans. Roll rotates those two axes apart.
    """
    cam = _camera(cameras, view)
    names = sorted({n for q in orb.QUANTITIES
                    for n in orb.quantity_landmarks(q)})
    base = orb.candidate_points(cam, names, world=world)
    control = orb._axis_aligned_control(base, cam, names, world)
    assert control["max_absolute_change"] > 0.1, (
        "the axis-aligned control did not move under a 37-degree roll "
        "probe, so the immunity test cannot tell an immune quantity "
        "from a confounded one")


def test_roll_confounded_targets_are_not_certified(cameras, world):
    """The four roll-sensitive gate targets stay out of the certified set."""
    coverage = orb.gate_target_coverage()
    degrees = {name for name, entry in coverage["targets"].items()
               if entry["basis"] == "DEGREES"}
    assert degrees == {"eye_slant_deg", "eye_slant_deg_r"}
    for name in degrees:
        assert coverage["targets"][name]["status"] == "ROLL_CONFOUNDED"


def test_slant_sum_is_roll_invariant_past_the_roll_determinacy(
        cameras, world):
    """The recovered angle is flat over more roll than the fit leaves open.

    `pixel_targets` measures each slant against `abs(run)`, so roll
    adds to one side and subtracts from the other and the SUM survives.
    The range over which that holds is MEASURED, and it has to cover
    the reported roll determinacy or the recovery would be empty.
    """
    for view in (FRONT, CLOSEUP):
        record = cameras["views"][view.value]
        determinacy = record["pose_fit"]["parameter_determinacy"]["roll_deg"]
        limit = orb.roll_invariance_limit(
            "canthal_slant_sum_deg", record["camera"], world)
        assert limit["flat_to_deg"]["+"] >= determinacy
        assert limit["flat_to_deg"]["-"] >= determinacy


def test_slant_sum_stops_being_invariant_somewhere(cameras, world):
    """The recovered angle's invariance is BOUNDED, and says so.

    Claiming an unbounded roll invariance would be a stronger claim
    than the `abs(run)` definition supports.
    """
    limit = orb.roll_invariance_limit(
        "canthal_slant_sum_deg", _camera(cameras, FRONT), world)
    assert limit["flat_to_deg"]["+"] < orb.ROLL_LIMIT_SEARCH_MAX_DEG


# ---------------------------------------------------------------------
# 2 — The scan is a restatement of the frozen camera, not a second one
# ---------------------------------------------------------------------


def test_grid_project_agrees_with_the_frozen_projector(cameras, world):
    """`_grid_project` must equal `camera.project`, cell for cell."""
    cam = _camera(cameras, FRONT)
    names = sorted(orb.ORBITAL_ANCHORS)
    points = np.array([world[n] for n in names], dtype=np.float64)
    dyaw, dpitch, _box = orb._grid_deltas(cam, half=3.0, step=1.0)
    grid = orb._grid_project(cam, points, dyaw, dpitch)
    for cell in range(0, grid.shape[0], 7):
        trial = dict(cam)
        trial["yaw_deg"] = cam["yaw_deg"] + float(dyaw[cell])
        trial["pitch_deg"] = cam["pitch_deg"] + float(dpitch[cell])
        assert np.allclose(grid[cell], project(trial, points),
                           rtol=0.0, atol=1e-12)


def test_the_scan_box_never_crosses_the_world_up_switch(cameras):
    """`camera.basis` swaps its reference beyond |pitch| = 89.19 deg."""
    for view in VIEW_ORDER:
        cam = _camera(cameras, view)
        box = orb.nuisance_box(cam)
        low, high = box["pitch_band_deg"]
        assert abs(low) <= orb.PITCH_LIMIT_DEG + 1e-9
        assert abs(high) <= orb.PITCH_LIMIT_DEG + 1e-9
        assert low < high


def test_a_box_that_would_cross_the_switch_is_refused(cameras):
    cam = dict(_camera(cameras, FRONT))
    cam["pitch_deg"] = 88.0
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    with pytest.raises(orb.OrbitalResidualError):
        orb._grid_project(cam, points, np.array([0.0]), np.array([5.0]))


def test_scan_box_is_recorded_on_every_scan(cameras, world):
    """An UNREACHABLE verdict is a claim ABOUT A BOX and carries it."""
    cam = _camera(cameras, FRONT)
    record = orb.breakdown("intercanthal_over_interocular", cam, world,
                           target=0.5, **SMALL)
    box = record["scanned_box_deg"]
    assert box["half_width_deg"] == SMALL["half"]
    assert box["step_deg"] == SMALL["step"]
    assert box["centred_on_yaw_deg"] == cam["yaw_deg"]
    # named as a BAND, so the frozen no-parameter guard still holds
    assert "yaw_deg" not in box and "pitch_deg" not in box


# ---------------------------------------------------------------------
# 3 — The breakdown scan answers the question it is asked
# ---------------------------------------------------------------------


def test_a_target_the_candidate_already_reads_costs_no_excursion(
        cameras, world):
    cam = _camera(cameras, FRONT)
    names = list(orb.quantity_landmarks("eye_aperture_ratio_l"))
    here = orb.evaluate("eye_aperture_ratio_l",
                        orb.candidate_points(cam, names, world=world))
    record = orb.breakdown("eye_aperture_ratio_l", cam, world,
                           target=here, **SMALL)
    assert record["excursion_deg"] is not None
    assert record["excursion_deg"] < 0.5


def test_an_unreachable_target_reports_no_excursion(cameras, world):
    cam = _camera(cameras, FRONT)
    record = orb.breakdown("intercanthal_over_interocular", cam, world,
                           target=42.0, **SMALL)
    assert record["reference_inside_achievable_range"] is False
    assert record["excursion_deg"] is None
    low, high = record["achievable_range"]
    assert low <= record["candidate_at_frozen_pose"] <= high


def test_verdict_uses_the_pre_registered_absorbing_boundary():
    """The boundary is the camera lane's, reused rather than chosen."""
    assert orb.ABSORBING_BOUNDARY_DEG == pc._ABLATION_ABSORBING_DEG
    assert orb.ROBUST_BOUNDARY_DEG == pc._ABLATION_ROBUST_DEG
    spec = orb.QUANTITIES["eye_aperture_ratio_l"]
    inside = {"reference_inside_achievable_range": True,
              "excursion_deg": orb.ABSORBING_BOUNDARY_DEG - 0.01}
    outside = {"reference_inside_achievable_range": True,
               "excursion_deg": orb.ABSORBING_BOUNDARY_DEG + 0.01}
    never = {"reference_inside_achievable_range": False,
             "excursion_deg": None}
    assert orb.verdict_for(spec, inside) is orb.Verdict.CONFOUNDED_BY_POSE
    assert orb.verdict_for(spec, outside) is orb.Verdict.NON_CIRCULAR
    assert orb.verdict_for(spec, never) is \
        orb.Verdict.NON_CIRCULAR_UNREACHABLE


def test_a_roll_sensitive_quantity_could_never_be_certified():
    """Even an unreachable scan must not certify a roll-sensitive one."""
    spec = dict(orb.QUANTITIES["eye_aperture_ratio_l"])
    spec["immunity"] = orb.Immunity.ROLL_SENSITIVE.value
    never = {"reference_inside_achievable_range": False,
             "excursion_deg": None}
    assert orb.verdict_for(spec, never) is orb.Verdict.CONFOUNDED_BY_POSE


# ---------------------------------------------------------------------
# 4 — THE FLOOR. Read, never written.
# ---------------------------------------------------------------------


def test_the_floor_is_the_frozen_one():
    assert orb.correspondence_floor() == rc.MIN_CORRESPONDENCE_WEIGHT
    assert orb.correspondence_floor() == 6.0


@pytest.mark.parametrize("view", [v.value for v in VIEW_ORDER])
def test_the_eyes_group_is_refused_in_every_view(view, world,
                                                 landmark_data):
    """B-R1's NOT_ABLATABLE finding, reproduced independently here.

    The refusal costs nothing to run -- no refit happens -- and it is
    the measurement, not an obstacle. The remaining weight is recorded
    so a reader can see how far below the floor it lands.
    """
    evidence = pc.anchor_evidence(ViewId(view), landmark_data)
    drop = [n for n in evidence["static"]
            if evidence["static"][n]["region"] == "eyes"]
    record = orb.leave_out_refit(ViewId(view), drop, data=landmark_data,
                                 world=world)
    assert record["verdict"] == "REFUSED_BELOW_FLOOR"
    assert record["remaining_weight"] < orb.correspondence_floor()
    assert record["correspondence_floor"] == rc.MIN_CORRESPONDENCE_WEIGHT
    assert "camera" not in record, (
        "a refused ablation must not hand back a camera; there is no "
        "camera it was entitled to fit")


def test_the_brow_group_clears_the_floor_unmodified(world, landmark_data):
    """A brow-blind camera exists, and it exists without touching 6.0."""
    record = orb.group_leave_out(FRONT, data=landmark_data,
                                 schedule=FAST)["brow"]
    assert record["verdict"] == "REFITTED"
    assert record["remaining_weight"] >= orb.correspondence_floor()
    assert record["blind_to"] == ["brow_inner.L", "brow_inner.R"]
    assert "brow_inner.L" not in record["fitted_from"]
    assert "brow_inner.R" not in record["fitted_from"]


def test_a_refit_that_lands_exactly_on_the_floor_says_so(world,
                                                         landmark_data):
    """sheet_profile's brow drop leaves EXACTLY 6.0. No margin at all."""
    record = orb.group_leave_out(PROFILE, data=landmark_data,
                                 schedule=FAST)["brow"]
    assert record["verdict"] == "REFITTED"
    assert record["remaining_weight"] == orb.correspondence_floor()
    assert record["at_floor_exactly"] is True
    assert "no margin" in record["at_floor_note"]


def test_leave_one_out_is_out_of_sample(world, landmark_data):
    """The landmark took no part in the camera it is scored against."""
    record = orb.leave_out_refit(FRONT, ["eye_apex_upper.L"],
                                 data=landmark_data, world=world,
                                 schedule=FAST)
    assert record["verdict"] == "REFITTED"
    assert "eye_apex_upper.L" not in record["fitted_from"]
    assert record["remaining_weight"] >= orb.correspondence_floor()


def test_leave_one_out_reports_an_inflation_above_one(world,
                                                      landmark_data):
    """Out-of-sample error is never smaller than in-sample, by design.

    If it were, the fit would have been made WORSE by evidence it was
    given, which would mean the objective is not the one being read.
    """
    result = orb.leave_one_out(FRONT, data=landmark_data,
                               schedule=FAST)
    scored = [entry for entry in result.values()
              if entry.get("inflation") is not None]
    assert len(scored) == 12
    for entry in scored:
        assert entry["inflation"] >= 1.0 - 1e-9


# ---------------------------------------------------------------------
# 5 — INVENT NO HIDDEN POINT
# ---------------------------------------------------------------------


def test_every_quantity_reads_only_landmarks_refcamera_already_pairs():
    for name in orb.QUANTITIES:
        for landmark in orb.quantity_landmarks(name):
            assert landmark in orb.ORBITAL_ANCHORS
            assert landmark in rc.STATIC_PAIRINGS
            assert landmark not in rc.EXTREMUM_PAIRINGS


def test_a_quantity_reaching_outside_the_orbit_is_refused(monkeypatch):
    """The hostile case: a definition that quietly authors a point."""
    patched = dict(orb.QUANTITIES)
    patched["smuggled"] = {
        "kind": "euclidean_ratio",
        "numerator": ("d", "eye_centre.L", "crown.C"),
        "denominator": ("d", "eye_centre.L", "eye_centre.R"),
        "region": "eyes", "what": "", "stands_in_for": None,
        "why_restated": None, "side": "C",
        "immunity": orb.Immunity.SIMILARITY_IMMUNE.value,
        "plane": pt.Plane.FRONTAL,
    }
    monkeypatch.setattr(orb, "QUANTITIES", patched)
    with pytest.raises(orb.OrbitalResidualError) as error:
        orb._check_quantities()
    assert "crown.C" in str(error.value)


def test_the_orbital_anchors_are_derived_not_listed():
    """Twelve, and every one of them a pose anchor in an orbital region."""
    assert len(orb.ORBITAL_ANCHORS) == 12
    for name in orb.ORBITAL_ANCHORS:
        assert name in pc.POSE_ANCHORS
        assert orb._region_of(name) in orb.ORBITAL_REGIONS
    for name in pc.POSE_ANCHORS:
        if orb._region_of(name) in orb.ORBITAL_REGIONS:
            assert name in orb.ORBITAL_ANCHORS


def test_an_extremum_pairing_could_never_become_an_orbital_anchor(
        monkeypatch):
    monkeypatch.setattr(orb, "ORBITAL_ANCHORS",
                        orb.ORBITAL_ANCHORS + ("crown.C",))
    with pytest.raises(orb.OrbitalResidualError) as error:
        orb._check_orbital_anchors()
    assert "extrema" in str(error.value)


def test_the_parameter_partition_covers_every_fitted_parameter():
    assert set(orb.SIMILARITY_PARAMETERS) | set(orb.POSE_PARAMETERS) \
        == set(rc.PARAMETER_ORDER)
    assert not set(orb.SIMILARITY_PARAMETERS) & set(orb.POSE_PARAMETERS)


def test_an_unclassified_camera_parameter_is_refused(monkeypatch):
    monkeypatch.setattr(orb, "POSE_PARAMETERS", ("yaw_deg",))
    with pytest.raises(orb.OrbitalResidualError) as error:
        orb._check_parameter_partition()
    assert "pitch_deg" in str(error.value)


# ---------------------------------------------------------------------
# 6 — UNKNOWN stays UNKNOWN
# ---------------------------------------------------------------------


def test_a_zero_denominator_refuses_rather_than_returning_a_number():
    points = {name: np.zeros(2) for name in orb.ORBITAL_ANCHORS}
    with pytest.raises(orb.InsufficientEvidence):
        orb.evaluate("intercanthal_over_interocular", points)


def test_a_missing_reference_landmark_yields_no_value(landmark_data,
                                                      mesh, world):
    """The profile has no left eye. Nothing is invented for it."""
    record = orb.view_report(PROFILE, data=landmark_data, mesh=mesh,
                             world=world, **SMALL)
    for name, entry in record["quantities"].items():
        assert entry["verdict"] in (
            orb.Verdict.REFUSED_AXIS_SEMANTICS.value,
            orb.Verdict.UNMEASURABLE_REFERENCE.value)
        assert "reference" not in entry
        assert "candidate_at_frozen_pose" not in entry


def test_transverse_orbital_spans_are_refused_in_the_profile(
        landmark_data, mesh, world):
    """A canthus separation in a profile is a DEPTH, not a width.

    The guard is `pixel_targets.plane_visible_in`, the frozen one that
    already refuses `eye_height_over_eye_width_r` there.
    """
    assert not pt.plane_visible_in(pt.Plane.FRONTAL, PROFILE)
    record = orb.view_report(PROFILE, data=landmark_data, mesh=mesh,
                             world=world, **SMALL)
    refused = [name for name, entry in record["quantities"].items()
               if entry["verdict"]
               == orb.Verdict.REFUSED_AXIS_SEMANTICS.value]
    assert len(refused) == len(orb.QUANTITIES)


def test_the_three_quarter_view_is_marked_restricted(landmark_data,
                                                     mesh, world):
    record = orb.view_report(ViewId.SHEET_THREE_QUARTER,
                             data=landmark_data, mesh=mesh, world=world,
                             **SMALL)
    assert record["restricted_diagnostic"] is True
    assert record["authority_for_orbital_regions"] \
        == "RESTRICTED_DIAGNOSTIC"


# ---------------------------------------------------------------------
# 7 — Views are not averaged, and a CONFLICT is not midpointed
# ---------------------------------------------------------------------


def test_cross_view_reuses_the_frozen_consensus_tolerance():
    assert orb.CONSENSUS_TOLERANCE_RELATIVE \
        == pt.CONSENSUS_TOLERANCE_RELATIVE
    assert orb.SMALL_SPAN_RATIO == pt.SMALL_SPAN_RATIO


def test_a_conflict_is_a_range_and_never_a_midpoint():
    entry = orb._cross_view({"sheet_front": 1.0, "sheet_closeup": 2.0})
    assert entry["consensus"] == pt.Consensus.CONFLICT.value
    assert entry["band"] == [1.0, 2.0]
    assert "value" not in entry
    assert 1.5 not in entry.values()


def test_the_three_quarter_view_carries_no_cross_view_weight():
    entry = orb._cross_view({"sheet_front": 1.0,
                             "sheet_three_quarter": 9.0})
    assert entry["consensus"] == pt.Consensus.SINGLE_VIEW.value
    assert entry["restricted_diagnostic"] == {"sheet_three_quarter": 9.0}
    assert entry["band"] is None


# ---------------------------------------------------------------------
# 8 — This lane and the frozen gate artefact measure ONE quantity
# ---------------------------------------------------------------------


@pytest.mark.parametrize("view", [FRONT.value, CLOSEUP.value])
def test_the_slant_re_derivation_reproduces_the_frozen_target(view,
                                                              landmark_data):
    """`_slant_deg` must equal `pixel_targets.json`'s own angle.

    The two are computed in different isotropic frames -- crop widths
    here, crop heights there -- and an angle is invariant to a uniform
    rescaling of both axes, so they must agree. If they did not, this
    lane would be restating a quantity it had silently redefined.
    """
    committed = pt.load_pixel_targets()
    reference = orb.reference_points(ViewId(view), landmark_data)
    wanted = {"eye_slant_deg": "L", "eye_slant_deg_r": "R"}
    seen = 0
    for row in committed["targets"]:
        if row["name"] not in wanted or row["view_id"] != view:
            continue
        if row["value"] is None:
            continue
        assert orb._slant_deg(reference, wanted[row["name"]]) == \
            pytest.approx(row["value"], abs=1e-9)
        seen += 1
    assert seen == 2


def test_gate_target_coverage_answers_every_gate_eligible_name():
    coverage = orb.gate_target_coverage()
    assert coverage["gate_eligible_target_records"] == 23
    statuses = {name: entry["status"]
                for name, entry in coverage["targets"].items()}
    assert statuses["brow_width_over_head_height"] \
        == "UNMEASURABLE_ON_CANDIDATE"
    assert statuses["brow_to_eye_over_lower_face_height_l"] \
        == "UNMEASURABLE_ON_CANDIDATE"
    assert statuses["eye_slant_deg"] == "ROLL_CONFOUNDED"
    assert statuses["eye_width_over_head_height_l"] == "RESTATED"
    for entry in coverage["targets"].values():
        assert entry["status"] in {
            "UNMEASURABLE_ON_CANDIDATE", "ROLL_CONFOUNDED",
            "RESTATED", "CARRIED_UNCHANGED"}


def test_the_brow_targets_are_blocked_by_geometry_not_by_circularity():
    """`brow_peak` is UNPAIRED because the candidate's brow is FLAT.

    Merging that with the circularity finding would blame the camera
    for a candidate-geometry problem.
    """
    coverage = orb.gate_target_coverage()
    entry = coverage["targets"]["brow_width_over_head_height"]
    assert entry["blocked_by"] == ["brow_peak.L", "brow_peak.R"]
    assert "brow_peak.L" in rc.UNPAIRED
    assert "GEOMETRY finding" in entry["reason"]


# ---------------------------------------------------------------------
# 9 — This lane writes nowhere but its own namespace
# ---------------------------------------------------------------------


def test_guard_write_refuses_a_path_outside_the_namespace(tmp_path):
    with pytest.raises(orb.OrbitalResidualError):
        orb.guard_write(tmp_path / "elsewhere.json")
    with pytest.raises(orb.OrbitalResidualError):
        orb.guard_write(orb.REPO_ROOT / "factory" / "rc1g" / "views.py")
    inside = orb.guard_write(orb.OUTPUT_NAMESPACE / "result.json")
    assert inside.name == "result.json"


def test_write_report_will_not_leave_the_namespace(tmp_path):
    with pytest.raises(orb.OrbitalResidualError):
        orb.write_report(tmp_path / "result.json", report={})


def test_the_output_namespace_is_this_lane_s_own():
    assert orb.OUTPUT_NAMESPACE.name == "rc1g-orbital-residual"
    assert orb.OUTPUT_NAMESPACE.parent.name == "_agents"


# ---------------------------------------------------------------------
# 10 — Rights, and what the lane does not claim
# ---------------------------------------------------------------------


def test_a_view_report_never_returns_a_camera_parameter(landmark_data,
                                                        mesh, world):
    """This lane consumes a frozen camera and returns residuals.

    `posecamera.measure_morphology` guards the same boundary; the same
    guard is reused here rather than re-implemented, so the two cannot
    disagree about what counts as a parameter.
    """
    record = orb.view_report(FRONT, data=landmark_data, mesh=mesh,
                             world=world, **SMALL)
    pc._assert_returns_no_parameters(record["quantities"],
                                     "orbital.quantities")


def test_every_quantity_declares_what_it_stands_in_for_or_does_not():
    for name, spec in orb.QUANTITIES.items():
        assert spec["what"]
        if spec["stands_in_for"]:
            assert spec["why_restated"], (
                f"{name} replaces a frozen definition without saying "
                f"why; a silent redefinition is how two vocabularies "
                f"for one quantity get started")


def test_this_lane_moved_no_geometry():
    """The champion assembly must still hash to the champion.

    Proved by rebuilding it, not asserted. `canonical_write` is false
    for this lane and there is no path through this module that could
    write into a region set, but a lane that only says so has said
    nothing.
    """
    record = orb.geometry_unchanged()
    assert record["built"] == orb.GEOMETRY_HASH
    assert record["unchanged"] is True
    for relative in orb.CANONICAL_REGION_SETS:
        assert record["canonical_region_sets"][relative] != "ABSENT"


def test_the_committed_result_is_the_module_s_own_output():
    """`result.json` must be reproducible from the committed module.

    Only the structure is checked here -- recomputing the 85-degree
    scan would cost the suite minutes -- but a result that had drifted
    out of the module's own shape would fail.
    """
    path = orb.OUTPUT_NAMESPACE / "result.json"
    if not path.exists():
        pytest.skip("no result.json in the output namespace "
                    "(builds/ is gitignored and not always present)")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["orbitalresidual_version"] == orb.ORBITALRESIDUAL_VERSION
    assert report["rights"]["exact_reproduction"] is False
    assert report["rights"]["commercial_cleared"] is False
    assert report["rights"]["protected_character_constraint"] == "ACTIVE"
    assert sorted(report["quantities"]) == sorted(orb.QUANTITIES)
    assert report["inherited"]["min_correspondence_weight"] == 6.0
    assert report["answer"]["eyes_group_not_ablatable_in_every_view"]
    assert report["answer"]["circularity_broken"]
    assert report["geometry"]["unchanged"] is True
    assert report["geometry"]["built"] == orb.GEOMETRY_HASH
    assert report["lane"]["canonical_write"] is False
    assert report["lane"]["deliberately_not_done"]
