"""AF-RC1G WAVE B-R1 — the tests that make decoupling PROVABLE.

Section 6 of `docs/rc1g/WAVE-B-R1-DESIGN.md` lists nine acceptance
tests. The first two are the milestone: they are what turns
"decoupled" from a claim in a docstring into a property of the code.
Everything else here exists to stop those two passing for the wrong
reason.

The rest of the file is structural: the class tables partition the
vocabulary, the fit evidence cannot reach a Class-B quantity, the
reported residual is the one the objective minimised, and the
morphology measurement cannot hand a camera parameter back.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np
import pytest

from factory.rc1.camera import project
from factory.rc1.contracts import Confidence
from factory.rc1g import posecamera as pc
from factory.rc1g import refcamera as rc
from factory.rc1g.contracts import VIEW_ORDER, CameraStatus, ViewId

#: A reduced schedule. The record says `production_schedule: false`
#: when one is used, so a camera fitted here can never be mistaken for
#: a frozen one.
FAST = {"landmark_sweeps": 8, "landmark_line_steps": 14}
#: Tighter, for the control: a self-recovery tolerance of 0.06 degrees
#: is a statement about the ALGORITHM, so it is measured on a schedule
#: fine enough for the algorithm rather than for the test suite.
CONTROL = {"landmark_sweeps": 18, "landmark_line_steps": 26}

PROFILE = ViewId.SHEET_PROFILE
#: The rejected Wave-B profile yaw. The number this milestone exists
#: to refuse.
REJECTED_PROFILE_YAW = -114.105


# ---------------------------------------------------------------------
# Shared, cached work
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def landmark_data():
    return rc.load_reference_landmarks()


@pytest.fixture(scope="module")
def mesh():
    return rc.candidate_mesh()


@pytest.fixture(scope="module")
def world(mesh):
    return pc.anchor_world_points(mesh)


@pytest.fixture(scope="module")
def fits(landmark_data, mesh):
    """One fast fit per view, reused by every test that needs a pose."""
    return {view.value: pc.fit_pose(view, landmark_data, mesh=mesh,
                                    schedule=FAST)
            for view in VIEW_ORDER}


@pytest.fixture(scope="module")
def committed():
    """The lane's actual product, as frozen on disk."""
    return pc.load_pose_cameras()


def _camera_params(record):
    return tuple(record["camera"][key] for key in rc.PARAMETER_ORDER)


# =====================================================================
# Section 6.1 — MORPHOLOGY-PERTURBATION INVARIANCE (the milestone)
# =====================================================================


@pytest.mark.parametrize("target,shift", [
    ("ear_tip.L", 0.25),
    ("crown.C", -0.30),
    ("chin_bottom.C", 0.40),
    ("muzzle_side.R", 0.20),
    ("jaw_side.L", -0.35),
])
def test_class_b_reference_move_cannot_move_the_camera(
        landmark_data, mesh, fits, target, shift):
    """Displace a Class-B REFERENCE coordinate; the camera must not move.

    Not "must move less than a tolerance" -- bit-identical. A camera
    that shifts by any amount when an ear annotation moves is a camera
    an ear annotation is steering, and that is the whole defect.
    """
    assert target in pc.MORPHOLOGY_TARGETS
    moved = copy.deepcopy(landmark_data)
    hits = 0
    for record in moved["views"].values():
        annotation = record["landmarks"].get(target)
        if annotation and annotation.get("u") is not None:
            annotation["u"] = float(annotation["u"]) + shift
            annotation["v"] = float(annotation["v"]) - shift
            hits += 1
    assert hits, f"{target} carries no coordinate in any view"
    for view in VIEW_ORDER:
        after = pc.fit_pose(view, moved, mesh=mesh, schedule=FAST)
        before = fits[view.value]
        assert _camera_params(after) == _camera_params(before), (
            f"{view.value}: moving {target} by {shift} of crop width "
            f"moved the camera")
        assert after["camera_digest"] == before["camera_digest"]
        assert (after["pose_fit"]["pose_anchor_rms"]
                == before["pose_fit"]["pose_anchor_rms"])


def test_deleting_every_class_b_annotation_changes_nothing(
        landmark_data, mesh, fits):
    """The strongest form: remove Class B entirely, refit, same camera."""
    stripped = copy.deepcopy(landmark_data)
    for record in stripped["views"].values():
        for name in list(record["landmarks"]):
            if name in pc.MORPHOLOGY_TARGETS:
                del record["landmarks"][name]
    for view in VIEW_ORDER:
        after = pc.fit_pose(view, stripped, mesh=mesh, schedule=FAST)
        assert _camera_params(after) == _camera_params(fits[view.value])


# =====================================================================
# Section 6.2 — EAR-DEFORMATION INVARIANCE (the milestone)
# =====================================================================


def _deform(mesh, regions, offset):
    """Displace whole head regions of the CANDIDATE mesh."""
    out = copy.deepcopy(mesh)
    verts = np.asarray(out["head_verts"], dtype=np.float64).copy()
    picked = np.array([str(r) in regions for r in out["head_regions"]])
    assert picked.any(), f"no vertices in {regions}"
    verts[picked] += np.asarray(offset, dtype=np.float64)
    out["head_verts"] = verts
    return out, int(picked.sum())


@pytest.mark.parametrize("regions,offset", [
    (("ear_outer", "ear_inner"), (0.0, 0.0, 0.12)),
    (("ear_outer",), (0.06, -0.04, 0.0)),
    (("chin",), (0.0, -0.09, 0.0)),
    (("muzzle",), (0.0, -0.07, 0.03)),
    (("jaw",), (0.05, 0.0, -0.05)),
])
def test_deforming_a_class_b_region_cannot_move_the_camera(
        landmark_data, mesh, fits, regions, offset):
    """Deform the candidate's own morphology; the camera must not move.

    Section 6.2 asks for agreement to 1e-9. The assertion is stricter:
    the parameters come out bit-identical, because the objective was
    built over a mesh object that contains the anchor world points and
    nothing else -- there is no path for a moved ear vertex to reach it.
    """
    deformed, count = _deform(mesh, set(regions), offset)
    assert count > 0
    for view in VIEW_ORDER:
        after = pc.fit_pose(view, landmark_data, mesh=deformed,
                            schedule=FAST)
        before = fits[view.value]
        for key in rc.PARAMETER_ORDER:
            assert abs(after["camera"][key]
                       - before["camera"][key]) < 1e-9, (
                f"{view.value}: deforming {regions} moved {key}")
        assert _camera_params(after) == _camera_params(before)


def test_deforming_an_anchor_region_DOES_move_the_camera(
        landmark_data, mesh, fits):
    """The control for the two invariance tests above.

    If nothing at all could move the camera the invariance results
    would be vacuous. Deforming an ANCHOR region must move it.
    """
    deformed, _count = _deform(mesh, {"eye_rim"}, (0.0, -0.05, 0.04))
    after = pc.fit_pose(ViewId.SHEET_CLOSEUP, landmark_data,
                        mesh=deformed, schedule=FAST)
    before = fits[ViewId.SHEET_CLOSEUP.value]
    assert _camera_params(after) != _camera_params(before)


# =====================================================================
# Section 6.3 — STATUS INDEPENDENCE
# =====================================================================


def test_status_ignores_the_morphology_residual(fits):
    """Perturb the morphology residual arbitrarily; status must hold."""
    for view in VIEW_ORDER:
        record = fits[view.value]
        status, confidence = pc.pose_status(record["pose_fit"])
        assert status.value == record["status"]
        assert confidence.value == record["confidence"]
        # `pose_status` reads a POSE_FIT_SCORE. There is no morphology
        # in its input at all, so the only way to show independence is
        # to show the morphology is not in the argument.
        contaminated = copy.deepcopy(record["pose_fit"])
        for key, value in (("silhouette_iou", 0.0),
                           ("morphology_rms", 99.0),
                           ("dominant_region", "ears")):
            contaminated[key] = value
        assert pc.pose_status(contaminated) == (status, confidence)


def test_a_ruinous_morphology_residual_does_not_fail_the_camera(
        landmark_data, mesh, fits):
    """A candidate deformed beyond recognition keeps its camera status.

    This is section 5.4 as an executable statement: a high morphology
    residual must NOT fail camera calibration when the pose anchors are
    sound, or the calibration could not measure the very error RC1G
    exists to correct.
    """
    view = ViewId.SHEET_FRONT
    record = fits[view.value]
    deformed, _count = _deform(
        mesh, {"ear_outer", "ear_inner", "chin", "muzzle", "jaw"},
        (0.0, -0.20, 0.25))
    clean = pc.measure_morphology(record, mesh=mesh, data=landmark_data)
    wrecked = pc.measure_morphology(record, mesh=deformed,
                                    data=landmark_data)
    assert wrecked["morphology_rms"] > clean["morphology_rms"]
    assert pc.pose_status(record["pose_fit"]) == (
        CameraStatus(record["status"]), Confidence(record["confidence"]))


# =====================================================================
# Section 6.4 — THE PROFILE CANARY
# =====================================================================


def test_profile_yaw_is_in_its_band_and_the_rejected_pose_is_refused(
        fits, landmark_data):
    record = fits[PROFILE.value]
    facing = int(landmark_data["views"][PROFILE.value]["facing_sign"])
    band = pc.yaw_band(PROFILE, facing)
    assert band == (-100.0, -80.0)
    yaw = record["camera"]["yaw_deg"]
    assert band[0] <= yaw <= band[1], yaw
    assert math.copysign(1.0, yaw) == -facing
    # the acceptance canary: the rejected Wave-B pose cannot be reached
    assert not pc.in_band(REJECTED_PROFILE_YAW, band)
    assert pc._clamp(REJECTED_PROFILE_YAW, band) == band[0]


def test_the_committed_profile_camera_is_not_the_rejected_one(committed):
    record = committed["views"][PROFILE.value]
    band = record["pose_fit"]["yaw_band_deg"]
    assert band == [-100.0, -80.0]
    assert band[0] <= record["camera"]["yaw_deg"] <= band[1]
    assert abs(record["camera"]["yaw_deg"] - REJECTED_PROFILE_YAW) > 10.0
    old = record.get("pose_fit")
    assert old is not None
    delta = committed["old_vs_new"][PROFILE.value]
    assert delta["old"]["yaw_deg"] == pytest.approx(
        REJECTED_PROFILE_YAW, abs=0.01)
    assert delta["old_yaw_inside_new_band"] is False


# =====================================================================
# Section 6.5 — VIEW-CLASS INTEGRITY
# =====================================================================


def test_no_view_lands_in_another_view_classes_band(fits,
                                                    landmark_data):
    bands = {}
    for view in VIEW_ORDER:
        facing = int(landmark_data["views"][view.value]["facing_sign"])
        bands[view.value] = (pc.yaw_band(view, facing),
                             landmark_data["views"][view.value]["role"])
    for view in VIEW_ORDER:
        yaw = fits[view.value]["camera"]["yaw_deg"]
        own_band, own_role = bands[view.value]
        assert own_band[0] <= yaw <= own_band[1]
        for other, (band, role) in bands.items():
            if role == own_role:
                continue
            assert not pc.in_band(yaw, band), (
                f"{view.value} at {yaw:.2f} falls inside the "
                f"{role} band {band}")


def test_the_bands_of_different_classes_do_not_overlap(landmark_data):
    seen = {}
    for view in VIEW_ORDER:
        record = landmark_data["views"][view.value]
        seen.setdefault(record["role"], set()).add(
            pc.yaw_band(view, record["facing_sign"]))
    for role, bands in seen.items():
        assert len(bands) == 1, f"{role} has inconsistent bands {bands}"
    flat = {role: next(iter(bands)) for role, bands in seen.items()}
    roles = sorted(flat)
    for i, first in enumerate(roles):
        for second in roles[i + 1:]:
            a, b = flat[first], flat[second]
            overlap = min(a[1], b[1]) - max(a[0], b[0])
            assert overlap <= 0.0, (
                f"{first} {a} and {second} {b} overlap by {overlap}")


# =====================================================================
# Section 6.6 — CONTROL / SELF-RECOVERY
# =====================================================================


def test_a_known_camera_is_recovered_from_anchors_alone(world):
    """Project the anchors through a known camera and get it back.

    The only test here whose answer is known independently of the
    reference art. If this fails, nothing else in the file means
    anything: the fit would be reporting a pose it cannot recover even
    when the evidence is exact.
    """
    view = ViewId.SHEET_CLOSEUP
    evidence = pc.anchor_evidence(view)
    names = sorted(evidence["static"])
    truth = dict(pc._template(evidence, world, names))
    truth.update({"yaw_deg": 4.0, "pitch_deg": -7.0, "roll_deg": 3.0,
                  "subject_scale": 2.4, "centre_u": 0.52,
                  "centre_v": 0.55})
    got = project(truth, np.array([world[n] for n in names],
                                  dtype=np.float64))
    synthetic = copy.deepcopy(evidence)
    for index, name in enumerate(names):
        synthetic["static"][name]["image"] = [float(got[index, 0]),
                                              float(got[index, 1])]
    record = pc.fit_pose(view, evidence=synthetic, schedule=CONTROL)
    for key in ("yaw_deg", "pitch_deg", "roll_deg"):
        assert abs(record["camera"][key] - truth[key]) < 0.06, (
            f"{key}: recovered {record['camera'][key]}, "
            f"truth {truth[key]}")
    assert record["camera"]["subject_scale"] == pytest.approx(
        truth["subject_scale"], rel=2e-3)
    assert record["pose_fit"]["pose_anchor_rms"] < 1e-4


# =====================================================================
# Section 6.7 — NO THRESHOLD LOOSENED
# =====================================================================


def test_inherited_thresholds_are_the_frozen_ones():
    """Read from the pinned module at test time, not hard-coded here."""
    assert rc.MIN_CORRESPONDENCE_WEIGHT == 6.0
    assert rc.MIN_LANDMARK_SPREAD == 0.05
    assert rc.MAX_USABLE_LANDMARK_RMS == 0.04
    assert rc.MAX_LOW_CONFIDENCE_LANDMARK_RMS == 0.08
    for name in pc.INHERITED_THRESHOLDS:
        assert hasattr(rc, name)
    assert rc.CONFIDENCE_WEIGHT == {
        Confidence.MEASURED.value: 1.0,
        Confidence.ESTIMATED.value: 0.5}


def test_the_status_rule_uses_the_frozen_numbers(fits, committed):
    for view in VIEW_ORDER:
        for record in (fits[view.value], committed["views"][view.value]):
            fit = record["pose_fit"]
            status = record["status"]
            if status == CameraStatus.USABLE.value:
                assert (fit["pose_anchor_rms"]
                        <= rc.MAX_USABLE_LANDMARK_RMS)
                assert (fit["pose_anchor_weight"]
                        >= rc.MIN_CORRESPONDENCE_WEIGHT)
                assert fit["view_prior_compliance"] == "INSIDE"
                assert not [g for g, e
                            in fit["anchor_group_ablation"].items()
                            if e["verdict"] == "ABSORBING"]
            elif status == CameraStatus.LOW_CONFIDENCE.value:
                assert (fit["pose_anchor_rms"]
                        <= rc.MAX_LOW_CONFIDENCE_LANDMARK_RMS)
                assert fit["view_prior_compliance"] in ("INSIDE",
                                                        "AT_BOUND")


def test_the_iou_thresholds_are_retired_and_not_deleted(committed):
    """Section 5.4: retired FROM THE GATE, with the reason recorded."""
    retired = pc.RETIRED_THRESHOLDS
    assert retired["min_usable_iou"]["value"] == rc.MIN_USABLE_IOU
    assert (retired["min_low_confidence_iou"]["value"]
            == rc.MIN_LOW_CONFIDENCE_IOU)
    for entry in retired.values():
        assert entry["now"] in ("REPORTING_ONLY", "NOT_APPLICABLE")
        # a cross-reference is allowed; a missing reason is not
        assert (len(entry["reason"]) > 80
                or entry["reason"].startswith("see ")), entry["reason"]
    assert len(retired["min_usable_iou"]["reason"]) > 200
    assert committed["retired_thresholds"] == retired
    # and no view's status may be a function of its IoU: the
    # POSE_FIT_SCORE carries no silhouette QUANTITY at all (prose
    # explaining the term's removal is expected, and is not a value)
    for view in VIEW_ORDER:
        fit = committed["views"][view.value]["pose_fit"]
        for key in ("silhouette_iou", "silhouette_dice",
                    "min_usable_iou", "min_low_confidence_iou"):
            assert key not in fit, key
        for value in fit.values():
            assert not isinstance(value, dict) or not (
                set(value) & {"silhouette_iou", "silhouette_dice"})


def test_every_new_threshold_is_experimental_with_evidence_needed():
    for name, entry in pc.EXPERIMENTAL_PARAMETERS.items():
        assert entry["state"] == "EXPERIMENTAL", name
        assert entry["evidence_needed"].strip(), name
        assert isinstance(entry["value"], (int, float)), name


# =====================================================================
# Section 6.8 — FROZEN-INPUT INTEGRITY
# =====================================================================


def test_every_pinned_input_hashes_to_its_pinned_value():
    seen = pc.verify_pinned_inputs()
    assert seen == pc.PINNED_INPUTS
    for relative, expected in pc.PINNED_INPUTS.items():
        actual = hashlib.sha256(
            (pc.REPO_ROOT / relative).read_bytes()).hexdigest()
        assert actual == expected, relative


def test_refcamera_and_the_rejected_cameras_are_still_loadable():
    """The rejected work is preserved verbatim, not overwritten."""
    assert (pc.PINNED_INPUTS["factory/rc1g/refcamera.py"]
            == "abf8bbf601041b1ecdbabac6db1c0b957aced0dab559e7f28ddd8"
               "44ab19aae02")
    old = rc.load_cameras()
    assert set(old["views"]) == {v.value for v in VIEW_ORDER}
    assert old["views"][PROFILE.value]["camera"]["yaw_deg"] == \
        pytest.approx(REJECTED_PROFILE_YAW, abs=0.01)


def test_a_moved_pinned_input_is_a_refusal(tmp_path, monkeypatch):
    monkeypatch.setitem(pc.PINNED_INPUTS, "factory/rc1g/refcamera.py",
                        "0" * 64)
    with pytest.raises(pc.PoseCameraError, match="PINNED INPUT"):
        pc.verify_pinned_inputs()


# =====================================================================
# Section 6.9 — DETERMINISM
# =====================================================================


def test_two_fits_of_the_same_evidence_agree_bit_for_bit(
        landmark_data, mesh, fits):
    for view in (ViewId.SHEET_FRONT, PROFILE):
        again = pc.fit_pose(view, landmark_data, mesh=mesh,
                            schedule=FAST)
        assert again["digest"] == fits[view.value]["digest"]
        assert (json.dumps(again, sort_keys=True)
                == json.dumps(fits[view.value], sort_keys=True))


def test_the_committed_file_hashes_to_itself_and_is_lf(committed):
    raw = pc.DATA_PATH.read_bytes()
    assert b"\r\n" not in raw, (
        "the emitted data file must be LF so its digest is portable; a "
        "downstream lane pins this file by byte hash")
    for name, record in committed["views"].items():
        assert record["digest"] == pc.pose_digest(record), name


# =====================================================================
# The partition, and why it is a refusal rather than a default
# =====================================================================


def test_the_two_classes_partition_the_paired_vocabulary():
    paired = set(rc.STATIC_PAIRINGS) | set(rc.EXTREMUM_PAIRINGS)
    anchors, targets = set(pc.POSE_ANCHORS), set(pc.MORPHOLOGY_TARGETS)
    assert anchors | targets == paired
    assert not anchors & targets
    assert len(anchors) == 21 and len(targets) == 22
    pc._check_partition()


def test_no_projected_extremum_is_ever_an_anchor():
    """Section 1.2: its world point is chosen BY the camera under test."""
    assert set(rc.EXTREMUM_PAIRINGS) <= set(pc.MORPHOLOGY_TARGETS)
    assert not set(rc.EXTREMUM_PAIRINGS) & set(pc.POSE_ANCHORS)
    assert set(pc.POSE_ANCHORS) <= set(rc.STATIC_PAIRINGS)


def test_every_class_entry_carries_its_reason():
    for table in (pc.POSE_ANCHORS, pc.MORPHOLOGY_TARGETS):
        for name, reason in table.items():
            assert isinstance(reason, str) and len(reason) > 8, name


def test_a_landmark_falling_through_the_partition_is_a_refusal(
        monkeypatch):
    reduced = dict(pc.POSE_ANCHORS)
    reduced.pop("eye_centre.L")
    monkeypatch.setattr(pc, "POSE_ANCHORS", reduced)
    with pytest.raises(pc.PoseCameraError, match="classified by"):
        pc._check_partition()


def test_classifying_a_landmark_twice_is_a_refusal(monkeypatch):
    doubled = dict(pc.MORPHOLOGY_TARGETS)
    doubled["eye_centre.L"] = "wrong"
    monkeypatch.setattr(pc, "MORPHOLOGY_TARGETS", doubled)
    with pytest.raises(pc.PoseCameraError, match="BOTH"):
        pc._check_partition()


# =====================================================================
# The objective is STRUCTURALLY unable to see Class B
# =====================================================================


def test_anchor_evidence_carries_no_class_b_and_no_masks():
    for view in VIEW_ORDER:
        evidence = pc.anchor_evidence(view)
        assert set(evidence["static"]) <= set(pc.POSE_ANCHORS)
        assert not set(evidence["static"]) & set(pc.MORPHOLOGY_TARGETS)
        assert evidence["extremum"] == {}
        for key in ("subject_grid", "uncertain_grid", "scored_rows",
                    "mask_sidecar", "mask_digest"):
            assert key not in evidence, (
                f"{key} would give the fit access to the silhouette, "
                f"which is entirely morphology")
        assert evidence["excluded_as_morphology"]


def test_the_fit_mesh_carries_no_candidate_shape(world):
    evidence = pc.anchor_evidence(ViewId.SHEET_FRONT)
    names = sorted(evidence["static"])
    fit_mesh = pc._fit_mesh(world, names)
    assert fit_mesh["silhouette_tris"].shape == (0, 3)
    assert fit_mesh["verts"].shape == (0, 3)
    assert fit_mesh["head_verts"].shape == (len(names), 3)
    assert np.array_equal(
        fit_mesh["head_verts"],
        np.array([world[n] for n in names], dtype=np.float64))


def test_asking_the_anchor_objective_for_a_silhouette_raises(world):
    """The structural proof, not a promise in a comment.

    `make_objective`'s detail path always computes a silhouette. On
    anchor evidence -- which carries no mask grids -- it cannot, and it
    says so loudly instead of contributing a quiet zero.
    """
    evidence = pc.anchor_evidence(ViewId.SHEET_FRONT)
    names = sorted(evidence["static"])
    template = pc._template(evidence, world, names)
    _cost, detail = rc.make_objective(
        evidence, pc._fit_mesh(world, names), template,
        {n: world[n] for n in names}, {}, use_silhouette=False)
    with pytest.raises(KeyError):
        detail(pc._seed(evidence, world, (-10.0, 10.0)))


def test_the_reported_residual_is_the_one_the_objective_minimised(
        fits, world):
    """`anchor_detail` restates the objective; it does not re-derive it."""
    for view in VIEW_ORDER:
        record = fits[view.value]
        evidence = pc.anchor_evidence(view)
        names = sorted(evidence["static"])
        cost = pc.anchor_objective(evidence, world,
                                   pc._template(evidence, world, names))
        params = {key: record["camera"][key]
                  for key in rc.PARAMETER_ORDER}
        assert cost(params) == pytest.approx(
            record["pose_fit"]["pose_anchor_rms"], abs=1e-12)
        detail = pc.anchor_detail(record["camera"], evidence, world)
        assert detail["pose_anchor_rms"] == pytest.approx(
            record["pose_fit"]["pose_anchor_rms"], abs=1e-12)


def test_the_camera_target_is_the_anchor_centroid_not_the_head(world):
    """Why: the pivot must not be a function of disputed morphology."""
    evidence = pc.anchor_evidence(ViewId.SHEET_FRONT)
    names = sorted(evidence["static"])
    template = pc._template(evidence, world, names)
    expected = np.array([world[n] for n in names]).mean(axis=0)
    assert np.allclose(template["target"], expected)
    head = rc.candidate_mesh()["head_verts"].mean(axis=0)
    assert not np.allclose(template["target"], head)


# =====================================================================
# The view prior clamps; it never optimises
# =====================================================================


def test_the_bands_come_from_frozen_sources_only(landmark_data):
    assert pc.VIEW_PRIOR_HALF_WIDTH_DEG == 10.0
    assert pc.yaw_band(ViewId.SHEET_FRONT, 0) == (-10.0, 10.0)
    assert pc.yaw_band(ViewId.SHEET_CLOSEUP, 0) == (-10.0, 10.0)
    assert pc.yaw_band(PROFILE, 1) == (-100.0, -90.0 + 10.0)
    assert pc.yaw_band(ViewId.SHEET_THREE_QUARTER, -1) == (10.0, 80.0)
    # the mirrored case, so handedness is shown to be read and not
    # assumed: a subject facing the other way gets the mirrored band
    assert pc.yaw_band(PROFILE, -1) == (80.0, 100.0)
    assert pc.yaw_band(ViewId.SHEET_THREE_QUARTER, 1) == (-80.0, -10.0)
    bands = pc.view_bands(landmark_data)
    assert bands[PROFILE.value]["band_deg"] == [-100.0, -80.0]


def test_the_three_quarter_band_invents_no_new_constant():
    half = pc.VIEW_PRIOR_HALF_WIDTH_DEG
    band = pc.yaw_band(ViewId.SHEET_THREE_QUARTER, -1)
    assert band == (half, 90.0 - half)


def test_a_view_with_no_measured_facing_sign_is_refused():
    with pytest.raises(pc.InsufficientEvidence, match="facing sign"):
        pc.yaw_band(PROFILE, 0)


def test_every_multistart_start_lies_inside_the_band():
    for band in ((-10.0, 10.0), (-100.0, -80.0), (10.0, 80.0)):
        for seed in (-180.0, 0.0, 47.0, 180.0):
            starts = pc.band_starts(band, seed)
            assert len(starts) >= 2
            assert all(band[0] <= s <= band[1] for s in starts)
            assert len(set(starts)) == len(starts)


def test_the_prior_never_enters_the_cost(world):
    """A clamp, not a penalty: the cost is blind to the band."""
    evidence = pc.anchor_evidence(PROFILE)
    names = sorted(evidence["static"])
    cost = pc.anchor_objective(evidence, world,
                               pc._template(evidence, world, names))
    seed = pc._seed(evidence, world, (-100.0, -80.0))
    inside = cost({**seed, "yaw_deg": -90.0})
    outside = cost({**seed, "yaw_deg": REJECTED_PROFILE_YAW})
    assert math.isfinite(inside) and math.isfinite(outside)
    # if a penalty had been added, the out-of-band value would be
    # inflated by a constant; it is not, it is just a worse fit
    assert outside > 0.0


def test_a_fit_held_at_a_bound_says_so(fits):
    for view in VIEW_ORDER:
        fit = fits[view.value]["pose_fit"]
        band = fit["yaw_band_deg"]
        yaw = fits[view.value]["camera"]["yaw_deg"]
        edge = min(abs(yaw - band[0]), abs(yaw - band[1]))
        if edge <= pc.AT_BOUND_TOL_DEG:
            assert fit["view_prior_compliance"] == "AT_BOUND"
            assert fit["yaw_determined_by"] == "PRIOR_BOUND"
        else:
            assert fit["view_prior_compliance"] == "INSIDE"
        if fit["yaw_determined_by"] == "ANCHORS":
            assert fit["free_fit_no_prior"]["inside_band"] is True
            assert fit["view_prior_compliance"] == "INSIDE"


# =====================================================================
# Freeze, then measure
# =====================================================================


def test_measure_morphology_returns_no_camera_parameter(fits, mesh):
    for view in VIEW_ORDER:
        result = pc.measure_morphology(fits[view.value], mesh=mesh)
        pc._assert_returns_no_parameters(result)
        blob = json.dumps(result, sort_keys=True)
        for key in rc.PARAMETER_ORDER:
            assert f'"{key}"' not in blob, key
        assert result["decides_about_the_camera"] == "NOTHING"


def test_measure_morphology_cannot_mutate_the_frozen_camera(fits, mesh):
    for view in VIEW_ORDER:
        record = fits[view.value]
        before = json.dumps(record, sort_keys=True)
        pc.measure_morphology(record, mesh=mesh)
        assert json.dumps(record, sort_keys=True) == before


def test_a_tampered_camera_is_refused_by_the_measurement(fits, mesh):
    record = copy.deepcopy(fits[ViewId.SHEET_FRONT.value])
    record["camera"]["yaw_deg"] += 5.0
    with pytest.raises(pc.PoseCameraError, match="frozen camera"):
        pc.measure_morphology(record, mesh=mesh)


def test_the_guard_would_catch_a_returned_parameter():
    with pytest.raises(pc.PoseCameraError, match="feedback loop"):
        pc._assert_returns_no_parameters({"a": [{"yaw_deg": 1.0}]})


def test_morphology_covers_every_class_b_target_or_says_why(fits, mesh):
    for view in VIEW_ORDER:
        result = pc.measure_morphology(fits[view.value], mesh=mesh)
        covered = set(result["per_landmark"]) | set(result["unmeasured"])
        assert covered == set(pc.MORPHOLOGY_TARGETS), view.value
        assert not set(result["per_landmark"]) & set(pc.POSE_ANCHORS)
        for reason in result["unmeasured"].values():
            assert len(reason) > 20


def test_signed_extent_delta_reads_as_a_direction(fits, mesh):
    result = pc.measure_morphology(fits[ViewId.SHEET_FRONT.value],
                                   mesh=mesh)
    for region, entry in result["signed_extent_delta"].items():
        assert entry["reading"]
        if len(entry["landmarks"]) >= 2:
            assert entry["width_delta"] is not None
            assert ("wider" in entry["reading"]
                    or "narrower" in entry["reading"])
        else:
            assert entry["width_delta"] is None


# =====================================================================
# Refuse rather than force
# =====================================================================


def test_thin_anchor_evidence_is_refused_and_never_backfilled(world):
    evidence = pc.anchor_evidence(PROFILE)
    thin = copy.deepcopy(evidence)
    keep = sorted(thin["static"])[:3]
    thin["static"] = {n: thin["static"][n] for n in keep}
    with pytest.raises(pc.InsufficientEvidence, match="below the frozen"):
        pc.fit_pose(PROFILE, evidence=thin, schedule=FAST)


def test_coincident_anchors_are_refused(world):
    evidence = pc.anchor_evidence(ViewId.SHEET_CLOSEUP)
    squashed = copy.deepcopy(evidence)
    for entry in squashed["static"].values():
        entry["image"] = [0.5, 0.5]
    with pytest.raises(pc.InsufficientEvidence, match="coincident"):
        pc.fit_pose(ViewId.SHEET_CLOSEUP, evidence=squashed,
                    schedule=FAST)


def test_an_excluded_camera_is_refused_to_a_consumer(committed):
    for view in VIEW_ORDER:
        record = committed["views"][view.value]
        if record["status"] == CameraStatus.EXCLUDED_FROM_METRIC_GATE.value:
            with pytest.raises(pc.PoseCameraError,
                               match="EXCLUDED_FROM_METRIC_GATE"):
                pc.pose_camera_for(view, committed)
        else:
            assert pc.pose_camera_for(view, committed) is record


# =====================================================================
# The ablation, and the budget it is measured against
# =====================================================================


def test_the_anchor_budget_clears_the_frozen_bars_everywhere(fits):
    for view in VIEW_ORDER:
        fit = fits[view.value]["pose_fit"]
        assert fit["pose_anchor_weight"] >= rc.MIN_CORRESPONDENCE_WEIGHT
        assert fit["pose_anchor_spread"] >= rc.MIN_LANDMARK_SPREAD
        ratios = fit["pose_anchor_world_svd_ratios"]
        assert ratios[0] > 1e-6 and ratios[1] > 1e-6, (
            "the anchor world points must be genuinely "
            "three-dimensional, or rotation is fixed by accident")


def test_every_anchor_group_is_ablated_or_says_why_not(fits):
    for view in VIEW_ORDER:
        ablation = fits[view.value]["pose_fit"]["anchor_group_ablation"]
        assert set(ablation) == set(pc.ANCHOR_GROUPS)
        for group, entry in ablation.items():
            assert entry["verdict"] in (
                "ROBUST", "PARTIAL", "ABSORBING", "NOT_ABLATABLE",
                "ABSENT_IN_VIEW")
            if entry["verdict"] in ("NOT_ABLATABLE", "ABSENT_IN_VIEW"):
                assert entry["note"]
                assert "largest_angle_shift_deg" not in entry
            else:
                assert entry["largest_angle_shift_deg"] >= 0.0


def test_the_ablation_bands_are_the_pre_registered_ones():
    assert pc.ABLATION_BANDS == {"ROBUST": "< 3.0",
                                 "PARTIAL": "3.0 - 10.0",
                                 "ABSORBING": "> 10.0"}
    assert pc._ABLATION_ROBUST_DEG == 3.0
    assert pc._ABLATION_ABSORBING_DEG == 10.0


def test_a_group_that_cannot_be_dropped_is_not_a_pass(fits):
    """An unmeasured group must never read as a ROBUST one."""
    for view in VIEW_ORDER:
        ablation = fits[view.value]["pose_fit"]["anchor_group_ablation"]
        for entry in ablation.values():
            if entry["verdict"] == "NOT_ABLATABLE":
                assert "UNMEASURED" in entry["note"]


# =====================================================================
# The review pack must not lie about what fitted the camera
# =====================================================================


def test_the_pose_anchor_column_can_draw_no_class_b_annotation():
    """If a reader can see an ear there, the column is lying."""
    forbidden_regions = {"ears", "cranium", "muzzle", "chin", "jaw"}
    for view in VIEW_ORDER:
        names = pc.anchor_annotation_names(view)
        assert names
        assert not set(names) & set(pc.MORPHOLOGY_TARGETS)
        for name in names:
            region = rc.LANDMARKS[name][0]
            value = getattr(region, "value", region)
            assert value not in forbidden_regions, name


def test_the_pack_colours_avoid_the_references_trap_colour():
    """Green is the sheet's own trap: eyes, gems, pendant and smoke."""
    palette = [pc._REF_OUTLINE, pc._CAND_OUTLINE, pc._OLD_OUTLINE,
               pc._ANCHOR_REF, pc._ANCHOR_GOT,
               *pc._REGION_COLOUR.values()]
    for red, green, blue in palette:
        assert not (green > red + 30 and green > blue + 30), (
            red, green, blue)


# =====================================================================
# Rights
# =====================================================================


def test_nothing_in_the_module_targets_the_excluded_image(committed):
    source = (pc.REPO_ROOT / "factory" / "rc1g"
              / "posecamera.py").read_text(encoding="utf-8")
    assert "9eac8bff" not in source
    assert "graffiti" in source          # named only to exclude it
    rights = committed["rights"]
    assert rights["mode"] == "OWNED_ORIGINAL"
    assert rights["exact_reproduction"] is False
    assert rights["commercial_cleared"] is False
    assert rights["protected_character_constraint"] == "ACTIVE"


def test_no_similarity_score_decides_anything_about_the_camera(
        committed):
    assert "IoU" not in json.dumps(
        {v: r["status"] for v, r in committed["views"].items()})
    for record in committed["views"].values():
        assert "silhouette_iou" not in record["pose_fit"]
    assert committed["acceptance"].startswith(
        "camera status is decided by POSE_FIT_SCORE")


# =====================================================================
# The emitted product
# =====================================================================


def test_the_committed_payload_is_complete(committed):
    assert set(committed["views"]) == {v.value for v in VIEW_ORDER}
    assert set(committed["morphology_residual"]) == set(committed["views"])
    assert set(committed["old_vs_new"]) == set(committed["views"])
    assert committed["classification"]["pose_anchors"] == pc.POSE_ANCHORS
    assert (committed["classification"]["morphology_targets"]
            == pc.MORPHOLOGY_TARGETS)
    assert committed["pinned_inputs"] == pc.PINNED_INPUTS
    assert committed["sheet"]
    for record in committed["views"].values():
        assert record["algorithm"]["params"]["production_schedule"] is True
        assert record["decoupling"]["silhouette_term"] == "ABSENT"
        assert record["decoupling"]["extremum_correspondences"] == "ABSENT"
        assert record["model_selection"]["chosen"] == "orthographic"


def test_the_old_pose_is_carried_beside_the_new_one(committed):
    for view in VIEW_ORDER:
        delta = committed["old_vs_new"][view.value]
        assert delta["old_camera_available"] is True
        assert set(delta["old"]) == set(rc.PARAMETER_ORDER)
        assert set(delta["delta"]) == set(rc.PARAMETER_ORDER)
        assert "NOT comparable" in delta["comparability_note"]


def test_the_cross_view_spread_is_reported_and_not_resolved(committed):
    cross = committed["cross_view"]
    assert "REPORTED, NOT RESOLVED" in cross["resolution"]
    assert cross["pitch_spread_deg"] >= 0.0
    assert set(cross["yaw_determined_by"]) <= set(committed["views"])
