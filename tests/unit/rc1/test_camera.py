"""Everything the comparator produces is downstream of the camera. A
camera that is a few degrees off reports a shape error that is really
a pose error — the failure the mission names as a stop condition.

The ground truth here is real: a known camera is used to project the
actual LB-2R2 head, and the fit has to recover it.
"""

from __future__ import annotations

import numpy as np
import pytest

from factory.rc1 import camera as K
from factory.rc1 import contracts as C


@pytest.fixture(scope="module")
def head_points():
    from builder.v2 import beeruz_assembly, feline_head2
    avatar = beeruz_assembly.build_beeruz_avatar(
        head_module=feline_head2, with_weights=False)
    verts = np.asarray(avatar["verts"], dtype=np.float64)
    head = [i for i, name in enumerate(avatar["regions"])
            if name != "body"]
    return verts[head]


@pytest.fixture(scope="module")
def landmarks(head_points):
    """A fixed, well-spread landmark set. Fixed seed: an AF-RC1 test
    may not depend on run-to-run randomness."""
    rng = np.random.default_rng(20260827)
    picked = sorted(rng.choice(len(head_points), 14,
                               replace=False).tolist())
    return head_points[picked]


def truth_camera(landmarks, **overrides) -> dict:
    params = {"yaw_deg": 35.0, "pitch_deg": -12.0, "roll_deg": 4.0,
              "subject_scale": 1.7, "centre_u": 0.52,
              "centre_v": 0.46}
    params.update(overrides)
    return K.camera("three_quarter", target=landmarks.mean(axis=0),
                    **params)


def evidence_from(cam, landmarks):
    image = K.project(cam, landmarks)
    return [K.correspondence(f"lm{i:02d}", landmarks[i], image[i])
            for i in range(len(landmarks))]


# ---------------------------------------------------------------------
# Recovery of a known camera
# ---------------------------------------------------------------------


def test_a_known_camera_is_recovered_from_its_own_projection(
        landmarks):
    truth = truth_camera(landmarks)
    fitted = K.calibrate_view("three_quarter",
                              evidence_from(truth, landmarks))
    assert fitted["yaw_deg"] == pytest.approx(truth["yaw_deg"],
                                              abs=0.05)
    assert fitted["pitch_deg"] == pytest.approx(truth["pitch_deg"],
                                                abs=0.05)
    assert fitted["roll_deg"] == pytest.approx(truth["roll_deg"],
                                               abs=0.05)
    assert fitted["subject_scale"] == pytest.approx(
        truth["subject_scale"], rel=0.001)


def test_the_recovered_camera_reprojects_onto_the_evidence(landmarks):
    """The real test of a fit. Target and frame centre are a GAUGE:
    sliding one against the other gives the same picture, so the
    reprojection is what must match, not the raw parameters."""
    truth = truth_camera(landmarks)
    evidence = evidence_from(truth, landmarks)
    fitted = K.calibrate_view("three_quarter", evidence)
    reprojected = K.project(fitted, landmarks)
    expected = np.array([e["image"] for e in
                         sorted(evidence, key=lambda e: e["name"])])
    assert np.allclose(reprojected, expected, atol=1e-6)


def test_the_residual_reports_the_quality_of_the_fit(landmarks):
    truth = truth_camera(landmarks)
    fitted = K.calibrate_view("three_quarter",
                              evidence_from(truth, landmarks))
    assert fitted["residual"]["rms_norm"] < 1e-6
    assert fitted["confidence"] == C.Confidence.MEASURED.value


@pytest.mark.parametrize("yaw,pitch", [(0.0, 0.0), (90.0, 0.0),
                                       (-60.0, 20.0), (145.0, -30.0)])
def test_recovery_holds_across_the_view_sphere(landmarks, yaw, pitch):
    truth = truth_camera(landmarks, yaw_deg=yaw, pitch_deg=pitch,
                         roll_deg=0.0)
    fitted = K.calibrate_view("front", evidence_from(truth, landmarks))
    assert np.allclose(K.project(fitted, landmarks),
                       K.project(truth, landmarks), atol=1e-5)


def test_a_deliberately_wrong_seed_still_converges(landmarks):
    truth = truth_camera(landmarks)
    fitted = K.calibrate_view(
        "three_quarter", evidence_from(truth, landmarks),
        seed_camera={"yaw_deg": -80.0, "pitch_deg": 30.0,
                     "roll_deg": -15.0, "subject_scale": 0.4,
                     "centre_u": 0.1, "centre_v": 0.9})
    assert fitted["residual"]["rms_norm"] < 1e-4


# ---------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------


def test_calibration_is_bit_identical_on_repeat(landmarks):
    evidence = evidence_from(truth_camera(landmarks), landmarks)
    first = K.calibrate_view("three_quarter", evidence)
    second = K.calibrate_view("three_quarter", evidence)
    assert K.camera_digest(first) == K.camera_digest(second)
    assert first["digest"] == second["digest"]


def test_evidence_order_does_not_change_the_camera(landmarks):
    """Correspondences are sorted by name internally, so the caller's
    ordering cannot move a gate."""
    evidence = evidence_from(truth_camera(landmarks), landmarks)
    forward = K.calibrate_view("three_quarter", evidence)
    backward = K.calibrate_view("three_quarter",
                                list(reversed(evidence)))
    assert forward["digest"] == backward["digest"]


def test_the_digest_excludes_itself(landmarks):
    cam = K.calibrate_view("three_quarter",
                           evidence_from(truth_camera(landmarks),
                                         landmarks))
    assert K.camera_digest(cam) == cam["digest"]


def test_a_different_camera_digests_differently(landmarks):
    a = K.calibrate_view("front", evidence_from(
        truth_camera(landmarks, yaw_deg=0.0), landmarks))
    b = K.calibrate_view("front", evidence_from(
        truth_camera(landmarks, yaw_deg=25.0), landmarks))
    assert a["digest"] != b["digest"]


def test_the_camera_records_its_optimiser_parameters(landmarks):
    cam = K.calibrate_view("three_quarter",
                           evidence_from(truth_camera(landmarks),
                                         landmarks))
    stamp = cam["algorithm"]
    assert stamp["params"]["sweeps"] == K._SWEEPS
    assert stamp["params"]["parameter_order"] == list(
        K.PARAMETER_ORDER)
    assert stamp["contract"] == C.CONTRACT_VERSION


# ---------------------------------------------------------------------
# Insufficient evidence is an error, never a guess
# ---------------------------------------------------------------------


def test_too_few_correspondences_are_refused(landmarks):
    evidence = evidence_from(truth_camera(landmarks), landmarks)
    with pytest.raises(K.CameraError, match="minimum"):
        K.calibrate_view("front", evidence[:K.MIN_CORRESPONDENCES - 1])


def test_no_evidence_at_all_is_refused():
    with pytest.raises(K.CameraError):
        K.calibrate_view("front", [])


def test_coincident_landmarks_are_refused(landmarks):
    evidence = [K.correspondence(f"lm{i}", landmarks[i], (0.5, 0.5))
                for i in range(8)]
    with pytest.raises(K.CameraError, match="coincident"):
        K.calibrate_view("front", evidence)


def test_collinear_world_landmarks_are_refused():
    """They leave the rotation underdetermined; a camera fitted to
    them would look plausible and mean nothing."""
    line = np.stack([np.linspace(0, 1, 8), np.zeros(8),
                     np.zeros(8)], axis=1)
    evidence = [K.correspondence(f"lm{i}", line[i],
                                 (0.1 + 0.1 * i, 0.5))
                for i in range(8)]
    with pytest.raises(K.CameraError, match="collinear"):
        K.calibrate_view("front", evidence)


def test_duplicate_landmark_names_are_refused(landmarks):
    evidence = evidence_from(truth_camera(landmarks), landmarks)
    evidence[1]["name"] = evidence[0]["name"]
    with pytest.raises(K.CameraError, match="duplicate"):
        K.calibrate_view("front", evidence)


def test_evidence_that_no_camera_explains_is_downgraded(landmarks):
    """Scrambled correspondences have no camera. The fit must not
    present its best effort as MEASURED."""
    truth = truth_camera(landmarks)
    image = K.project(truth, landmarks)
    scrambled = np.roll(image, 5, axis=0)
    evidence = [K.correspondence(f"lm{i:02d}", landmarks[i],
                                 scrambled[i])
                for i in range(len(landmarks))]
    fitted = K.calibrate_view("front", evidence)
    assert fitted["confidence"] == C.Confidence.ESTIMATED.value
    assert "residual" in fitted["note"]


# ---------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------


def test_uncertainty_is_reported_per_parameter(landmarks):
    cam = K.calibrate_view("three_quarter",
                           evidence_from(truth_camera(landmarks),
                                         landmarks))
    assert set(cam["uncertainty"]) == set(K.PARAMETER_ORDER)


def test_a_well_constrained_fit_has_tight_uncertainty(landmarks):
    cam = K.calibrate_view("three_quarter",
                           evidence_from(truth_camera(landmarks),
                                         landmarks))
    yaw = cam["uncertainty"]["yaw_deg"]
    assert yaw is not None and yaw < 5.0


# ---------------------------------------------------------------------
# Views are calibrated independently
# ---------------------------------------------------------------------


def test_each_view_is_fitted_alone(landmarks):
    cam = K.calibrate_view("profile",
                           evidence_from(truth_camera(landmarks),
                                         landmarks))
    assert cam["independently_calibrated"] is True


def test_cross_view_inconsistency_is_reported_not_resolved(landmarks):
    """Reference art may be internally perspective-inconsistent.
    Averaging that away would spread one view's error across all."""
    cameras = {}
    for name, scale in (("front", 1.7), ("profile", 2.3)):
        truth = truth_camera(landmarks, subject_scale=scale)
        cameras[name] = K.calibrate_view(
            name, evidence_from(truth, landmarks))
    report = K.cross_view_consistency(cameras)
    assert report["subject_scale_relative_spread"] > 0.2
    assert "NOT RESOLVED" in report["resolution"]
    for name in cameras:
        assert cameras[name]["subject_scale"] == pytest.approx(
            {"front": 1.7, "profile": 2.3}[name], rel=0.01)


def test_consistent_views_report_a_small_spread(landmarks):
    cameras = {
        name: K.calibrate_view(
            name, evidence_from(truth_camera(landmarks, yaw_deg=yaw),
                                landmarks))
        for name, yaw in (("front", 0.0), ("profile", 90.0))
    }
    report = K.cross_view_consistency(cameras)
    assert report["subject_scale_relative_spread"] < 0.01


def test_one_view_cannot_be_cross_checked(landmarks):
    cam = K.calibrate_view("front", evidence_from(
        truth_camera(landmarks), landmarks))
    report = K.cross_view_consistency({"front": cam})
    assert report["comparable_views"] == 1
    assert "nothing to compare" in report["note"]


# ---------------------------------------------------------------------
# The camera model itself
# ---------------------------------------------------------------------


def test_the_basis_is_orthonormal():
    for yaw, pitch, roll in ((0, 0, 0), (35, -12, 4), (180, 60, -30)):
        right, up, forward = K.basis(yaw, pitch, roll)
        for axis in (right, up, forward):
            assert float(np.linalg.norm(axis)) == pytest.approx(1.0)
        assert float(np.dot(right, up)) == pytest.approx(0.0, abs=1e-9)
        assert float(np.dot(right, forward)) == pytest.approx(0.0,
                                                              abs=1e-9)


def test_a_straight_up_view_does_not_collapse_the_basis():
    """The world-up degeneracy at pitch = +-90 has to be handled or
    the top view silently produces garbage."""
    right, up, forward = K.basis(0.0, 90.0, 0.0)
    assert float(np.linalg.norm(np.cross(right, up))) == \
        pytest.approx(1.0)
    assert abs(float(np.dot(forward, [0, 0, 1]))) == \
        pytest.approx(1.0, abs=1e-9)


def test_subject_scale_is_resolution_independent(landmarks):
    """The fast loop renders small and the heavy gate renders large; a
    camera valid at only one size would silently mis-measure."""
    cam = truth_camera(landmarks)
    normalised = K.project(cam, landmarks)
    assert normalised.min() > -1.0 and normalised.max() < 2.0
    for size in (256, 1024):
        pixels = normalised * size
        assert pixels.shape == (len(landmarks), 2)


def test_a_perspective_camera_needs_a_lens():
    with pytest.raises(K.CameraError, match="lens"):
        K.camera("front", yaw_deg=0, pitch_deg=0, subject_scale=1.0,
                 projection="perspective")


def test_a_point_behind_a_perspective_camera_is_refused(landmarks):
    cam = K.camera("front", yaw_deg=0, pitch_deg=0, subject_scale=1.0,
                   projection="perspective", lens_mm=50.0,
                   target=landmarks.mean(axis=0))
    cam["distance_m"] = 0.001
    with pytest.raises(K.CameraError, match="behind"):
        K.project(cam, landmarks)


def test_a_nonpositive_subject_scale_is_refused():
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(K.CameraError):
            K.camera("front", yaw_deg=0, pitch_deg=0,
                     subject_scale=bad)


def test_an_unknown_projection_is_refused():
    with pytest.raises(K.CameraError):
        K.camera("front", yaw_deg=0, pitch_deg=0, subject_scale=1.0,
                 projection="fisheye")


# ---------------------------------------------------------------------
# Handing the camera to a renderer
# ---------------------------------------------------------------------


def test_render_params_carry_what_a_blender_driver_needs(landmarks):
    cam = K.calibrate_view("three_quarter",
                           evidence_from(truth_camera(landmarks),
                                         landmarks))
    params = K.render_params(cam)
    for field in ("direction", "target", "projection",
                  "orthographic_scale", "camera_digest", "framing"):
        assert field in params
    assert len(params["direction"]) == 3
    assert float(np.linalg.norm(params["direction"])) == \
        pytest.approx(1.0)


def test_the_render_direction_points_from_camera_to_subject(landmarks):
    """The driver orbits ALONG this direction, so it must be the
    camera's side of the subject, not the view axis."""
    cam = truth_camera(landmarks, yaw_deg=0.0, pitch_deg=0.0,
                       roll_deg=0.0)
    params = K.render_params(cam)
    # yaw 0 looks along +y, so the camera sits at -y
    assert params["direction"][1] == pytest.approx(-1.0, abs=1e-9)


def test_render_params_carry_the_camera_digest(landmarks):
    cam = K.calibrate_view("front", evidence_from(
        truth_camera(landmarks), landmarks))
    assert K.render_params(cam)["camera_digest"] == cam["digest"]


# ---------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------


def test_no_camera_threshold_claims_to_be_production():
    for name, entry in K.EXPERIMENTAL_PARAMETERS.items():
        assert entry["state"] == C.ThresholdState.EXPERIMENTAL.value, name
        assert entry["evidence_needed"], name
