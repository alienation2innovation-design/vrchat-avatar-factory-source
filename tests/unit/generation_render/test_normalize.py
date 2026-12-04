"""Normalization: the part that decides whether tier-2 is possible.

The fixture is asymmetric on purpose in BOTH directions -- a muzzle on
-Y and a character's LEFT ear of 86 mm against a RIGHT ear of 68 mm --
so a mirrored import produces a visibly wrong picture instead of a
plausible one. The test that earns this lane is the one where a
deliberately mirrored input FAILS: a mirrored result satisfies every
symmetric metric and will never announce itself, so it has to be
measured and named.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from afgen_render_support import box, join, mirrored, uv_sphere


# ---------------------------------------------------------------------
# The pinned world datum is re-derived, so the pin cannot rot silently
# ---------------------------------------------------------------------


def test_world_head_datum_still_matches_the_procedural_champion(module):
    """The head datum is measured from the current champion and pinned
    so a render need not build the procedural head. If the champion
    moves, this fails loudly instead of placing candidates against a
    stale number."""
    from factory.rc1g import refcamera

    mesh = refcamera.candidate_mesh()
    datum = module.WORLD_HEAD_DATUM
    assert mesh["digest"] == datum["mesh_digest"]
    assert mesh["candidate"] == datum["candidate"]
    head = np.asarray(mesh["head_verts"], dtype=np.float64)
    assert head[:, 2].min() == pytest.approx(datum["neck_plane_z"])
    assert head[:, 2].max() == pytest.approx(datum["crown_z"])
    assert (head[:, 2].max() - head[:, 2].min()) == pytest.approx(
        datum["head_height_m"])
    assert head[:, 1].mean() == pytest.approx(
        datum["sagittal_centroid_y"])


# ---------------------------------------------------------------------
# The symmetry read
# ---------------------------------------------------------------------


def test_symmetry_finds_the_lateral_axis_of_the_fixture(
        module, fixture_mesh):
    evidence = module.symmetry_evidence(fixture_mesh["verts"])
    assert evidence["resolved"] is True
    assert evidence["lateral_axis"] == "x"
    assert evidence["margin_over_runner_up"] >= module.SYMMETRY_MARGIN
    # the refined plane agrees with the axis it snapped to
    assert evidence["axis_deviation_deg"] < 1.0


def test_symmetry_refuses_a_sphere(module):
    """A sphere is symmetric about everything, so it is symmetric about
    nothing in particular. That is UNKNOWN, not a lucky guess."""
    verts, faces = uv_sphere()
    evidence = module.symmetry_evidence(verts)
    assert evidence["resolved"] is False
    assert evidence["lateral_axis"] is None
    assert evidence["multiply_symmetric"] is True
    assert "guessed" in evidence["why_unresolved"]


def test_mirror_residual_is_zero_for_a_symmetric_cloud(module):
    verts, _faces = uv_sphere()
    assert module.mirror_residual(verts, np.array([1.0, 0.0, 0.0]),
                                  0.0) == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------
# The frame the fixture must land in
# ---------------------------------------------------------------------


def test_fixture_normalizes_to_the_factory_world_frame(
        fixture_placement):
    placement = fixture_placement
    assert placement["matrix"] is not None
    assert placement["normalization_confidence"] in ("MEASURED",
                                                     "ESTIMATED")
    # measured from a Blender-frame import: up is -y, front is -z
    assert placement["source_axes"]["front"] == "-z"
    assert placement["source_axes"]["up"] == "-y"


def test_the_transform_is_a_proper_rotation(fixture_placement):
    """An improper transform silently un-mirrors a mirrored candidate.
    The determinant is +1 by construction and is asserted anyway."""
    assert fixture_placement["determinant"] == pytest.approx(1.0)


def test_the_muzzle_lands_on_minus_y(module, fixture_mesh,
                                     fixture_placement):
    """The muzzle is the 26-vertex component. In the world frame the
    character faces -Y, so the muzzle must be the FRONT-most geometry
    and it must sit forward of the bulk."""
    labels = fixture_mesh["component_labels"]
    sizes = {int(label): int((labels == label).sum())
             for label in np.unique(labels)}
    muzzle_label = [label for label, size in sizes.items()
                    if size == 26][0]
    world = module.apply_transform(fixture_mesh["verts"],
                                   fixture_placement["matrix"])
    muzzle = world[labels == muzzle_label]
    assert muzzle[:, 1].min() == pytest.approx(world[:, 1].min())
    assert muzzle[:, 1].mean() < world[:, 1].mean()


def test_the_taller_ear_lands_on_plus_x(module, fixture_mesh,
                                        fixture_placement):
    """+X is CHARACTER LEFT, and the fixture's LEFT ear is 86 mm
    against the RIGHT ear's 68 mm."""
    labels = fixture_mesh["component_labels"]
    sizes = {int(label): int((labels == label).sum())
             for label in np.unique(labels)}
    ears = [label for label, size in sizes.items() if size == 8]
    assert len(ears) == 2
    world = module.apply_transform(fixture_mesh["verts"],
                                   fixture_placement["matrix"])
    heights = {}
    for label in ears:
        points = world[labels == label]
        side = "LEFT" if points[:, 0].mean() > 0 else "RIGHT"
        heights[side] = float(points[:, 2].max() - points[:, 2].min())
    assert heights["LEFT"] > heights["RIGHT"]
    # 86 vs 68 mm, carried through the head-height scale
    assert heights["LEFT"] / heights["RIGHT"] == pytest.approx(
        86.0 / 68.0, rel=0.02)


def test_the_head_is_placed_on_the_world_neck_plane(module,
                                                    fixture_placement):
    low, high = fixture_placement["world_bounds"]
    datum = module.WORLD_HEAD_DATUM
    assert low[2] == pytest.approx(datum["neck_plane_z"], abs=1e-6)
    assert high[2] == pytest.approx(datum["crown_z"], abs=1e-6)
    assert (low[0] + high[0]) / 2.0 == pytest.approx(0.0, abs=1e-6)


def test_a_head_only_candidate_says_its_scale_is_an_assumption(
        fixture_placement):
    assert fixture_placement["subject_kind"] == "HEAD_LIKE"
    assert "STATED ASSUMPTION" in fixture_placement["scale_basis"]
    assert fixture_placement["normalization_confidence"] == "ESTIMATED"
    assert any("stature" in reason for reason
               in fixture_placement["confidence_reasons"])


def test_the_matrix_is_replayable(module, fixture_mesh,
                                  fixture_placement):
    """The 4x4 is measurement input, so applying it must reproduce the
    reported bounds exactly."""
    world = module.apply_transform(fixture_mesh["verts"],
                                   fixture_placement["matrix"])
    low, high = fixture_placement["world_bounds"]
    assert np.allclose(world.min(axis=0), low, atol=1e-6)
    assert np.allclose(world.max(axis=0), high, atol=1e-6)


def test_the_file_frame_normalizes_to_the_identity(module,
                                                   fixture_path):
    """Read RAW, the fixture is already authored in the world frame, so
    the measured rotation must be the identity. Any other answer means
    the axis reads are keying off something other than the geometry."""
    raw = module.read_glb(fixture_path, axis_convention="RAW")
    placement = module.normalize(raw["verts"], raw["faces"])
    assert np.allclose(placement["rotation"], np.eye(3))
    assert placement["source_axes"]["front"] == "-y"
    assert placement["source_axes"]["up"] == "+z"


# ---------------------------------------------------------------------
# The mirror. This is the test that earns the lane.
# ---------------------------------------------------------------------


def test_chirality_names_the_fixtures_left_side(fixture_placement):
    chirality = fixture_placement["chirality"]
    assert chirality["heavier_lateral_side"] == "LEFT"
    assert chirality["by_height"] == "LEFT"
    assert chirality["by_residual"] == "LEFT"
    assert "VIEWER'S RIGHT" in chirality["convention"]


def test_a_mirrored_input_fails(module, fixture_mesh):
    """A mirrored candidate is a plausible picture of the WRONG
    character. It satisfies every symmetric metric, so the only defence
    is to measure which side carries the unmatched mass and refuse when
    it is not the side that was expected."""
    flipped = mirrored(fixture_mesh)
    placement = module.normalize(flipped["verts"], flipped["faces"])

    # the frame itself is still recovered -- a mirror is not a broken
    # mesh, which is precisely why it is dangerous
    assert placement["matrix"] is not None
    assert placement["determinant"] == pytest.approx(1.0)

    # ... and the chirality has flipped, visibly
    assert placement["chirality"]["heavier_lateral_side"] == "RIGHT"
    with pytest.raises(module.MirroredCandidate) as excinfo:
        module.assert_expected_chirality(placement["chirality"], "LEFT")
    assert "mirrored candidate" in str(excinfo.value).lower()


def test_the_unmirrored_fixture_passes_the_same_check(
        module, fixture_placement):
    module.assert_expected_chirality(fixture_placement["chirality"],
                                     "LEFT")


def test_a_mirrored_input_puts_the_tall_ear_on_the_wrong_side(
        module, fixture_mesh):
    """The failure is not abstract: after mirroring, the 86 mm ear is
    on the character's RIGHT."""
    flipped = mirrored(fixture_mesh)
    placement = module.normalize(flipped["verts"], flipped["faces"])
    labels = fixture_mesh["component_labels"]
    sizes = {int(label): int((labels == label).sum())
             for label in np.unique(labels)}
    ears = [label for label, size in sizes.items() if size == 8]
    world = module.apply_transform(flipped["verts"],
                                   placement["matrix"])
    heights = {}
    for label in ears:
        points = world[labels == label]
        side = "LEFT" if points[:, 0].mean() > 0 else "RIGHT"
        heights[side] = float(points[:, 2].max() - points[:, 2].min())
    assert heights["RIGHT"] > heights["LEFT"]


def test_a_symmetric_candidate_reports_unknown_chirality(module):
    """No asymmetry means no measurable handedness. Naming a side here
    would be a guess dressed as a measurement."""
    verts, _faces = uv_sphere()
    evidence = module.chirality_evidence(verts)
    assert evidence["heavier_lateral_side"] == "UNKNOWN"
    assert "margin" in evidence["why"]


# ---------------------------------------------------------------------
# Ambiguity yields UNKNOWN, never a confident wrong answer
# ---------------------------------------------------------------------


def test_a_sphere_is_refused_rather_than_placed(module):
    verts, faces = uv_sphere()
    placement = module.normalize(verts, faces)
    assert placement["matrix"] is None
    assert placement["normalization_confidence"] == "UNKNOWN"
    assert "left-right axis" in placement["refused"]
    assert placement["signals"][0]["multiply_symmetric"] is True


def test_a_candidate_with_no_front_evidence_is_refused(module):
    """A sheared blob: exactly one bilateral plane, so the LATERAL axis
    resolves cleanly -- and then nothing at all says which way it
    faces. No appendage, no flat cut, no elongation. That is UNKNOWN,
    not a coin flip."""
    verts, faces = uv_sphere(radius=1.0)
    verts = verts.copy()
    verts[:, 2] += 0.4 * verts[:, 1]
    placement = module.normalize(verts, faces)
    symmetry = placement["signals"][0]
    assert symmetry["resolved"] is True
    assert symmetry["lateral_axis"] == "x"
    assert placement["matrix"] is None
    assert placement["normalization_confidence"] == "UNKNOWN"
    assert "front" in placement["refused"]
    assert "guessed" in placement["refusal_note"]


def test_a_refused_candidate_carries_no_transform_to_borrow(module):
    verts, faces = uv_sphere()
    placement = module.normalize(verts, faces)
    assert "rotation" not in placement
    assert "scale" not in placement


def test_prepare_candidate_refuses_an_unplaceable_glb(module, tmp_path):
    from afgen_render_support import simple_glb
    verts, faces = uv_sphere()
    path = simple_glb(tmp_path / "ball.glb", verts, faces)
    with pytest.raises(module.NormalizationRefused):
        module.prepare_candidate(path, key="c", title="C")


# ---------------------------------------------------------------------
# A full figure takes the other datum, and says so
# ---------------------------------------------------------------------


def _synthetic_figure():
    """A crude standing figure: a tall body, a head, a median nose and
    a mirrored pair of arms hanging at the sides.

    The arms matter to the test: on a figure a mirrored pair points
    DOWN, which is the opposite of what it means on a head, so this is
    the case that would break a normalizer that read "ears" into every
    pair it found.
    """
    body = box((-0.25, -0.15, 0.0), (0.25, 0.15, 1.5))
    head = box((-0.14, -0.14, 1.5), (0.14, 0.14, 1.85))
    nose = box((-0.03, -0.28, 1.60), (0.03, -0.15, 1.68))
    left_arm = box((0.25, -0.08, 0.75), (0.40, 0.08, 1.30))
    right_arm = box((-0.40, -0.08, 0.75), (-0.25, 0.08, 1.30))
    return join(body, head, nose, left_arm, right_arm)


def test_a_full_figure_is_scaled_to_the_stated_two_one_metres(module):
    verts, faces = _synthetic_figure()
    placement = module.normalize(verts, faces)
    assert placement["matrix"] is not None
    assert placement["subject_kind"] == "FULL_FIGURE"
    assert "2.1 m figure" in placement["scale_basis"]
    low, high = placement["world_bounds"]
    assert low[2] == pytest.approx(0.0, abs=1e-6)
    assert high[2] - low[2] == pytest.approx(
        module.REFERENCE_FIGURE_HEIGHT_M, abs=1e-6)


def test_a_full_figure_faces_minus_y(module):
    verts, faces = _synthetic_figure()
    placement = module.normalize(verts, faces)
    world = module.apply_transform(verts, placement["matrix"])
    nose = world[verts[:, 1] < -0.16]
    assert len(nose) == 4
    assert nose[:, 1].min() == pytest.approx(world[:, 1].min())


def test_a_figures_arms_do_not_get_read_as_ears(module):
    """On a head a mirrored pair points UP; on a figure it points DOWN.
    The pair signal is suppressed for a figure rather than inverted on
    a guess, and the suppression is recorded."""
    verts, faces = _synthetic_figure()
    placement = module.normalize(verts, faces)
    pair = [signal for signal in placement["signals"]
            if signal["signal"] == "lateral_pair"][0]
    assert pair["suppressed_because_figure_like"] is True
    assert not [vote for vote in placement["votes"]["up"]
                if vote["signal"] == "lateral_pair"]


def test_a_stated_subject_kind_contradicting_the_measurement_is_recorded(
        module, fixture_mesh):
    placement = module.normalize(fixture_mesh["verts"],
                                 fixture_mesh["faces"],
                                 subject_kind="FULL_FIGURE")
    assert placement["subject_kind"] == "FULL_FIGURE"
    assert placement["subject_kind_measured"] == "HEAD_LIKE"
    assert placement["normalization_confidence"] == "ESTIMATED"
    assert any("stated FULL_FIGURE" in reason
               for reason in placement["confidence_reasons"])


# ---------------------------------------------------------------------
# Determinism of the measurement itself
# ---------------------------------------------------------------------


def test_normalization_is_reproducible(module, fixture_mesh):
    """Downstream of the frozen .glb, determinism applies normally. A
    normalization that changes when it is rerun is not measurement."""
    first = module.normalize(fixture_mesh["verts"],
                             fixture_mesh["faces"])
    second = module.normalize(fixture_mesh["verts"],
                              fixture_mesh["faces"])
    assert first["matrix"] == second["matrix"]
    assert first["chirality"] == second["chirality"]


def test_vertex_order_does_not_change_the_frame(module, fixture_mesh):
    """The subsample is stride-based, not random, but a reordered mesh
    is still a different sample -- the ANSWER must not move."""
    verts = np.asarray(fixture_mesh["verts"])
    faces = np.asarray(fixture_mesh["faces"])
    order = np.arange(len(verts))[::-1]
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    placement = module.normalize(verts[order], inverse[faces])
    original = module.normalize(verts, faces)
    assert np.allclose(placement["rotation"], original["rotation"])
    assert (placement["chirality"]["heavier_lateral_side"]
            == original["chirality"]["heavier_lateral_side"])


def test_the_transform_family_is_stated_not_implied(fixture_placement):
    """A reader must be able to see that no continuous pose was fitted
    and that the residual is reported instead."""
    assert "PROPER axis permutations" in fixture_placement[
        "transform_family"]
    symmetry = fixture_placement["signals"][0]
    assert "axis_deviation_deg" in symmetry
    assert math.isfinite(symmetry["axis_deviation_deg"])
