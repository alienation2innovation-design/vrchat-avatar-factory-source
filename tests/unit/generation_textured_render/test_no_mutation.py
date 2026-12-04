"""'Do not retopologise it before I see it', made machine-checkable.

This is the important suite in the lane. A board that quietly welds a
seam or decimates a heavy candidate before rendering is showing Gary a
mesh nobody asked for, and it would look exactly like a board that did
not.
"""

from __future__ import annotations

import numpy as np
import pytest

import afgen_textured_support as support

TR = support.TR


def _grid(offset=0.0):
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                      [1.0, 1.0, 0.0], [0.0, 1.0, offset]],
                     dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return verts, faces


def test_a_reorder_is_not_a_mutation():
    """An importer may order vertices however it likes.

    The fingerprint is order-invariant on purpose, because a reorder
    changes nothing about the surface and flagging it would train a
    reader to ignore the check.
    """
    verts, faces = _grid()
    order = np.array([2, 0, 3, 1])
    remap = np.argsort(order)
    shuffled = verts[order]
    reindexed = remap[faces]

    before = TR.shape_fingerprint(verts, faces)
    after = TR.shape_fingerprint(shuffled, reindexed)
    assert before["sorted_vertex_digest"] == after["sorted_vertex_digest"]
    comparison = TR.compare_shapes(before, after,
                                   before_points=verts,
                                   after_points=shuffled)
    assert comparison["unmutated"] is True


def test_a_decimation_is_caught():
    verts, faces = _grid()
    before = TR.shape_fingerprint(verts, faces)
    after = TR.shape_fingerprint(verts[:3], faces[:1])
    comparison = TR.compare_shapes(before, after,
                                   before_points=verts,
                                   after_points=verts[:3])
    assert comparison["unmutated"] is False
    assert comparison["vertex_count_unchanged"] is False


def test_a_moved_vertex_is_caught_even_with_the_counts_intact():
    """A smooth or a repair keeps the counts and moves the surface."""
    verts, faces = _grid()
    moved = verts.copy()
    moved[3, 2] += 0.002              # two millimetres
    before = TR.shape_fingerprint(verts, faces)
    after = TR.shape_fingerprint(moved, faces)
    comparison = TR.compare_shapes(before, after, before_points=verts,
                                   after_points=moved)
    assert comparison["unmutated"] is False
    assert comparison["displacement"]["symmetric_max_m"] > \
        TR.FLOAT32_PLACEMENT_TOLERANCE_M


def test_the_displacement_is_measured_in_both_directions():
    """A one-directional deviation is blind, and blind reassuringly.

    Wave N4 measured -0.41 mm forward against +33.57 mm reverse on the
    same pair. Here: every AFTER point sits exactly on a BEFORE point,
    so the forward direction sees nothing at all, while the reverse
    direction sees the vertex that was dropped.
    """
    verts, faces = _grid()
    subset = verts[:3]
    displacement = TR.surface_displacement(verts, subset)
    assert displacement["forward_max_m"] == pytest.approx(0.0)
    assert displacement["reverse_max_m"] > 0.5
    assert displacement["symmetric_max_m"] == \
        displacement["reverse_max_m"]


def test_the_tolerance_is_a_precision_allowance_not_a_quality_band():
    """It must sit far below anything a real edit would do."""
    assert TR.FLOAT32_PLACEMENT_TOLERANCE_M == 1e-6
    assert TR.MEASURED_WORST_DISPLACEMENT_M < \
        TR.FLOAT32_PLACEMENT_TOLERANCE_M
    # A decimation, weld or remesh moves vertices by tenths of a
    # millimetre at least -- two orders of magnitude above this.
    assert TR.FLOAT32_PLACEMENT_TOLERANCE_M < 1e-4


def test_a_rigid_placement_is_not_a_mutation():
    """Positions move together; the surface does not change."""
    verts, faces = _grid()
    matrix = TR.translation((0.3, -0.2, 1.6)) @ TR.rotation_x(-90.0)
    moved = TR.place(verts, matrix)
    before = TR.shape_fingerprint(verts, faces)
    after = TR.shape_fingerprint(moved, faces)
    assert before["vertices"] == after["vertices"]
    assert before["surface_area_m2"] == pytest.approx(
        after["surface_area_m2"])


def test_a_scale_is_refused_because_nothing_is_squeezed_to_fit():
    matrix = np.eye(4)
    matrix[0, 0] = 1.5
    with pytest.raises(TR.TexturedRenderRefused, match="squeeze|scale"):
        TR.assert_rigid(matrix)


def test_a_mirror_is_refused_because_it_is_silent():
    matrix = np.eye(4)
    matrix[0, 0] = -1.0
    with pytest.raises(TR.TexturedRenderRefused, match="MIRROR"):
        TR.assert_rigid(matrix)


def test_a_shear_is_refused():
    matrix = np.eye(4)
    matrix[0, 1] = 0.2
    with pytest.raises(TR.TexturedRenderRefused):
        TR.assert_rigid(matrix)


def test_a_projective_bottom_row_is_refused():
    matrix = np.eye(4)
    matrix[3, 0] = 0.5
    with pytest.raises(TR.TexturedRenderRefused):
        TR.assert_rigid(matrix)


def test_datum_placement_moves_without_scaling():
    verts, _faces = _grid()
    placement = TR.datum_placement(verts, rotation=TR.rotation_x(-90.0),
                                   anchor_z=1.45, centre_xy=(0.0, None))
    matrix = np.asarray(placement["matrix"])
    TR.assert_rigid(matrix)
    placed = TR.place(verts, matrix)
    assert placed[:, 2].min() == pytest.approx(1.45)
    assert (placed[:, 0].min() + placed[:, 0].max()) / 2 == \
        pytest.approx(0.0)
    # Extents are preserved exactly: nothing was resized.
    assert np.ptp(placed, axis=0).sum() == pytest.approx(
        np.ptp(TR.place(verts, TR.rotation_x(-90.0)), axis=0).sum())


@pytest.mark.blender
def test_nothing_was_mutated_across_a_real_render(rendered):
    """The claim the brief actually asked for, on real Blender output."""
    evidence = rendered["no_mutation"]
    assert evidence["all_unmutated"] is True
    assert evidence["no_modifiers_anywhere"] is True
    for column in evidence["columns"]:
        comparison = column["comparison"]
        assert comparison["vertex_count_unchanged"] is True
        assert comparison["face_count_unchanged"] is True
        assert comparison["within_float32_tolerance"] is True
        assert column["modifier_count_in_blender"] == 0
        if column["source_sha256"]:
            assert column["source_file_unchanged_by_the_render"] is True


@pytest.mark.blender
def test_the_measured_displacement_stays_at_float32_scale(rendered):
    """It is not merely under the tolerance -- it is round-off."""
    for column in rendered["no_mutation"]["columns"]:
        measured = column["comparison"]["displacement"][
            "symmetric_max_m"]
        assert measured <= TR.MEASURED_WORST_DISPLACEMENT_M * 1.5
