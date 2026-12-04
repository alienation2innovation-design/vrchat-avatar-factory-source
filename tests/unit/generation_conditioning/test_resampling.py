"""The canvas policy: aspect-preserving, deterministic, no stretch.

A resampler that quietly changes the aspect ratio produces a plausible
conditioning image of a different character, and nothing downstream
catches it. So the properties are asserted rather than eyeballed.
"""

from __future__ import annotations

import numpy as np
import pytest

from factory.generation import conditioning as C


def test_constant_image_resamples_to_the_same_constant():
    """Weights are normalised per output sample; a flat field stays flat.

    This is the one property that catches an unnormalised kernel, which
    would darken every conditioning image by a factor nobody notices
    until the model is confused about albedo.
    """
    field = np.full((37, 53), 0.42)
    for shape in ((11, 9), (37, 53), (91, 120)):
        out = C.resample(field, *shape)
        assert out.shape == shape
        assert np.allclose(out, 0.42, atol=1e-12)


def test_resample_to_its_own_size_is_the_identity():
    rng = np.random.default_rng(20260829)
    image = rng.random((23, 29, 3))
    out = C.resample(image, 23, 29)
    assert np.allclose(out, image, atol=1e-12)


def test_resample_is_deterministic():
    rng = np.random.default_rng(1)
    image = rng.random((40, 40, 3))
    first = C.resample(image, 17, 21)
    second = C.resample(image, 17, 21)
    assert first.tobytes() == second.tobytes()


def test_downscale_averages_rather_than_point_samples():
    """A 2x reduction of a checkerboard must go grey, not stay striped.

    Point sampling would return the checkerboard's own values; the
    area-widened kernel returns their mean. This is the difference
    between showing the model aliasing and showing it the picture.
    """
    board = np.indices((64, 64)).sum(axis=0) % 2
    out = C.resample(board.astype(float), 32, 32)
    assert out.min() > 0.3 and out.max() < 0.7


def test_resample_refuses_a_zero_axis():
    with pytest.raises(C.ConditioningError):
        C.resample(np.zeros((4, 4)), 0, 4)


def _subject(height=100, width=60, pad=10):
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    alpha = np.zeros((height, width), dtype=bool)
    alpha[pad:height - pad, pad:width - pad] = True
    rgb[alpha] = 200
    return rgb, alpha


def test_place_on_canvas_does_not_stretch():
    """One scale factor for both axes. The subject's aspect ratio in the
    output must equal its aspect ratio in the source."""
    rgb, alpha = _subject()
    _colour, out_alpha, record = C.place_on_canvas(rgb, alpha)
    assert record["stretched"] is False
    source = record["subject_bbox_px"]
    ys, xs = np.nonzero(out_alpha > 127)
    out_w = xs.max() - xs.min() + 1
    out_h = ys.max() - ys.min() + 1
    assert (out_w / out_h) == pytest.approx(source[0] / source[1], rel=0.02)


def test_place_on_canvas_honours_the_margin():
    rgb, alpha = _subject()
    _colour, out_alpha, _record = C.place_on_canvas(
        rgb, alpha, canvas=512, margin=0.1)
    ys, xs = np.nonzero(out_alpha > 127)
    longest = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    # The subject fills the usable box on its longer axis, within a
    # pixel of rounding.
    assert longest == pytest.approx(512 * 0.8, abs=3)
    assert xs.min() >= 0 and ys.min() >= 0


def test_place_on_canvas_centres_the_subject_not_the_crop():
    """A crop with all its empty margin on one side must still land in
    the middle: two views cropped differently must put the head in the
    same place, or a multi-view set is two different cameras."""
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    alpha = np.zeros((100, 100), dtype=bool)
    alpha[5:45, 5:45] = True          # subject hard against one corner
    rgb[alpha] = 180
    _colour, out_alpha, _record = C.place_on_canvas(rgb, alpha, canvas=256)
    ys, xs = np.nonzero(out_alpha > 127)
    assert (xs.min() + xs.max()) / 2 == pytest.approx(127.5, abs=3)
    assert (ys.min() + ys.max()) / 2 == pytest.approx(127.5, abs=3)


def test_matted_colour_is_zeroed_outside_the_alpha():
    """A consumer that ignores alpha must still never see backdrop."""
    rgb = np.full((60, 60, 3), 255, dtype=np.uint8)
    alpha = np.zeros((60, 60), dtype=bool)
    alpha[20:40, 20:40] = True
    colour, out_alpha, _record = C.place_on_canvas(rgb, alpha, canvas=128)
    assert colour[out_alpha == 0].max() == 0


def test_place_on_canvas_refuses_an_empty_subject():
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    with pytest.raises(C.ConditioningError):
        C.place_on_canvas(rgb, np.zeros((10, 10), dtype=bool))


def test_place_on_canvas_refuses_a_nonsense_margin():
    rgb, alpha = _subject()
    for margin in (-0.1, 0.5, 0.9):
        with pytest.raises(C.ConditioningError):
            C.place_on_canvas(rgb, alpha, margin=margin)
