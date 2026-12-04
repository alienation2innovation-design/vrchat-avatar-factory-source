"""The frozen image layer must be lossless and byte-reproducible: it
is the only thing standing between a reference PNG and a PASS/FAIL."""

from __future__ import annotations

import numpy as np
import pytest

from factory.rc1 import contracts as C
from factory.rc1 import pngio


def _pattern(height=37, width=53, channels=3, seed=7):
    """A deterministic non-trivial image. Fixed seed: an AF-RC1 test
    may not depend on run-to-run randomness."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (height, width, channels),
                        dtype=np.uint8)


# ---- round-tripping --------------------------------------------------


@pytest.mark.parametrize("channels", [1, 3])
def test_round_trip_is_exact(rc1_tmp, channels):
    original = _pattern(channels=channels)
    path = pngio.write_png(rc1_tmp / f"rt{channels}.png", original)
    decoded = pngio.read_png(path)
    assert decoded.shape == original.shape
    assert np.array_equal(decoded, original)


def test_write_is_byte_reproducible(rc1_tmp):
    """Identical pixels must produce identical file bytes, so an
    artefact's own hash is usable as evidence."""
    image = _pattern()
    a = pngio.write_png(rc1_tmp / "a.png", image)
    b = pngio.write_png(rc1_tmp / "b.png", image)
    assert C.file_digest(a) == C.file_digest(b)


def test_float_input_is_quantised_deterministically(rc1_tmp):
    values = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    image = np.tile(values, (4, 1))
    path = pngio.write_png(rc1_tmp / "f.png", image)
    decoded = pngio.read_png(path)
    assert decoded[0, 0, 0] == 0
    assert decoded[0, -1, 0] == 255
    assert np.array_equal(decoded[0], decoded[3])


def test_out_of_range_floats_are_clipped_not_wrapped(rc1_tmp):
    image = np.array([[-0.5, 0.5, 1.5]], dtype=np.float64)
    decoded = pngio.read_png(
        pngio.write_png(rc1_tmp / "clip.png", image))
    assert list(decoded[0, :, 0]) == [0, 128, 255]


# ---- reading the real artefacts --------------------------------------


def test_reads_a_blender_workbench_render(repo_root):
    path = (repo_root / "builds" / "_review" / "lb2r2-wip-recovery"
            / "baseline" / "10_front.png")
    if not path.exists():
        pytest.skip("LB-2R2 baseline pack has not been rendered here")
    info = pngio.read_png_info(path)
    assert (info["width"], info["height"]) == (1024, 1024)
    assert not info["interlaced"]
    image = pngio.read_png(path)
    assert image.shape[:2] == (info["height"], info["width"])


def test_reads_the_tracked_primary_reference(beeruz_reference_dir):
    path = (beeruz_reference_dir
            / "ChatGPT Image Aug 25, 2026, 09_58_36 PM.png")
    info = pngio.read_png_info(path)
    # the dimensions recorded in the tracked MANIFEST
    assert (info["width"], info["height"]) == (1448, 1086)
    image = pngio.read_png(path)
    assert image.shape == (1086, 1448, 3)


def test_header_read_agrees_with_the_full_decode(beeruz_reference_dir):
    path = (beeruz_reference_dir
            / "ChatGPT Image Aug 25, 2026, 09_54_44 PM.png")
    info = pngio.read_png_info(path)
    image = pngio.read_png(path)
    assert image.shape == (info["height"], info["width"],
                           info["channels"])


# ---- luma ------------------------------------------------------------


def test_luma_of_a_grey_image_is_that_grey():
    image = np.full((3, 4, 3), 128, dtype=np.uint8)
    assert np.allclose(pngio.to_luma(image), 128.0 / 255.0)


def test_luma_uses_rec709_weights():
    red = np.zeros((1, 1, 3), dtype=np.uint8)
    red[..., 0] = 255
    assert pngio.to_luma(red)[0, 0] == pytest.approx(0.2126)


def test_luma_is_deterministic_across_calls():
    image = _pattern()
    assert np.array_equal(pngio.to_luma(image), pngio.to_luma(image))


def test_luma_drops_alpha_rather_than_compositing():
    """Compositing against an assumed backdrop would invent pixels."""
    rgba = np.zeros((1, 1, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = 0
    assert pngio.to_luma(rgba)[0, 0] == pytest.approx(1.0)


def test_alpha_channel_is_none_without_alpha():
    assert pngio.alpha_channel(_pattern(channels=3)) is None


# ---- refusals rather than silent mis-decodes -------------------------


def test_non_png_is_refused(rc1_tmp):
    path = rc1_tmp / "not.png"
    path.write_bytes(b"GIF89a" + b"\x00" * 32)
    with pytest.raises(pngio.PngError):
        pngio.read_png(path)


def test_truncated_png_is_refused(rc1_tmp):
    good = pngio.write_png(rc1_tmp / "good.png", _pattern())
    data = good.read_bytes()
    bad = rc1_tmp / "bad.png"
    bad.write_bytes(data[:len(data) // 2])
    with pytest.raises(Exception):
        pngio.read_png(bad)


def test_write_rejects_unsupported_channel_counts(rc1_tmp):
    with pytest.raises(pngio.PngError):
        pngio.write_png(rc1_tmp / "rgba.png",
                        np.zeros((2, 2, 4), dtype=np.uint8))


def test_png_errors_are_rc1_errors():
    """So a caller catching RC1Error catches image failures too."""
    assert issubclass(pngio.PngError, C.RC1Error)
