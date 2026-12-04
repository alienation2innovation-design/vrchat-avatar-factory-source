"""What `hand/hand_skin_match.py` must NOT touch, proved by pixel differences
(Codex 2026-09-27 review of the unrun stage): claw and non-skin texels stay
byte-identical in both images, a zero-weight normal stays byte-identical even
when it is not unit length, a normal image of another resolution gets the
skin mask carried by UV rather than weight 1, and garment or claw samples on
the arm faces cannot enter the arm reference."""
import numpy as np
import pytest

from blender_scripts.authoring.hand.hand_skin_match import (
    arm_reference, lab_stats, mask_to_shape, match_skin_image, scale_normal_tilt, skin_weight, srgb_to_lab)

SKIN = [0.47, 0.25, 0.47]
CLAW = [0.45, 0.43, 0.42]           # grey-brown, saturation ~0.07
BRACER_GOLD = [0.85, 0.65, 0.15]
BRACER_BLACK = [0.05, 0.05, 0.06]


def _hand_image(n=64):
    rng = np.random.default_rng(7)
    px = np.ones((n, n, 4), dtype=np.float32)
    px[..., :3] = np.clip(rng.normal(SKIN, 0.02, (n, n, 3)), 0, 1)
    px[: n // 4, : n // 4, :3] = np.clip(rng.normal(CLAW, 0.004, (n // 4, n // 4, 3)), 0, 1)   # a claw block
    return px


def test_claw_texels_are_byte_identical_after_the_colour_match():
    px = _hand_image()
    ref = srgb_to_lab(np.clip(np.random.default_rng(8).normal([0.34, 0.24, 0.37], 0.05, (3000, 3)), 0, 1))
    new, _p, w = match_skin_image(px, px[..., :3].reshape(-1, 3).astype(np.float64), ref)
    claw = w == 0.0
    assert claw[:16, :16].all()
    assert np.array_equal(new[claw], px[claw])               # bytes, not a count
    assert np.any(new[~claw] != px[~claw])                   # the skin DID move


def test_a_texel_at_the_masks_edge_is_only_partly_moved_and_reported_so():
    # saturation ~0.13, inside the 0.12-0.18 ramp: weight strictly between 0 and 1.
    # The stage must therefore verify the REAL claws by pixel difference, never
    # assume the mask put them at 0.
    w = skin_weight(np.array([[0.46, 0.40, 0.44]]))
    assert 0.0 < w[0] < 1.0


def test_zero_weight_normals_stay_byte_identical_even_when_not_unit_length():
    rng = np.random.default_rng(9)
    n = rng.random((32, 32, 3)).astype(np.float32)           # arbitrary, mostly NOT unit after decoding
    w = np.zeros((32, 32))
    w[16:, :] = 1.0
    out = scale_normal_tilt(n, 2.0, w)
    assert np.array_equal(out[:16], n[:16])
    assert np.any(out[16:] != n[16:])


def test_a_normal_image_of_another_size_gets_the_mask_by_uv_not_weight_one():
    w = np.zeros((64, 64))
    w[32:, :] = 1.0                                          # lower half skin, upper half claw
    m = mask_to_shape(w, (128, 32))
    assert m.shape == (128, 32)
    assert (m[:64] == 0).all() and (m[64:] == 1).all()
    rng = np.random.default_rng(10)
    n = rng.random((128, 32, 3)).astype(np.float32)
    out = scale_normal_tilt(n, 2.5, m)
    assert np.array_equal(out[:64], n[:64])


def test_a_mask_that_is_not_2d_is_refused():
    with pytest.raises(ValueError):
        mask_to_shape(np.ones((4, 4, 3)), (8, 8))


def test_garment_and_claw_samples_cannot_contaminate_the_arm_reference():
    rng = np.random.default_rng(11)
    skin = np.clip(rng.normal([0.34, 0.24, 0.37], 0.03, (3000, 3)), 0, 1)
    tilted = np.tile([0.55, 0.5, 0.99], (3000, 1))
    junk = np.array([BRACER_GOLD, BRACER_BLACK, CLAW] * 400)
    flat_junk = np.tile([0.9, 0.9, 0.3], (1200, 1))          # wildly tilted normals under the garment
    lab_clean, tilt_clean, kept_clean = arm_reference(skin, tilted)
    lab_mix, tilt_mix, kept_mix = arm_reference(np.vstack([skin, junk]), np.vstack([tilted, flat_junk]))
    assert kept_mix == kept_clean
    assert lab_stats(lab_mix) == lab_stats(lab_clean)
    assert tilt_mix == tilt_clean
    assert (skin_weight(junk) < 0.99).all()
