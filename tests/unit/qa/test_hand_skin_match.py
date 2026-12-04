"""Pure-numpy core of `hand/hand_skin_match.py` (Gary 2026-09-27: the hand's
skin does not match the arm's): the Lab round trip is exact, the transfer puts
the hand on the arm's mean AND spread, the skin mask leaves the claws alone,
and the normal gain scales tilt without copying anything."""
import numpy as np
import pytest

from blender_scripts.authoring.hand.hand_skin_match import (
    apply_transfer, lab_stats, lab_to_srgb, normal_tilt_deg, scale_normal_tilt, skin_weight,
    srgb_to_lab, transfer_params)


def test_lab_round_trip_is_exact():
    rgb = np.random.default_rng(1).random((500, 3))
    assert np.abs(lab_to_srgb(srgb_to_lab(rgb)) - rgb).max() < 1e-6


def test_transfer_lands_on_the_reference_mean_and_spread():
    rng = np.random.default_rng(2)
    hand = srgb_to_lab(np.clip(rng.normal([0.47, 0.25, 0.47], 0.02, (4000, 3)), 0, 1))   # pink, flat
    arm = srgb_to_lab(np.clip(rng.normal([0.34, 0.24, 0.37], 0.05, (4000, 3)), 0, 1))    # violet, mottled
    after = apply_transfer(hand, transfer_params(hand, arm))
    a, r = lab_stats(after), lab_stats(arm)
    for k in ("L_mean", "a_mean", "b_mean", "L_std", "a_std", "b_std"):
        assert a[k] == pytest.approx(r[k], abs=1e-6)


def test_transfer_keeps_each_texels_place_in_the_pattern():
    rng = np.random.default_rng(3)
    hand = srgb_to_lab(rng.random((1000, 3)) * 0.3 + 0.35)
    arm = srgb_to_lab(rng.random((1000, 3)) * 0.2 + 0.3)
    after = apply_transfer(hand, transfer_params(hand, arm))
    # monotone per channel: a crease darker than its neighbour stays darker
    for c in range(3):
        assert np.all(np.diff(after[np.argsort(hand[:, c]), c]) >= -1e-9)


def test_the_skin_mask_leaves_claws_and_keeps_skin():
    skin = np.array([[0.42, 0.26, 0.45], [0.36, 0.24, 0.38]])       # violet / pink skin
    claw = np.array([[0.45, 0.42, 0.40], [0.30, 0.29, 0.28]])       # grey-brown claw
    assert (skin_weight(skin) == 1.0).all()
    assert (skin_weight(claw) == 0.0).all()


def test_normal_gain_scales_tilt_and_leaves_flat_normals_flat():
    rng = np.random.default_rng(4)
    xy = rng.normal(0, 0.03, (2000, 2))
    n = np.concatenate([xy, np.sqrt(1 - (xy ** 2).sum(1))[:, None]], 1)
    rgb = (n + 1) / 2
    t0 = np.percentile(normal_tilt_deg(rgb), 90)
    t1 = np.percentile(normal_tilt_deg(scale_normal_tilt(rgb, 2.0, np.ones(len(rgb)))), 90)
    assert t1 == pytest.approx(2 * t0, rel=0.02)
    flat = np.tile([0.5, 0.5, 1.0], (10, 1))
    assert np.allclose(scale_normal_tilt(flat, 2.0, np.ones(10)), flat)
    assert np.allclose(scale_normal_tilt(rgb, 2.0, np.zeros(len(rgb))), rgb / 1.0, atol=1e-6)


def test_colour_mode_moves_the_mean_to_the_arm_and_keeps_the_hands_own_texture_contrast():
    from blender_scripts.authoring.hand.hand_skin_match import match_skin_image
    rng = np.random.default_rng(5)
    px = np.ones((48, 48, 4), dtype=np.float32)
    px[..., :3] = np.clip(rng.normal([0.47, 0.25, 0.47], 0.02, (48, 48, 3)), 0, 1)     # pink, fine texture
    arm = srgb_to_lab(np.clip(rng.normal([0.36, 0.26, 0.40], 0.06, (4000, 3)), 0, 1))  # lilac, mottled
    samples = px[..., :3].reshape(-1, 3).astype(np.float64)
    new, _p, w = match_skin_image(px, samples, arm, mode="colour")
    before = lab_stats(srgb_to_lab(samples))
    after = lab_stats(srgb_to_lab(new[..., :3].reshape(-1, 3).astype(np.float64)))
    ref = lab_stats(arm)
    for k in ("L_mean", "a_mean", "b_mean"):
        assert after[k] == pytest.approx(ref[k], abs=0.5)
    for k in ("L_std", "a_std", "b_std"):                     # the texture is the hand's, not the arm's
        assert after[k] == pytest.approx(before[k], rel=0.05)


def test_an_unknown_mode_is_refused():
    from blender_scripts.authoring.hand.hand_skin_match import match_skin_image
    with pytest.raises(ValueError):
        match_skin_image(np.ones((4, 4, 4), dtype=np.float32), np.ones((4, 3)) * 0.4, srgb_to_lab(np.ones((4, 3)) * 0.4),
                         mode="tint")
