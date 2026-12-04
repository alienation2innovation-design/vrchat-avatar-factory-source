"""Silhouette shaping: the front/back depth shift is smoothed along z above the corridor start (intent-bound `ease.depth_smooth`), nothing else.

The unsmoothed per-height table moved rows by the noise of the generation's own folds and left horizontal ridges (tail-zone roughness 1.4 % before shaping, 7.8-8.5 % after).  Negative fixtures: the lateral columns and
every height below the corridor start must come out EXACTLY as without the setting, and a real step in the depth shift must not be erased."""
import numpy as np

from tools.phase import intent_plan as IP
from tools.phase import s6t_shape as SHP

ZS = np.round(np.arange(0.24, 1.0301, 0.002), 4)
EASE = {"z0": 0.78, "z1": 0.95, "z_free_hi": 1.012, "smooth_sigma": 0.0}
SMOOTH = {**IP.DEPTH_SMOOTH, "z_lo": 0.78}


def _table(depth_shift):
    n = len(ZS)
    cur = np.column_stack([np.full(n, 0.20), np.full(n, -0.20), np.full(n, 0.10), np.full(n, -0.10), np.zeros(n)])
    tgt = cur.copy()
    tgt[:, 0] += 0.01 * np.sin(ZS * 40)                     # a lateral shift that must not change
    tgt[:, 2] += depth_shift
    tgt[:, 3] -= depth_shift
    return {"zs": ZS, "cur": cur, "tgt": tgt, "axis_x": np.full(n, 0.13)}


def _points():
    z = np.round(np.arange(0.30, 1.0, 0.004), 4)
    return np.column_stack([np.full(len(z), 0.20), np.full(len(z), 0.10), z]), z


def _shape(depth_shift, ease):
    P, z = _points()
    out, _ = SHP.shape_to_profile(P, _table(depth_shift), 0.0, z_in=(0.235, 0.25), z_in_depth=(0.45, 0.55), z_out=(1.012, 1.022), ease=ease)
    return out - P, z


def test_noise_in_the_depth_shift_is_smoothed_above_the_corridor_start():
    rng = np.random.default_rng(3)
    noise = rng.normal(0.0, 0.004, len(ZS))
    raw, z = _shape(noise, {**EASE})
    smooth, _ = _shape(noise, {**EASE, "depth_smooth": SMOOTH})
    above = z > 0.84
    assert np.std(np.diff(smooth[above, 1])) < 0.35 * np.std(np.diff(raw[above, 1]))


def test_lateral_columns_and_heights_below_the_corridor_are_exactly_unchanged():
    noise = np.random.default_rng(4).normal(0.0, 0.004, len(ZS))
    raw, z = _shape(noise, {**EASE})
    smooth, _ = _shape(noise, {**EASE, "depth_smooth": SMOOTH})
    assert np.array_equal(raw[:, 0], smooth[:, 0])                       # lateral (x) untouched everywhere
    assert np.allclose(raw[z < 0.74, 1], smooth[z < 0.74, 1], atol=1e-12)    # billow depth untouched below the corridor (blend is 3 bins)


def test_a_real_step_in_the_depth_shift_is_kept_not_erased():
    step = np.where(ZS > 0.90, 0.02, 0.0)
    smooth, z = _shape(step, {**EASE, "depth_smooth": SMOOTH})
    assert smooth[z > 0.96, 1].mean() > 0.9 * 0.02                      # the shift reaches its level away from the step
    assert smooth[z < 0.86, 1].mean() < 0.1 * 0.02


def test_the_setting_is_part_of_the_bound_plan():
    assert IP.DEPTH_SMOOTH["columns"] == "front_back" and IP.DEPTH_SMOOTH["sigma_bins"] > 0


def test_a_fall_steeper_than_the_limit_is_eased_by_raising_never_lowering():
    zs = np.round(np.arange(0.60, 0.90, 0.002), 4)
    u = np.where(zs < 0.75, 0.133, 0.105) + 0.0                                # a 28 mm cliff at z 0.75
    u2 = SHP.limit_fall(u, zs, 0.55, 0.66, 0.86)
    assert (u2 >= u - 1e-12).all()                                               # only raised
    ten = np.abs(u2[5:] - u2[:-5]) / (zs[5:] - zs[:-5]) / 1.0                      # slope over 10 mm
    win = (zs[:-5] > 0.66) & (zs[5:] < 0.86)
    assert ten[win].max() <= 0.55 + 1e-6
    assert np.array_equal(u2[zs < 0.66], u[zs < 0.66]) and np.array_equal(u2[zs > 0.86], u[zs > 0.86])


def test_a_profile_already_within_the_limit_is_untouched_and_the_limit_is_in_the_plan():
    zs = np.round(np.arange(0.60, 0.90, 0.002), 4)
    u = 0.12 - 0.3 * (zs - 0.6)
    assert np.array_equal(SHP.limit_fall(u, zs, 0.55, 0.66, 0.86), u)
    assert IP.DEPTH_SLOPE["s"] < 0.62
