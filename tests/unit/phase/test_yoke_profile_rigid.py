"""The yoke builder's opt-in rigid plate, smooth rim opening and lozenge gems (lord-z collar lane, 2026-11-05).  Synthetic body only: a bumpy shoulder dome with a neck column -- no avatar data."""
import math

import numpy as np

from tools.phase import yoke_profile as YP


def _body(bump_mm=14.0, n_az=96, n_r=60):
    """A dome (shoulders) with a vertical neck column and azimuthal bumps; z up, neck base at z = 1.0."""
    V, F = [], []
    az = np.linspace(0, 2 * math.pi, n_az, endpoint=False)
    rows = []
    for k in range(n_r, 0, -1):                             # the neck column, top first
        rows.append([(0.05 * math.cos(a), 0.05 * math.sin(a), 1.0 + 0.004 * k) for a in az])
    for r in np.linspace(0.05, 0.36, n_r):                  # the dome, neck base outward
        rows.append([(r * math.cos(a), r * math.sin(a), 1.0 - 0.9 * (r - 0.05) ** 1.2 + (bump_mm / 1000.0) * math.sin(5 * a) * math.exp(-((r - 0.16) / 0.06) ** 2)) for a in az])
    for row in rows:
        V.extend(row)
    for i in range(len(rows) - 1):
        for j in range(n_az):
            j2 = (j + 1) % n_az
            a0, a1, b0, b1 = i * n_az + j, i * n_az + j2, (i + 1) * n_az + j, (i + 1) * n_az + j2
            F += [(a0, a1, b1), (a0, b1, b0)]
    return np.array(V, float), np.array(F, np.int64)


PARAMS = {"segments": 48, "neck_slab_mm": [4, 40], "zmax_offset_mm": 0.0, "neck_percentile": 50, "width_front_mm": 90, "width_side_mm": 100, "support_mask_margin_mm": 8.0,
          "gems": {"count": 5, "arc": 1.0, "half_diagonal_mm": 10.0, "rim_mm": 2.0, "bezel_height_mm": 3.0, "gem_height_mm": 5.0}}


def _outer_wave(out):
    V = out["shell"][0]
    Vr = V.reshape(out["report"]["segments"], -1, 3)
    c = np.asarray(out["report"]["neck_centre_refined"], float)
    z = Vr[:, int(np.argmax(np.linalg.norm(Vr[0, :, :2] - c[:2], axis=1))), 2]
    return float(np.abs(np.roll(z, 1) - 2 * z + np.roll(z, -1)).max() * 1000.0)


def test_rigid_fit_is_opt_in_and_makes_the_outer_rim_smoother_than_the_body_following_plate():
    BV, BF = _body()
    base = YP.build_yoke(BV, BF, [0.0, 0.0, 1.0], dict(PARAMS))
    rigid = YP.build_yoke(BV, BF, [0.0, 0.0, 1.0], dict(PARAMS, rigid_fit={"fourier_order": 2, "radial_degree": 2, "dilate_cells": 1, "lift_percentile": 100}, rim_fourier_order=2))
    assert "rigid_fit" not in YP.DEFAULTS and "rim_fourier_order" not in YP.DEFAULTS            # absent = the previous behaviour
    assert base["shell"][1].shape == rigid["shell"][1].shape                                     # same topology and budget
    assert _outer_wave(rigid) < 0.6 * _outer_wave(base), (_outer_wave(rigid), _outer_wave(base))


def test_lozenge_gems_are_longer_across_the_band_and_square_by_default():
    BV, BF = _body(bump_mm=0.0)
    for across, want in ((None, 1.0), (15.0, 1.5)):
        g = dict(PARAMS["gems"])
        if across:
            g["half_diagonal_across_mm"] = across
        V = YP.build_yoke(BV, BF, [0.0, 0.0, 1.0], dict(PARAMS, gems=g))["bezels"][0]
        one = V[:17]                                                                             # the first gem: 4 rings of 4 corners + apex
        d = np.linalg.norm(one[:4] - one[:4].mean(axis=0), axis=1)                               # outer base ring: along, across, along, across
        assert abs(d[1] / d[0] - want) < 0.02 and abs(d[3] / d[2] - want) < 0.02, d


def test_follow_plate_seats_the_gems_on_the_sloped_plate_without_changing_their_count_or_size():
    BV, BF = _body(bump_mm=0.0)
    flat = YP.build_yoke(BV, BF, [0.0, 0.0, 1.0], dict(PARAMS))
    seated = YP.build_yoke(BV, BF, [0.0, 0.0, 1.0], dict(PARAMS, gems=dict(PARAMS["gems"], follow_plate=True)))
    assert flat["bezels"][1].shape == seated["bezels"][1].shape
    a, b = flat["bezels"][0][:4], seated["bezels"][0][:4]                         # the first gem's outer base ring: along, across, along, across
    assert abs(np.linalg.norm(a[1] - a[3]) - np.linalg.norm(b[1] - b[3])) < 1e-9   # same diagonal across the band
    assert abs(a[1][2] - a[3][2]) < 1e-4                                           # default: the across-band diagonal is horizontal
    assert abs(b[1][2] - b[3][2]) > 0.002                                          # seated: it follows the dome's slope
