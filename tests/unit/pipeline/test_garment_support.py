"""Regressions for fitting against body regions that do not support the cloth."""
import numpy as np
import pytest

from tools.phase import s6_profile as PR
from tools.phase import s6t_shape as SHP


def rings(zs, radius=0.05, cx=0.0, cy=0.0, count=192):
    angle = (np.arange(count) + 0.5) * 2 * np.pi / count
    return np.concatenate([np.column_stack((cx + radius * np.cos(angle),
                                           cy + radius * np.sin(angle),
                                           np.full(count, z))) for z in zs])


PARAMS = dict(clear_m=0.01, cuff_m=0.004, f_min=0.5, f_max=2.2,
              z_smooth=0, z_smooth_cuff=0, th_dilate=0, th_smooth=0,
              refine_iters=0)


def test_missing_endpoint_body_rows_are_not_invented_for_active_cloth():
    body = rings([0.005, 0.015, 0.025, 0.035])
    garment = rings(np.arange(0.005, 0.100, 0.01), radius=0.04)
    with pytest.raises(ValueError, match="unsupported body"):
        PR.ring_model(garment, body, 0.0, 0.10, PARAMS, 0.0)


def test_internal_interpolation_does_not_fill_endpoint_or_empty_sectors():
    raw = np.array([[np.nan, np.nan], [2.0, np.nan], [np.nan, np.nan],
                    [4.0, np.nan], [np.nan, np.nan]])
    out = PR._fill_nan(raw)
    assert np.isnan(out[0, 0]) and np.isnan(out[-1, 0])
    assert out[2, 0] == 3.0
    assert np.isnan(out[:, 1]).all()


def test_supported_ring_with_internal_gap_fits_and_exposes_sample_support():
    body = rings([0.005, 0.015, 0.035, 0.045])
    garment = rings(np.arange(0.005, 0.050, 0.01), radius=0.04)
    model = PR.ring_model(garment, body, 0.0, 0.05, PARAMS, 0.0)
    out = PR._lookup(model, garment)
    assert np.isfinite(out).all()
    assert np.hypot(out[:, 0], out[:, 1]).min() >= 0.059
    assert "body_support" in model
    support = model["body_support"]
    assert support["measured_rows"].tolist() == [True, True, False, True, True]
    assert support["interpolated_rows"].tolist() == [False, False, True, False, False]
    assert support["supported_cells"].all()


def test_unmeasured_sector_does_not_turn_into_a_one_metre_body_radius():
    body = rings(np.arange(0.005, 0.050, 0.01))
    body = body[body[:, 1] < 0.0]
    garment = rings(np.arange(0.005, 0.050, 0.01), radius=0.04)
    with pytest.raises(ValueError, match="unsupported body"):
        PR.ring_model(garment, body, 0.0, 0.05, PARAMS, 0.0)


def test_lookup_refuses_new_cloth_outside_the_models_body_support():
    body = rings([0.005, 0.015, 0.025, 0.035])
    garment = rings([0.005, 0.015, 0.025], radius=0.04)
    model = PR.ring_model(garment, body, 0.0, 0.10, PARAMS, 0.0)
    with pytest.raises(ValueError, match="unsupported body"):
        PR._lookup(model, np.array([[0.04, 0.0, 0.085]]))


def test_lookup_refuses_clamping_beyond_the_measured_ring_family():
    body = rings(np.arange(0.005, 0.050, 0.01))
    garment = rings(np.arange(0.005, 0.050, 0.01), radius=0.04)
    model = PR.ring_model(garment, body, 0.0, 0.05, PARAMS, 0.0)
    with pytest.raises(ValueError, match="unsupported body"):
        PR._lookup(model, np.array([[0.04, 0.0, 0.08]]))


def test_lookup_never_returns_nonfinite_geometry_from_incomplete_tables():
    body = rings([0.005, 0.015, 0.025, 0.035])
    garment = rings([0.005, 0.015, 0.025], radius=0.04)
    model = PR.ring_model(garment, body, 0.0, 0.10,
                          {**PARAMS, "additive": True}, 0.0)
    # a row the GARMENT does not occupy takes its own nearest rows' radius (garment-side gaps are not body evidence: PR._fill_garment); whatever a lookup returns must be finite or refused, never nonfinite geometry
    try:
        out = PR._lookup(model, np.array([[0.04, 0.0, 0.034]]))
    except ValueError as exc:
        assert "unsupported" in str(exc)
    else:
        assert np.isfinite(out).all()


def test_lookup_at_last_supported_centre_does_not_consume_zero_weight_unknown_row():
    body = rings([0.005, 0.015, 0.025, 0.035])
    garment = rings([0.005, 0.015, 0.025], radius=0.04)
    model = PR.ring_model(garment, body, 0.0, 0.10,
                          {**PARAMS, "additive": True}, 0.0)
    out = PR._lookup(model, np.array([[0.04, 0.0, 0.025]]))
    assert np.isfinite(out).all()
    assert out[0, 0] >= 0.059


def test_apply_does_not_query_inactive_pelvis_or_opposite_leg_families():
    body = rings(np.arange(0.005, 0.050, 0.01))
    garment = rings(np.arange(0.005, 0.050, 0.01), radius=0.04)
    leg = PR.ring_model(garment, body, 0.0, 0.05, PARAMS, 0.0)
    model = {"models": {"L": leg, "R": {}, "P": {}},
             "params": {"z_lo": 0.0, "z_leg_hi": 0.05,
                        "z_pel_lo": 0.04, "z_hi": 0.1}}
    out = PR.apply(np.array([[0.04, 0.0, 0.025]]), model)
    assert np.isfinite(out).all()
    assert out[0, 0] >= 0.059


def test_shaping_excludes_tail_vertices_even_when_they_are_also_torso():
    zs = np.arange(0.82, 0.941, 0.005)
    torso = rings(zs, radius=0.10)
    tail = rings(zs, radius=0.012, cy=0.23)
    body = np.vstack((torso, tail))
    parts = {name: np.zeros(len(body), bool)
             for name in ("torso", "thighs", "lower-legs", "tail")}
    parts["torso"][:] = True
    parts["tail"][len(torso):] = True
    shell = rings(zs, radius=0.125)
    query = np.array([0.85, 0.86, 0.87, 0.88, 0.89, 0.90])
    target = SHP.build_targets(query, shell, body, parts, shell, 0.83, 0.165,
                              ease={"z0": 0.84, "z1": 0.90, "hug_m": 0.0038})
    assert np.all(target["body"][:, 2] <= 0.101)
    assert np.all(target["tgt"][:, 2] <= 0.126)
    assert parts["torso"].all(), "support selection must not mutate anatomical masks"
