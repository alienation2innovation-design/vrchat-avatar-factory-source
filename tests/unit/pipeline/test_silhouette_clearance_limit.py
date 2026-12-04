"""Silhouette shaping: a body-aware limit (intent-bound `ease.clearance_limit`) keeps vertices the shift would carry into the body at the clearance floor (or where they were), leaves everything else exactly as shaped."""
import numpy as np

from tools.phase import intent_plan as IP
from tools.phase import s6t_shape as SHP

CFG = {"floor_mm": 3.0, "smooth_iters": 20, "z_lo": 0.60, "z_hi": 1.07}


def _body(r=0.10, z0=0.5, z1=1.2, nz=140, nth=128):
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    zs = np.linspace(z0, z1, nz)
    V = [[r * np.cos(t), r * np.sin(t), z] for z in zs for t in th] + [[0, 0, z0], [0, 0, z1]]
    F = []
    for i in range(nz - 1):
        for j in range(nth):
            a, b, c, d = i * nth + j, i * nth + (j + 1) % nth, (i + 1) * nth + j, (i + 1) * nth + (j + 1) % nth
            F += [[a, b, d], [a, d, c]]
    for j in range(nth):
        F += [[nz * nth, (j + 1) % nth, j], [nz * nth + 1, (nz - 1) * nth + j, (nz - 1) * nth + (j + 1) % nth]]
    return np.array(V), np.array(F)


def _shell(r=0.12, z0=0.55, z1=1.15, nz=60, nth=64):
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    zs = np.linspace(z0, z1, nz)
    V = np.array([[r * np.cos(t), r * np.sin(t), z] for z in zs for t in th])
    F = []
    for i in range(nz - 1):
        for j in range(nth):
            a, b, c, d = i * nth + j, i * nth + (j + 1) % nth, (i + 1) * nth + j, (i + 1) * nth + (j + 1) % nth
            F += [[a, b, d], [a, d, c]]
    return V, np.array(F)


def _clear(P, BV, BF):
    from tools.phase import clearance as CL
    return CL.signed_clearance(P, BV, BF) * 1000.0


def test_a_shift_into_the_body_is_held_at_the_floor_and_the_rest_is_exactly_as_shaped():
    BV, BF = _body()
    V, F = _shell()
    new = V.copy()
    hip = (V[:, 2] > 0.80) & (V[:, 2] < 0.95)
    new[hip, :2] *= 0.70                                   # the shaping shift drives the band to r 0.084: 16 mm inside the body surface (r 0.10)
    new[V[:, 2] > 1.10, :2] *= 0.90                        # above z_hi: outside the limit's scope, left as shaped
    out, n = SHP.limit_to_clearance(V, new, BV, BF, F, CFG)
    assert n > 0
    assert _clear(new[hip], BV, BF).min() < -10.0          # without the limit the band is inside the body
    true = (np.hypot(out[hip][:, 0], out[hip][:, 1]) - 0.10) * 1000.0           # exact distance to the cylinder; the limit decides with the surface-sample estimate source-fit uses (it reads up to ~1.6 mm high on this body)
    assert true.min() > 0.5 and np.median(true) > 2.5
    assert np.array_equal(out[V[:, 2] > 1.10], new[V[:, 2] > 1.10])
    assert np.array_equal(out[V[:, 2] < 0.60], new[V[:, 2] < 0.60])


def test_a_shift_that_stays_clear_is_untouched_and_a_shift_outward_is_never_reduced():
    BV, BF = _body()
    V, F = _shell()
    new = V.copy()
    new[:, :2] *= 1.05                                     # outward everywhere
    out, n = SHP.limit_to_clearance(V, new, BV, BF, F, CFG)
    assert n == 0 and np.array_equal(out, new)
    new = V.copy()
    new[(V[:, 2] > 0.8) & (V[:, 2] < 0.9), :2] *= 0.95     # inward to r 0.114: 14 mm clear, above the floor
    out, n = SHP.limit_to_clearance(V, new, BV, BF, F, CFG)
    assert n == 0 and np.array_equal(out, new)


def test_a_vertex_that_was_already_inside_is_not_pushed_deeper():
    BV, BF = _body()
    V, F = _shell(r=0.09)                                  # the whole shell starts 10 mm inside the body
    new = V.copy()
    new[(V[:, 2] > 0.8) & (V[:, 2] < 0.9), :2] *= 0.9
    out, _ = SHP.limit_to_clearance(V, new, BV, BF, F, CFG)
    assert _clear(out, BV, BF).min() >= _clear(V, BV, BF).min() - 1e-6


def test_the_limit_is_part_of_the_bound_plan_and_matches_the_source_fit_target():
    assert IP.CLEARANCE_LIMIT["floor_mm"] == 3.0 and IP.CLEARANCE_LIMIT["smooth_iters"] > 0
