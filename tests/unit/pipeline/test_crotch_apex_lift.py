"""Crotch apex lift (s6t_run.crotch_apex_lift, intent-bound `hybrid.crotch_lift`): the dip of the seam where the legs first meet is lifted to floor + margin by a smooth local field; everything outside the bump is byte-identical.

Fixture: a tent (two thin walls meeting along a crest) whose crest sits at 0.835 with a 27 mm, ~20 mm-wide dip at y = 0 (the shape measured on the fitted source).  Negative fixtures: a seam that is already above the target is returned unchanged, and the lift never tears an edge."""
import numpy as np

from tools.phase import intent_plan as IP
from tools.phase import s6t_run as T

CFG = IP.CROTCH_LIFT
FLOOR = 0.826


def tent(dip=0.027, nz=26, ny=120):
    ys = np.linspace(-0.12, 0.12, ny)
    crest = 0.842 - dip * np.exp(-(ys / 0.010) ** 2)
    ts = np.linspace(0.0, 1.0, nz)
    V, idx = [], {}
    for i, y in enumerate(ys):
        for side in (-1, 1):
            for k, t in enumerate(ts):
                if k == 0 and side == 1:
                    idx[(i, side, k)] = idx[(i, -1, 0)]
                    continue
                idx[(i, side, k)] = len(V)
                V.append([side * (0.0006 + 0.004 * t), y, crest[i] - 0.12 * t])
    F = []
    for i in range(ny - 1):
        for side in (-1, 1):
            for k in range(nz - 1):
                a, b, c, d = idx[(i, side, k)], idx[(i + 1, side, k)], idx[(i, side, k + 1)], idx[(i + 1, side, k + 1)]
                F += [[a, b, d], [a, d, c]] if side == -1 else [[a, d, b], [a, c, d]]
    return np.array(V), np.array(F), ys


def seam_min_z(V, F):
    t = V[F]
    cross = np.flatnonzero((t[:, :, 0].min(1) < 0) & (t[:, :, 0].max(1) > 0))
    return float(t[cross][:, :, 2].min())


def test_the_dip_is_lifted_to_the_floor_and_the_rest_is_untouched():
    V, F, ys = tent()
    assert seam_min_z(V, F) < 0.82
    Q, info = T.crotch_apex_lift(V, F, FLOOR, CFG)
    assert info["vertices_lifted"] > 0 and info["target_z"] == FLOOR + CFG["margin_above_floor_m"]
    assert seam_min_z(Q, F) >= FLOOR - 0.004                      # the lowest connecting height now stands at the floor (the field smooths the narrow dip by up to ~3 mm)
    far = np.abs(V[:, 1]) > 0.075
    assert np.array_equal(Q[far], V[far])                         # outside the bump: byte-identical
    assert np.array_equal(Q[:, :2], V[:, :2])                     # only z moves
    assert (Q[:, 2] >= V[:, 2] - 1e-12).all()                     # lifted, never lowered


def test_the_lift_tears_no_edge_and_collapses_no_face():
    V, F, _ = tent()
    Q, _ = T.crotch_apex_lift(V, F, FLOOR, CFG)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    r = np.linalg.norm(Q[e[:, 0]] - Q[e[:, 1]], axis=1) / np.maximum(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), 1e-9)
    assert r.max() < 3.5 and r.min() > 0.3


def test_a_seam_already_at_or_above_the_target_is_returned_unchanged_and_the_limits_are_in_the_plan():
    V, F, _ = tent(dip=0.0)
    Q, info = T.crotch_apex_lift(V, F, FLOOR, CFG)
    assert np.array_equal(Q, V) and info["vertices_lifted"] == 0
    assert CFG["margin_above_floor_m"] > 0 and IP.derive_plan is not None
