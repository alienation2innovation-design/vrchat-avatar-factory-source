"""Tail-rim collapse guard (s6t_run.collapse_guard, intent-bound `post_fit_law.collapse_guard_ratio`): the in-plane slide of a face's vertices is backed off when the face would fall under the area ratio; the move along the surface normal is kept.
Negative fixtures: a move that collapses no face is returned unchanged; the normal component of a collapsing move survives."""
import numpy as np

from tools.phase import intent_plan as IP
from tools.phase import s6t_run as T


def sheet():
    V = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0.01, 0.01, 0]], float)
    return V, np.array([[0, 1, 2], [1, 3, 2]])


def test_a_sliding_move_that_collapses_a_face_is_backed_off_and_the_normal_part_is_kept():
    V, F = sheet()
    X = V.copy()
    X[1] += [-0.0098, 0.0, 0.002]                                   # vertex 1 slides almost onto vertex 0 (in plane) and lifts 2 mm (normal)
    Y, left, backed = T.collapse_guard(V, X, F, 0.25)
    a0 = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    a1 = np.linalg.norm(np.cross(Y[F[:, 1]] - Y[F[:, 0]], Y[F[:, 2]] - Y[F[:, 0]]), axis=1)
    assert left == 0 and backed > 0 and (a1 >= 0.25 * a0 - 1e-12).all()
    assert abs((Y[1] - V[1])[2] - 0.002) < 5e-4                     # the lift (along the normal) is not undone


def test_a_harmless_move_is_unchanged_and_the_ratio_is_in_the_plan():
    V, F = sheet()
    X = V + np.array([0, 0, 0.001])
    Y, left, backed = T.collapse_guard(V, X, F, 0.25)
    assert np.array_equal(Y, X) and backed == 0
    assert IP.POST_FIT_LAW["collapse_guard_ratio"] == 0.25 and IP.POST_FIT_LAW["band_mm"] == [2.0, 3.5]
