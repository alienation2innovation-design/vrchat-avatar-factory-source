"""Seam twins: two copies of one cloth point must move together and sit together in the texture (2026-11-26).

Lord Z's trousers carried 75 inseam twins since z4m: each twin had its own fitted corrective delta (the seam opened by up to 16 mm in a knee bend) and the copy
for the far side of the texture wrap sat one tile from its twin where the wrap is six wide (152 faces drew the texture squeezed into a band of nested lines)."""
import numpy as np
from tools.phase import seam_twins as ST


def _strip():
    """a 3-vertex-wide strip around a wrap: columns u = 5.6, 5.8, then the seam copy.  Vertices 0..5 the body of the cloth, 6..7 the twins of 0..1 (same place)."""
    basis = np.array([[0, 0, 0], [0, 1, 0], [-0.2, 0, 0], [-0.2, 1, 0], [-0.4, 0, 0], [-0.4, 1, 0], [0, 0, 0], [0, 1, 0]], float)
    W = np.tile([1.0, 0.0], (8, 1))
    # faces: (4,2,3),(4,3,5) inner; (2,6,7),(2,7,3) reach the seam through the twins
    polys = [(0, 3), (3, 3), (6, 3), (9, 3)]
    loop_vert = np.array([4, 2, 3, 4, 3, 5, 2, 6, 7, 2, 7, 3])
    u = {0: 0.0, 1: 0.0, 2: 5.8, 3: 5.8, 4: 5.6, 5: 5.6, 6: 1.0, 7: 1.0}          # the twins were given u + 1; the wrap is 6
    loop_uv = np.array([[u[v], basis[v][1]] for v in loop_vert])
    return basis, W, polys, loop_vert, loop_uv


def test_twins_are_coincident_equally_weighted_pairs_of_the_piece_only():
    basis, W, *_ = _strip()
    mask = np.ones(8, bool)
    pairs, skipped = ST.twins(basis, W, mask)
    assert pairs == [(0, 6), (1, 7)] and skipped == {"larger_groups": 0, "different_weights": 0}
    W2 = W.copy(); W2[6] = [0.5, 0.5]                                    # a second layer that happens to touch is not the same cloth point
    assert ST.twins(basis, W2, mask) == ([(1, 7)], {"larger_groups": 0, "different_weights": 1})
    mask[7] = False                                                       # outside the piece: not paired
    assert ST.twins(basis, W, mask)[0] == [(0, 6)]
    b3 = np.vstack([basis, basis[0]]); W3 = np.vstack([W, W[0]])
    assert ST.twins(b3, W3, np.ones(9, bool)) == ([(1, 7)], {"larger_groups": 1, "different_weights": 0})


def test_both_twins_take_the_mean_delta_and_nothing_else_moves():
    basis, W, *_ = _strip()
    pairs, _ = ST.twins(basis, W, np.ones(8, bool))
    D = np.zeros((8, 3)); D[0] = [0, 0, 0.010]; D[6] = [0, 0, 0.002]; D[3] = [0.005, 0, 0]
    same = np.zeros((8, 3)); same[1] = same[7] = [0.001, 0, 0]
    new, rep = ST.close_keys(pairs, {"Corr_Knee": D, "Corr_Same": same})
    assert set(new) == {"Corr_Knee"} and rep == {"Corr_Knee": {"pairs": 1, "max_gap_mm": 8.0}}
    X = new["Corr_Knee"]
    assert np.allclose(X[0], [0, 0, 0.006]) and np.allclose(X[6], X[0])
    others = [i for i in range(8) if i not in (0, 6)]
    assert np.array_equal(X[others], D[others])
    assert ST.close_keys([], {"Corr_Knee": D}) == ({}, {})


def test_unwrap_moves_only_twin_corners_by_whole_tiles_and_ends_the_wrap():
    basis, W, polys, loop_vert, loop_uv = _strip()
    pairs, _ = ST.twins(basis, W, np.ones(8, bool))
    uv, rep = ST.unwrap(pairs, loop_vert, loop_uv, polys)
    assert rep["wrapped_faces"] == 2 and rep["faces_still_wrapped"] == 0 and rep["shift_per_axis"] == {"u": 5} and rep["twin_vertices_shifted"] == 2
    moved = np.abs(uv - loop_uv).max(1) > 0
    assert set(loop_vert[moved]) == {6, 7}                                # no corner of a non-twin vertex changed
    d = (uv - loop_uv)[moved]
    assert np.array_equal(d, np.round(d)) and np.allclose(d, [5, 0])     # whole tiles: a repeating texture shows the same texel there
    assert np.allclose(uv[loop_vert == 6][:, 0], 6.0)


def test_unwrap_leaves_a_wrapped_face_without_a_twin_alone_and_says_so():
    basis, W, polys, loop_vert, loop_uv = _strip()
    uv, rep = ST.unwrap([], loop_vert, loop_uv, polys)
    assert np.array_equal(uv, loop_uv) and rep["wrapped_faces_without_a_twin_left_alone"] == 2 and rep["faces_still_wrapped"] == 2


def test_one_shift_for_the_whole_seam_even_when_one_face_votes_otherwise():
    basis, W, polys, loop_vert, loop_uv = _strip()
    pairs, _ = ST.twins(basis, W, np.ones(8, bool))
    uv0 = loop_uv.copy()
    uv0[9, 0] = 4.6; uv0[11, 0] = 4.6                                     # the last face's own corners sit a tile lower (an irregular unwrap near a dart)
    uv, rep = ST.unwrap(pairs, loop_vert, uv0, polys)
    assert rep["shift_per_axis"] == {"u": 5} and rep["vertices_outvoted"] >= 1
    assert len({round(float(x), 6) for x in uv[loop_vert == 7][:, 0]}) == 1          # vertex 7 has ONE coordinate, the seam's
