"""unity_dump_metrics: stretch in absolute posed mm, folds, and piece selection through position-welded vertices (Unity splits a vertex at every UV seam)."""
import json

import numpy as np

from tools.phase import unity_dump_metrics as U


def _quad_pair():
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    rest = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    return tri, rest


def test_stretch_counts_edges_past_two_and_reports_absolute_excess():
    tri, rest = _quad_pair()
    posed = rest.copy()
    posed[1] = [3, 0, 0]                                  # the edge 0-1 triples: 1 m rest -> 3 m posed; 1-2 and 0-2 stretch too
    r = U.stretch(tri, rest, posed)
    assert r["over_2x"] >= 1 and r["max_ratio"] >= 3 - 1e-9
    assert r["excess_over_2x_mm"] > 0
    assert U.stretch(tri, rest, rest)["over_2x"] == 0 and U.stretch(tri, rest, rest)["excess_over_2x_mm"] == 0


def test_a_flipped_triangle_is_a_fold_and_a_rigid_move_is_not():
    tri, rest = _quad_pair()
    flip = rest.copy()
    flip[[1, 2]] = flip[[2, 1]]
    assert U.folded_triangles(tri, rest, flip) >= 1
    assert U.folded_triangles(tri, rest, rest + [5, 5, 5]) == 0


def test_piece_selection_follows_welded_positions_across_a_uv_seam():
    # two triangles that share an EDGE by position but not by index (a UV seam), plus a far triangle that must not be selected
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],  [1, 0, 0], [1, 1, 0], [0, 1, 0],  [10, 10, 10], [11, 10, 10], [10, 11, 10]], float)
    tri = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    near = U.piece_triangles(tri, rest, [0.2, 0.2, 0])
    assert sorted(near.tolist()) == [0, 1]
    far = U.piece_triangles(tri, rest, [10.1, 10.1, 10])
    assert far.tolist() == [2]


def test_load_reads_a_dump_directory(tmp_path):
    tri, rest = _quad_pair()
    (tmp_path / "geometry.json").write_text(json.dumps({"vertices": 4, "triangles": tri.ravel().tolist(), "host": [0, 1, 2, 3], "piece": [], "body_triangles": []}))
    rest.astype(np.float32).tofile(tmp_path / "rest_V.f32")
    g, n, t, r = U.load(tmp_path)
    assert n == 4 and t.shape == (2, 3) and np.allclose(r, rest)
