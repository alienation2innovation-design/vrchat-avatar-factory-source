import numpy as np
import trimesh

from factory.avatar import c5_derive as D, neck_region as N, patch_refine as PR


def _sphere_pair():
    src = trimesh.creation.icosphere(subdivisions=5, radius=0.1)
    coarse = trimesh.creation.icosphere(subdivisions=2, radius=0.1)
    return D.SourceSurface(np.asarray(src.vertices), np.asarray(src.faces)), np.asarray(coarse.vertices), np.asarray(coarse.faces)


def test_refine_projects_new_vertices_keeps_old_and_stays_watertight_and_conforming():
    ss, V, F = _sphere_pair()
    mask = V[F][:, :, 2].mean(axis=1) > 0.05                      # a cap
    V2, F2, rep = PR.refine_patch(V, F, mask, ss)
    assert np.array_equal(V2[:len(V)], V)                         # original vertices never move
    e = np.sort(np.vstack([F2[:, [0, 1]], F2[:, [1, 2]], F2[:, [2, 0]]]), axis=1)
    _u, c = np.unique(e, axis=0, return_counts=True)
    assert (c == 2).all()                                         # closed and 2-manifold: no T-junction survives
    assert rep["faces_after"] > rep["faces_before"] and rep["projected"] == rep["new_vertices"]


def test_chordal_deviation_falls_with_projection_and_does_not_without_it():
    ss, V, F = _sphere_pair()
    mask = V[F][:, :, 2].mean(axis=1) > 0.05
    before = PR.patch_chordal_deviation(V, F, mask, ss)["p95_mm"]
    V2, F2, _ = PR.refine_patch(V, F, mask, ss)
    m2 = V2[F2][:, :, 2].mean(axis=1) > 0.05
    after = PR.patch_chordal_deviation(V2, F2, m2, ss)["p95_mm"]
    V3, F3, _ = PR.refine_patch(V, F, mask, None)                 # negative control: splitting without the projection sags exactly as much
    m3 = V3[F3][:, :, 2].mean(axis=1) > 0.05
    flat = PR.patch_chordal_deviation(V3, F3, m3, ss)["p95_mm"]
    assert after < 0.5 * before and flat > 0.9 * before
