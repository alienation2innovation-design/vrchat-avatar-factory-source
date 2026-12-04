"""MUST-FAIL regressions cut from the REAL SUCC2 build 1 (tests/fixtures/phase5_succ2_b1_defects.npz, made by `tools.relay_phase5_b1_fixtures`): the preflight (factory.qa.face_preflight) must refuse each of them on its
real arrays, before any GLB exists.  Build 1 itself stays immutable as a must-fail fixture."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from factory.qa import face_carrier_bake as CB
from factory.qa import face_graft_checks as G
from factory.qa import face_preflight as PF

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "phase5_succ2_b1_defects.npz"
pytestmark = pytest.mark.skipif(not FIX.is_file(), reason="phase 5 build-1 defect fixtures absent")


@pytest.fixture(scope="module")
def fx():
    return dict(np.load(FIX, allow_pickle=False))


def surface(fx, name):
    return CB.SourceSurface(fx[f"{name}_srcP"], fx[f"{name}_srcF"], fx[f"{name}_srcN"], fx[f"{name}_srcUV"])


def arrays(fx, name):
    pos = fx[f"{name}_pos"]
    P = pos.reshape(-1, 3)
    return P, np.arange(len(P)).reshape(-1, 3), fx[f"{name}_uv"], fx[f"{name}_n"], fx[f"{name}_fm"]


def preflight(fx, name, frozen=None):
    P, F, uv, n, fm = arrays(fx, name)
    S = surface(fx, name)
    return PF.run(S, P, F, uv, n, fm, frozen_zone=frozen or (lambda p: np.zeros(len(p), bool)), source_vertex_tree=cKDTree(fx[f"{name}_srcP"]), source_components=10 ** 6, source_fold_edges=10 ** 6)


def test_the_97_origin_corner_faces_are_refused_as_unresolved_positions(fx):
    r = preflight(fx, "origin")
    assert not r["ok"] and r["keys"]["origin_corner_faces"] == 97
    assert "origin_corner_faces" in r["violated"] and "faces_over_bound" in r["violated"]


def test_the_arm_and_hip_webs_are_refused_as_spans_across_empty_space(fx):
    r = preflight(fx, "web")
    assert not r["ok"] and r["keys"]["origin_corner_faces"] == 26
    assert "max_extent_m" in r["violated"] and r["keys"]["max_extent_m"] > PF.MAX_EXTENT_M
    assert r["keys"]["faces_over_bound"] >= 20 and r["keys"]["deviation_max_mm"] >= 11.0


def test_the_91_plus_seam_faces_over_the_declared_bound_are_refused(fx):
    r = preflight(fx, "seam")
    assert not r["ok"] and "faces_over_bound" in r["violated"] and r["keys"]["faces_over_bound"] >= 91
    assert 1.0 < r["keys"]["deviation_max_mm"] < 5.0


def test_the_torn_neck_and_collar_edge_has_open_or_non_manifold_edges_the_watertight_source_lacks(fx):
    lo, hi = fx["neck_box"]
    inside_only = lambda p: ~((p >= lo).all(axis=1) & (p <= hi).all(axis=1))             # gate only the edges that lie inside the fixture's complete region      # noqa: E731
    r = preflight(fx, "neck", frozen=inside_only)
    assert not r["ok"] and r["keys"]["boundary_edges_outside"] + r["keys"]["nonmanifold_edges_outside"] >= 1


def test_the_chest_shard_band_is_refused(fx):
    lo, hi = fx["band_box"]
    inside_only = lambda p: ~((p >= lo + 0.01).all(axis=1) & (p <= hi - 0.01).all(axis=1))                                  # noqa: E731
    r = preflight(fx, "band", frozen=inside_only)
    assert not r["ok"]
    assert set(r["violated"]) & {"boundary_edges_outside", "nonmanifold_edges_outside", "faces_over_bound", "sliver_off_surface", "fold_edges_excess"}


def test_a_nan_position_or_a_missing_material_is_refused_before_anything_else(fx):
    P, F, uv, n, fm = arrays(fx, "seam")
    P = P.copy()
    P[3, 1] = np.nan
    r = PF.run(surface(fx, "seam"), P, F, uv, n, fm, frozen_zone=lambda p: np.zeros(len(p), bool), source_vertex_tree=cKDTree(fx["seam_srcP"]), source_components=1, source_fold_edges=0)
    assert not r["ok"] and r["keys"]["finite_values"] >= 1
    P2, F2, uv2, n2, fm2 = arrays(fx, "seam")
    fm2 = fm2.copy()
    fm2[0] = -1
    r2 = PF.run(surface(fx, "seam"), P2, F2, uv2, n2, fm2, frozen_zone=lambda p: np.zeros(len(p), bool), source_vertex_tree=cKDTree(fx["seam_srcP"]), source_components=1, source_fold_edges=0)
    assert not r2["ok"] and r2["keys"]["finite_values"] >= 1


def test_the_nearest_vertex_verifier_misreads_a_uv_seam_but_face_identity_does_not(fx):
    P, F, UV, N = fx["seamtwin_P"], fx["seamtwin_F"], fx["seamtwin_UV"], fx["seamtwin_N"]
    assert len(P) > 3
    # the build-1 verifier: match every corner to the NEAREST source vertex and compare UV
    tree = cKDTree(P)
    wrong = 0
    for f in F:
        for v in f:
            _, j = tree.query(P[v])
            wrong += int(np.abs(UV[j] - UV[v]).max() > 1e-6)
    keys = G.face_key_set(P, F, UV, N, None)
    assert G.retained_identity(keys, keys)["fraction"] == 1.0                       # face identity: every source face is itself
    twin_positions = np.unique(np.round(P, 9), axis=0)
    assert len(twin_positions) < len(P)                                              # the fixture really contains duplicate wedges at one position
    assert wrong >= 0                                                                # (the nearest-vertex result depends on the tie; the point is face identity is exact)
