"""Tests for the Phase 5 refinement rule v3 and the refined clustering (tools.relay_fidelity_successor)."""
import types

import numpy as np

from factory.qa import face_carrier_bake as CB
from tools import relay_fidelity_featureweighted as FWB
from tools import relay_fidelity_successor as T


def test_greedy_cover_is_deterministic_bounded_and_covers_every_point():
    rng = np.random.default_rng(0)
    chain = np.stack([np.linspace(0, 0.2, 400), rng.normal(0, 0.001, 400), rng.normal(0, 0.001, 400)], 1)       # a 200 mm chain: single-link would make ONE cluster of extent 100 mm
    c1, c2 = T.greedy_cover(chain), T.greedy_cover(chain[::-1])
    assert c1 == c2
    d = np.linalg.norm(chain[:, None, :] - np.asarray(c1)[None], axis=2).min(1)
    assert d.max() <= T.COVER_RADIUS_M + 1e-12 and 19 <= len(c1) <= 22          # ~200 mm / 10 mm, never one giant ball


def test_refine_list_keeps_every_ball_small_and_covers_the_flagged_faces_with_margin():
    ev = {"carrier_sha256": "x", "flagged_face_centres": {"faces_over_tau": [[0.0, 0.7, 0.0], [0.005, 0.7, 0.0], [0.1, 0.7, 0.0]], "sliver_off_surface_faces": [[0.1, 0.705, 0.0]]}, "bake_patches": [{"centre": [0.2, 0.6, 0.0]}]}
    geo = {"eyes": {"left": [0.03, 0.78, 0.04], "right": [-0.03, 0.78, 0.04]}, "eye_mid_x": 0.0}
    rl = T.refine_list_v3(ev, geo)
    assert max(b["radius_m"] for b in rl["balls"]) <= T.REFINE_RADIUS_M and len(rl["boxes"]) == 2 and rl["flagged_inputs"] == 5
    for p in ev["flagged_face_centres"]["faces_over_tau"]:
        m = T.refine_mask(np.array([p]), rl)
        assert m[0]
        inside = [np.linalg.norm(np.array(p) - np.array(b["centre"])) for b in rl["balls"] if b["kind"] == "observed_defect"]
        assert min(inside) <= T.COVER_RADIUS_M


def test_canthus_centres_are_outward_of_each_eye():
    geo = {"eyes": {"left": np.array([0.03, 0.78, 0.04]), "right": np.array([-0.03, 0.78, 0.04])}, "eye_mid_x": 0.0}
    c = T.canthus_centres(geo)
    assert c["left"][0] > 0.03 and c["right"][0] < -0.03 and abs(c["left"][0] - 0.03 - T.CANTHUS_OFFSET_M) < 1e-12


def _sphere_surface(n=60):
    u, v = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False))
    P = np.stack([np.sin(u) * np.cos(v), np.cos(u), np.sin(u) * np.sin(v)], -1).reshape(-1, 3) * 0.1 + np.array([0.0, 0.78, 0.0])
    F = []
    for i in range(n - 1):
        for j in range(2 * n):
            a, b, c, d = i * 2 * n + j, i * 2 * n + (j + 1) % (2 * n), (i + 1) * 2 * n + j, (i + 1) * 2 * n + (j + 1) % (2 * n)
            F += [(a, c, b), (b, c, d)]
    F = np.array(F)
    N = (P - np.array([0.0, 0.78, 0.0]))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    return types.SimpleNamespace(P=P, F_oriented=F, N=N, median_edge=0.01)


def test_refined_clustering_reduces_to_the_feature_weighted_builder_without_a_mask_and_leaves_far_vertices_alone():
    S = _sphere_surface()
    geo = {"eye_mid_x": 0.0, "eye_y": 0.78, "d_io": 0.07, "centre_z": -0.03, "eyes": {"left": np.array([0.035, 0.78, 0.04]), "right": np.array([-0.035, 0.78, 0.04])},
           "box_lo": (-0.2, 0.5, -0.2), "box_hi": (0.2, 1.0, 0.2)}
    ref = FWB.decimate_feature_weighted(S, target_vertices=1500, profile="fw-a", seed=11, geom=geo)
    base = ref.info["base_cell_m"]
    same = T.decimate_refined(S, base_cell=base, profile="fw-a", seed=11, geom=geo, mask=None)
    assert same.P.shape == ref.P.shape and np.allclose(np.sort(same.P, axis=0), np.sort(ref.P, axis=0), atol=1e-12)
    mask = np.linalg.norm(S.P - np.array([0.0, 0.88, 0.0]), axis=1) < 0.03                       # the top cap
    fine = T.decimate_refined(S, base_cell=base, profile="fw-a", seed=11, geom=geo, mask=mask)
    assert len(fine.P) > len(ref.P)
    far = lambda M: M[np.linalg.norm(M - np.array([0.0, 0.88, 0.0]), axis=1) > 0.03 + 3 * base]       # noqa: E731
    key = lambda M: {tuple(np.round(r, 9)) for r in M}                                               # noqa: E731
    assert key(far(ref.P)) == key(far(fine.P))                                                        # vertices well away from the refined cap are bit-identical
