"""Pure-numpy cores of the Replay R1 hand stages: the ring is sampled on the
loops by angle, and the source registration recovers a similarity -- a
reflection included, because the Left P-8k hand is a reflected derivative."""
from __future__ import annotations

import numpy as np
import pytest

from blender_scripts.authoring.hand.hand_attach import loop_point_at_angle
from blender_scripts.qa.hand_source_registration import umeyama


def _circle(r, n, z=0.0, phase=0.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False) + phase
    return np.c_[r * np.cos(t), r * np.sin(t), np.full(n, z)]


def test_the_ring_point_lies_on_the_loop_at_the_asked_angle():
    loop = _circle(0.04, 58, phase=0.013)
    u, v = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    for theta in np.linspace(-np.pi, np.pi, 24, endpoint=False):
        p = loop_point_at_angle(loop, np.zeros(3), u, v, theta)
        # linear on the chord, so within ~2e-5 rad of the asked angle, not exact
        err = abs((np.arctan2(p[1], p[0]) - theta + np.pi) % (2 * np.pi) - np.pi)
        assert err < 1e-3
        assert abs(np.linalg.norm(p[:2]) - 0.04) < 1e-4       # on the chord, inside the circle


def test_umeyama_recovers_a_proper_similarity_and_a_reflection():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(300, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rot = q if np.linalg.det(q) > 0 else -q
    for R, allow in ((rot, False), (rot @ np.diag([1, 1, -1]), True)):
        dst = (0.145 * (R @ src.T)).T + np.array([0.3, -0.1, 1.2])
        s, Rf, t = umeyama(src, dst, allow_reflection=allow)
        assert abs(s - 0.145) < 1e-9 and np.allclose(Rf, R, atol=1e-9)
        assert np.sign(np.linalg.det(Rf)) == np.sign(np.linalg.det(R))


def test_a_proper_fit_refuses_to_invent_a_reflection():
    rng = np.random.default_rng(2)
    src = rng.normal(size=(200, 3))
    dst = src @ np.diag([1, 1, -1])                         # a mirror image
    _s, R, _t = umeyama(src, dst, allow_reflection=False)
    assert np.linalg.det(R) > 0


# --- the collar UV gate (Codex 2026-09-26) ------------------------------------
# The reference is EXTERNAL (the original surface's texel density), so a mapping
# cannot validate itself by defining its own median. Measured values below come
# from docs/r14/evidence/replay-r1/uv-gate-false-positive-attempt3.json.

from blender_scripts.authoring.hand.hand_attach import (  # noqa: E402
    polygon_uv_area, reference_uv_density, uv_collapse_verdict)

REFERENCE = 0.0992143580615633                       # original wrist, attempt 3
SLIVER = (8.306741960950603e-10, 8.361112691090966e-09)   # face 27349: tiny, right density


def _ok_faces(n=50, density=REFERENCE, area=1e-5):
    return [(density * area, area)] * n


def test_the_measured_tiny_sliver_passes_at_its_true_density():
    v = uv_collapse_verdict(_ok_faces() + [SLIVER], REFERENCE)
    assert v["problems"] == [] and v["degenerate_uv_faces"] == 0
    assert v["tiny_faces_uv_area_below_1e-9"] == 1          # still counted, never hidden


def test_a_collapsed_face_fails():
    v = uv_collapse_verdict(_ok_faces() + [(0.0, 1e-5)], REFERENCE)
    assert v["degenerate_uv_faces"] == 1 and v["problems"]


def test_an_all_zero_mapping_fails_every_face():
    """The false green Codex found: median 0 rejected nothing."""
    v = uv_collapse_verdict([(0.0, 1e-5)] * 40, REFERENCE)
    assert v["degenerate_uv_faces"] == 40 and v["problems"]


def test_a_uniformly_compressed_mapping_cannot_validate_itself():
    v = uv_collapse_verdict(_ok_faces(density=REFERENCE * 0.005), REFERENCE)
    assert v["degenerate_uv_faces"] == 50 and v["problems"]


@pytest.mark.parametrize("face,key", [
    ((None, 1e-5), "missing_uv_faces"),
    ((float("nan"), 1e-5), "invalid_uv_faces"),
    ((float("inf"), 1e-5), "invalid_uv_faces"),
    ((-1e-7, 1e-5), "invalid_uv_faces"),
    ((1e-6, 0.0), "invalid_surface_faces"),
    ((1e-6, float("nan")), "invalid_surface_faces"),
])
def test_missing_and_invalid_uv_data_fail_explicitly(face, key):
    v = uv_collapse_verdict(_ok_faces() + [face], REFERENCE)
    assert v[key] == 1 and v["problems"]


@pytest.mark.parametrize("ref", [0.0, float("nan"), -1.0, None])
def test_no_valid_reference_refuses(ref):
    assert uv_collapse_verdict(_ok_faces(), ref)["problems"]


def test_no_faces_refuses():
    assert uv_collapse_verdict([], REFERENCE)["problems"]


def test_uv_area_is_nan_for_non_finite_or_malformed_uvs():
    assert polygon_uv_area([[0, 0], [1, 0], [0, 1]]) == 0.5
    assert polygon_uv_area([[0, 0], [float("nan"), 0], [0, 1]]) != polygon_uv_area([[0, 0], [1, 0], [0, 1]])
    assert np.isnan(polygon_uv_area([[0, 0], [1, 0]]))


def test_the_reference_is_the_original_surface_and_ignores_collapsed_triangles():
    uvs = [[[0, 0], [0.1, 0], [0, 0.1]], [[0, 0], [0, 0], [0, 0]]]
    xyz = [[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 0], [1, 0, 0], [0, 1, 0]]]
    assert abs(reference_uv_density(uvs, xyz) - 0.01) < 1e-12
    assert np.isnan(reference_uv_density([uvs[1]], [xyz[1]]))


# --- the texels must come from the face's OWN part of the original wrist ----
# Replay R1 export 194503Z: every band face passed the density gate while
# 20-58% of those distal of the station sampled the vest and trousers, because
# the corners of one face were projected into DIFFERENT UV islands.
from blender_scripts.authoring.hand.hand_attach import (  # noqa: E402
    BACKPROJECT_LIMIT_MM, backprojection_verdict, barycentric, uv_islands)


def test_a_uv_seam_splits_islands_even_where_the_3d_edge_is_shared():
    tris = [[0, 1, 2], [1, 3, 2], [4, 5, 6]]
    same = [[[0, 0], [1, 0], [0, 1]], [[1, 0], [1, 1], [0, 1]], [[5, 5], [6, 5], [5, 6]]]
    ids = uv_islands(tris, same)
    assert ids[0] == ids[1] != ids[2]
    seam = [[[0, 0], [1, 0], [0, 1]], [[3, 0], [3, 1], [2, 1]], [[5, 5], [6, 5], [5, 6]]]
    ids = uv_islands(tris, seam)                    # edge 1-2 carries different UVs
    assert len(set(ids.tolist())) == 3


def test_barycentric_reproduces_the_point():
    P = np.array([[0.0, 0], [1, 0], [0, 1]])
    w = barycentric(P, [0.2, 0.3])
    assert np.allclose(w @ P, [0.2, 0.3]) and abs(w.sum() - 1) < 1e-12


def test_a_face_sampling_its_own_wrist_passes():
    v = backprojection_verdict([0.4, 2.0, 7.5])
    assert v["problems"] == [] and v["faces_sampling_elsewhere"] == 0


@pytest.mark.parametrize("offsets,key", [
    ([1.0, 950.0], "faces_sampling_elsewhere"),       # the measured vest/trouser sample
    ([1.0, None], "uv_outside_original_layout"),      # empty atlas space
    ([1.0, float("nan")], "invalid_offsets"),
    ([1.0, -2.0], "invalid_offsets"),
])
def test_a_face_sampling_elsewhere_or_nowhere_fails(offsets, key):
    v = backprojection_verdict(offsets)
    assert v[key] == 1 and v["problems"]


def test_no_faces_cannot_back_project():
    assert backprojection_verdict([])["problems"]


def test_the_limit_is_strict_above_and_inclusive_at():
    assert not backprojection_verdict([BACKPROJECT_LIMIT_MM])["problems"]
    assert backprojection_verdict([BACKPROJECT_LIMIT_MM + 1e-6])["problems"]


# --- the collar must be wound like the surface it joins ------------------------
# 16e0b1eb: the hand-side half of the fan annulus (106 / 90 faces) was wound
# INWARD -- built by the same call as the body side, on the far side of the ring
# -- and no attach gate looked (diagnosis-16e0b1eb, defect 1).
from blender_scripts.authoring.hand.hand_attach import winding_conflicts  # noqa: E402


def test_two_faces_that_agree_share_an_edge_in_opposite_directions():
    assert winding_conflicts([(0, 1, 2), (2, 1, 3)]) == 0


def test_a_face_wound_against_its_neighbour_is_a_conflict():
    assert winding_conflicts([(0, 1, 2), (1, 2, 3)]) == 1


def test_only_the_named_faces_edges_are_judged():
    polys = [(0, 1, 2), (1, 2, 3), (10, 11, 12), (12, 11, 13)]
    assert winding_conflicts(polys, only={2, 3}) == 0
    assert winding_conflicts(polys, only={0}) == 1


# --- anatomical wrist placement (Gary 2026-09-27: bone-frame placement left
# the P-8k palm ~50 mm down the limb, an elongated pinched wrist) --------------
from blender_scripts.authoring.hand.hand_attach import (  # noqa: E402
    hull_perimeter, morph_weight, section_girths, wrist_station)


def _tube(radius_fn, z0=0.0, z1=0.2, rings=81, seg=48):
    co, edges = [], []
    for i, z in enumerate(np.linspace(z0, z1, rings)):
        r = radius_fn(z)
        for j in range(seg):
            a = 2 * np.pi * j / seg
            co.append([r * np.cos(a), r * np.sin(a), z])
            k = i * seg + j
            edges.append([k, i * seg + (j + 1) % seg])
            if i + 1 < rings:
                edges.append([k, k + seg])
    return np.array(co), np.array(edges)


def test_hull_perimeter_of_a_square():
    assert abs(hull_perimeter([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]) - 4.0) < 1e-12


def test_the_section_girth_of_a_cylinder_is_its_circumference():
    co, e = _tube(lambda z: 0.04)
    g = section_girths(co, e, np.zeros(3), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), [0.05, 0.1])
    assert np.allclose(g, 2 * np.pi * 0.04, rtol=2e-3)


def test_the_wrist_is_the_narrowest_section_proximal_of_the_palm():
    # forearm 45 mm radius, wrist 35 at z=0.06, palm 55 at z=0.14
    rf = lambda z: 0.035 + 0.01 * ((z - 0.06) / 0.06) ** 2 if z < 0.06 else 0.035 + 0.02 * min(1, (z - 0.06) / 0.08)
    co, e = _tube(rf)
    st = np.arange(0.004, 0.196, 0.002)
    g = section_girths(co, e, np.zeros(3), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), st)
    assert abs(wrist_station(st, g) - 0.06) < 0.004


def test_a_part_with_no_section_before_its_widest_has_no_wrist():
    with pytest.raises(ValueError):
        wrist_station([0.0, 0.002, 0.004], [3.0, 2.0, 1.0])


def test_the_band_blend_is_full_at_the_rim_and_gone_after_its_length():
    w = morph_weight(np.array([0.014, 0.024, 0.034, 0.05]), 0.014, 0.020)
    assert w[0] == 1.0 and 0.0 < w[1] < 1.0 and w[2] == 0.0 and w[3] == 0.0


def test_a_ragged_cut_end_is_not_mistaken_for_the_wrist():
    st = np.arange(0.0, 0.2, 0.002)
    g = np.where(st < 0.008, 0.08, 0.26 - 0.04 * np.exp(-((st - 0.07) / 0.02) ** 2) + np.where(st > 0.1, 0.1, 0.0))
    assert abs(wrist_station(st, g) - 0.07) < 0.003


def test_the_measured_p8k_left_profile_finds_its_real_wrist():
    """The P-8k Left rest form as placed (part_profile_mm, dev 2026-09-27):
    a ragged cut end, the donor forearm, the wrist, the palm."""
    prof = [(-14, 82.1), (-8, 87.2), (-2, 196.0), (4, 212.1), (10, 251.5), (16, 256.9), (22, 259.7),
            (28, 253.8), (34, 245.5), (40, 235.7), (46, 226.1), (52, 218.7), (58, 216.7), (64, 220.0),
            (70, 231.0), (76, 245.5), (82, 266.0), (88, 284.8), (94, 297.2), (100, 306.2), (112, 326.0),
            (124, 355.4), (136, 361.4)]
    s = np.array([p[0] for p in prof]) / 1000.0
    g = np.array([p[1] for p in prof]) / 1000.0
    assert abs(wrist_station(s, g) - 0.058) < 0.004


from blender_scripts.authoring.hand.hand_attach import girth_matched_station  # noqa: E402


def test_the_girth_match_is_on_the_palm_side_of_the_wrist():
    prof = [(-14, 82.1), (-2, 196.0), (10, 251.5), (22, 259.7), (34, 245.5), (46, 226.1), (58, 216.7),
            (70, 231.0), (76, 245.5), (82, 266.0), (94, 297.2), (112, 326.0), (136, 361.4)]
    s = np.array([p[0] for p in prof]) / 1000.0
    g = np.array([p[1] for p in prof]) / 1000.0
    m = girth_matched_station(s, g, 0.262)
    assert 0.076 < m < 0.082          # NOT the forearm's 262 at +10..+22
    assert girth_matched_station(s, g, 0.5) is None


from blender_scripts.authoring.hand.hand_attach import smooth_factor  # noqa: E402


def test_the_band_factor_keeps_ellipse_shape_and_drops_vertex_jitter():
    th = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    ellipse = 1.1 + 0.08 * np.cos(2 * th)
    jitter = 0.05 * np.sign(np.sin(11 * th))
    f = smooth_factor(th, ellipse + jitter)
    assert np.max(np.abs(f(th) - ellipse)) < 0.02
