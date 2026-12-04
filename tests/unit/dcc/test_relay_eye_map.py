"""Relay eye map: classification, painted-eye contour, surface mapping, canthi/paths.

Must-pass: synthetic painted eyes (and a closed spherical eyeball for TRUE_GEOMETRY) and the real
Relay data (skipped when the builds are absent).  Must-refuse: texture-only / ambiguous classes.
"""
from __future__ import annotations

import copy
import functools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from factory.dcc import relay_eye_map as R
from factory.qa import eye_rim

REPO = Path(__file__).resolve().parents[3]
GLB = REPO / "builds/_work/relay-v1/meshy-budget-import-20261003T2150-recovery/generation/meshy/01a10473-d546-76bf-a45b-88199cd192a2/model.glb"
SHA = "700b5dcf91d3ad5ac91f1aa12e19433f084b8be0e8baff51db302e596c668562"
PARAMS = REPO / ".local/relay-face-v6-root-20261004/parameters.json"

# Real old Relay eye-patch outlines in eye-local mm (axis, up); the sawtooth fixtures.
OLD_LEFT_MM = [[-25.34, -0.93], [-15.5, -4.09], [-7.07, -1.49], [-2.89, -9.34], [3.89, -3.57], [10.57, -9.42], [28.72, -0.43], [16.22, 1.88],
               [19.95, 5.56], [12.52, 1.7], [1.2, 8.81], [-8.09, 4.43], [-7.7, 4.56], [-13.79, 2.38], [-12.68, -0.03]]
OLD_RIGHT_MM = [[-15.2, 0.43], [-12.42, -5.0], [7.95, -8.79], [14.17, -3.63], [16.9, 0.46], [13.14, 4.32], [4.0, 4.4], [-9.99, 2.9], [-18.56, 4.9]]


@functools.lru_cache(maxsize=1)
def synth():
    target, image, eyes = R.synthetic_scene()
    out = {s: R.build_eye_mapping(s, target, image, eyes[s], "synthetic", half=0.03, res=0.0001)[0] for s in ("left", "right")}
    return target, image, eyes, out


def test_frame_must_be_right_handed_and_orthonormal():
    R.eye_frame(dict(axis=[1, 0, 0], up=[0, 1, 0], forward=[0, 0, 1]))
    with pytest.raises(R.EyeMapRefused):
        R.eye_frame(dict(axis=[1, 0, 0], up=[0, 1, 0], forward=[0, 0, -1]))  # mirrored
    with pytest.raises(R.EyeMapRefused):
        R.eye_frame(dict(axis=[1, 0, 0], up=[0.5, 1, 0], forward=[0, 0, 1]))


def test_marching_squares_subpixel_circle():
    yy, xx = np.mgrid[0:80, 0:80]
    f = np.clip(12.3 - np.hypot(xx - 40.2, yy - 39.7), -1, 1) * 0.5 + 0.5
    loops = R.iso_contours(f, 0.5)
    assert len(loops) == 1
    p = np.array(loops[0])
    r = np.hypot(p[:, 0] - 40.2, p[:, 1] - 39.7)
    assert abs(r.mean() - 12.3) < 0.05 and r.std() < 0.05


def test_render_chart_uses_per_triangle_uv_not_vertex_interpolation():
    pos = np.array([[-.01, -.01, 0], [.01, -.01, 0], [.01, .01, 0], [-.01, .01, 0]], np.float32)
    idx = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[.1, .1], [.2, .1], [.2, .2], [.7, .7]], np.float32)  # triangle 1 reaches a far atlas island
    img = np.zeros((100, 100, 3), np.uint8)
    img[10:20, 10:20] = (255, 0, 0)
    t = {"positions": pos, "indices": idx, "uv": uv, "normals": np.tile(np.array([0, 0, 1], np.float32), (4, 1))}
    e = dict(center=[0, 0, 0], axis=[1, 0, 0], up=[0, 1, 0], forward=[0, 0, 1])
    ch = R.render_chart(t, img, e, half=0.012, res=0.0005)
    assert (ch["fid"] == 0).any() and (ch["fid"] == 1).any()
    # face 0 interior samples stay inside its own red island, never blended with face 1's UV
    assert np.abs(ch["rgb"][ch["fid"] == 0] - np.array([255, 0, 0])).mean() < 40


def test_map_points_to_surface_is_exact_on_a_tilted_plane():
    n = 6
    xs = np.linspace(-.02, .02, n)
    X, Y = np.meshgrid(xs, xs)
    pos = np.c_[X.ravel(), Y.ravel(), 0.3 * X.ravel() + 0.1 * Y.ravel() + 0.01].astype(np.float32)
    ids = np.arange(n * n).reshape(n, n)
    idx = np.array([r for i in range(n - 1) for j in range(n - 1)
                    for r in ([ids[i, j], ids[i, j + 1], ids[i + 1, j + 1]], [ids[i, j], ids[i + 1, j + 1], ids[i + 1, j]])])
    t = {"positions": pos, "indices": idx, "uv": np.zeros((len(pos), 2), np.float32), "normals": np.tile(np.array([0, 0, 1], np.float32), (len(pos), 1))}
    e = dict(center=[0, 0, 0.01], axis=[1, 0, 0], up=[0, 1, 0], forward=[0, 0, 1])
    pts = np.random.default_rng(3).uniform(-.017, .017, (40, 2))
    m = R.map_points_to_surface(pts, {"half": 0.03}, t, e)
    assert np.allclose(m["xyz"][:, :2], pts, atol=1e-7)
    assert np.allclose(m["xyz"][:, 2], 0.3 * pts[:, 0] + 0.1 * pts[:, 1] + 0.01, atol=1e-7)
    assert np.allclose(m["bary"].sum(1), 1) and (m["bary"] >= -1e-9).all()
    with pytest.raises(R.EyeMapRefused):
        R.map_points_to_surface(np.array([[0.5, 0.5]]), {"half": 0.03}, t, e)


def test_classify_true_geometry_on_a_closed_spherical_eyeball():
    nu, nv, r, c = 24, 12, 0.015, np.array([0, 0, 0.012])
    verts = [c + r * np.array([math.sin(v) * math.cos(u), math.sin(v) * math.sin(u), math.cos(v)])
             for v in np.linspace(0, math.pi, nv + 1) for u in np.linspace(0, 2 * math.pi, nu, endpoint=False)]
    faces = []
    for i in range(nv):
        for j in range(nu):
            a, b = i * nu + j, i * nu + (j + 1) % nu
            faces += [[a, b, a + nu], [b, b + nu, a + nu]]
    nsph = len(faces)
    base = len(verts)
    xs = np.linspace(-.06, .06, 25)
    verts += [[x, y, 0.0] for y in xs for x in xs]
    for i in range(24):
        for j in range(24):
            a = base + i * 25 + j
            faces += [[a, a + 1, a + 26], [a, a + 26, a + 25]]
    P = np.array(verts, np.float32)
    t = {"positions": P, "indices": np.array(faces), "uv": np.zeros((len(P), 2), np.float32),
         "normals": np.tile(np.array([0, 0, 1], np.float32), (len(P), 1))}
    e = dict(center=[0, 0, 0.012], axis=[1, 0, 0], up=[0, 1, 0], forward=[0, 0, 1], target_face_ids=list(range(nsph)))
    cls = R.classify_eye(t, e)
    assert cls["closed"] and cls["boundary_loops"] == 0
    assert cls["sphere_rel_rms"] < R.SPHERE_REL_RMS_TRUE
    assert cls["class"] == "TRUE_GEOMETRY", cls


def test_ambiguous_and_texture_only_classification_refuse_downstream():
    target, image, eyes, out = synth()
    e = copy.deepcopy(eyes["left"])
    assert R.classify_eye(target, e)["class"] == "AMBIGUOUS"  # no painted mask: patch vs texture cannot be told
    ch = R.render_chart(target, image, e, 0.03, 0.0001)
    pm = R.painted_eye_contour(ch, e, e["target_face_ids"])
    assert R.classify_eye(target, dict(e, target_face_ids=[]), ch, pm["aperture"])["class"] == "TEXTURE_ONLY"
    for cls in ("AMBIGUOUS", "TEXTURE_ONLY"):
        eye = copy.deepcopy(out["left"])
        eye["classification"]["class"] = cls
        assert any("refuses downstream" in p for p in eye_rim.check_eye(eye, "left"))


def test_synthetic_painted_eye_contour_matches_truth_and_excludes_lash_and_brow():
    target, image, eyes, out = synth()
    for side in ("left", "right"):
        q = eyes[side]["_truth"]
        m = out[side]
        assert m["classification"]["class"] == "IRREGULAR_PATCH"
        xy = np.array(m["contour"]["xy"])
        c = np.array([q["cx"], q["cy"]]) - np.array(eyes[side]["center"][:2])
        th = q["th"]
        d = xy - c
        u = d[:, 0] * math.cos(th) + d[:, 1] * math.sin(th)
        v = -d[:, 0] * math.sin(th) + d[:, 1] * math.cos(th)
        rho = np.hypot(u / q["a"], v / q["b"])
        assert abs(rho.mean() - 1) < 0.03 and rho.max() < 1.08 and rho.min() > 0.9, (rho.min(), rho.max())
        assert len(m["upper"]["xy"]) == len(m["lower"]["xy"]) == R.PATH_SAMPLES == 33
        assert m["lower"]["xy"][0] == m["upper"]["xy"][0] and m["lower"]["xy"][-1] == m["upper"]["xy"][-1]
        inn, outc = np.array(m["inner_canthus"]["xyz"]), np.array(m["outer_canthus"]["xyz"])
        assert abs(inn[0]) < abs(outc[0])  # inner = toward the midline x=0
        assert np.hypot(*(np.array(m["inner_canthus"]["xy"]) - np.array(m["outer_canthus"]["xy"]))) > 0.8 * 2 * q["a"]
        assert np.mean(m["upper"]["xy"], axis=0)[1] > np.mean(m["lower"]["xy"], axis=0)[1]
        # the lash band and brow sit above the white; the rim never climbs into them
        assert max(y for _, y in m["contour"]["xy"]) < c[1] + 1.15 * q["b"] + 0.5e-3
        assert eye_rim.measure_eye(m)["lash_pixels_inside"] == 0
        P = np.asarray(target["positions"], float)
        for face, bary, xyz in zip(m["upper"]["face"], m["upper"]["bary"], m["upper"]["xyz"]):
            assert np.allclose(np.array(bary) @ P[target["indices"][face]], xyz, atol=1e-6)


def test_synthetic_pair_passes_all_rim_gates_and_is_independent():
    _, _, _, out = synth()
    assert eye_rim.check_mapping({"schema": eye_rim.SCHEMA, "eyes": out}) == []
    assert out["left"]["contour"]["xy"] != out["right"]["contour"]["xy"]


def test_old_patch_outline_is_a_sawtooth_by_the_classifier_metric():
    for mm in (OLD_LEFT_MM, OLD_RIGHT_MM):
        frac, flips = R.turning_reversals(np.array(mm) / 1000)
        assert frac >= R.SAWTOOTH_REVERSAL_FRACTION and flips >= 4


# --------------------------------------------------------------- real data

real_data = pytest.mark.skipif(not (GLB.exists() and PARAMS.exists()), reason="Relay build artifacts absent")


@functools.lru_cache(maxsize=1)
def real():
    params = json.loads(PARAMS.read_text(encoding="utf-8"))
    mapping, target, image, charts = R.build_mapping(GLB, SHA, params)
    return mapping, target


@real_data
def test_real_relay_eyes_classify_irregular_patch_with_evidence():
    mapping, _ = real()
    for side, faces in (("left", 23), ("right", 43)):
        c = mapping["eyes"][side]["classification"]
        assert c["class"] == "IRREGULAR_PATCH", c
        assert c["face_count"] == faces and c["closed"] is False
        assert c["sphere_rel_rms"] > 0.15 and c["outline_turn_reversal_fraction"] >= R.SAWTOOTH_REVERSAL_FRACTION
        assert c["painted_pixels_outside_patch_fraction"] >= R.PAINT_OUTSIDE_PATCH_FRACTION


@real_data
def test_real_relay_mapping_paths_canthi_and_gates():
    mapping, target = real()
    assert eye_rim.check_mapping(mapping) == []
    for side in ("left", "right"):
        e = mapping["eyes"][side]
        assert len(e["upper"]["xy"]) == 33 and len(e["lower"]["xy"]) == 33 and len(e["contour"]["xy"]) == R.CONTOUR_SAMPLES
        assert abs(e["inner_canthus"]["xyz"][0]) < abs(e["outer_canthus"]["xyz"][0])
        assert math.copysign(1, e["inner_canthus"]["xyz"][0]) == math.copysign(1, e["frame"]["center"][0])
        assert e["provenance"]["image_sha256"] == target["base_color_sha256"]
    assert mapping["eyes"]["left"]["contour"]["face"] != mapping["eyes"]["right"]["contour"]["face"]
