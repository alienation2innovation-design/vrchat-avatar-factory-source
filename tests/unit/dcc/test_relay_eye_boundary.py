"""Painted-eye boundary extraction: synthetic concave eye (must pass) and the real Relay data (skipped if absent)."""
import cv2
import numpy as np
import pytest

from factory.dcc import relay_eye_boundary as E
from factory.qa import eye_boundary as Q

N, HALF, RES = 720, 0.036, 1e-4
SKIN, SCLERA, IRIS, BLACK = (190, 140, 110), (245, 245, 245), (50, 130, 180), (10, 10, 15)


def _upper(x):
    return 5.0 * (1 - (x / 14.0) ** 2) - 1.9 * np.exp(-(x / 3.5) ** 2)


def _lower(x):
    return -4.0 * (1 - (x / 14.0) ** 2)


def synthetic_chart(seed=3):
    g = (np.arange(N) + 0.5) * RES * 1000 - HALF * 1000
    X, Y = np.meshgrid(g, g)                       # rows = +up
    paint = (np.abs(X) <= 14) & (Y <= _upper(X)) & (Y >= _lower(X))
    band = (np.abs(X) <= 15.5) & (Y > _upper(X)) & (Y <= _upper(X) + 3.5)
    img = np.empty((N, N, 3), np.float32)
    img[:] = SKIN
    img[band] = BLACK
    img[paint] = SCLERA
    iris = paint & (np.hypot(X - 1, Y + 0.5) < 4.2)
    img[iris] = IRIS
    img[paint & (np.hypot(X - 1, Y + 0.5) < 1.5)] = BLACK
    img = cv2.GaussianBlur(img, (0, 0), 3.0)       # ~0.5 mm anti-aliasing, like the atlas
    img += np.random.default_rng(seed).normal(0, 1.5, img.shape).astype(np.float32)
    return dict(rgb=img, valid=np.ones((N, N), bool), half=HALF, res=RES, n=N)


@pytest.fixture(scope="module")
def synth():
    chart = synthetic_chart()
    gen = E.extract_generator(chart, None)
    ver = E.verifier_segment(chart)
    vb = E.verifier_boundaries(ver, chart)
    return chart, gen, ver, vb


def _gate_args(synth):
    chart, gen, ver, vb = synth
    (xl, yl), (xh, yh) = gen["apex_low"], gen["apex_high"]
    c = dict(upper=E.sample_curve(gen["upper"], xl, yl, xh, yh, 33), lower=E.sample_curve(gen["lower"], xl, yl, xh, yh, 33))
    d = dict(upper=E.sample_curve(gen["upper"], xl, yl, xh, yh, 129), lower=E.sample_curve(gen["lower"], xl, yl, xh, yh, 129))
    v = dict(mask=ver["mask"], upper=vb["upper"], lower=vb["lower"],
             upper_indeterminate_xrange=E._runs_x(vb["upper"][:, 0], vb["upper_indeterminate"]))
    return dict(curves=c, dense=d, ver=v, gen_tips=(gen["apex_low"], gen["apex_high"]), ver_tips=(vb["tip_low"], vb["tip_high"]),
                half=HALF, res=RES, texel_mm=0.5, bridged_x=E._runs_x(gen["upper"]["x"], gen["upper"]["bridged"]),
                gen_prov=E.GEN_PROV, ver_prov=E.VER_PROV, gen_classmap=gen["seg"]["label"], ver_classmap=ver["cls"])


def test_synthetic_canthi_are_measured_corners(synth):
    _, gen, _, vb = synth
    assert np.hypot(gen["apex_low"][0] + 0.014, gen["apex_low"][1]) < 0.0012
    assert np.hypot(gen["apex_high"][0] - 0.014, gen["apex_high"][1]) < 0.0012
    assert np.hypot(vb["tip_low"][0] + 0.014, vb["tip_low"][1]) < 0.0015


def test_synthetic_curves_follow_concave_lids_not_a_chord(synth):
    _, gen, _, _ = synth
    xs = np.linspace(-12, 12, 49) / 1000
    assert np.abs(gen["upper"]["f"](xs) * 1000 - _upper(xs * 1000)).max() < 0.5
    assert np.abs(gen["lower"]["f"](xs) * 1000 - _lower(xs * 1000)).max() < 0.5
    f = lambda x: float(gen["upper"]["f"](x / 1000) * 1000)    # noqa: E731
    assert f(0.0) < min(f(-3.5), f(3.5)) - 0.3  # the concave dip is real, not chorded away
    assert not gen["upper"]["bridged"].any()                   # a shallow dip is not a hidden lid edge


def test_synthetic_passes_all_gates_with_independent_verifier(synth):
    r = Q.eye_problems(**_gate_args(synth))
    assert r["problems"] == []
    assert r["metrics"]["interior"]["upper"]["interior_length_fraction"] == 0.0
    assert r["metrics"]["boundary"]["lower"]["median_mm"] < Q.THRESHOLDS["boundary_median_mm"]


def test_generator_and_verifier_are_different_segmentations(synth):
    _, gen, ver, _ = synth
    assert E.GEN_PROV["feature_space"] != E.VER_PROV["feature_space"]
    assert Q.check_independent(E.GEN_PROV, E.VER_PROV, gen["seg"]["label"], ver["cls"]) == []
    assert Q.check_independent(E.GEN_PROV, E.GEN_PROV)         # same method refused


def test_synthetic_chord_and_hull_are_rejected(synth):
    a = _gate_args(synth)
    c = a["curves"]
    chord = np.linspace(c["upper"][0], c["upper"][-1], 33)
    r = Q.eye_problems(**{**a, "curves": dict(upper=chord, lower=c["lower"]),
                          "dense": dict(upper=Q.resample(chord, 129), lower=a["dense"]["lower"])})
    assert any("crosses eye-interior" in p for p in r["problems"])
    hull = c["lower"] - np.array([0, 0.0018])
    r = Q.eye_problems(**{**a, "curves": dict(upper=c["upper"], lower=hull),
                          "dense": dict(upper=a["dense"]["upper"], lower=Q.resample(hull, 129))})
    assert any(p.startswith("lower") for p in r["problems"])


def test_synthetic_displaced_canthi_and_crossing_are_rejected(synth):
    a = _gate_args(synth)
    r = Q.eye_problems(**{**a, "gen_tips": ((a["gen_tips"][0][0] + 0.003, 0.0), a["gen_tips"][1])})
    assert any("canthus" in p for p in r["problems"])
    low = a["curves"]["upper"] - np.array([0, 0.0025])
    r = Q.eye_problems(**{**a, "curves": dict(upper=low, lower=a["curves"]["lower"]),
                          "dense": dict(upper=Q.resample(low, 129), lower=a["dense"]["lower"])})
    assert any("crosses eye-interior" in p for p in r["problems"])


def test_fusion_valley_is_bridged_but_gentle_slope_is_not():
    x = np.linspace(-0.014, 0.014, 281)
    slope = 0.004 - 0.25 * x
    assert not E.fusion_runs(x, slope).any()
    valley = slope.copy()
    m = np.abs(x) < 0.004
    valley[m] -= 0.004 * np.cos(np.abs(x[m]) / 0.004 * np.pi / 2)        # 4 mm deep, 8 mm wide pupil V
    f = E.fusion_runs(x, valley)
    assert f[m].any() and f.sum() >= 40
    b, dropped = E.split_valleys(x, f)
    assert b.any() and not dropped.any()
    narrow = slope.copy()
    narrow[140:146] -= 0.002                                              # 0.5 mm slit: painted detail
    b, dropped = E.split_valleys(x, E.fusion_runs(x, narrow))
    assert dropped.any() and not b.any()


def test_sample_curve_has_exact_shared_endpoints(synth):
    _, gen, _, _ = synth
    (xl, yl), (xh, yh) = gen["apex_low"], gen["apex_high"]
    for k in ("upper", "lower"):
        s = E.sample_curve(gen[k], xl, yl, xh, yh, 33)
        assert np.allclose(s[0], [xl, yl]) and np.allclose(s[-1], [xh, yh])


# ----------------------------------------------------------- real Relay data

def _real_paths():
    from tools import relay_eye_boundary as T
    need = [T.SOURCE, T.TARGET, T.PARAMS, T.REGISTRATION, T.OLD_OVERLAY]
    return T, all(p.exists() for p in need)


@pytest.fixture(scope="module")
def real():
    T, ok = _real_paths()
    if not ok:
        pytest.skip("Relay source/budget models or eye parameters are not present")
    world = E.load_world(T.SOURCE, T.SOURCE_SHA, T.TARGET, T.TARGET_SHA, T.PARAMS, T.REGISTRATION, T.OLD_OVERLAY)
    return world, {s: E.analyze_eye(world, s) for s in ("left", "right")}


def test_real_geometry_gates_pass_for_both_eyes(real):
    _, an = real
    for side, a in an.items():
        r = Q.eye_problems(**E.gate_inputs(a))
        assert r["problems"] == [], (side, r["problems"])
        m = r["metrics"]["interior"]
        assert m["upper"]["interior_length_fraction"] == 0.0 and m["lower"]["interior_length_fraction"] == 0.0


def test_real_original_atlas_is_not_a_continuous_chart(real):
    _, an = real
    for a in an.values():
        assert a["uv_report"]["continuous_chart"] is False and a["uv_report"]["uv_islands"] > 1


def test_real_correspondence_is_measured_for_every_sample(real):
    _, an = real
    for a in an.values():
        for name, r in a["samples"].items():
            b = r["bud"]
            assert np.isfinite(b["residual_mm"]).all() and np.isfinite(b["normal_cos"]).all() and np.isfinite(b["layer_gap_mm"]).all()
            assert len(b["tri"]) == len(r["xy"])
    # the left curves have no layer or residual defect (a borderline smooth-normal sample may exist); the right
    # outer upper lid is occluded by a budget layer and is REFUSED
    left = Q.check_correspondence(E.correspondence_arrays(an["left"])["upper"])
    right = Q.check_correspondence(E.correspondence_arrays(an["right"])["upper"])
    assert not any("budget layer" in p or "residual" in p for p in left[0])
    assert right[0] and any("budget layer" in p for p in right[0])


def test_real_old_hull_contour_fails_the_new_gates(real):
    world, an = real
    for side, a in an.items():
        gi = E.gate_inputs(a)
        hull = E.old_hull_curves(world, a["frames"], side)
        r = Q.eye_problems(hull["curves"], hull["dense"], gi["ver"], hull["gen_tips"], gi["ver_tips"], gi["half"], gi["res"],
                           texel_mm=gi["texel_mm"])
        assert len(r["problems"]) >= 5, (side, r["problems"])
        assert any("crosses eye-interior" in p for p in r["problems"])
        assert any("Hausdorff" in p or "boundary error" in p for p in r["problems"])


def test_real_sides_are_independent_measurements(real):
    _, an = real
    L, R = an["left"]["samples"]["upper"], an["right"]["samples"]["upper"]

    def prov(s, r):
        return dict(side=s, source_triangles=[int(t) for t in r["src"]["tri"]])
    assert Q.check_not_borrowed(L["xy"], R["xy"], prov("left", L), prov("right", R)) == []
