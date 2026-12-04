"""Gates for the painted-eye boundary: analytic eye (must pass) and every known failure mode (must fail)."""
import cv2
import numpy as np
import pytest

from factory.qa import eye_boundary as Q

HALF, RES, N = 0.018, 1e-4, 360


def _upper(x):                       # concave dip at the centre: NOT a convex curve
    return 5.0 * (1 - (x / 14.0) ** 2) - 1.2 * np.exp(-(x / 3.5) ** 2)


def _lower(x):
    return -4.0 * (1 - (x / 14.0) ** 2)


def _curve(f, n, shift=(0.0, 0.0)):
    x = np.linspace(-14, 14, 4001)
    y = f(x)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, x) + shift[0], np.interp(t, s, y) + shift[1]], 1) / 1000.0   # metres


def _mask():
    poly = np.vstack([_curve(_upper, 400), _curve(_lower, 400)[::-1]])
    return Q._raster_polygon(poly, HALF, RES, N)


def _ver():
    return dict(mask=_mask(), upper=_curve(_upper, 400), lower=_curve(_lower, 400), upper_indeterminate_xrange=())


def _run(curves=None, dense=None, ver=None, gen_tips=None, ver_tips=None, corr=None, **kw):
    ver = ver or _ver()
    curves = curves or dict(upper=_curve(_upper, 33), lower=_curve(_lower, 33))
    dense = dense or dict(upper=_curve(_upper, 129), lower=_curve(_lower, 129))
    tips = ((-0.014, 0.0), (0.014, 0.0))
    return Q.eye_problems(curves, dense, ver, gen_tips or tips, ver_tips or tips, HALF, RES, corr=corr, **kw)


def _shifted(dy=0.0, dx=0.0, kind="upper"):
    c = dict(upper=_curve(_upper, 33), lower=_curve(_lower, 33))
    d = dict(upper=_curve(_upper, 129), lower=_curve(_lower, 129))
    for k in (c, d):
        k[kind] = k[kind] + np.array([dx, dy]) / 1000.0
    return c, d


GOOD_PROV = (dict(method="lab", feature_space="lab", smoothing="gauss", seed_rule="learned", pupil_rule="valley", apex_rule="thickness"),
             dict(method="kmeans", feature_space="hsv", smoothing="median", seed_rule="kmeans++", seed_source="centroid-named",
                  pupil_rule="enclosed", apex_rule="line-intersection"))


def test_analytic_concave_eye_passes_every_gate():
    r = _run()
    assert r["problems"] == []
    m = r["metrics"]
    assert m["boundary"]["upper"]["max_mm"] < 0.05
    assert m["curvature"]["upper"]["sign_changes"] >= 1           # concavity is preserved, not chorded
    assert m["interior"]["upper"]["interior_length_fraction"] == 0


def test_chord_through_the_eye_fails():
    chord = np.linspace([-0.014, 0.0], [0.014, 0.0], 33)
    r = _run(curves=dict(upper=chord, lower=_curve(_lower, 33)), dense=dict(upper=np.linspace([-0.014, 0.0], [0.014, 0.0], 129), lower=_curve(_lower, 129)))
    text = " ".join(r["problems"])
    assert "crosses eye-interior" in text and "boundary error" in text and "Hausdorff" in text and "sagitta" in text


def test_convex_hull_style_lower_lid_fails():
    c, d = _shifted(dy=-1.6, kind="lower")                         # a rounded hull sits outside the real lower lid
    r = _run(curves=c, dense=d)
    assert any(p.startswith("lower") and "boundary error" in p for p in r["problems"])
    assert any("not painted eye" in p for p in r["problems"])


def test_rounded_or_displaced_canthi_fail():
    r = _run(gen_tips=((-0.0115, 0.0), (0.0115, 0.0)))
    assert sum("canthus" in p for p in r["problems"]) == 2


def test_curve_crossing_interior_pixels_fails():
    c, d = _shifted(dy=-2.0, kind="upper")                         # lid edge dragged down into the iris/sclera
    r = _run(curves=c, dense=d)
    assert any("crosses eye-interior" in p for p in r["problems"])


def test_curve_far_from_boundary_fails():
    c, d = _shifted(dy=1.5, kind="upper")
    r = _run(curves=c, dense=d)
    assert any("max boundary error" in p for p in r["problems"])
    assert any("Hausdorff" in p for p in r["problems"])


def test_circular_validation_oracle_equals_generator_refused():
    gen, ver = GOOD_PROV
    assert Q.check_independent(gen, ver) == []
    same = dict(gen)
    probs = Q.check_independent(gen, same)
    assert len(probs) >= 5 and all("oracle == generator" in p for p in probs)
    cm = np.zeros((10, 10), int)
    assert any("bit-identical" in p for p in Q.check_independent(gen, ver, cm, cm.copy()))
    derived = dict(ver, seed_source="generator-output")
    assert any("seeds derived" in p for p in Q.check_independent(gen, derived))
    r = _run(gen_prov=gen, ver_prov=gen, gen_classmap=cm, ver_classmap=cm)
    assert any("oracle == generator" in p for p in r["problems"])


def test_mirrored_or_borrowed_side_refused():
    L = _curve(_upper, 33)
    R = L * np.array([-1.0, 1.0])
    assert Q.check_not_borrowed(L, R)
    assert Q.check_not_borrowed(L, L.copy())
    assert Q.check_not_borrowed(L, L + np.array([0, 0.003]) + np.random.default_rng(1).normal(0, 4e-4, L.shape)) == []
    assert Q.check_not_borrowed(L, L + 0.003, dict(side="right"), dict(side="right"))
    assert Q.check_not_borrowed(L, L + 0.003, dict(side="left", source_triangles=[1, 2]), dict(side="right", source_triangles=[2]))


def test_bad_correspondence_refused():
    n = 5
    ok = dict(residual_mm=np.full(n, 0.3), normal_cos=np.ones(n), layer_gap_mm=np.zeros(n))
    assert Q.check_correspondence(ok)[0] == []
    bad = {k: v.copy() for k, v in ok.items()}
    bad["residual_mm"][1] = 2.0
    bad["layer_gap_mm"][3] = 2.2
    bad["normal_cos"][4] = 0.1
    probs, m = Q.check_correspondence(bad)
    assert m["bad_samples"] == [1, 3, 4] and len(probs) == 3
    assert "residual" in probs[0] and "layer" in probs[1] and "normal" in probs[2]
    assert any(p.startswith("correspondence") for p in _run(corr=bad)["problems"])


def test_turning_profile_and_hausdorff_primitives():
    t, j = Q.turning_profile(np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]))
    assert np.allclose(t, [90, 90])
    assert Q.hausdorff(np.array([[0, 0], [1, 0.0]]), np.array([[0, 0.5], [1, 0.5]])) == pytest.approx(0.5, abs=1e-3)
    assert Q.sagitta(np.array([[0, 0], [1, 1], [2, 0.0]])) == pytest.approx(1.0)
