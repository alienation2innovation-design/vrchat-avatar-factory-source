"""A registration fitted on a region the process moved misreports every
other region -- the 2026-09-27 head-fit failure, as a regression fixture."""
import numpy as np
import pytest

from factory.limbs import registration as R


def _figure(seed=0):
    rng = np.random.default_rng(seed)
    pts, labels = [], []
    for name, centre in (("head", (0, 0, 1700)), ("torso", (0, 0, 1200)),
                         ("leg", (100, 0, 500)), ("arm", (400, 0, 1100))):
        p = rng.normal(size=(200, 3)) * 40 + np.array(centre, float)
        pts.append(p)
        labels += [name] * 200
    return np.vstack(pts), np.array(labels)


def test_fit_on_an_unmoved_region_recovers_the_offset_and_the_arm_reads_true():
    src, lab = _figure()
    true_offset = np.array([-0.1, -124.3, -950.9])
    cand = src - true_offset
    # the face stages moved the head 7 mm; the arm is 0.7 mm off (noise)
    cand[lab == "head"] += np.array([0.0, 6.7, 0.0])
    cand[lab == "arm"] += np.random.default_rng(1).normal(size=(200, 3)) * 0.4
    rep = R.register(src, cand, lab, "leg")
    assert rep["refused"] is None
    assert np.allclose(rep["offset"], true_offset, atol=0.05)
    arm = next(r for r in rep["regions"] if r["region"] == "arm")
    assert arm["p50"] < 1.0


def test_fit_on_the_moved_region_is_refused_not_reported_as_the_arm():
    src, lab = _figure()
    cand = src - np.array([-0.1, -124.3, -950.9])
    cand[lab == "head"] += np.array([0.0, 6.7, 0.0])
    rep = R.register(src, cand, lab, "head")
    assert rep["refused"] is not None and "head" in rep["refused"]
    # and the reason is visible in the report: the arm now reads the head's move
    arm = next(r for r in rep["regions"] if r["region"] == "arm")
    assert arm["p50"] > 6.0


def test_every_region_is_reported_with_the_fit_flag():
    src, lab = _figure()
    rep = R.register(src, src.copy(), lab, "torso")
    assert sorted(r["region"] for r in rep["regions"]) == ["arm", "head", "leg", "torso"]
    assert [r["fitted_on"] for r in rep["regions"] if r["region"] == "torso"] == [True]


def test_translation_only_never_grows_a_rotation():
    src, lab = _figure()
    th = np.radians(3.0)
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    cand = src @ Rz.T
    rep = R.register(src, cand, lab, "torso")
    # a rotated subject cannot be registered by a translation: the far
    # regions show it, and nothing here hides it
    assert max(r["p50"] for r in rep["regions"]) > 5.0
    assert rep["kind"] == "translation-only"


def test_too_few_fit_points_refuses():
    src, lab = _figure()
    lab = lab.copy()
    lab[lab == "leg"] = "torso"
    lab[:2] = "leg"
    with pytest.raises(R.RegistrationError):
        R.register(src, src, lab, "leg")
