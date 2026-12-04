"""Eye semantics + Blink contract gates: synthetic must-pass controls and one fixture per known failure mode."""
import numpy as np
import pytest

from factory.qa import eye_semantics as Q

N, RES, HALF = 200, 1e-4, 0.01
C = Q.CLASS


def _grid():
    g = (np.arange(N) + 0.5) * RES * 1000 - HALF * 1000        # mm
    return np.meshgrid(g, g)                                    # X, Y (rows = +up)


def masks():
    X, Y = _grid()
    aperture = (np.abs(X) <= 8) & (Y >= -3) & (Y < 2)
    m = dict(
        eyebrow=(np.abs(X) <= 9) & (Y >= 7.5) & (Y <= 8.5),
        upper_lid=(np.abs(X) <= 11) & (Y >= 2) & (Y <= 5),            # wings: 3 mm beyond each canthus
        iris=aperture & (np.abs(X) <= 3),
        pupil=aperture & (np.abs(X) <= 1.5) & (Y < 1) & (Y >= -1))
    m["sclera"] = aperture & ~m["iris"]
    m["iris"] = m["iris"] & ~m["pupil"]
    return m


def classes(m):
    out = np.zeros((N, N), np.uint8)
    for k in ("eyebrow", "upper_lid", "sclera", "iris", "pupil"):
        out[m[k]] = C[k]
    return out


def tris():
    jj, ii = np.mgrid[:N, :N]
    return (((jj + 5) // 12) * 100 + (ii + 5) // 12).astype(np.int64)


def contract(m=None, assign=None, split=None, cut=True, cls=None):
    m = m or masks()
    cls = classes(m) if cls is None else cls
    t = tris()
    if assign is None:
        assign, split = Q.plan_lid_set(cls, t)
    return Q.check_blink_contract(cls, t, assign, split or [], np.zeros((10, 3)) if cut else None, RES)


def test_synthetic_planned_blink_contract_passes():
    problems, m = contract()
    assert problems == []
    assert m["lid_transfer_coverage"] == pytest.approx(1.0) and m["eyebrow_in_moving_set"] == 0
    assert m["partial_count"] > 0 and m["unplanned_partial_count"] == 0       # the boundary cuts triangles: they are split
    assert m["boundary_follow_symmetric_difference_fraction"] < 0.01       # only sub-3-texel rasterisation noise


def test_synthetic_semantic_masks_pass_with_identical_verifier():
    m = masks()
    probs, metrics = Q.check_class_agreement(m, m, RES)
    assert probs == []
    probs, _ = Q.check_semantic_separation(m, m, RES)
    assert probs == []
    probs, _ = Q.check_lid_completeness(m["upper_lid"], m["upper_lid"], (-0.008, 0.008), RES, HALF)
    assert probs == []


def test_lid_artwork_left_on_stationary_surface_fails():
    cls = classes(masks())
    t = tris()
    ids = np.unique(t[cls == C["upper_lid"]])
    # a Blink that moves only the thin strip of triangles touching the aperture edge
    jj = np.mgrid[:N, :N][0]
    edge = np.unique(t[(cls == C["upper_lid"]) & (jj < 130)])
    problems, m = Q.check_blink_contract(cls, t, {int(x): "upper_lid" for x in edge}, [], np.zeros((10, 3)), RES)
    assert m["lid_on_stationary"] > 0 and len(edge) < len(ids)
    assert any("stationary face" in p for p in problems)
    assert any("boundary departs" in p for p in problems)


def test_eyebrow_merged_into_lid_fails():
    m = masks()
    bad = dict(m)
    bad["upper_lid"] = m["upper_lid"] | m["eyebrow"] | ((np.abs(_grid()[0]) <= 9) & (_grid()[1] > 5) & (_grid()[1] < 7.5))
    probs, _ = Q.check_semantic_separation(bad, m, RES)
    assert any("eyebrow texels" in p and "inside the upper-lid mask" in p for p in probs)
    # and the Blink would move the eyebrow
    cls = classes(m)
    t = tris()
    brow_tris = np.unique(t[cls == C["eyebrow"]])
    assign, split = Q.plan_lid_set(cls, t)
    assign = {**assign, **{int(x): "upper_lid" for x in brow_tris}}
    problems, mm = Q.check_blink_contract(cls, t, assign, split, np.zeros((10, 3)), RES)
    assert mm["eyebrow_in_moving_set"] > 0 and any("eyebrow texels are in a moving set" in p for p in problems)


def test_eyebrow_touching_the_lid_fails_the_separation_gap():
    m = masks()
    X, Y = _grid()
    near = dict(m, eyebrow=(np.abs(X) <= 9) & (Y >= 5.3) & (Y <= 6.3))
    probs, _ = Q.check_semantic_separation(near, near, RES)
    assert any("from the lid mask" in p for p in probs)


def test_pupil_mistaken_for_lid_fails():
    m = masks()
    bad = dict(m, upper_lid=m["upper_lid"] | m["pupil"])
    probs, _ = Q.check_semantic_separation(bad, m, RES)
    assert any("pupil mistaken for lid" in p for p in probs)
    assert any("overlap" in p for p in probs)


def test_missing_lid_wings_fail():
    m = masks()
    X = _grid()[0]
    no_wings = m["upper_lid"] & (np.abs(X) <= 8)
    probs, metrics = Q.check_lid_completeness(no_wings, m["upper_lid"], (-0.008, 0.008), RES, HALF)
    assert any("canthus extension missing" in p for p in probs)
    assert metrics["low_x_wing"]["recall"] < 0.1 and metrics["high_x_wing"]["recall"] < 0.1


def test_partially_covered_triangle_not_planned_fails():
    cls = classes(masks())
    t = tris()
    assign, split = Q.plan_lid_set(cls, t)
    problems, m = Q.check_blink_contract(cls, t, assign, [], np.zeros((10, 3)), RES)         # forgot the split plan
    assert m["unplanned_partial_count"] == m["partial_count"] > 0
    assert any("only partially covered" in p for p in problems)
    # the naive majority plan fails the same way and loses lid texels
    na, ns = Q.plan_majority(cls, t)
    problems, m = Q.check_blink_contract(cls, t, na, ns, np.zeros((10, 3)), RES)
    assert problems and any("not on the split plan" in p or "boundary departs" in p for p in problems)
    assert m["boundary_follow_symmetric_difference_fraction"] > 0.05


def test_split_plan_without_cut_path_fails():
    problems, _ = contract(cut=False)
    assert any("no cut path" in p for p in problems)


def _ver():
    m = masks()
    return dict(lid=m["upper_lid"], sclera=m["sclera"], iris=m["iris"], pupil=m["pupil"])


def _boundary_curve():
    x = np.linspace(-8, 8, 100)
    return np.stack([x, np.full_like(x, 2.0)], 1) / 1000.0


def test_control_points_on_the_lid_edge_pass_and_inside_iris_fail():
    ok = np.array([[-5.0, 2.0], [0.0, 2.0], [5.0, 2.0]]) / 1000.0
    probs, m = Q.check_control_points(ok, _boundary_curve(), _ver(), "upper", HALF, RES, [(-0.008, 0.0), (0.008, 0.0)])
    assert probs == [] and m["failing"] == []
    # the v2 bug: the bottom of the pupil (iris | pupil edge) taken as the lid edge
    bug = np.array([[0.0, -1.0], [0.5, -1.0], [-2.0, 0.5]]) / 1000.0
    probs, m = Q.check_control_points(bug, _boundary_curve(), _ver(), "upper", HALF, RES, [])
    assert m["failing"] == [0, 1, 2] and any("inside the eyeball" in p for p in probs)
    # a point on the sclera|skin line is not an UPPER control point
    probs, _ = Q.check_control_points(np.array([[-5.0, -3.0]]) / 1000.0, _boundary_curve(), _ver(), "upper", HALF, RES, [])
    assert probs


def test_arch_must_be_a_continuous_arch_not_a_chord_or_through_paint():
    curve = _boundary_curve() + np.array([0.0, 0.0006])            # a hidden edge runs through black, above the paint
    ok = [dict(mode="C2-quintic")]
    probs, _ = Q.check_arch([(-0.002, 0.002)], curve, _ver(), ok, HALF, RES)
    assert probs == []
    probs, _ = Q.check_arch([(-0.002, 0.002)], curve, _ver(), [dict(mode="linear-fallback")], HALF, RES)
    assert any("a chord" in p for p in probs)
    sag = curve.copy()
    sag[:, 1] = np.where(np.abs(sag[:, 0]) < 0.004, -0.002, 0.002)                        # dips into the iris
    probs, _ = Q.check_arch([(-0.004, 0.004)], sag, _ver(), ok, HALF, RES)
    assert any("visibly painted" in p for p in probs)


def test_aggregate_returns_all_gates_for_a_clean_eye():
    m = masks()
    cls = classes(m)
    t = tris()
    a, s = Q.plan_lid_set(cls, t)
    r = Q.eye_semantics_problems(m, m, RES, HALF, (-0.008, 0.008), class_px=cls, tri_px=t, assignment=a, split_plan=s,
                                 cut_path=np.zeros((10, 3)))
    assert r["problems"] == [] and "blink" in r["metrics"]
