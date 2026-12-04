"""The final floor must not reintroduce a nearest-sample discontinuity."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from tools.phase import s6t_envelope as EV


def body_samples(samples, normals):
    samples, normals = np.asarray(samples, float), np.asarray(normals, float)
    return SimpleNamespace(S=samples, N=normals, tree=cKDTree(samples))


@pytest.mark.parametrize("passes", [1, 2])
def test_floor_does_not_tear_a_shared_edge_when_nearest_sample_switches(monkeypatch, passes):
    # Recorded real envelope edge: 0.437 mm -> 0.418 mm after interpolation,
    # then 2.273 mm after the old moving-nearest-sample floor. Reproduce the
    # measured upstream interpolation result; exercise the real final cap.
    a = [-.027744753637070813, .13595244942348603, .9133671028647639]
    b = [-.027639014032195104, .13582619014895114, .9137715315005455]
    p = np.array([a, b, np.array(a) + [0, .0004, 0], np.array(b) - [0, .0004, 0]])
    pre = np.array([[-.025741334100817508, .13486680615366065, .9132610379589697],
                    [-.025668045736811466, .13475768385632522, .9136574971127842]])
    pre = np.vstack([pre, pre[0] + [0, .0004, 0], pre[1] - [0, .0004, 0]])
    body = body_samples(
        [[-.02904686467266717, .13510772537194957, .908330504811711],
         [-.026898547550049647, .1389097864228127, .9184485517794099],
         [-.029113440054718026, .13159772814389198, .9176790060227231]],
        [[-.940665568963575, .32802160842878675, .08689137914790791],
         [-.850408550143401, .4261815790173382, .3085037431690041],
         [-.8566065310395841, .47850006865832845, .1930360983710171]])
    assert body.tree.query(p)[1][:2].tolist() == [0, 1]
    assert body.tree.query(pre)[1][:2].tolist() == [0, 2]
    saved = [v.copy() for v in (p, body.S, body.N)]
    monkeypatch.setattr(EV, "continuous_displacement", lambda points, delta, cell: pre - points)
    result, info = EV.cap_outer_standoff(p, body, [[.5, .075], [.9, .005]],
                                        faces=[[0, 1, 2], [1, 0, 3]], floor_m=.0038, passes=passes)
    assert np.linalg.norm(result[1] - result[0]) < .001
    for before, current in zip(saved, (p, body.S, body.N)):
        np.testing.assert_array_equal(current, before)
    # Receipt must disclose that this is not a true surface-clearance proof.
    assert info["floor_projection"]["guarantee"] == "INPUT_PLANE_DIRECTIONAL_NON_WORSENING"
    assert info["floor_projection"]["surface_clearance"] == "UNVERIFIED"


def test_floor_preserves_analytic_plane_clearance_and_preexisting_penetration(monkeypatch):
    # x=0 is the actual body surface, so x is independent exact signed distance.
    p = np.array([[.005, 0, .8], [.006, .001, .8], [.003, 0, .801], [-.001, .001, .801]])
    body = body_samples([[0, 0, .8], [0, .001, .801]], [[1, 0, 0], [1, 0, 0]])
    monkeypatch.setattr(EV, "continuous_displacement", lambda points, delta, cell: np.tile([-.004, .001, 0], (len(points), 1)))
    result, info = EV.cap_outer_standoff(p, body, [[.5, .01], [.9, .01]],
                                        faces=[[0, 1, 2], [1, 3, 2]], floor_m=.0038)
    np.testing.assert_allclose(result[:, 0], [.0038, .0038, .003, -.001], atol=1e-12)
    np.testing.assert_allclose(result[:, 1], p[:, 1] + .001, atol=1e-12)
    assert info["floor_projection"]["input_plane_residual_max_mm"] < 1e-9
    assert info["floor_projection"]["fresh_sample_residual_max_mm"] < 1e-9
    assert info["floor_projection"]["fresh_sample_residual_over_0p1mm"] == 0


def test_floor_leaves_vertices_below_first_knot_exactly_fixed(monkeypatch):
    p = np.array([[.005, 0, .49], [.005, .001, .5], [.005, 0, .52]])
    body = body_samples([[0, 0, .49], [0, 0, .52]], [[1, 0, 0], [1, 0, 0]])
    monkeypatch.setattr(EV, "continuous_displacement", lambda points, delta, cell: np.tile([-.003, .001, 0], (len(points), 1)))
    result, _ = EV.cap_outer_standoff(p, body, [[.5, .01], [.9, .01]],
                                     faces=[[0, 1, 2]], floor_m=.0038)
    np.testing.assert_array_equal(result[:2], p[:2])
    assert result[2, 0] == np.float64(.0038)


@pytest.mark.parametrize("passes", [1, 2])
def test_fresh_sample_residual_is_reported_even_when_input_plane_is_preserved(monkeypatch, passes):
    p = np.array([[.005, -.001, .8], [.005, -.002, .8], [.005, -.001, .801]])
    # A lateral move crosses the boundary to a sample with a different plane.
    body = body_samples([[0, -.01, .8], [.004, .01, .8]], [[1, 0, 0], [1, 0, 0]])
    assert body.tree.query(p)[1].tolist() == [0, 0, 0]
    monkeypatch.setattr(EV, "continuous_displacement", lambda points, delta, cell: np.tile([0, .02, 0], (len(points), 1)))
    result, info = EV.cap_outer_standoff(p, body, [[.5, .01], [.9, .01]],
                                        faces=[[0, 1, 2]], floor_m=.0038, passes=passes)
    # No movement toward the anchored x=0 plane occurred. Fresh nearest-sample
    # standoff is 1 mm and misses its 3.8 mm target: retain the full 2.8 mm defect.
    np.testing.assert_allclose(result[:, 0], .005, atol=1e-12)
    assert info["floor_projection"]["fresh_sample_residual_max_mm"] == pytest.approx(2.8)
    assert info["floor_projection"]["fresh_sample_residual_over_0p1mm"] == 3
    assert info["floor_projection"]["fresh_sample_residual_over_0p5mm"] == 3
