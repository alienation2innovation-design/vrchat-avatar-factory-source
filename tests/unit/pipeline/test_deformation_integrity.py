"""Catch local cloth damage even when boundary topology is unchanged."""
import numpy as np
import pytest

from tools.phase import s6t_envelope as EV


def test_neighbouring_points_do_not_take_opposite_discontinuous_field_samples():
    # Two neighbouring cloth points straddle a grid boundary. The old mapping
    # independently uses displacements 60 mm apart on a 1 mm edge.
    p = np.array([[.0095, 0, .8], [.0105, 0, .8], [.0105, .001, .8]])
    delta = np.array([[0, 0, .03], [0, 0, -.03], [0, 0, -.03]])
    smooth = EV.continuous_displacement(p, delta, cell=.01)
    assert np.linalg.norm(smooth[1] - smooth[0]) < .004
    # A common translation must not be attenuated or acquire lateral drift.
    shift = np.tile([.002, -.003, .004], (3, 1))
    translated = EV.continuous_displacement(p, shift, cell=.01)
    np.testing.assert_allclose(translated, shift, atol=1e-12)


def test_a_triangle_can_collapse_without_any_long_edges():
    from tools.phase import deformation_integrity as DI
    before = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]])
    after = before.copy()
    after[2] = [.005, 0, 0]
    with pytest.raises(DI.DeformationError, match="collapsed"):
        DI.require_intact(before, after, [[0, 1, 2]], stage="shape")


def test_stretched_edge_fixture_is_refused_before_output():
    from tools.phase import deformation_integrity as DI
    before = np.array([[0, 0, 0], [.0010698, 0, 0], [0, .002, 0]])
    after = before.copy()
    after[1, 0] = .0628697  # measured a2: 1.07 mm -> 62.87 mm
    with pytest.raises(DI.DeformationError, match="stretch"):
        DI.require_intact(before, after, [[0, 1, 2]], stage="envelope")


def test_rigid_motion_and_uniform_fit_preserve_integrity():
    from tools.phase import deformation_integrity as DI
    before = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]])
    rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    after = before @ rotation.T * 1.3 + [.1, .2, .3]
    report = DI.require_intact(before, after, [[0, 1, 2]], stage="profile")
    assert report["pass"]
    assert report["max_edge_stretch"] == pytest.approx(1.3)


def test_unused_vertices_and_preexisting_degenerate_faces_do_not_hide_new_damage():
    from tools.phase import deformation_integrity as DI
    before = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0], [0, 0, 0]])
    after = before.copy()
    after[3] = [100, 100, 100]
    report = DI.require_intact(before, after, [[0, 1, 2], [0, 0, 1]], stage="shape")
    assert report["pass"] and report["preexisting_degenerate_faces"] == 1
    after[2] = [.005, 0, 0]
    with pytest.raises(DI.DeformationError):
        DI.require_intact(before, after, [[0, 1, 2], [0, 0, 1]], stage="shape")


def test_guard_keeps_stage_failure_evidence_and_never_returns_bad_geometry(tmp_path):
    from tools.phase import s6t_run as T
    from tools.phase import deformation_integrity as DI
    import json
    before = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]])
    after = before.copy()
    after[1, 0] = .2
    with pytest.raises(DI.DeformationError):
        T.check_deformation(before, after, [[0, 1, 2]], "bad-step", tmp_path)
    record = json.loads((tmp_path / "deformation-failure.json").read_text())
    assert record["stage"] == "bad-step" and record["pass"] is False
    assert not list(tmp_path.glob("*.npz"))


def test_discarded_vertices_cannot_pin_the_retained_wall():
    from scipy.spatial import cKDTree
    from types import SimpleNamespace
    p = np.array([[.1, 0, .8], [.1, .01, .8], [.1, 0, .81], [.001, .005, .805]])
    samples = np.array([[0, 0, .8], [0, .01, .8], [0, 0, .81]])
    body = SimpleNamespace(S=samples, N=np.tile([1., 0, 0], (3, 1)), tree=cKDTree(samples))
    out, _ = EV.cap_outer_standoff(p, body, [[.5, .01], [.9, .01]], faces=[[0, 1, 2]])
    assert out[:3, 0].max() < .05
    np.testing.assert_array_equal(out[3], p[3])


def _plane_body():
    from scipy.spatial import cKDTree
    from types import SimpleNamespace
    samples = np.array([[0, 0, .8], [0, .01, .8], [0, 0, .81]])
    return SimpleNamespace(S=samples, N=np.tile([1., 0, 0], (3, 1)), tree=cKDTree(samples))


def test_full_envelope_does_not_share_wall_estimates_across_components():
    p = np.array([[.1, 0, .8], [.1, .01, .8], [.1, 0, .81]])
    alone, _ = EV.cap_outer_standoff(p, _plane_body(), [[.5, .01], [.9, .01]], faces=[[0, 1, 2]])
    both = np.vstack((p, p + [-.099, 0, 0]))
    joined, _ = EV.cap_outer_standoff(both, _plane_body(), [[.5, .01], [.9, .01]], faces=[[0, 1, 2], [3, 4, 5]])
    np.testing.assert_allclose(joined[:3], alone, atol=1e-12)


@pytest.mark.parametrize("faces", [[[-1, 1, 2]], [[0.5, 1, 2]], [[0, 1, 3]]])
def test_invalid_connectivity_cannot_be_silently_reinterpreted(faces):
    from tools.phase import deformation_integrity as DI
    p = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]])
    with pytest.raises(ValueError, match="indices"):
        DI.require_intact(p, p, faces, stage="invalid")


def test_nonfinite_limits_cannot_disable_integrity():
    from tools.phase import deformation_integrity as DI
    p = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]])
    with pytest.raises(ValueError, match="limits"):
        DI.require_intact(p, p * 20, [[0, 1, 2]], stage="invalid", max_stretch=float("nan"))


def test_empty_measurable_surface_is_not_a_pass():
    from tools.phase import deformation_integrity as DI
    p = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]])
    with pytest.raises(DI.DeformationError, match="measurable"):
        DI.require_intact(p, p, [[0, 0, 1]], stage="invalid")


def test_grid_capacity_is_checked_before_allocation(monkeypatch):
    p = np.array([[.1, 0, .8], [.1, .01, .8], [.1, 0, .81]])
    original = np.full
    def bounded(shape, *args, **kwargs):
        assert np.prod(shape) < 8_000_001, "unbounded grid allocated before refusal"
        return original(shape, *args, **kwargs)
    monkeypatch.setattr(np, "full", bounded)
    with pytest.raises(ValueError, match="capacity"):
        EV.cap_outer_standoff(p, _plane_body(), [[.5, .01], [.9, .01]], cell=1e-6, faces=[[0, 1, 2]])


def test_post_fit_stops_at_damaging_intermediate_not_only_final_net_move():
    from tools.phase import s6t_run as T
    from tools.phase import deformation_integrity as DI
    p = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]])
    ledger = T.ClothLedger(p, [[0, 1, 2]])
    bad = p.copy()
    bad[1, 0] = .2
    with pytest.raises(DI.DeformationError, match="first-repair"):
        ledger.step("first-repair", bad)
    np.testing.assert_array_equal(ledger.last, p)
    assert not ledger.steps


def test_post_fit_refusal_is_recorded_before_returning_geometry(tmp_path, monkeypatch):
    from tools.phase import s6t_run as T
    from tools.phase import deformation_integrity as DI
    import json
    report = {"stage": "post-fit-first-repair", "pass": False, "problems": ["newly collapsed face"]}
    def refuse(*args, **kwargs):
        raise DI.DeformationError(report)
    monkeypatch.setattr(T, "run_post", refuse)
    with pytest.raises(DI.DeformationError):
        T.checked_post(None, None, None, None, None, None, None, None, tmp_path)
    assert json.loads((tmp_path / "deformation-failure.json").read_text()) == report
    assert not list(tmp_path.glob("*.npz"))


def test_envelope_does_not_move_the_protected_lower_zone():
    p = np.array([[.1, 0, .499], [.1, .01, .501], [.1, 0, .51]])
    from scipy.spatial import cKDTree
    from types import SimpleNamespace
    samples = p.copy()
    samples[:, 0] = 0
    body = SimpleNamespace(S=samples, N=np.tile([1., 0, 0], (3, 1)), tree=cKDTree(samples))
    # This transition is steep enough to be refused, which is also acceptable:
    # it must not silently spill a displacement into the protected region.
    from tools.phase.deformation_integrity import DeformationError
    try:
        out, _ = EV.cap_outer_standoff(p, body, [[.5, .01], [.9, .01]], faces=[[0, 1, 2]])
    except DeformationError:
        return
    np.testing.assert_array_equal(out[0], p[0])
