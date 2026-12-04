"""The hit field is low-passed before it is applied: thickness, not folds."""
import numpy as np

from factory.limbs import restore as R


def _line(n=11):
    edges = np.array([[i, i + 1] for i in range(n - 1)])
    return edges


def test_zero_iterations_is_identity():
    h = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    out = R.smooth_hits(h, _line(), np.ones(11, bool), 0)
    assert np.array_equal(out, h)


def test_a_spike_is_spread_and_the_range_is_never_left():
    h = np.zeros(11)
    h[5] = 4.0
    out = R.smooth_hits(h, _line(), np.ones(11, bool), 3)
    assert out[5] < 4.0 and out[4] > 0.0 and out[6] > 0.0
    assert out.min() >= 0.0 and out.max() <= 4.0
    # mass is conserved on an interior spike with self-inclusion? not exactly;
    # what matters: no new extremum anywhere
    assert np.argmax(out) == 5


def test_nan_hits_stay_nan_and_do_not_poison_neighbours():
    h = np.ones(11)
    h[3] = np.nan
    out = R.smooth_hits(h, _line(), np.ones(11, bool), 2)
    assert np.isnan(out[3])
    assert np.all(np.isfinite(np.delete(out, 3)))
    assert np.allclose(np.delete(out, 3), 1.0)


def test_inactive_vertices_are_untouched_and_not_used():
    h = np.zeros(11)
    h[0] = 9.0          # inactive, large: must not leak into the active field
    active = np.ones(11, bool)
    active[0] = False
    out = R.smooth_hits(h, _line(), active, 3)
    assert out[0] == 9.0
    assert np.allclose(out[1:], 0.0)


def test_a_uniform_field_is_a_fixed_point():
    h = np.full(11, 2.5)
    out = R.smooth_hits(h, _line(), np.ones(11, bool), 5)
    assert np.allclose(out, 2.5)
