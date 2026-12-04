"""piece_drape_fit.solve_keys: keys fitted across poses reproduce consistent targets exactly, and a pose the symmetric key alone would get wrong (one leg raised) is fitted instead of halved."""
import numpy as np

from tools.phase import piece_drape_fit as PF

KEYS = ["L", "R"]


def test_consistent_targets_are_reproduced_exactly_per_vertex():
    rng = np.random.default_rng(2)
    kl, kr = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    w = {"left": {"L": 1.0}, "right": {"R": 1.0}, "both": {"L": 1.0, "R": 1.0}}
    t = {"left": kl, "right": kr, "both": kl + kr}
    sol = PF.solve_keys(t, w, {}, KEYS)
    assert np.allclose(sol["L"], kl, atol=1e-6) and np.allclose(sol["R"], kr, atol=1e-6)


def test_a_single_leg_pose_is_fitted_not_halved():
    # the symmetric target is 1.0; one leg alone needs 0.8 (a key built from the symmetric pose alone gives each leg 0.5)
    t = {"left": np.full((1, 3), 0.8), "right": np.full((1, 3), 0.8), "both": np.full((1, 3), 1.0)}
    w = {"left": {"L": 1.0}, "right": {"R": 1.0}, "both": {"L": 1.0, "R": 1.0}}
    sol = PF.solve_keys(t, w, {}, KEYS)
    assert 0.55 < sol["L"][0, 0] < 0.7                                           # moved toward the single-leg target: 0.6 against the halved 0.5
    assert abs(sol["L"][0, 0] + sol["R"][0, 0] - 1.0) < 0.25                      # the symmetric pose pays a bounded price
    heavy = PF.solve_keys(t, w, {"both": 10.0}, KEYS)                            # weighting the symmetric pose up keeps it nearly exact
    assert abs(heavy["L"][0, 0] + heavy["R"][0, 0] - 1.0) < 0.05
