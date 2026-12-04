"""elbowmove: the elbow lands where the contract says, on the UpperArm line, and the
weight rule moves with it without changing mass or the identity case."""
from __future__ import annotations

import numpy as np
import pytest

from factory.limbs import elbowmove as E


U = np.array([0.0, 0.0, 0.0])
L = np.array([0.2231, 0.0, -0.0])       # 223.1 mm upper arm along +x
H = L + 0.1356 * np.array([np.cos(np.radians(19.8)), 0.0, -np.sin(np.radians(19.8))])


def test_the_window_is_read_from_the_gate_library_not_restated():
    lo, hi = E.fraction_window()
    assert lo == pytest.approx(0.50) and hi == pytest.approx(0.575)      # 0.60 gate cut by min_reach 0.15
    from factory.motion import gates as G
    lib = G.GATE_LIBRARY if "elbow_fraction" in G.GATE_LIBRARY else G._resolvable_library()
    assert lo == float(lib["elbow_fraction"].low) and 0.5 + float(lib["min_reach"].limit) / 2 == pytest.approx(hi)


def test_the_measured_rig_violates_the_contract_and_the_solver_lands_on_the_fraction():
    assert E.chain_fraction(U, L, H) == pytest.approx(0.622, abs=0.002)
    Ln, info = E.solve_elbow(U, L, H, 0.51)
    assert info["fraction_after"] == pytest.approx(0.51, abs=1e-9)
    assert info["upper_mm_after"] < info["upper_mm_before"] and info["lower_mm_after"] > info["lower_mm_before"]
    # on the UpperArm line: the UpperArm direction (and the bind hinge plane) do not change
    d = (Ln - U) / np.linalg.norm(Ln - U)
    assert np.allclose(d, (L - U) / np.linalg.norm(L - U), atol=1e-12)
    assert info["bind_bend_after_deg"] < info["bind_bend_before_deg"] and info["bind_bend_before_deg"] == pytest.approx(19.8, abs=0.05)


@pytest.mark.parametrize("bad", [0.30, 0.49, 0.59, 0.60, 0.70])
def test_a_fraction_outside_the_contract_window_is_refused(bad):
    with pytest.raises(E.ElbowMoveError):
        E.solve_elbow(U, L, H, bad)


def _profile():
    s = np.linspace(0, 360, 721)
    return s, E.share_profile(s, 1.0 - np.clip((s - 166.0) / 108.0, 0, 1), np.ones_like(s, bool), 372.0)


def test_shift_zero_is_the_identity_and_pair_mass_and_other_columns_are_kept():
    s, prof = _profile()
    rng = np.random.default_rng(1)
    wu = np.clip(1.0 - np.clip((s - 166.0) / 108.0, 0, 1) + rng.normal(0, 0.02, len(s)), 0, 1)
    wl = 1.0 - wu
    a, b = E.shifted_pair_weights(wu, wl, s, prof, 0.0)
    assert np.allclose(a, wu) and np.allclose(b, wl)
    a, b = E.shifted_pair_weights(wu, wl, s, prof, 40.0)
    assert np.allclose(a + b, wu + wl, atol=1e-12)
    assert np.all((a >= 0) & (b >= 0))


def test_the_transition_moves_proximally_by_d_and_a_vertexs_own_deviation_survives():
    s, prof = _profile()
    wu = 1.0 - np.clip((s - 166.0) / 108.0, 0, 1)
    wl = 1.0 - wu
    a, _ = E.shifted_pair_weights(wu, wl, s, prof, 40.0)
    cross_before = float(np.interp(0.5, wu[::-1], s[::-1]))
    cross_after = float(np.interp(0.5, a[::-1], s[::-1]))
    assert cross_before - cross_after == pytest.approx(40.0, abs=3.0)
    # a vertex 0.05 above the rule stays ~0.05 above it after the shift (delta form)
    k = int(np.argmin(np.abs(s - 200.0)))
    wu2 = wu.copy()
    wu2[k] += 0.05
    a2, _ = E.shifted_pair_weights(wu2, 1 - wu2, s, prof, 40.0)
    assert a2[k] - a[k] == pytest.approx(0.05, abs=1e-6)


def test_the_apply_mask_leaves_other_vertices_untouched():
    s, prof = _profile()
    wu = 1.0 - np.clip((s - 166.0) / 108.0, 0, 1)
    mask = s < 100.0
    a, b = E.shifted_pair_weights(wu, 1 - wu, s, prof, 40.0, apply_mask=mask)
    assert np.allclose(a[~mask], wu[~mask])
