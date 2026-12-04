"""Hybrid fit law (garment-production 2.2.0): the fitted-zone standoff gate and the body-derived zone fit, on synthetic bodies."""
import numpy as np

from tools.phase import s6_hybrid as HY


def tube(radius, z0, z1, nz=24, nth=48, cx=0.0):
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    zs = np.linspace(z0, z1, nz)
    V = np.array([[cx + radius * np.cos(t), radius * np.sin(t), z] for z in zs for t in th])
    F = []
    for i in range(nz - 1):
        for j in range(nth):
            a, b = i * nth + j, i * nth + (j + 1) % nth
            c, d = a + nth, b + nth
            F += [[a, b, c], [b, d, c]]
    return V, np.array(F)


def balloon(r0, r1, z0, z1, nz=40, nth=48):
    """A shell whose radius swells from r0 at the ends to r1 in the middle (a balloon waist)."""
    V, F = tube(1.0, z0, z1, nz, nth)
    t = (V[:, 2] - z0) / (z1 - z0)
    r = r0 + (r1 - r0) * np.sin(np.pi * t)
    V = V.copy()
    V[:, 0] *= r
    V[:, 1] *= r
    return V, F


def test_balloon_waisted_shell_fails_the_standoff_gate():
    BV, BF = tube(0.15, 0.6, 1.1)
    GV, GF = balloon(0.16, 0.19, 0.6, 1.1)                         # up to 40 mm off the body at the waist
    r = HY.fitted_standoff(GV, GF, BV, BF, 0.75, 0.95)
    assert r["max_mm"] > 8.0 and not r["pass"]


def test_hugging_shell_passes_the_standoff_gate():
    BV, BF = tube(0.15, 0.6, 1.1)
    GV, GF = tube(0.1545, 0.6, 1.1)                                # 4.5 mm off the body
    r = HY.fitted_standoff(GV, GF, BV, BF, 0.75, 0.95)
    assert r["pass"] and r["max_mm"] < 6.0


def test_gate_limit_is_hard_at_eight_millimetres():
    BV, BF = tube(0.15, 0.6, 1.1)
    just_over = HY.fitted_standoff(*tube(0.1585, 0.6, 1.1), BV, BF, 0.75, 0.95)
    just_under = HY.fitted_standoff(*tube(0.1575, 0.6, 1.1), BV, BF, 0.75, 0.95)
    assert not just_over["pass"] and just_under["pass"]


def test_zone_fit_brings_a_balloon_waist_onto_the_body_and_leaves_the_billow():
    BV, BF = tube(0.15, 0.6, 1.1)
    GV, GF = balloon(0.20, 0.30, 0.6, 1.1)
    assert not HY.fitted_standoff(GV, GF, BV, BF, 0.80, 0.95)["pass"]
    X, info = HY.fit_zone(GV, BV, BF, 0.0045, z_full=0.80, z_zero=0.65)
    assert HY.fitted_standoff(X, GF, BV, BF, 0.80, 0.95)["pass"]
    low = GV[:, 2] < 0.64
    assert np.allclose(X[low], GV[low])                            # below the zone the generation's own shape is untouched
    assert info["off_mm"] == 4.5


def test_height_weight_is_a_smooth_step():
    w = HY.height_weight(np.array([0.5, 0.65, 0.725, 0.8, 0.9]), 0.8, 0.65)
    assert w[0] == 0 and w[1] == 0 and w[3] == 1 and w[4] == 1 and 0.45 < w[2] < 0.55


def test_exclusion_disc_leaves_out_the_uncovered_tail_root():
    BV, BF = tube(0.15, 0.6, 1.1)
    GV, GF = tube(0.1545, 0.6, 1.1)
    # open the garment on one side (the tail port): without the exclusion the gate fails there, with it the covered rest passes
    keep = ~((GV[GF].mean(1)[:, 0] > 0.1) & (np.abs(GV[GF].mean(1)[:, 1]) < 0.06))
    GF2 = GF[keep]
    assert not HY.fitted_standoff(GV, GF2, BV, BF, 0.75, 0.95)["pass"]
    assert HY.fitted_standoff(GV, GF2, BV, BF, 0.75, 0.95, exclude_xy=(0.15, 0.0), exclude_r=0.12)["pass"]
