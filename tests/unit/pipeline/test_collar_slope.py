"""v5j K2 synthetic: a cone 'shoulder'.  A horizontal free-air torus band (the v5i construction) crosses the slope and FAILS; the surface-projected band passes the hard checks (clearance >= 2 mm, 0 crossings)."""
import numpy as np

from tools.phase import collar_slope as CS
from tests.unit.pipeline.test_garment_independence import cylinder


def cone_body():
    # neck column r=0.06 down to z=1.50, then a slope widening 0.9 m per m down to z=1.32 (a trapezius-like shoulder)
    def r(t, z):
        return 0.06 + max(0.0, (1.50 - z)) * 0.9
    V, F = cylinder(r, 96, 90, 1.32, 1.62)
    return V, F


def horizontal_torus(z, R, tube=0.01, n=72, m=12):
    V, F = [], []
    for i in range(n):
        a = 2 * np.pi * i / n
        for j in range(m):
            b = 2 * np.pi * j / m
            rr = R + tube * np.cos(b)
            V.append([rr * np.cos(a), rr * np.sin(a), z + tube * np.sin(b)])
    for i in range(n):
        for j in range(m):
            a, b = i * m + j, ((i + 1) % n) * m + j
            c, d = ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m
            F += [[a, b, c], [a, c, d]]
    return np.array(V), np.array(F, np.int64)


def test_horizontal_band_crosses_the_slope_and_projected_band_passes():
    V, F = cone_body()
    Vt, Ft = horizontal_torus(1.44, 0.075)               # a ring at the neck's radius, hung 6 cm down the slope: it is inside the cone there
    bad = CS.check(Vt, Ft, V, F)
    assert bad["crossings_with_body"] > 0 or bad["min_clearance_mm"] < 2.0, bad
    surf = CS.Surface(V, F)
    c, ax, e1, e2 = np.array([0, 0, 1.5]), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    curve = CS.curve_on_surface(surf, c, ax, e1, e2, lambda a: -0.06)
    Vb, Fb = CS.slope_band(surf, curve, 0.016, 0.0025, 0.003, body=(V, F))
    good = CS.check(Vb, Fb, V, F)
    assert good["crossings_with_body"] == 0 and good["self_crossings"] == 0 and good["min_clearance_mm"] >= 2.0, good
