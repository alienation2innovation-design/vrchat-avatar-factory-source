"""G1 synthetic: a cylinder arm with a marked visible elbow (a girth waist at 0.52 of the chord) and a part seam at 0.40: the placement lands on the waist, not the seam (the z28 s11 defect: bone 49-52 mm proximal of the visible elbow)."""
import numpy as np

from tests.unit.pipeline.test_garment_independence import cylinder
from tools.phase import s4_joints as J


def test_visible_waist_beats_the_part_seam():
    L = 0.42
    V, F = cylinder(lambda t, z: 0.045 - 0.012 * np.exp(-(((z / L) - 0.52) / 0.05) ** 2), 48, 200, 0.0, L)
    a, b = np.array([0, 0, 0.0]), np.array([0, 0, L])
    p, f, _ = J.visible_waist(V, a, b, 0.46, 0.60)
    assert abs(f - 0.52) < 0.02 and abs(p[2] - 0.52 * L) < 0.01
    seam = 0.40 * L
    assert abs(p[2] - seam) > 0.04                    # the seam placement would be ~50 mm proximal of the visible elbow
