"""factory.limbs.jointmove: a joint moved onto the anatomy, the pair's weight
re-split around it, and nothing else touched."""
from __future__ import annotations

import numpy as np
import pytest

from factory.limbs import jointmove as JM


def test_the_resplit_keeps_each_vertex_pair_mass_and_other_vertices():
    st = np.array([100.0, 130.0, 136.0, 142.0, 200.0, 50.0])
    wp = np.array([1.0, 0.6, 0.5, 0.2, 0.0, 0.0])
    wd = np.array([0.0, 0.0, 0.3, 0.8, 1.0, 0.0])
    p, d = JM.resplit_pair(wp, wd, st, 132.0, 152.0)
    assert np.allclose(p + d, wp + wd)
    assert p[0] == 1.0 and d[0] == 0.0                       # proximal of the band
    assert d[4] == 1.0 and p[4] == 0.0                       # distal
    assert p[5] == 0.0 and d[5] == 0.0                       # no pair mass: untouched


def test_the_old_mid_palm_split_moves_to_the_new_joint():
    """A palm vertex at 170 mm was 90 % forearm under a split centred at
    204 mm; with the joint at 136 it belongs to the hand."""
    p, d = JM.resplit_pair([0.9], [0.1], [170.0], 132.0, 152.0)
    assert d[0] == pytest.approx(1.0) and p[0] == pytest.approx(0.0)


def test_a_mask_limits_the_resplit():
    p, d = JM.resplit_pair([1.0, 1.0], [0.0, 0.0], [200.0, 200.0], 132.0, 152.0,
                           only=np.array([True, False]))
    assert d.tolist() == [1.0, 0.0]


def test_translation_refuses_a_rotated_target_frame():
    with pytest.raises(JM.JointMoveError, match="rotated"):
        JM.translation_onto([0, 0, 0], [0, 0, 1], [0, 0, -0.07], target_tail=[0, 0.1, -0.07 + 0.995],
                            max_angle_deg=0.5)
    v = JM.translation_onto([0, 0, 0.2043], [0, 0, 0.3073], [0, 0, 0.1356],
                            target_tail=[0, 0, 0.2386], max_angle_deg=0.5)
    assert v == pytest.approx([0, 0, 0.1356 - 0.2043])


def test_a_band_must_have_width():
    with pytest.raises(JM.JointMoveError):
        JM.distal_fraction([1.0], 5.0, 5.0)


def test_the_b328e382_pivot_is_refused_and_the_corrected_one_passes():
    """Negative regression, the real numbers (Left): rig joint 204.35, the
    hand's designed joint 135.55, elected wrist 136.27, weight split 203.12,
    source uncertainty 11.03 mm."""
    bad = JM.pivot_problems(204.35, 135.55, 136.27, 203.12, tolerance_mm=11.03)
    assert len(bad) == 2 and "rig joint" in bad[0] and "weights" in bad[1]
    assert JM.pivot_problems(135.55, 135.55, 136.27, 137.0, tolerance_mm=11.03) == []
