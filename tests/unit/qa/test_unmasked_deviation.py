"""The UNMASKED whole-silhouette depth deviation (face_fidelity.unmasked_deviation): a local defect that the masked population hides is seen, and the reader re-derives it from the bytes
(the must-fail for a stored number that disagrees is parametrized over these keys in test_geometry_rederivation.py)."""
from __future__ import annotations

import numpy as np

from factory.qa import face_fidelity as FF


def arrays(n=64, dent=None, mask_dent=False):
    d = np.full((n, n), 1.0, np.float32)
    c = d.copy()
    if dent:
        y, x, r, depth = dent
        yy, xx = np.mgrid[:n, :n]
        c[(yy - y) ** 2 + (xx - x) ** 2 <= r * r] += np.float32(depth)
    nrm = np.zeros((n, n, 3), np.float32)
    nrm[..., 2] = 1.0
    mat = np.zeros((n, n), np.int32)
    return {"depth": d, "normal": nrm, "material": mat}, {"depth": c, "normal": nrm.copy(), "material": mat.copy()}


def test_identical_captures_have_zero_unmasked_deviation():
    s, c = arrays()
    m = FF.unmasked_deviation(s, c, 1.0)
    assert m == {"unmasked_depth_dev_p99_norm": 0.0, "unmasked_depth_dev_max_norm": 0.0, "unmasked_depth_defect_area_fraction": 0.0}


def test_a_small_dent_is_seen_by_max_and_area_not_by_p99():
    s, c = arrays(dent=(30, 30, 3, 0.02))
    m = FF.unmasked_deviation(s, c, 1.0)
    assert abs(m["unmasked_depth_dev_max_norm"] - 0.02) < 1e-6
    assert 0.004 < m["unmasked_depth_defect_area_fraction"] < 0.01            # about 29 px of 4096
    assert m["unmasked_depth_dev_p99_norm"] < 0.02                              # p99 of a 0.7 percent patch sits below the dent depth: declared honestly in the class


def test_the_masked_population_hides_what_the_unmasked_numbers_show():
    s, c = arrays(dent=(30, 30, 3, 0.02))
    mask = np.zeros((64, 64), bool)
    mask[20:40, 20:40] = True                                                   # the dent sits INSIDE the transition mask
    masked = FF.view_metrics(s, c, 1.0, transition_mask=mask)
    assert masked["depth_p95_norm"] == 0.0 and masked["unmasked_depth_dev_max_norm"] > 0.019


def test_no_shared_pixel_is_the_worst_value_never_a_refusal():
    s, c = arrays()
    c["depth"][:] = np.nan
    m = FF.unmasked_deviation(s, c, 1.0)
    assert m["unmasked_depth_dev_max_norm"] == FF.DEPTH_UNMATCHED and m["unmasked_depth_defect_area_fraction"] == 1.0


def test_the_keys_are_view_metrics_keys():
    assert set(FF.UNMASKED_METRICS) <= set(FF.VIEW_METRICS)
    s, c = arrays()
    assert set(FF.UNMASKED_METRICS) <= set(FF.view_metrics(s, c, 1.0))
