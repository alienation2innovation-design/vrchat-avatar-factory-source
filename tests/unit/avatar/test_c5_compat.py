import numpy as np

from factory.avatar import c5_compat as C

PASS = {"digits": {"Left": 5, "Right": 5}, "missing_digit_bones": [], "tail_modelled": True, "reverse_p90_body_mm": 1.2, "reverse_p90_hands_mm": 1.0,
        "shoulder_offset_max_mm": 8.0, "stretch_max": 1.8, "predicted_tris": 35000}


def test_clean_metrics_pass():
    assert C.compat_problems(PASS) == []


def test_each_dimension_fails_alone():
    for k, v in (("digits", {"Left": 5, "Right": 4}), ("missing_digit_bones", ["RingProximal"]), ("tail_modelled", False), ("reverse_p90_body_mm", 3.0),
                 ("reverse_p90_hands_mm", 4.0), ("shoulder_offset_max_mm", 30.0), ("stretch_max", 28.9), ("predicted_tris", 61384)):
        assert C.compat_problems(dict(PASS, **{k: v})), k


def test_missing_measurements_fail_closed():
    assert len(C.compat_problems({})) >= 5


def test_predicted_tris_one_subdivision():
    assert C.predicted_tris(100, 0, 1) == 800


def test_reverse_distance_is_independent_of_wrap():
    a = np.random.RandomState(0).rand(500, 3)
    p90, mx = C.reverse_distance_mm(a, a + np.array([0.003, 0, 0]))
    assert 2.0 < p90 < 3.5


def test_launch_gate_blocks_before_any_subcandidate():
    import pytest
    from factory.avatar import c5_body
    with pytest.raises(RuntimeError, match="COMPATIBILITY GATE REFUSED"):
        c5_body.launch_gate(dict(PASS, predicted_tris=61384))
    c5_body.launch_gate(PASS)
