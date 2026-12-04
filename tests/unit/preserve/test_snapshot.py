# tests/unit/preserve/test_snapshot.py
import numpy as np


def test_snapshot_ignores_sub_quantum_noise_and_sees_real_moves():
    from factory.preserve import snapshot
    rng = np.random.default_rng(1)
    co = rng.random((50, 3))
    idx = np.arange(0, 50, 2)
    a = snapshot.protected_snapshot(co, idx)
    b = snapshot.protected_snapshot(co + 1e-9, idx)
    c = snapshot.protected_snapshot(co + np.array([1e-3, 0, 0]), idx)
    assert a == b and a != c
    moved = co.copy(); moved[1] += 1.0          # index 1 is NOT protected
    assert snapshot.protected_snapshot(moved, idx) == a


def test_max_displacement_mm():
    from factory.preserve import snapshot
    before = np.zeros((3, 3)); after = before.copy(); after[2, 0] = 0.0005
    assert np.isclose(snapshot.max_displacement_mm(before, after, np.array([0, 1, 2])), 0.5)
    assert snapshot.max_displacement_mm(before, after, np.array([0, 1])) == 0.0
    assert snapshot.IMMUTABLE_MAX_DISPLACEMENT_MM == 0.01


def test_constant_matches_region_contract_when_importable():
    import importlib
    from factory.preserve import snapshot
    try:
        rc = importlib.import_module("blender_scripts.authoring.motion.region_contract")
    except Exception:
        return
    assert rc.IMMUTABLE_MAX_DISPLACEMENT_MM == snapshot.IMMUTABLE_MAX_DISPLACEMENT_MM
