# tests/unit/preserve/test_instruments_features.py
import numpy as np

from tests.fixtures.preserve.synthetic import gen
from tests.unit.preserve.test_instruments_distance import _region_all


def _feature(V, F, feats, **extra):
    d = {"ridge_edges": feats["ridge_edges"], "ridge_dihedral_deg": 20.0,
         "feature_tolerance_m": 0.02, "landmarks": feats["landmarks"],
         "class_boundary": feats["class_boundary"]}
    d.update(extra)
    return d


def test_ridges_survive_identity_and_die_under_smoothing():
    from factory.preserve import instruments as I
    V, F, fc, feats = gen.featured_sheet()
    ctx = I.MeasureContext(2000, 0, _feature(V, F, feats), ())
    reg = _region_all(V, F)
    same = I.measure_ridges(I.Surface(V, F, None), I.Surface(V, F, np.arange(len(F))), reg, ctx)
    assert same.applicable and same.values["survival_fraction"] == 1.0
    Vs = gen.smoothed(V, F, 20)
    gone = I.measure_ridges(I.Surface(V, F, None), I.Surface(Vs, F, np.arange(len(F))), reg, ctx)
    assert gone.values["survival_fraction"] < 0.5


def test_landmark_displacement_sees_local_loss():
    from factory.preserve import instruments as I
    V, F, fc, feats = gen.featured_sheet()
    ctx = I.MeasureContext(2000, 0, _feature(V, F, feats), ())
    Vl = gen.local_loss(V, F, feats["landmarks"]["bump_a"], 0.12, 0.025)
    r = I.measure_landmarks(I.Surface(V, F, None), I.Surface(Vl, F, np.arange(len(F))), _region_all(V, F), ctx)
    assert r.values["bump_a"] > 20.0 and r.values["bump_b"] < 1e-6


def test_boundary_registration_and_straddling():
    from factory.preserve import instruments as I
    V, F, fc, feats = gen.featured_sheet()
    owner = fc.copy()
    ctx = I.MeasureContext(2000, 0, _feature(V, F, feats, candidate_owner_face=owner, source_owner=fc), ())
    r = I.measure_boundary(I.Surface(V, F, None), I.Surface(V, F, np.arange(len(F))), _region_all(V, F), ctx)
    assert r.values["max_mm"] < 1e-6 and r.values["straddling_faces"] == 0
    bad = owner.copy(); bad[0] = 1 - bad[0]
    ctx2 = I.MeasureContext(2000, 0, _feature(V, F, feats, candidate_owner_face=bad, source_owner=fc), ())
    r2 = I.measure_boundary(I.Surface(V, F, None), I.Surface(V, F, np.arange(len(F))), _region_all(V, F), ctx2)
    assert r2.values["straddling_faces"] == 1


def test_hits_unmeasured_without_a_bake_and_ownership_counts_shells():
    from factory.preserve import instruments as I
    V, F, fc, feats = gen.featured_sheet()
    ctx = I.MeasureContext(2000, 0, _feature(V, F, feats), ())
    h = I.measure_hits(I.Surface(V, F, None), I.Surface(V, F, np.arange(len(F))), _region_all(V, F), ctx)
    assert h.applicable is False
    o = I.measure_ownership(I.Surface(V, F, None), I.Surface(V, F, np.arange(len(F))), _region_all(V, F), ctx)
    assert o.values["shells"] == 1 and o.values["non_manifold_edges"] == 0


def test_protected_movement():
    from factory.preserve import instruments as I
    V, F, fc, feats = gen.featured_sheet()
    Vm = V.copy(); Vm[5, 2] += 0.001          # one millimetre along z (the plan moved all three axes: sqrt(3) mm)
    ctx = I.MeasureContext(2000, 0, _feature(V, F, feats, protected_before=V, protected_indices=np.array([5, 6])), ())
    r = I.measure_protected(I.Surface(V, F, None), I.Surface(Vm, F, np.arange(len(F))), _region_all(V, F), ctx)
    assert np.isclose(r.values["max_mm"], 1.0)
