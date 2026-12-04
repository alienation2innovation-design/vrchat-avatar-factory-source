# tests/unit/preserve/test_instruments_distance.py
import numpy as np
import pytest

from tests.fixtures.preserve.synthetic import gen


def _region_all(V, F):
    from factory.preserve import subregions
    decl = {"schema": "af-preserve-subregions/1", "source_sha256": gen.SOURCE_SHA,
            "regions": [{"id": "all", "side": "centre",
                         "rule": {"kind": "box", "min": [-1, -1, -1], "max": [2, 2, 2]}}]}
    return subregions.resolve(decl, V, F).regions[0]


def _ctx():
    from factory.preserve import instruments
    return instruments.MeasureContext(samples=4000, seed=0, feature={}, cameras=())


def test_identical_surfaces_measure_zero_distance_and_normals():
    from factory.preserve import instruments as I
    V, F, fc, feats = gen.featured_sheet()
    src = I.Surface(V, F, None); cand = I.Surface(V.copy(), F.copy(), np.arange(len(F)))
    r = I.measure_distance(src, cand, _region_all(V, F), _ctx())
    assert r.values["src_to_cand_p95_mm"] < 1e-6 and r.values["cand_to_src_max_mm"] < 1e-6
    assert r.values["samples_each_way"] == 4000
    n = I.measure_normals(src, cand, _region_all(V, F), _ctx())
    assert n.values["max_deg"] < 1e-6
    c = I.measure_curvature(src, cand, _region_all(V, F), _ctx())
    assert np.isclose(c.values["survival_ratio"], 1.0)


def test_smoothing_keeps_distance_small_but_normals_and_curvature_see_it():
    from factory.preserve import instruments as I
    V, F, fc, feats = gen.featured_sheet()
    Vs = gen.smoothed(V, F, 20)
    src = I.Surface(V, F, None); cand = I.Surface(Vs, F, np.arange(len(F)))
    reg = _region_all(V, F)
    d = I.measure_distance(src, cand, reg, _ctx())
    assert d.values["src_to_cand_p95_mm"] < 8.0
    n = I.measure_normals(src, cand, reg, _ctx())
    assert n.values["p95_deg"] > 3.0
    c = I.measure_curvature(src, cand, reg, _ctx())
    assert c.values["survival_ratio"] < 0.6


def test_local_loss_is_visible_only_in_its_region():
    from factory.preserve import instruments as I, subregions
    V, F, fc, feats = gen.featured_sheet()
    Vl = gen.local_loss(V, F, feats["landmarks"]["bump_a"], 0.12, 0.025)
    decl = {"schema": "af-preserve-subregions/1", "source_sha256": gen.SOURCE_SHA,
            "regions": [{"id": "bump_a", "side": "left", "rule": {"kind": "box", "min": [0.16, 0.18, -1], "max": [0.40, 0.42, 1]}},
                        {"id": "bump_b", "side": "right", "rule": {"kind": "box", "min": [0.60, 0.18, -1], "max": [0.84, 0.42, 1]}}]}
    srs = subregions.resolve(decl, V, F)
    src = I.Surface(V, F, None); cand = I.Surface(Vl, F, np.arange(len(F)))
    a = I.measure_distance(src, cand, srs.regions[0], _ctx())
    b = I.measure_distance(src, cand, srs.regions[1], _ctx())
    assert a.values["src_to_cand_p95_mm"] > 10.0
    assert b.values["src_to_cand_max_mm"] < 1e-6
