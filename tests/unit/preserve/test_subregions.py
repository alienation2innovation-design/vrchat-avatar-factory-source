# tests/unit/preserve/test_subregions.py
import numpy as np
import pytest


def _decl(regions):
    return {"schema": "af-preserve-subregions/1", "source_sha256": "a" * 64, "regions": regions}


def test_box_rules_resolve_to_hashed_face_sets_and_bilateral_is_disjoint():
    from factory.preserve import subregions
    from tests.fixtures.preserve.synthetic import gen
    V, F, fc, _ = gen.featured_sheet()
    decl = _decl([{"id": "left", "side": "left", "rule": {"kind": "box", "min": [0, 0, -1], "max": [0.5, 1, 1]}},
                  {"id": "right", "side": "right", "rule": {"kind": "box", "min": [0.5, 0, -1], "max": [1, 1, 1]}}])
    srs = subregions.resolve(decl, V, F)
    assert {r.region_id for r in srs.regions} == {"left", "right"}
    left = next(r for r in srs.regions if r.region_id == "left")
    assert len(left.faces) > 0 and len(left.digest) == 64
    assert np.isclose(subregions.normaliser(left), np.sqrt(left.area_m2))
    assert not set(left.faces) & set(next(r for r in srs.regions if r.region_id == "right").faces)


def test_empty_region_is_refused():
    from factory.preserve import subregions, refusals
    from tests.fixtures.preserve.synthetic import gen
    V, F, fc, _ = gen.featured_sheet()
    decl = _decl([{"id": "nowhere", "side": "centre", "rule": {"kind": "box", "min": [5, 5, 5], "max": [6, 6, 6]}}])
    with pytest.raises(refusals.Refused) as info:
        subregions.resolve(decl, V, F)
    assert info.value.code == "SURFACE_CLASS_UNRESOLVED"


def test_candidate_faces_inherit_regions_through_origin_face():
    from factory.preserve import subregions
    from tests.fixtures.preserve.synthetic import gen
    V, F, fc, _ = gen.featured_sheet()
    decl = _decl([{"id": "left", "side": "left", "rule": {"kind": "box", "min": [0, 0, -1], "max": [0.5, 1, 1]}}])
    srs = subregions.resolve(decl, V, F)
    origin = np.array([srs.regions[0].faces[0], int(F.shape[0] - 1)])
    got = subregions.region_of_candidate_faces(srs, origin)
    assert got[0] == 0 and got[1] == -1
