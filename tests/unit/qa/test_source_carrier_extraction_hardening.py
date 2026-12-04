"""Hardening of the generic carrier extraction (record_not_live / must-fail): UV islands are bound by exact source identity, not sorted area; no unexplained face is silently truncated; the semantic-layer boundary is enforced or
honestly refused; and parameters are consumed only when COMPLETE and bound to the recipe version, the deriving code and their own digest.  Synthetic meshes only."""
import json

import numpy as np
import pytest

from tests.unit.qa import test_source_carrier_fallback as FB
from tools import source_preserving_carrier as SC


# -------------------------------------------------------------------------------- UV island identity
def two_quads():
    """Two disjoint unit quads of EQUAL area, each its own UV island, at different places in position and UV space."""
    P = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [3, 0, 0], [4, 0, 0], [4, 1, 0], [3, 1, 0]], float)
    UV = np.array([[0, 0], [.4, 0], [.4, .4], [0, .4], [.5, .5], [.9, .5], [.9, .9], [.5, .9]], float)
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    return P, UV, F, np.array([0, 0, 1, 1])


def test_an_identical_candidate_binds_every_face_to_its_own_source_island():
    P, UV, F, isl = two_quads()
    r = SC.bind_islands(P, UV, F, isl, P[F], UV[F])
    assert r["unidentified"] == 0 and r["face_island"].tolist() == [0, 0, 1, 1]


def test_must_fail__swapped_equal_area_uv_islands_are_not_identified():
    """The candidate keeps both islands' areas and counts but carries island A's UVs on island B's geometry and vice versa.  Sorted-area comparison cannot tell; identity can."""
    P, UV, F, isl = two_quads()
    UV2 = UV.copy()
    UV2[:4], UV2[4:] = UV[4:], UV[:4]
    r = SC.bind_islands(P, UV, F, isl, P[F], UV2[F])
    assert r["unidentified"] == 4
    assert SC.island_area_problems(np.array([1.0, 1.0]), np.array([1.0, 1.0]), (0.97, 1.03))["ok"], "area alone would have passed"


def test_must_fail__geometry_swapped_between_islands_and_a_missing_island_are_refused():
    P, UV, F, isl = two_quads()
    P2 = P.copy()
    P2[:4], P2[4:] = P[4:], P[:4]
    assert SC.bind_islands(P, UV, F, isl, P2[F], UV[F])["unidentified"] == 4
    ia = SC.island_area_problems(np.array([1.0, 1.0]), np.array([2.0, 0.0]), (0.97, 1.03))
    assert not ia["ok"] and ia["missing_islands"] == 1


def test_a_face_spanning_two_source_islands_is_unidentified():
    P, UV, F, isl = two_quads()
    span = np.array([[0, 1, 4]])
    assert SC.bind_islands(P, UV, F, isl, P[span], UV[span])["unidentified"] == 1


# -------------------------------------------------------------------------------- no silent truncation
def test_must_fail__more_than_256_unexplained_faces_are_all_retained():
    P, F = FB.grid()
    r = SC.unexplained_keys(F, np.arange(300))
    assert r["unexplained_faces"] == 300 and len(r["unexplained_face_keys"]) == 300 and not r["unexplained_overflow"]
    assert SC.face_key(F[299]) in set(map(tuple, r["unexplained_face_keys"]))


def test_must_fail__above_the_explicit_bound_nothing_is_cut_silently_and_the_fallback_refuses():
    P, F = FB.grid()
    big = SC.unexplained_keys(np.tile(F, (8, 1)), np.arange(SC.MAX_UNEXPLAINED_KEYS + 1))
    assert big["unexplained_overflow"] and big["unexplained_face_keys"] == [] and big["unexplained_faces"] == SC.MAX_UNEXPLAINED_KEYS + 1
    hist = [{"round": 2, **big}, {"round": 3, **big}]
    with pytest.raises(SC.FallbackRefused) as e:
        SC.exact_source_fallback(FB.final_for(P, F, [1]), hist, np.zeros(len(P), bool), FB.footprint_fn_for(P, F), F, FB.attrs(F), lambda d: None, allow_unenforced_semantic_boundary=True)
    assert e.value.code == "TOO_MANY_UNEXPLAINED"


def test_three_hundred_persistent_faces_are_all_considered_not_the_first_256():
    P, F = FB.grid()
    bad_idx = list(range(300))
    keys = [SC.face_key(F[i]) for i in bad_idx]
    seen = {}

    def trial(detail):
        seen["d"] = detail
        return {"Fw": F, "bad": np.zeros(len(F), bool), "record": {"round": 4, "unexplained_colour": 0, "unexplained_shading": 0, "triangles": len(F), "detail_pins": int(detail.sum())}}
    r = SC.exact_source_fallback(FB.final_for(P, F, bad_idx), FB.history_with(keys, keys), np.zeros(len(P), bool), FB.footprint_fn_for(P, F), F, FB.attrs(F), trial,
                                 max_fraction=1.0, allow_unenforced_semantic_boundary=True)
    assert r["entry"]["fallback"]["persistent_faces"] == 300
    assert seen["d"][F[299]].all()


# -------------------------------------------------------------------------------- semantic boundary
def test_must_fail__without_a_region_classifier_the_fallback_refuses_a_semantic_boundary_it_cannot_enforce():
    P, F = FB.grid()
    keys = [SC.face_key(F[i]) for i in (100, 101)]
    with pytest.raises(SC.FallbackRefused) as e:
        SC.exact_source_fallback(FB.final_for(P, F, [100, 101]), FB.history_with(keys, keys), np.zeros(len(P), bool), FB.footprint_fn_for(P, F), F, FB.attrs(F), lambda d: None)
    assert e.value.code == "SEMANTIC_BOUNDARY_UNENFORCEABLE"


def test_the_semantic_boundary_is_recorded_as_enforced_or_acknowledged_never_implied():
    P, F = FB.grid()
    keys = [SC.face_key(F[i]) for i in (100, 101)]

    def trial(detail):
        return {"Fw": F, "bad": np.zeros(len(F), bool), "record": {"round": 4, "unexplained_colour": 0, "unexplained_shading": 0, "triangles": len(F), "detail_pins": int(detail.sum())}}
    hist, fp, d0 = FB.history_with(keys, keys), FB.footprint_fn_for(P, F), np.zeros(len(P), bool)
    acked = SC.exact_source_fallback(FB.final_for(P, F, [100, 101]), hist, d0, fp, F, FB.attrs(F), trial, 0.05, allow_unenforced_semantic_boundary=True)
    assert acked["entry"]["fallback"]["semantic_boundary"] == "UNENFORCED_ACKNOWLEDGED"
    enforced = SC.exact_source_fallback(FB.final_for(P, F, [100, 101]), hist, d0, fp, F, FB.attrs(F, layer=np.zeros(len(F), object)), trial, 0.05)
    assert enforced["entry"]["fallback"]["semantic_boundary"] == "ENFORCED"


def test_the_single_material_restriction_is_declared_and_recorded():
    assert SC.SUPPORT["materials"] == "SINGLE_MATERIAL_ONLY"


# -------------------------------------------------------------------------------- parameters are consumed only when bound
def params(tmp_path, monkeypatch, **over):
    spec = SC.Spec(product="t", source_path=tmp_path / "s.glb", source_sha256="0" * 64, work_dir=tmp_path)
    spec.baseline_path.write_bytes(b"baseline")
    spec.face_island_path.write_bytes(b"islands")
    (tmp_path / "measured-detail-pins.npy").write_bytes(b"pins")
    prm = {"source_sha256": "0" * 64, "detail_pins": 1}
    rec = {"schema": "af-source-carrier-parameters/2", "status": "COMPLETE", "recipe_version": SC.RECIPE_VERSION, "tool_code_sha256": SC.tool_code_sha256(), "parameters_sha256": SC._prm_sha(prm),
           "parameters": prm, "baseline": {"npz_sha256": SC.sha_file(spec.baseline_path), "face_island_sha256": SC.sha_file(spec.face_island_path)},
           "detail_pins_sha256": SC.sha_file(tmp_path / "measured-detail-pins.npy"), "measure_history": [{}]}
    rec.update(over)
    (tmp_path / "carrier-parameters.json").write_text(json.dumps(rec), "utf-8")
    monkeypatch.setattr(np, "load", lambda *a, **k: np.array([0]))
    return spec


def test_bound_parameters_load_and_report_their_binding(tmp_path, monkeypatch):
    spec = params(tmp_path, monkeypatch)
    prm, _, _ = SC.load_parameters(spec)
    assert prm["source_sha256"] == "0" * 64
    b = SC.parameter_binding(spec)
    assert b["status"] == "COMPLETE" and b["recipe_version"] == SC.RECIPE_VERSION and b["tool_code_sha256"] == SC.tool_code_sha256() and len(b["parameters_sha256"]) == 64


@pytest.mark.parametrize("over", [{"status": "INCOMPLETE_DIAGNOSTIC"}, {"schema": "af-source-carrier-parameters/1"}, {"recipe_version": "1.1.0"}, {"tool_code_sha256": "e" * 64},
                                  {"parameters_sha256": "f" * 64}])
def test_must_fail__parameters_that_are_incomplete_old_or_from_other_code_are_never_consumed(tmp_path, monkeypatch, over):
    spec = params(tmp_path, monkeypatch, **over)
    with pytest.raises(SystemExit):
        SC.load_parameters(spec)


def test_must_fail__edited_parameters_do_not_match_their_digest(tmp_path, monkeypatch):
    spec = params(tmp_path, monkeypatch)
    rec = json.loads((tmp_path / "carrier-parameters.json").read_text("utf-8"))
    rec["parameters"]["detail_pins"] = 999
    (tmp_path / "carrier-parameters.json").write_text(json.dumps(rec), "utf-8")
    with pytest.raises(SystemExit):
        SC.load_parameters(spec)
