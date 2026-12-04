"""Rim gates (factory.qa.face_rim_gates): six separate, individually reported gates on the carrier geometry of a validated aperture, with positive and negative OPEN-APERTURE controls
whose expected violations are declared in rim_fixtures.EXPECTED BEFORE any measurement.  The receipt reader re-derives every number from the bound carrier GLB + topology JSON.
SYNTHETIC worlds only: nothing here is Relay geometry and no limit here is calibrated on a Relay candidate."""
from __future__ import annotations

import copy
import json
import shutil

import pytest

from factory.qa import face_fidelity as FF
from factory.qa import face_masks as FM
from factory.qa import face_rim_gates as G
from tests.unit.qa import rim_fixtures as W

MDOC = {"continuity": {"version": FF.CONTINUITY_VERSION, "definition": {"guard_band_mm": 2.0}}}          # an aperture-derived continuity definition: rim gates are mandatory
CLEAN = "P1_clean_rim_loop_with_interior_3mm_behind"


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    root = tmp_path_factory.mktemp("rim")
    return {name: W.write_world(root / name[:2], name) for name in W.EXPECTED}


def _failed(res):
    return {g for s in G.SIDES for g, v in res["gates"][s].items() if not v["pass"]}


def _doc(w):
    ev = G.build_evidence(w["root"], w["carrier"], w["topology"])
    return {"candidate": {"sha256": w["sha256"]}, "evidence": {"rim_gates": ev}}


# ------------------------------------------------------------------ the declared controls
@pytest.mark.parametrize("name", list(W.EXPECTED))
def test_each_control_fails_exactly_the_gates_declared_for_it_before_measuring(worlds, name):
    res = G.measure(worlds[name]["carrier"], worlds[name]["topology"])
    assert _failed(res) == W.EXPECTED[name], (name, res["sides"]["left"])


def test_the_positive_control_passes_every_gate_on_both_eyes_and_reports_each_gate_separately(worlds):
    res = G.measure(worlds[CLEAN]["carrier"], worlds[CLEAN]["topology"])
    assert set(res["gates"]) == set(G.SIDES) and all(set(res["gates"][s]) == set(W.GATES) for s in G.SIDES)
    assert all(v["pass"] and v["violations"] == [] for s in G.SIDES for v in res["gates"][s].values())
    assert res["sides"]["left"]["rim_boundary_loops"] == 1 and res["sides"]["left"]["exposed_cap_triangles"] == 0


def test_every_gate_has_a_negative_control_and_the_positive_declares_none():
    assert W.EXPECTED[CLEAN] == set() and all(v for k, v in W.EXPECTED.items() if k != CLEAN)
    assert set().union(*W.EXPECTED.values()) == set(W.GATES)


@pytest.mark.parametrize("name,key", [("N1_open_rim_loop", "rim_open_vertices"), ("N2_nonmanifold_rim_edge", "rim_nonmanifold_edges"), ("N3_zigzag_depth_profile", "rim_depth_step_max_mm"),
                                      ("N4_inward_oriented_rim_faces", "rim_inward_face_fraction"), ("N5_reversed_triangles_beside_the_rim", "reversed_triangles"),
                                      ("N6_exposed_cap_flush_with_the_rim", "exposed_cap_triangles"), ("N7_rim_stepped_off_the_skin", "rim_skin_step_max_mm"),
                                      ("N8_crack_in_the_skin_band", "skin_band_open_edges")])
def test_the_violating_key_is_the_one_the_control_defect_names(worlds, name, key):
    res = G.measure(worlds[name]["carrier"], worlds[name]["topology"])
    assert any(key in v["violations"] for s in G.SIDES for v in res["gates"][s].values()), key


def test_an_unmeasurable_structure_is_a_violation_never_a_pass():
    assert all(not v["pass"] for v in G.judge({}).values())
    assert G.judge({k: G.SENTINEL for gg in G.GATE_SPEC["gates"].values() for k in gg})["depth_profile"]["pass"] is False


def test_the_spec_is_hashed_and_a_changed_or_unnumbered_limit_is_refused():
    s2 = copy.deepcopy(G.GATE_SPEC)
    s2["gates"]["exposed_cap"]["exposed_cap_triangles"] = ["max", 5]
    assert G.spec_sha256(s2) != G.spec_sha256() and G.spec_problems(G.GATE_SPEC) == []
    s3 = copy.deepcopy(G.GATE_SPEC)
    s3["gates"]["exposed_cap"]["exposed_cap_triangles"] = ["max", None]
    assert G.spec_problems(s3)


# ------------------------------------------------------------------ the receipt reader recomputes from the bound carrier + topology
def test_reader_accepts_a_genuine_clean_carrier_and_refuses_each_declared_negative_per_gate(worlds):
    w = worlds[CLEAN]
    assert G.reader_problems(w["root"], _doc(w), MDOC) == []
    for name, expected in W.EXPECTED.items():
        if not expected:
            continue
        p = G.reader_problems(worlds[name]["root"], _doc(worlds[name]), MDOC)
        assert {g for g in W.GATES if any(f"rim gate {g!r} fails" in m for m in p)} == expected, (name, p)


def test_must_fail__an_altered_rim_number_is_caught_even_inside_the_limit(worlds):
    w = worlds[CLEAN]
    doc = _doc(w)
    doc["evidence"]["rim_gates"]["sides"]["left"]["rim_depth_step_max_mm"] *= 0.5
    assert any("not what the bound carrier and topology measure" in m for m in G.reader_problems(w["root"], doc, MDOC))


def test_must_fail__a_missing_or_extra_key_is_caught(worlds):
    w = worlds[CLEAN]
    doc = _doc(w)
    del doc["evidence"]["rim_gates"]["sides"]["right"]["exposed_cap_triangles"]
    assert G.reader_problems(w["root"], doc, MDOC)
    doc = _doc(w)
    doc["evidence"]["rim_gates"]["sides"]["right"]["invented"] = 0
    assert G.reader_problems(w["root"], doc, MDOC)


def test_must_fail__clean_numbers_paired_with_the_dirty_carriers_correct_hashes(worlds):
    """Correct hashes for the dirty carrier, clean numbers copied from the clean one: the recomputation refuses (foreign measurement)."""
    clean, dirty = worlds[CLEAN], worlds["N6_exposed_cap_flush_with_the_rim"]
    doc = _doc(dirty)
    doc["evidence"]["rim_gates"]["sides"] = copy.deepcopy(_doc(clean)["evidence"]["rim_gates"]["sides"])
    p = G.reader_problems(dirty["root"], doc, MDOC)
    assert any("not what the bound carrier and topology measure" in m for m in p) and any("rim gate 'exposed_cap' fails" in m for m in p)


def test_must_fail__a_carrier_that_is_not_the_measured_candidate(worlds):
    w = worlds[CLEAN]
    doc = _doc(w)
    doc["candidate"]["sha256"] = "0" * 64
    assert any("not the measured candidate" in m for m in G.reader_problems(w["root"], doc, MDOC))


def test_must_fail__changed_topology_bytes_a_missing_carrier_and_a_changed_spec(worlds, tmp_path):
    src = worlds[CLEAN]
    root = tmp_path / "copy"
    shutil.copytree(src["root"], root)
    w = {"root": root, "carrier": root / "carrier.glb", "topology": root / "eye-topology.json", "sha256": src["sha256"]}
    doc = _doc(w)
    topo = json.loads((root / "eye-topology.json").read_text("utf-8"))
    topo["x"] = 1
    (root / "eye-topology.json").write_text(json.dumps(topo), encoding="utf-8")
    assert any("topology input changed" in m for m in G.reader_problems(root, doc, MDOC))
    (root / "carrier.glb").unlink()
    assert any("carrier input is missing" in m for m in G.reader_problems(root, doc, MDOC))
    doc2 = _doc(src)
    doc2["evidence"]["rim_gates"]["spec_sha256"] = "1" * 64
    assert any("spec changed" in m for m in G.reader_problems(src["root"], doc2, MDOC))


def test_rim_gates_are_mandatory_where_the_continuity_definition_is_aperture_derived(worlds):
    w = worlds[CLEAN]
    empty = {"candidate": {"sha256": w["sha256"]}, "evidence": {}}
    assert any("UNMEASURED" in m for m in G.reader_problems(w["root"], empty, MDOC))
    pixel_world = {"continuity": {"version": FF.CONTINUITY_VERSION, "definition": {"synthetic": True}}}
    assert G.reader_problems(w["root"], empty, pixel_world) == []


def test_the_aperture_is_the_one_the_transition_mask_uses(worlds):
    """The rim gates take the opening from face_masks.eye_geometry, the same function the transition mask / guard band are derived from."""
    g = FM.eye_geometry(worlds[CLEAN]["carrier"], worlds[CLEAN]["topology"])
    assert set(g) == set(G.SIDES) and abs(g["left"]["width_mm"] - 32.0) < 0.5


# ------------------------------------------------------------------ production-like profile (real aperture size / density / head curvature; still SYNTHETIC skin)
@pytest.fixture(scope="module")
def prod_worlds(tmp_path_factory):
    root = tmp_path_factory.mktemp("rimprod")
    W.use_profile("production_like")
    try:
        return {name: W.write_world(root / name[:2], name) for name in W.EXPECTED}
    finally:
        W.use_profile("baseline")


@pytest.mark.parametrize("name", list(W.EXPECTED))
def test_the_same_declared_matrix_holds_at_production_like_aperture_size_and_density(prod_worlds, name):
    res = G.measure(prod_worlds[name]["carrier"], prod_worlds[name]["topology"])
    assert _failed(res) == W.EXPECTED[name], (name, res["sides"]["left"])


def test_production_like_profile_matches_the_reviewed_interface_apertures():
    p = W.PROFILES["production_like"]
    assert abs(2 * p["A_MM"] - 33.8) < 0.5 and abs(2 * p["B_MM"] - 13.05) < 0.5 and p["N_RIM"] in (251, 252, 256)      # the interface's opening extents / rim vertex counts
    assert 0.5 <= p["STEP_MM"] <= 1.0 and p["R"] < 0.100        # radial spacing within the interface's measured edge-length band (median 0.86 mm)
