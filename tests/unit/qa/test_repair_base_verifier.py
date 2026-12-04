"""Repair-base verifier (Lord Z, b328e382 geometry + cleaned candidate04 material replay): the evidence the tool wrote must pass the REAL gate functions, and every adversarial mutation of it must be refused.  Texture-embedded domains
(Codex ruling 2026-10-11) are bound to exact mesh, UV set, material slot and texture hashes.  Needs the coordinating checkout's builds/ (skipped where absent).  The trusted-operation registry must stay empty."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from factory.avatar import component_baseline as CB
from factory.chronicle import lessons as LL
from tools import lordz_repair_base_verify as RV

REPO = Path(__file__).resolve().parents[3]
DATA = Path("C:/Projects/vrchat-avatar-factory")
OUT = DATA / "builds/_work/lord-z-sale/c04-on-b328-20261011e/repair-base-3"
pytestmark = pytest.mark.skipif(not (OUT / "evidence.json").is_file(), reason="needs the coordinating checkout's builds/")


def load():
    return json.loads((OUT / "evidence.json").read_text("utf-8")), json.loads((OUT / "authority.json").read_text("utf-8"))


def info_for(auth_doc=None, tmp=None):
    ev, auth = load()
    scope = LL.product_scope(DATA, "lord-z")
    path = OUT / "authority.json"
    if auth_doc is not None:
        path = tmp / "authority.json"
        path.write_text(json.dumps(auth_doc), "utf-8")
    item = {"path": RV.rel(DATA, path) if path.is_relative_to(DATA) else str(path), "sha256": RV.sha(path)}
    return CB.authority_check(DATA, "lord-z", {"product": scope["product"], "lineage": scope["lineage_id"]}, item, ev["candidate_sha256"])


def test_the_evidence_the_tool_wrote_passes_the_real_gate_functions():
    ev, auth = load()
    info, bad = info_for()
    assert bad == [] and info is not None
    assert CB.attribution_problems(ev["attribution"], info, ev["candidate_sha256"]) == []
    sha, probs, plan = CB.repair_plan_problems(DATA, {"path": RV.rel(DATA, OUT / "repair-plan.json"), "sha256": RV.sha(OUT / "repair-plan.json")}, info, ev["candidate_sha256"], set(RV.WRITERS))
    assert probs == [] and sha == ev["repair_plan_sha256"]
    assert set(ev["frozen_region_digests"]) == set(plan["frozen_regions"]) and ev["ok"] is True and ev["preflight"]["violated"] == []
    assert ev["recipe_version"] == RV.RECIPE_VERSION and ev["tool_code_sha256"] == RV.tool_code_sha256()


def test_every_face_is_attributed_once_to_the_approved_assembly_with_measured_identity():
    ev, _ = load()
    t = ev["attribution"]
    assert t["total_faces"] == sum(o["faces"] for o in t["objects"]) == 38635 and t["unattributed_faces"] == 0 and t["overlaps"] == 0
    assert {p["source_id"] for p in t["partitions"]} == {RV.SOURCE}
    assert all(p["deviation_mm"]["max"] <= RV.IDENTITY_TOL_MM for p in t["partitions"])
    assert {p["region"] for p in t["partitions"]} == {"head", "body", "arms", "hands", "garments"}
    assert {d["region"] for d in t["domains"]} == {"ornaments", "garments"}


def test_the_hands_are_measured_against_the_approved_hands():
    ev, _ = load()
    h = ev["preflight"]["checks"]["hands_vs_e98e90a6_mm"]
    assert h["n"] > 6000 and h["p99"] <= RV.HAND_P99_MM and h["max"] <= RV.HAND_MAX_MM


def test_the_trusted_operation_registry_is_still_empty():
    assert json.loads((REPO / "contracts/assembly/trusted-operations.json").read_text("utf-8"))["tools"] == []


@pytest.mark.parametrize("name,mutate,why", [
    ("domain texture hash", lambda t: t["domains"][0]["textures"].__setitem__("basecolor", {"sha256": "0" * 64}), "exact texture hashes"),
    ("domain dropped", lambda t: t.__setitem__("domains", []), "required regions"),
    ("domain on an unknown object", lambda t: t["domains"][0].__setitem__("object", "Nowhere"), "not a declared texture-embedded domain"),
    ("domain on another slot", lambda t: t["domains"][0].__setitem__("material_slot", 3), "not a declared texture-embedded domain"),
    ("domain on another UV set", lambda t: t["domains"][0].__setitem__("uv_set", "UVMap.001"), "not a declared texture-embedded domain"),
    ("domain without a geometry digest", lambda t: t["domains"][0].__setitem__("geometry_digest_sha256", "x"), "geometry digest"),
    ("deviation above tolerance", lambda t: t["partitions"][0].__setitem__("deviation_mm", {"p99": 3.0, "max": 9.0, "n": 1}), "exceeds its declared tolerance"),
    ("malformed deviation", lambda t: t["partitions"][0].__setitem__("deviation_mm", "0"), "malformed deviation"),
    ("an unattributed face", lambda t: t["partitions"][0].__setitem__("face_ranges", [[a, b - 1] if i == 0 else [a, b] for i, (a, b) in enumerate(t["partitions"][0]["face_ranges"])]), "face"),
    ("an overlapping face", lambda t: t["partitions"][1].__setitem__("face_ranges", t["partitions"][1]["face_ranges"] + [t["partitions"][0]["face_ranges"][0]]) if t["partitions"][1]["object"] == t["partitions"][0]["object"] else t["partitions"][1].__setitem__("object", t["partitions"][0]["object"]), "face"),
    ("another candidate", lambda t: t.__setitem__("candidate_sha256", "1" * 64), "different candidate bytes"),
    ("another source", lambda t: t["partitions"][0].__setitem__("source_sha256", "2" * 64), "not a live authority source"),
])
def test_must_fail__adversarial_attribution_and_domain_mutations(name, mutate, why):
    ev, _ = load()
    info, bad = info_for()
    t = copy.deepcopy(ev["attribution"])
    mutate(t)
    probs = CB.attribution_problems(t, info, ev["candidate_sha256"])
    assert probs and any(why in p for p in probs), (name, probs)


def test_must_fail__an_authority_whose_domain_texture_changed_or_region_maps_to_a_missing_domain(tmp_path):
    ev, auth = load()
    a = copy.deepcopy(auth)
    a["texture_embedded_domains"][0]["textures"]["basecolor"]["sha256"] = "3" * 64
    info, bad = info_for(a, tmp_path)
    assert info is None and any("no longer hashes" in p for p in bad)
    a = copy.deepcopy(auth)
    a["regions"]["ornaments"] = {"domain": "nonexistent"}
    info, bad = info_for(a, tmp_path)
    assert info is None and any("not declared for that region" in p for p in bad)
    a = copy.deepcopy(auth)
    a["texture_embedded_domains"][0]["geometry_source"] = "not-a-source"
    info, bad = info_for(a, tmp_path)
    assert info is None and any("not a construction source" in p for p in bad)
    a = copy.deepcopy(auth)
    a["texture_embedded_domains"][0]["textures"] = {}
    info, bad = info_for(a, tmp_path)
    assert info is None and any("texture_embedded_domains must be" in p for p in bad)


def test_must_fail__an_authority_that_omits_a_required_source_or_names_a_superseded_target(tmp_path):
    ev, auth = load()
    a = copy.deepcopy(auth)
    a["construction_sources"] = [s for s in a["construction_sources"] if s != "meshy-arm-extract-2-2-1"]
    info, bad = info_for(a, tmp_path)
    assert info is None and any("omits required component sources" in p for p in bad)
    a = copy.deepcopy(auth)
    a["appearance_target"] = "final-target"
    info, bad = info_for(a, tmp_path)
    assert info is None and any("superseded" in p or "rank-1" in p for p in bad)


def test_must_fail__a_repair_plan_that_preserves_leaf_names_an_unregistered_writer_or_overlaps_regions(tmp_path):
    ev, auth = load()
    info, bad = info_for()
    if info is None:
        pytest.skip("the live repair-base authority is not a valid positive control: " + "; ".join(bad))
    plan = json.loads((OUT / "repair-plan.json").read_text("utf-8"))

    def check(edit):
        p = copy.deepcopy(plan)
        edit(p)
        f = tmp_path / "plan.json"
        f.write_text(json.dumps(p), "utf-8")
        return CB.repair_plan_problems(DATA, {"path": str(f), "sha256": RV.sha(f)}, info, ev["candidate_sha256"], set(RV.WRITERS))[1]
    assert any("preserving leaf-bearing appearance" in x for x in check(lambda p: p["appearance"].__setitem__("preserved_appearance", [{"what": "leaf motif on the vest"}])))
    assert any("not registered corrective repair writers" in x for x in check(lambda p: p["writers"].append("lord_z_export_everything")))
    assert any("partition the required regions" in x for x in check(lambda p: p["frozen_regions"].append("hands")))
    assert any("outside the declared repair regions" in x for x in check(lambda p: p["defects"].append({"id": "x", "kind": "k", "region": "head", "status": "OPEN"})))


def test_ranges_compress_contiguous_faces_exactly():
    assert RV.ranges([0, 1, 2, 5, 6, 9]) == [[0, 3], [5, 7], [9, 10]] and RV.ranges([]) == []
