"""The default route for generated avatars (factory/avatar/route.py, contracts/workflow/avatar-route.json), proven on TWO synthetic projects that share nothing: each supplies its own source, measurements
and evidence; neither borrows a coordinate, weight, calibration value or verdict from the other or from a real avatar.  No paid generation, no avatar construction."""
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from factory.avatar import build_order as BO
from factory.avatar import garment_schedule as GS
from factory.avatar import route as R

REPO = Path(__file__).resolve().parents[3]
SCOPE = {"id": "garment_construction", "covers": ["reconstruct_garment"], "set_by": "a synthetic requester", "authority": "explicitly requested custom garment construction for this synthetic project"}


def _project(pid, source_name, route=None, **extra):
    d = {"product_id": pid, "display_name": pid, "sources": [{"id": source_name, "kind": "3d", "provider": "meshy", "path": "assets/%s.glb" % pid, "sha256": hashlib.sha256(pid.encode()).hexdigest()}]}
    if route is not None:
        d["route"] = route
    d.update(extra)
    return d


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "contracts" / "workflow").mkdir(parents=True)
    shutil.copy(REPO / R.CONTRACT_REL, tmp_path / R.CONTRACT_REL)
    shutil.copy(REPO / BO.CONTRACT_REL, tmp_path / BO.CONTRACT_REL)
    (tmp_path / "contracts" / "recipes").mkdir()
    shutil.copy(REPO / "contracts" / "recipes" / "source-preserving-carrier.json", tmp_path / "contracts" / "recipes" / "source-preserving-carrier.json")
    return tmp_path


def _write(repo, proj):
    d = repo / "avatar-projects" / proj["product_id"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "PROJECT.json").write_text(json.dumps(proj), encoding="utf-8")
    return d / "PROJECT.json"


# --------------------------------------------------------------------------- selection
def test_two_unrelated_generated_projects_are_both_selected_onto_the_default_route(repo):
    a, b = _project("synthetic-fox", "fox_master"), _project("synthetic-heron", "heron_master")
    ra, rb = R.resolve(repo, a), R.resolve(repo, b)
    for r in (ra, rb):
        assert r["route"] == R.DEFAULT_ROUTE and "factory default" in r["selected_by"] and r["problems"] == [] and r["custom_scopes"] == []


def test_an_explicit_route_wins_and_a_bad_one_is_reported(repo):
    ok = R.resolve(repo, _project("p", "s", route={"id": R.DEFAULT_ROUTE, "custom_construction_scopes": [SCOPE]}))
    assert ok["selected_by"].startswith("PROJECT.json") and ok["problems"] == [] and ok["custom_scopes"][0]["id"] == "garment_construction"
    assert R.resolve(repo, _project("p", "s", route={"id": "NO_SUCH_ROUTE/9"}))["problems"]
    assert R.resolve(repo, _project("p", "s", route={"id": R.DEFAULT_ROUTE, "custom_construction_scopes": [{"id": "x", "covers": ["reconstruct_garment"]}]}))["problems"]      # no setter, no authority


def test_a_legacy_order_without_a_route_and_a_project_with_no_source_are_never_silently_routed(repo):
    legacy = R.resolve(repo, _project("p", "s", build_order=BO.BUILD_ORDER_ID))
    assert legacy["route"] == R.LEGACY_UNRECONCILED and legacy["problems"]
    none = R.resolve(repo, {"product_id": "q", "sources": [{"id": "ref", "kind": "2d", "provider": "an image"}]})
    assert none["route"] == R.UNSELECTED and none["problems"]


# --------------------------------------------------------------------------- the shared gate applies it (no silent fallback to reconstruction)
def test_the_shared_stage_gate_refuses_construction_on_the_default_route_without_a_scope(repo):
    p = _project("synthetic-fox", "fox_master")
    probs = BO.stage_problems(repo, p, "cuff-all")
    assert probs and any("reconstruct_garment" in x and "refuses" in x for x in probs)
    with pytest.raises(SystemExit, match="reconstruct_garment"):
        GS.refuse_if_blocked(_write(repo, p), "cuff-all")                                  # the launcher path (garment_schedule.refuse_if_blocked) hits it too


def test_mechanics_stages_and_permitted_operations_are_not_refused(repo):
    p = _project("synthetic-fox", "fox_master")
    for op in ("rig", "weights", "facial_expressions", "blinking", "mouth_visemes", "attachments", "clothing_deformation", "optimize_with_source_comparison"):
        assert BO.stage_problems(repo, p, "mechanics-pass", {"route_operation": op}) == [], op
    assert BO.stage_problems(repo, p, "mechanics-pass") == []


def test_every_refused_operation_needs_its_own_explicit_scope(repo):
    contract = R.load_contract(repo)
    refused = contract["routes"][R.DEFAULT_ROUTE]["refused_operations"]
    bare = _project("synthetic-heron", "heron_master")
    for op in refused:
        assert BO.stage_problems(repo, bare, "mechanics-pass", {"route_operation": op}), op
    scoped = _project("synthetic-heron", "heron_master", route={"id": R.DEFAULT_ROUTE, "custom_construction_scopes": [SCOPE]})
    assert BO.stage_problems(repo, scoped, "cuff-all") == []                                             # the explicitly requested scope is honoured ...
    assert BO.stage_problems(repo, scoped, "mechanics-pass", {"route_operation": "reconstruct_body"})    # ... and covers only what it names
    assert BO.stage_problems(repo, scoped, "mechanics-pass", {"route_operation": "redesign_character"})


# --------------------------------------------------------------------------- trust is computed, per avatar, from files and hashes
def _status(repo, proj):
    return {c["component"]: c for c in R.component_status(repo, proj)}


def test_editing_a_status_or_maturity_word_does_not_make_anything_trusted(repo):
    p = _project("synthetic-fox", "fox_master")
    before = _status(repo, p)
    assert before["clothing_deformation"]["method_status"] == "EXPERIMENTAL" and before["recipe:source-preserving-carrier"]["method_status"] == "EXPERIMENTAL"
    c = json.loads((repo / R.CONTRACT_REL).read_text(encoding="utf-8"))
    for comp in c["components"]:
        comp["maturity_requires"] = []                                                                    # try to wave the client-evidence requirement away
    (repo / R.CONTRACT_REL).write_text(json.dumps(c), encoding="utf-8")
    rp = repo / "contracts" / "recipes" / "source-preserving-carrier.json"
    r = json.loads(rp.read_text(encoding="utf-8")); r["status"] = "TRUSTED"; rp.write_text(json.dumps(r), encoding="utf-8")      # ... and relabel a recipe
    after = _status(repo, p)
    assert after["clothing_deformation"]["method_status"] == "EXPERIMENTAL" and after["mechanics_face_blink_mouth"]["method_status"] == "EXPERIMENTAL"
    assert after["recipe:source-preserving-carrier"]["method_status"] == "EXPERIMENTAL"                   # its own validation still fails: a word is not evidence


def test_evidence_belongs_to_one_avatar_and_to_the_bytes_it_names(repo):
    a, b = _project("synthetic-fox", "fox_master"), _project("synthetic-heron", "heron_master")
    _write(repo, a); _write(repo, b)
    (repo / "builds").mkdir()
    subj = repo / "builds" / "fox_candidate.fbx"; subj.write_bytes(b"FOX BYTES")
    R.record_evidence(repo, "synthetic-fox", "early_unity_integration", subject_path="builds/fox_candidate.fbx", measurements={"fox_own_measurement": 1.0}, recorded_by="test")
    assert _status(repo, a)["early_unity_integration"]["this_avatar"] == "EVIDENCED"
    assert _status(repo, b)["early_unity_integration"]["this_avatar"] == "UNPROVEN_FOR_THIS_AVATAR"       # nothing of the fox's counts for the heron
    # a record copied into the other avatar's folder does not count either: it names the wrong product
    dst = R.evidence_path(repo, "synthetic-heron", "early_unity_integration"); dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(R.evidence_path(repo, "synthetic-fox", "early_unity_integration"), dst)
    assert any("product" in x for x in R.evidence_problems(repo, b, "early_unity_integration"))
    subj.write_bytes(b"CHANGED AFTER THE RECORD")
    assert any("no longer match" in x for x in R.evidence_problems(repo, a, "early_unity_integration"))      # evidence of old bytes is not evidence of new ones
    with pytest.raises(R.RouteRefused):
        R.record_evidence(repo, "synthetic-fox", "early_unity_integration", subject_path="builds/fox_candidate.fbx", measurements={}, recorded_by="test")      # no measurements, no record


def test_client_evidence_on_one_avatar_makes_the_method_trusted_but_not_the_other_avatar_proven(repo):
    a, b = _project("synthetic-fox", "fox_master"), _project("synthetic-heron", "heron_master")
    _write(repo, a); _write(repo, b)
    for comp in R.load_contract(repo)["components"]:                                    # the files the component names must exist in this repo (part of the trust rule)
        for f in comp.get("code", []):
            (repo / f).parent.mkdir(parents=True, exist_ok=True); (repo / f).write_text("x", encoding="utf-8")
    subj = repo / "fox_clothing.fbx"; subj.write_bytes(b"FOX CLOTHING")
    R.record_evidence(repo, "synthetic-fox", "clothing_deformation", subject_path="fox_clothing.fbx", measurements={"fox_stretch": 1.1}, recorded_by="test", client_runtime_verified=True, verified_in="VRChat client (synthetic)")
    sa, sb = _status(repo, a)["clothing_deformation"], _status(repo, b)["clothing_deformation"]
    assert sa["method_status"] == "TRUSTED" and sb["method_status"] == "TRUSTED"                         # the METHOD now has hash-bound client evidence somewhere ...
    assert sa["this_avatar"] == "EVIDENCED" and sb["this_avatar"] == "UNPROVEN_FOR_THIS_AVATAR"          # ... and the heron still has to show it on its own bytes


# --------------------------------------------------------------------------- nothing of one avatar is a default; the real projects are reconciled
def test_no_avatar_specific_value_is_baked_into_the_route(repo):
    text = ((REPO / R.CONTRACT_REL).read_text(encoding="utf-8") + (REPO / "factory" / "avatar" / "route.py").read_text(encoding="utf-8")).lower()
    for token in ("lord", "beeruz", "zyvrax", "relay", "z2g", "z2k", "z2l"):
        assert token not in text, token


def test_the_real_projects_declare_their_route_and_lord_zs_custom_scopes_are_explicit():
    lz = R.resolve(REPO, json.loads((REPO / "avatar-projects" / "lord-z" / "PROJECT.json").read_text(encoding="utf-8")))
    assert lz["problems"] == [] and lz["route"] == R.DEFAULT_ROUTE and {s["id"] for s in lz["custom_scopes"]} == {"separate_garments_and_accessories", "base_body_source_derivation"}
    assert all(s["set_by"] == "Gary" and s["authority"] for s in lz["custom_scopes"])
    rl = R.resolve(REPO, json.loads((REPO / "avatar-projects" / "relay" / "PROJECT.json").read_text(encoding="utf-8")))
    assert rl["problems"] == [] and rl["custom_scopes"] == []
